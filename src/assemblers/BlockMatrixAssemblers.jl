struct IncompatibleBlockFieldsError <: AbstractFECError
    msg::String
end
_incompatible_block_fields(msg::String) = throw(IncompatibleBlockFieldsError(msg))

const DofManagers = Tuple{DofManager, Vararg{DofManager}}

abstract type AbstractBlockAssembler <: AbstractAssembler end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Assembler for mixed problems, e.g. displacement and pressure, with one function space per field.

The unknowns of all fields are stored one field after another in a single vector, and
`stiffness(asm)` and `mass(asm)` are ordinary sparse matrices of the coupled system, so they
work with any solver. Use [`blocked`](@ref) to access the block of a field or a pair of fields.

The kernels of the physics take a tuple with one entry per field for `interps` (or `ref_fe`),
`x_el`, `u_el`, `u_el_old` and `v_el`. A residual returns a tuple of vectors and a stiffness or
mass returns a tuple of rows, e.g. `((K_uu, K_up), (K_pu, K_pp))`.
"""
struct BlockSparseMatrixAssembler{
    SparseMatrixType,
    UseInPlaceMethods,
    Assemblers    <: Tuple{SparseMatrixAssembler, Vararg{SparseMatrixAssembler}},
    Dofs          <: DofManagers,
    MatrixPattern <: AbstractMatrixPattern,
    VectorPatterns,
    RV            <: AbstractVector{Float64},
    Fields,
    ScalarStorage
} <: AbstractBlockAssembler
    field_assemblers::Assemblers
    dof::Dofs
    matrix_pattern::MatrixPattern
    vector_pattern::VectorPatterns
    constraint_storage::RV
    # empty until first read
    mass_storage::RV
    residual_storage::Fields
    residual_unknowns::RV
    scalar_quadrature_storage::ScalarStorage
    stiffness_storage::RV
    stiffness_action_storage::Fields
    stiffness_action_unknowns::RV

    function BlockSparseMatrixAssembler{SparseMatrixType, UseInPlaceMethods}(
        field_assemblers, matrix_pattern, constraint_storage, mass_storage,
        residual_unknowns, stiffness_storage, stiffness_action_unknowns
    ) where {SparseMatrixType, UseInPlaceMethods}
        dof = map(x -> x.dof, field_assemblers)
        vector_pattern = map(x -> x.vector_pattern, field_assemblers)
        residual_storage = BlockField(map(x -> x.residual_storage, field_assemblers))
        scalar_quadrature_storage = first(field_assemblers).scalar_quadrature_storage
        stiffness_action_storage = BlockField(map(x -> x.stiffness_action_storage, field_assemblers))
        new{
            SparseMatrixType, UseInPlaceMethods,
            typeof(field_assemblers), typeof(dof), typeof(matrix_pattern), typeof(vector_pattern),
            typeof(stiffness_storage), typeof(residual_storage), typeof(scalar_quadrature_storage)
        }(
            field_assemblers, dof, matrix_pattern, vector_pattern,
            constraint_storage, mass_storage,
            residual_storage, residual_unknowns,
            scalar_quadrature_storage,
            stiffness_storage,
            stiffness_action_storage, stiffness_action_unknowns
        )
    end
end

"""
$(TYPEDSIGNATURES)
The function spaces must come from meshes with the same element blocks and elements in the same
order, e.g. a mesh and its [`linear_mesh`](@ref), and have the same number of quadrature points.
"""
function BlockSparseMatrixAssembler(
    dofs::DofManagers;
    sparse_matrix_type::Symbol = :csc,
    use_inplace_methods::Bool = false
)
    return BlockSparseMatrixAssembler{
        _sym_to_sparse_matrix_type(sparse_matrix_type), use_inplace_methods
    }(dofs)
end

"""
$(TYPEDSIGNATURES)
Type stable, which executables built with `--trim` need. `SparseMatrixType` is e.g. `CSCMatrix()`.
"""
function BlockSparseMatrixAssembler{SparseMatrixType, UseInPlaceMethods}(
    dofs::DofManagers
) where {SparseMatrixType, UseInPlaceMethods}
    _check_compatible_fields(dofs)
    dofs = _share_coloring(dofs)
    field_assemblers = map(dofs) do dof
        SparseMatrixAssembler{SparseMatrixType, UseInPlaceMethods, false}(dof; matrix_free = true)
    end
    matrix_pattern = _unbuilt_matrix_pattern(dofs)
    return BlockSparseMatrixAssembler{SparseMatrixType, UseInPlaceMethods}(
        field_assemblers, matrix_pattern,
        vcat(map(x -> x.constraint_storage, field_assemblers)...), zeros(0),
        create_unknowns(dofs), zeros(matrix_pattern.max_entries[1]), create_unknowns(dofs)
    )
end

function BlockSparseMatrixAssembler(
    vars::Tuple{AbstractFunction, Vararg{AbstractFunction}};
    use_condensed::Bool = false,
    kwargs...
)
    dofs = map(var -> DofManager(var; use_condensed = use_condensed), vars)
    return BlockSparseMatrixAssembler(dofs; kwargs...)
end

function Base.show(io::IO, asm::BlockSparseMatrixAssembler)
    n_dofs = map(_num_system_dofs, asm.dof)
    println(io, "BlockSparseMatrixAssembler:")
    println(io, "  Block layout = $(length(n_dofs)) x $(length(n_dofs))")
    for dof in asm.dof
        show(io, dof; pad = "  ")
        println(io)
    end
    println(io, "  Matrix sizes:")
    for m in n_dofs
        println(io, "    ", join(("($m, $n)" for n in n_dofs), ", "))
    end
end

@inline function Base.getproperty(asm::BlockSparseMatrixAssembler, name::Symbol)
    if name === :mass_storage
        return _mass_storage(asm)
    elseif name === :matrix_pattern
        return _matrix_pattern(getfield(asm, :matrix_pattern), getfield(asm, :dof))
    end
    return getfield(asm, name)
end

KA.get_backend(asm::BlockSparseMatrixAssembler) = KA.get_backend(first(asm.dof))

_sparse_matrix_type(::BlockSparseMatrixAssembler{T}) where T = T
_use_inplace_methods(::BlockSparseMatrixAssembler{T, U}) where {T, U} = U
_use_sparse_vector(::BlockSparseMatrixAssembler) = false
_is_matrix_free(::BlockSparseMatrixAssembler) = false

#######################################################################
# Layout of the coupled system
#######################################################################
_is_condensed(dofs::DofManagers) = _is_condensed(first(dofs))
_num_system_dofs(dofs::DofManagers) = sum(_num_system_dofs, dofs)
function_space(dofs::DofManagers) = map(function_space, dofs)

# rows of each field in the coupled system
@inline function _field_ranges(dofs::NTuple{N, DofManager}) where N
    lengths = map(_num_system_dofs, dofs)
    stops = cumsum(lengths)
    return ntuple(i -> (stops[i] - lengths[i] + 1):stops[i], Val(N))
end

@inline _field_views(x::BlockedVector, dofs::DofManagers) = _field_views(parent(x), dofs)
@inline _field_views(x, dofs::DofManagers) = map(r -> view(x, r), _field_ranges(dofs))

"""
$(TYPEDSIGNATURES)
View a vector or matrix of the coupled system, such as `create_unknowns(asm)`, `residual(asm)`
or `stiffness(asm)`, as a blocked array with one block per field. With `using BlockArrays: Block`,
`blocked(asm, stiffness(asm))[Block(1, 2)]` couples the first field to the second.
"""
function blocked(asm::BlockSparseMatrixAssembler, x::AbstractVecOrMat)
    sizes = collect(map(_num_system_dofs, asm.dof))
    return BlockedArray(x, ntuple(_ -> sizes, ndims(x))...)
end

# Meshes that number their elements differently would otherwise couple
# unrelated elements without any error.
function _check_compatible_fields(dofs::DofManagers)
    fspaces = map(function_space, dofs)
    all(dof -> _is_condensed(dof) == _is_condensed(first(dofs)), dofs) ||
        _incompatible_block_fields("Either all or none of the fields can be condensed.")
    _foreach_field(Base.tail(fspaces)) do fspace
        block_names(fspace) == block_names(first(fspaces)) ||
            _incompatible_block_fields("The function spaces have different element blocks.")
        block_quadrature_sizes(fspace) == block_quadrature_sizes(first(fspaces)) ||
            _incompatible_block_fields(
                "The function spaces have different numbers of elements or quadrature points. " *
                "Use the same q_degree for all of them."
            )
        _have_same_elements(first(fspaces), fspace) ||
            _incompatible_block_fields("The meshes of the function spaces number their elements differently.")
        (fspace.elem_colors isa NoColoring) == (first(fspaces).elem_colors isa NoColoring) ||
            _incompatible_block_fields("Either all or none of the function spaces can have a coloring.")
    end
    return nothing
end

# the nodes both element types have, vertices come first in every element type
function _have_same_elements(fspace_1, fspace_2)
    X_1, X_2 = coordinates(fspace_1), coordinates(fspace_2)
    size(X_1, 1) == size(X_2, 1) || return false
    scale = maximum(abs, X_1.data; init = 0.0)
    for b in 1:num_blocks(fspace_1)
        conns_1, conns_2 = coordinate_connectivity(fspace_1, b), coordinate_connectivity(fspace_2, b)
        for e in axes(conns_1, 2), n in 1:min(size(conns_1, 1), size(conns_2, 1)), d in axes(X_1, 1)
            isapprox(X_1[d, conns_1[n, e]], X_2[d, conns_2[n, e]]; atol = 1e-8 * scale) || return false
        end
    end
    return true
end

# The kernels use the coloring of the first field for all of them. If it does not separate
# the dofs of the others, the first field gets one of the dofs of all fields.
function _share_coloring(dofs::DofManagers)
    fspaces = map(function_space, dofs)
    coloring = first(fspaces).elem_colors
    (coloring isa NoColoring || all(V -> validate_coloring(V.dof_conns, coloring), fspaces)) && return dofs
    lengths = map(num_entities, fspaces)
    offsets = cumsum(lengths) .- lengths
    conns = map(1:num_blocks(first(fspaces))) do b
        vcat(map((V, offset) -> connectivity(V, b) .+ offset, fspaces, offsets)...)
    end
    return (_with_coloring(first(dofs), DofColoring(Connectivity(conns))), Base.tail(dofs)...)
end

function _with_coloring(dof::DofManager{Condensed}, coloring::AbstractColoring) where Condensed
    (; var) = dof
    V = var.fspace
    fspace = FunctionSpace{_field_type(V)}(
        V.block_names, V.coords, V.dof_conns, V.dof_signs, coloring, V.elem_conns,
        V.elem_id_maps, V.node_id_map, V.ref_fes, V.elements
    )
    return DofManager{Condensed}(
        dof.dirichlet_dofs, dof.dof_to_unknown,
        dof.periodic_side_a_dofs, dof.periodic_side_b_dofs, dof.periodic_side_b_to_side_a_unknown,
        dof.unknown_dofs, typeof(var)(fspace, names(var))
    )
end

#######################################################################
# Sparsity pattern
#######################################################################
# The element matrices of all pairs of fields are in one vector, so the
# coupled matrix has the same kind of pattern as that of a single field. Each
# pair of fields (i, j) has its own entries in block_start_indices.
@inline function _pair_block(pattern, N::Int, i::Int, j::Int, b::Int)
    n_blocks = length(pattern.block_start_indices) ÷ (N * N)
    return ((i - 1) * N + j - 1) * n_blocks + b
end

@inline _matrix_block_storage(storage, pattern, ::DofManager, b::Int) = block_view(storage, pattern, b)
@inline function _matrix_block_storage(storage, pattern, ::NTuple{N, DofManager}, b::Int) where N
    return ntuple(Val(N)) do i
        ntuple(j -> block_view(storage, pattern, _pair_block(pattern, N, i, j, b)), Val(N))
    end
end

function _unbuilt_matrix_pattern(dofs::DofManagers)
    block_start_indices = Int[]
    n_entries = 0
    sizes = map(dof_1 -> map(dof_2 -> _setup_block_sizes(dof_1, dof_2), dofs), dofs)
    for row in sizes, (starts, n) in row
        append!(block_start_indices, starts .+ n_entries)
        n_entries += n
    end
    return SparseMatrixPattern(
        Int[], Int[], Int[],
        block_start_indices, [n_entries],
        Int[], Int[], Int[], Float64[],
        Int[], Int[], Float64[], Float64[]
    )
end

function _pair_pattern(dof_1::DofManager, dof_2::DofManager)
    _is_condensed(dof_1) && return SparseMatrixPattern(dof_1, dof_2)
    pattern = _unbuilt_matrix_pattern(dof_1, dof_2)
    _update_dofs!(
        pattern,
        dof_1, dof_1.dirichlet_dofs, dof_1.periodic_side_b_dofs,
        dof_2, dof_2.dirichlet_dofs, dof_2.periodic_side_b_dofs
    )
    return pattern
end

function _build_matrix_pattern!(pattern::SparseMatrixPattern, dofs::DofManagers)
    ranges = _field_ranges(dofs)
    pair_patterns = map(dof_1 -> map(dof_2 -> _pair_pattern(dof_1, dof_2), dofs), dofs)
    _resize_pattern!(pattern, sum(row -> sum(num_entries, row), pair_patterns), _num_system_dofs(dofs))
    n, storage_offset = 0, 0
    for i in eachindex(dofs), j in eachindex(dofs)
        pair_pattern = pair_patterns[i][j]
        ids = (n + 1):(n + num_entries(pair_pattern))
        pattern.Is[ids] .= pair_pattern.Is .+ (first(ranges[i]) - 1)
        pattern.Js[ids] .= pair_pattern.Js .+ (first(ranges[j]) - 1)
        pattern.unknown_dofs[ids] .= pair_pattern.unknown_dofs .+ storage_offset
        n = last(ids)
        storage_offset += pair_pattern.max_entries[1]
    end
    return nothing
end

function _matrix_pattern(pattern::SparseMatrixPattern, dofs::DofManagers)
    _is_unbuilt(pattern) && _build_matrix_pattern!(pattern, dofs)
    return pattern
end

#######################################################################
# Boundary conditions
#######################################################################
"""
$(TYPEDSIGNATURES)
`dirichlet_bcs` and `periodic_bcs` have one entry per field.
"""
function update_dofs!(assembler::BlockSparseMatrixAssembler, dirichlet_bcs::Tuple, periodic_bcs::Tuple)
    @assert length(dirichlet_bcs) == length(periodic_bcs) == length(assembler.dof)
    _foreach_field(update_dofs!, assembler.field_assemblers, dirichlet_bcs, periodic_bcs)
    _update_system!(assembler)
    return nothing
end

# bring the coupled system in line with the dof managers of the fields
function _update_system!(assembler::BlockSparseMatrixAssembler)
    pattern = getfield(assembler, :matrix_pattern)
    pattern isa CompressedMatrixPattern && _update_dofs!(pattern)
    if _is_condensed(assembler.dof)
        _foreach_field(_field_ranges(assembler.dof), assembler.field_assemblers) do ids, field_assembler
            assembler.constraint_storage[ids] .= field_assembler.constraint_storage
        end
    else
        n_dofs = _num_system_dofs(assembler.dof)
        resize!(assembler.residual_unknowns, n_dofs)
        resize!(assembler.stiffness_action_unknowns, n_dofs)
        _build_matrix_pattern!(pattern, assembler.dof)
    end
    return nothing
end

function assemble_vector_source!(assembler::AbstractBlockAssembler, Uu, p)
    _foreach_field(assemble_vector_source!, assembler.field_assemblers, _field_views(Uu, assembler.dof), p.field_parameters)
    return nothing
end

function assemble_vector_neumann_bc!(assembler::AbstractBlockAssembler, Uu, p)
    _foreach_field(assemble_vector_neumann_bc!, assembler.field_assemblers, _field_views(Uu, assembler.dof), p.field_parameters)
    return nothing
end

function assemble_vector_robin_bc!(assembler::AbstractBlockAssembler, Uu, p)
    _foreach_field(assemble_vector_robin_bc!, assembler.field_assemblers, _field_views(Uu, assembler.dof), p.field_parameters)
    return nothing
end

# a Robin BC only depends on its own field, so it is on the diagonal blocks
function assemble_matrix_robin_bc!(assembler::AbstractBlockAssembler, Uu, p)
    all(x -> length(x.robin_bcs) == 0, p.field_parameters) && return nothing
    _update_for_assembly!(p, assembler.dof, Uu)
    pattern, N = assembler.matrix_pattern, length(assembler.dof)
    ids = ntuple(identity, Val(N))
    _foreach_field(ids, assembler.field_assemblers, p.field_parameters) do i, field_assembler, p_i
        update_bc_values!(p_i.robin_bcs, field_assembler, coordinates(p_i), current_time(p), p_i.field)
        _assemble_matrix_weakly_enforced_bc!(
            assembler.stiffness_storage, pattern, field_assembler.dof,
            coordinates(p_i), p_i.robin_bcs, b -> _pair_block(pattern, N, i, i, b)
        )
    end
    return nothing
end

update_field_bcs!(U::BlockField, bcs::Tuple) = _foreach_field(update_field_bcs!, U.fields, bcs)

#######################################################################
# Assembled quantities
#######################################################################
for (f, storage) in (
    (:residual, :residual_unknowns),
    (:diagonal, :residual_unknowns),
    (:lumped_mass, :residual_unknowns)
)
    @eval function $f(asm::AbstractBlockAssembler)
        _foreach_field(_field_views(asm.$storage, asm.dof), asm.field_assemblers) do dst, field_assembler
            copyto!(dst, $f(field_assembler))
        end
        return asm.$storage
    end
end

function hvp(asm::AbstractBlockAssembler, v)
    dst = asm.stiffness_action_unknowns
    _foreach_field(_field_views(dst, asm.dof), asm.field_assemblers, _field_views(v, asm.dof)) do dst_i, field_assembler, v_i
        copyto!(dst_i, hvp(field_assembler, v_i))
    end
    return dst
end

function create_assembler_cache(asm::BlockSparseMatrixAssembler, ::AssembledMatrix)
    return fec_dense_array(KA.get_backend(asm), Float64, asm.matrix_pattern.max_entries[1])
end

function create_assembler_cache(asm::BlockSparseMatrixAssembler, type::AssembledScalar)
    return create_assembler_cache(first(asm.field_assemblers), type)
end

#######################################################################
# Methods of the element level helpers for a tuple of fields
#######################################################################
const FunctionSpaces = Tuple{FunctionSpace, Vararg{FunctionSpace}}
const ReferenceFEs = Tuple{AbstractReferenceFE, Vararg{AbstractReferenceFE}}

num_colors(fspaces::FunctionSpaces) = num_colors(first(fspaces))
_synchronize_color(fspaces::FunctionSpaces, backend) = _synchronize_color(first(fspaces), backend)
function _scatter_field(fspaces::FunctionSpaces, field::BlockField, b::Int)
    return BlockField(map((V, f) -> _scatter_field(V, f, b), fspaces, field.fields))
end

@inline _vector_block_storage(storage::BlockField, pattern, b::Int) = storage

# the dofs, nodes and signs of each field
function _element_connectivities(fspaces::FunctionSpaces, b::Int)
    conns = map(f -> _element_connectivities(f, b), fspaces)
    return map(c -> c[1], conns), map(c -> c[2], conns), map(c -> c[3], conns)
end
foreach_element(f, fspaces::FunctionSpaces, b::Int; kwargs...) = foreach_element(f, first(fspaces), b; kwargs...)

@inline function _element_connectivity(ref_fes::ReferenceFEs, dofs::Tuple, nodes::Tuple, signs::Tuple, e::Int)
    conns = map((r, d, n, s) -> _element_connectivity(r, d, n, s, e), ref_fes, dofs, nodes, signs)
    return map(c -> c[1], conns), map(c -> c[2], conns), map(c -> c[3], conns)
end

@inline function element_level_fields(
    ref_fes::ReferenceFEs, dofs_e::Tuple, nodes_e::Tuple, signs_e::Tuple, X::Tuple, fields::Vararg{Tuple, N}
) where N
    x_el = map(_element_coordinates, X, nodes_e)
    return (x_el, map(U -> map(_element_values, U, ref_fes, dofs_e, signs_e), fields)...)
end

# the block of rows i and columns j has the signs of field i on its rows and of field j on its columns
@inline _signed_value(::AssembledVector, R_el::Tuple, signs::Tuple) = map(_signed, R_el, signs)
@inline function _signed_value(::AssembledMatrix, K_el::Tuple, signs::Tuple)
    return map((K_i, s_i) -> map((K_ij, s_j) -> _signed(K_ij, s_i, s_j), K_i, signs), K_el, signs)
end

@inline _num_quadrature_points(ref_fes::ReferenceFEs) = _num_quadrature_points(first(ref_fes))
@inline _cell_interpolants(ref_fes::ReferenceFEs, q::Int) = map(r -> _cell_interpolants(r, q), ref_fes)

@inline _element_scratch(::AssembledScalar, ref_fes, U::Tuple) = zero(eltype(first(U)))
@inline function _element_scratch(
    type::Union{AssembledVector, AssembledDiagonal}, ref_fes::ReferenceFEs, U::Tuple
)
    return map((r, u) -> _element_scratch(type, r, u), ref_fes, U)
end
@inline function _element_scratch(type::AssembledMatrix, ref_fes::ReferenceFEs, U::Tuple)
    return map(ref_fes, U) do r_i, u_i
        map((r_j, u_j) -> _element_scratch(type, r_i, u_i, r_j, u_j), ref_fes, U)
    end
end

@inline _add(a, b) = a + b
@inline _add(a::Tuple, b::Tuple) = map(_add, a, b)

@inline function _accumulate_q_value(
    ::AdditiveAssembledReturnType, storage, val_q::Tuple, val_e::Tuple, q, e
)
    return _add(val_e, val_q)
end

@inline function _accumulate_q_value(type::AssembledDiagonal, storage, val_q::Tuple, val_e::Tuple, q, e)
    return _add(val_e, _element_value(type, val_q))
end

# Blocks have different types, so indexing them with an integer is not inferrable on GPUs.
# Take the first diagonal block and continue without the first row and column.
@inline _diagonal_blocks(::Tuple{}) = ()
@inline function _diagonal_blocks(rows::Tuple{Tuple, Vararg{Tuple}})
    return (first(first(rows)), _diagonal_blocks(map(Base.tail, Base.tail(rows)))...)
end

@inline _element_value(::AssembledDiagonal, d_el::SVector) = d_el
@inline _element_value(type::AssembledDiagonal, val::Tuple) = map(x -> _element_value(type, x), val)
@inline function _element_value(type::AssembledDiagonal, rows::Tuple{Tuple, Vararg{Tuple}})
    return _element_value(type, _diagonal_blocks(rows))
end

@inline _element_matvec(K_el::Tuple, v_el::Tuple) = map(K_i -> +(map(*, K_i, v_el)...), K_el)

@inline function _assemble_element!(storage::BlockField, val_el::Tuple, conns::Tuple, e::Int)
    map((s, v, c) -> _assemble_element!(s, v, c, e), storage.fields, val_el, conns)
    return nothing
end
@inline function _assemble_element!(
    storage::Tuple{Tuple, Vararg{Tuple}}, val_el::Tuple{Tuple, Vararg{Tuple}}, conns::Tuple, e::Int
)
    map(storage, val_el, conns) do s_i, v_i, c_i
        map((s, v) -> _assemble_element!(s, v, c_i, e), s_i, v_i)
        nothing
    end
    return nothing
end

@inline function _element_storage(
    type::AssembledVector, storage::BlockField, ref_fes::ReferenceFEs, U::Tuple, dofs_e::Tuple, signs_e::Tuple, e
)
    return map((s, r, u, d, g) -> _element_storage(type, s, r, u, d, g, e), storage.fields, ref_fes, U, dofs_e, signs_e)
end
@inline function _element_storage(
    ::AssembledMatrix, storage::Tuple, ref_fes::ReferenceFEs, U::Tuple, dofs_e::Tuple, signs_e::Tuple, e
)
    n_dofs = map((r, u) -> Val(ReferenceFiniteElements.num_cell_dofs(r) * num_fields(u)), ref_fes, U)
    return map(storage, n_dofs, signs_e) do s_i, m, g_i
        map((s, n, g_j) -> ElementMatrix(s, m, n, e, g_i, g_j), s_i, n_dofs, signs_e)
    end
end
