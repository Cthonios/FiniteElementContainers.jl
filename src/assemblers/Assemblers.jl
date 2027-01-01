"""
$(TYPEDEF)
$(TYPEDFIELDS)
"""
abstract type AbstractAssembler end
"""
$(TYPEDSIGNATURES)
"""
KA.get_backend(asm::AbstractAssembler) = KA.get_backend(asm.dof)

# The kernels run on one field or, for block assemblers, on a tuple of fields.
const FieldOrFields = Union{AbstractField, Tuple{AbstractField, Vararg{AbstractField}}}
const RefFEOrRefFEs = Union{AbstractReferenceFE, Tuple{AbstractReferenceFE, Vararg{AbstractReferenceFE}}}

# The connectivities that the element loop of block b reads: the dofs, the nodes of the
# geometry (nothing if they are the dofs) and the signs of the dofs (nothing if the dofs
# have no direction), each as its data and the offset of the block. They are taken once
# per block, so which gathers and scatters an element uses is fixed by their types.
_element_connectivities(fspace::FunctionSpace, b::Int) = _block_data(fspace.dof_conns, b), nothing, nothing
function _element_connectivities(fspace::FunctionSpace{L2Field}, b::Int)
  return _block_data(fspace.dof_conns, b), _block_data(fspace.elem_conns, b), nothing
end
function _element_connectivities(fspace::FunctionSpace{FT}, b::Int) where FT <: HcurlOrHdivField
  return _block_data(fspace.dof_conns, b), _block_data(fspace.elem_conns, b), _block_data(fspace.dof_signs, b)
end
# the field of block b that the element loop adds to
_scatter_field(fspace::FunctionSpace, field, b::Int) = _scatter_field(fspace.elem_colors, _kernel_field(field, b))
_scatter_field(::AbstractColoring, field) = field
_scatter_field(::NoColoring, field) = _atomic_field(field)

# elements of the next color can share dofs with those of this one
_synchronize_color(fspace::FunctionSpace, backend) = _synchronize_color(fspace.elem_colors, backend)
_synchronize_color(::AbstractColoring, backend) = KA.synchronize(backend)
_synchronize_color(::NoColoring, backend) = nothing

_block_data(conns::Connectivity, b::Int) = get_data(conns), block_offset(conns, b)

foreach_element(f::F, fspace::FunctionSpace, b::Int; kwargs...) where F = foreach_element(f, fspace.dof_conns, b; kwargs...)

# the dofs, nodes and signs of element e
@inline function _element_connectivity(ref_fe::AbstractReferenceFE, dofs, nodes, signs, e::Int)
  N = Val(ReferenceFiniteElements.num_cell_dofs(ref_fe))
  dofs_e = _element_entries(dofs, N, e)
  return dofs_e, _element_nodes(ref_fe, nodes, dofs_e, e), _element_entries(signs, N, e)
end

@inline _element_entries(::Nothing, ::Val{N}, e::Int) where N = nothing
@inline function _element_entries((data, offset)::Tuple{AbstractVector, Int}, ::Val{N}, e::Int) where N
  return SVector{N, Int}(ntuple(i -> @inbounds(data[offset + (e - 1) * N + i - 1]), Val(N)))
end

@inline _element_nodes(ref_fe, ::Nothing, dofs_e, e::Int) = dofs_e
@inline function _element_nodes(ref_fe, nodes, dofs_e, e::Int)
  geometry = ReferenceFiniteElements.geometry_element(ref_fe)
  return _element_entries(nodes, Val(ReferenceFiniteElements.num_cell_dofs(geometry)), e)
end

# The dofs of an element with signs s are s .* (its dofs in the reference element), so
# the values of an element are s .* (global values) and an element vector R or matrix K
# goes into the global system as s .* R or (s * s') .* K. Diagonals are unchanged.
@inline _signed(u_el, ::Nothing) = u_el
@inline function _signed(u_el::SVector{L, T}, signs::SVector{N, Int}) where {L, T, N}
  NF = L ÷ N
  return SVector{L, T}(ntuple(i -> signs[(i - 1) ÷ NF + 1] * u_el[i], Val(L)))
end
@inline _signed(K_el::SMatrix, ::Nothing, ::Nothing) = K_el
@inline function _signed(K_el::SMatrix{R, C, T, L}, row_signs, col_signs) where {R, C, T, L}
  s_r = _signed(ones(SVector{R, Int}), row_signs)
  s_c = _signed(ones(SVector{C, Int}), col_signs)
  return SMatrix{R, C, T, L}(ntuple(i -> s_r[(i - 1) % R + 1] * s_c[(i - 1) ÷ R + 1] * K_el[i], Val(L)))
end

@inline _element_matvec(K_el, v_el) = K_el * v_el
# max tells the compiler that loops over the points run at least once, which avoids copies of the
# element quantities
@inline _num_quadrature_points(ref_fe) = max(1, num_cell_quadrature_points(ref_fe))

# number of rows of the assembled system
_num_system_dofs(dof::DofManager) = _is_condensed(dof) ? length(dof) : length(dof.unknown_dofs)

abstract type AssembledReturnType end
abstract type AdditiveAssembledReturnType <: AssembledReturnType end
abstract type IndexedAssembledReturnType <: AssembledReturnType end

struct AssembledMatrix <: AdditiveAssembledReturnType
end

struct AssembledScalar <: IndexedAssembledReturnType
end

struct AssembledStruct{T} <: IndexedAssembledReturnType
end

struct AssembledVector <: AdditiveAssembledReturnType
end

struct AssembledSparseVector <: AdditiveAssembledReturnType
end

struct AssembledDiagonal <: AssembledReturnType
end

@inline _signed_value(::AssembledVector, R_el::SVector, signs) = _signed(R_el, signs)
@inline _signed_value(::AssembledMatrix, K_el::SMatrix, signs) = _signed(K_el, signs, signs)
@inline _signed_value(::Union{AssembledDiagonal, IndexedAssembledReturnType}, val_el, signs) = val_el

@inline function _accumulate_q_value(::AdditiveAssembledReturnType, storage, val_q, val_e, q, e)
  return val_e + val_q
end

@inline function _accumulate_q_value(::IndexedAssembledReturnType, storage, val_q, val_e, q, e)
  storage[q, e] = val_q
  return nothing
end

@inline function _accumulate_q_value(::AssembledDiagonal, storage, K_q::SMatrix{N, N, T}, val_e, q, e) where {N, T}
  diag_q = SVector{N, T}(ntuple(i -> K_q[i, i], Val(N)))
  return val_e + diag_q
end

# A diagonal-only element kernel returns the per-quadrature-point diagonal
# directly as an SVector, so the full N×N element matrix is never formed.
@inline function _accumulate_q_value(::AssembledDiagonal, storage, d_q::SVector{N, T}, val_e, q, e) where {N, T}
  return val_e + d_q
end

@inline function _accumulate_q_value(::AssembledScalar, storage::AbstractArray{T, 3}, val_q, val_e, q, e) where T
  # TODO will it always be 1 for how we're using this?
  storage[1, q, e] = val_q
  return nothing
end

@inline function _accumulate_q_value(::AssembledStruct{S}, storage::AbstractArray{T, 3}, val_q, val_e, q, e) where {S, T}
  # TODO will it always be 1 for how we're using this?
  storage[1, q, e] = val_q
  return nothing
end

# Below methods assume the if storage is a AbstraVector but NOT an AbstractField
# that the provided storage came from either a sparse matrix or vector
# if you pass a vector expecting it to act like a dense vector, it WON'T!
# for IndexedAssembledReturnType, does nothing
function _assemble_element!(
  storage, val_q, 
  conns, # all connectivities for this element
  ::Int
)
  return nothing
end

# assembled vector where storage is a field
function _assemble_element!(
  storage::AbstractField, R_el::SVector{NDOF, T}, 
  conns, # all connectivities for this element
  ::Int
) where {NDOF, T <: Number}
  n_dofs = num_fields(storage)
  for d in 1:n_dofs
    for n in axes(conns, 1)
      global_id = n_dofs * (conns[n] - 1) + d
      local_id = n_dofs * (n - 1) + d
      _add_entry!(get_data(storage), global_id - _data_offset(storage), R_el[local_id])
    end
  end
  return nothing
end

# sparse vector attempt
# this one is good for pbcs
function _assemble_element!(
  storage::AbstractVector, R_el::SVector{NDOF, T},
  conns,
  el_id::Int
) where {NDOF, T <: Number}
  # figure out ids needed to update
  start_id = (el_id - 1) * NDOF + 1
  end_id = start_id + NDOF - 1
  ids = start_id:end_id
  for (i, id) in enumerate(ids)
    storage[id] = R_el.data[i]
  end
  return nothing
end

function _assemble_element!(
  storage, K_el::SMatrix{NDOF1, NDOF2, T, NDOF1xNDOF2}, 
  conns, # all connectivities for this element
  el_id::Int
) where {NDOF1, NDOF2, T, NDOF1xNDOF2}
  # figure out ids needed to update
  start_id = (el_id - 1) * NDOF1xNDOF2 + 1
  end_id = start_id + NDOF1xNDOF2 - 1
  ids = start_id:end_id

  # get appropriate storage and update values
  for (i, id) in enumerate(ids)
    storage[id] = K_el.data[i]
  end
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
@inline function _cell_interpolants(ref_fe::R, q::Int) where R <: AbstractReferenceFE
  return @inbounds cell_interpolants(ref_fe, q)
end

"""
$(TYPEDEF)
The state variables of one element, handed to the kernels of a physics with
`assembly_granularity(physics) == ByElement()`.  `state_variables(states, q)` returns
the pair (old, new) of state-variable views of quadrature point `q`.
"""
struct ElementState{SO, SN}
  state_old::SO
  state_new::SN
  e::Int
  b::Int
end

@inline function state_variables(states::ElementState, q::Int)
  return state_variables(states.state_old, q, states.e, states.b),
         state_variables(states.state_new, q, states.e, states.b)
end

# Quadrature-point assemblies store one value per quadrature point; an
# element kernel returns them all at once, and this stores each in turn.
@inline function _store_element_values!(return_type::IndexedAssembledReturnType, storage, vals, e)
  for q in eachindex(vals)
    _accumulate_q_value(return_type, storage, vals[q], nothing, q, e)
  end
  return nothing
end

@inline _store_element_values!(::AssembledReturnType, storage, vals, e) = nothing

# A diagonal assembly accepts either the element diagonal or the element
# matrix, as the per-quadrature-point path does.
@inline function _element_value(::AssembledDiagonal, K_el::SMatrix{N, N, T}) where {N, T}
  return SVector{N, T}(ntuple(i -> K_el[i, i], Val(N)))
end
@inline _element_value(::AssembledReturnType, val_el) = val_el

# The element quantity of the return-type assemblies, at either granularity.
@inline function _element_quantity(
  ::ByElement, return_type, field, func, physics, ref_fe, x_el, t, dt, u_el, u_el_old,
  state_old, state_new, e, b, props_el, U
)
  states = ElementState(state_old, state_new, e, b)
  val_el = _element_value(return_type,
    func(physics, ref_fe, x_el, t, dt, u_el, u_el_old, states, props_el)
  )
  _store_element_values!(return_type, field, val_el, e)
  return val_el
end

@inline function _element_quantity(
  ::ByQuadraturePoint, return_type, field, func, physics, ref_fe, x_el, t, dt, u_el, u_el_old,
  state_old, state_new, e, b, props_el, U
)
  val_el = _element_scratch(return_type, ref_fe, U)
  for q in 1:_num_quadrature_points(ref_fe)
    interps = _cell_interpolants(ref_fe, q)
    state_old_q = state_variables(state_old, q, e, b)
    state_new_q = state_variables(state_new, q, e, b)
    val_q = func(physics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el)
    val_el = _accumulate_q_value(return_type, field, val_q, val_el, q, e)
  end
  return val_el
end

create_field(asm::AbstractAssembler) = create_field(asm.dof)
create_unknowns(asm::AbstractAssembler) = create_unknowns(asm.dof)

@inline function _element_level_connectivity(conns, e)
  return @views conns[:, e]
end

"""
$(TYPEDSIGNATURES)
"""
@inline function _element_level_fields(U::H1Field{T, D, NF}, ref_fe, conns, e) where {T, D, NF}
  NNPE = ReferenceFiniteElements.num_vertices(ref_fe)
  NxNDof = NNPE * NF
  u_el = @views SMatrix{NNPE, NF, eltype(U), NxNDof}(U[:, conns[:, e]])
  return u_el
end

@inline function _element_level_fields(U::H1Field{T, D, NF}, ref_fe, conns) where {T, D, NF}
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  u_el = @views SMatrix{NF, NNPE, eltype(U), NxNDof}(U[:, conns])
  return u_el
end

"""
$(TYPEDSIGNATURES)
"""
@inline function _element_level_fields_flat(U::H1Field{T, D, NF}, ref_fe, conns, e) where {T, D, NF}
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  u_el = @views SVector{NxNDof, eltype(U)}(U[:, conns[:, e]])
  return u_el
end

@inline function _element_level_fields_flat(U::AbstractContinuousField{T, D, NF}, ref_fe, conns) where {T, D, NF}
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  u_el = @views SVector{NxNDof, eltype(U)}(U[:, conns])
  return u_el
end

@inline function _element_level_fields_flat(
  U::Union{L2Field{<:Any, T, <:Any, <:Any, NF}, L2FieldView{T, <:Any, NF}}, ref_fe, conns::SVector{NNPE, Int}
) where {T, NF, NNPE}
  return SVector{NNPE * NF, T}(ntuple(i -> U[NF * (conns[(i - 1) ÷ NF + 1] - 1) + (i - 1) % NF + 1], Val(NNPE * NF)))
end

@inline function _element_coordinates(X::H1Field{T, D, ND}, nodes::SVector{N, Int}) where {T, D, ND, N}
  return @views SVector{ND * N, T}(X[:, nodes])
end

@inline function _element_coordinates_matrix(X::H1Field{T, D, ND}, nodes::SVector{N, Int}) where {T, D, ND, N}
  return @views SMatrix{ND, N, T, ND * N}(X[:, nodes])
end

@inline function _element_values(U, ref_fe, dofs_e, signs_e)
  return _signed(_element_level_fields_flat(U, ref_fe, dofs_e), signs_e)
end

@inline function element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U, U_old)
  x_el = _element_coordinates(X, nodes_e)
  u_el = _element_values(U, ref_fe, dofs_e, signs_e)
  u_el_old = _element_values(U_old, ref_fe, dofs_e, signs_e)
  return x_el, u_el, u_el_old
end

@inline function element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U, U_old, V)
  x_el, u_el, u_el_old = element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U, U_old)
  return x_el, u_el, u_el_old, _element_values(V, ref_fe, dofs_e, signs_e)
end

"""
$(TYPEDSIGNATURES)
"""
@inline function _element_scratch(::AssembledMatrix, ref_fe, U::AbstractField)
  NF = num_fields(U)
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  K_el = zeros(SMatrix{NxNDof, NxNDof, eltype(U), NxNDof * NxNDof})
  return K_el
end

"""
$(TYPEDSIGNATURES)
"""
@inline function _element_scratch(::AssembledScalar, ref_fe, U)
  s_el = zero(eltype(U))
  return s_el
end

"""
$(TYPEDSIGNATURES)
"""
@inline function _element_scratch(::AssembledStruct, ref_fe, U)
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
@inline function _element_scratch(::AssembledVector, ref_fe, U::AbstractField)
  NF = num_fields(U)
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  R_el = zeros(SVector{NxNDof, eltype(U)})
  return R_el
end

@inline function _element_scratch(::AssembledDiagonal, ref_fe, U::AbstractField)
  NF = num_fields(U)
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  return zeros(SVector{NxNDof, eltype(U)})
end

"""
$(TYPEDSIGNATURES)
Element level storage of element ```e``` for an in-place matrix assembly,
an ```ElementMatrix``` over the values of its block.
"""
@inline function _element_storage(
  ::AssembledMatrix, storage, ref_fe, U::AbstractField, dofs_e, signs_e, e
)
  NF = num_fields(U)
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  return ElementMatrix(storage, Val(NxNDof), Val(NxNDof), e, signs_e, signs_e)
end

"""
$(TYPEDSIGNATURES)
Element level storage of element ```e``` for an in-place vector assembly,
an ```ElementVector``` over the field.
"""
@inline function _element_storage(
  ::AssembledVector, storage::AbstractField, ref_fe, U, dofs_e, signs_e, e
)
  return ElementVector(storage, dofs_e, signs_e)
end

# element level sparse vector storage of a block, element e owns a
# contiguous chunk of NNPE * NF values
@inline function _element_storage(
  ::AssembledVector, storage::AbstractVector, ref_fe, U::AbstractField, dofs_e, signs_e, e
)
  NF = num_fields(U)
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  return _contiguous_element_vector(storage, Val(NNPE * NF), e, signs_e)
end

# fields are vectors too, but are always assembled into through the connectivity
@inline function _element_storage(
  ::AssembledVector, storage::AbstractField, ref_fe, U::AbstractField, dofs_e, signs_e, e
)
  return ElementVector(storage, dofs_e, signs_e)
end

# the diagonal of (s * s') .* K is the diagonal of K
@inline function _element_storage(::AssembledDiagonal, storage, ref_fe, U, dofs_e, signs_e, e)
  values = _element_storage(AssembledVector(), storage, ref_fe, U, dofs_e, _no_signs(signs_e), e)
  return _element_diagonal(values)
end
@inline _no_signs(signs) = nothing
@inline _no_signs(signs::Tuple) = map(_no_signs, signs)

@inline function _contiguous_element_vector(storage, ::Val{NDOF}, e::Int, signs = nothing) where NDOF
  offset = (e - 1) * NDOF
  return ElementVector(storage, SVector{NDOF, Int}(ntuple(i -> offset + i, Val(NDOF))), signs)
end

@inline function _element_scratch(
  ::AssembledMatrix,
  ref_fe_row,
  U_row::AbstractField,
  ref_fe_col,
  U_col::AbstractField,
)
  T, NFr, NFc = eltype(U_row), num_fields(U_row), num_fields(U_col)
  nr = num_cell_dofs(ref_fe_row) * NFr
  nc = num_cell_dofs(ref_fe_col) * NFc
  return zeros(SMatrix{nr, nc, T, nr * nc})
end

function _sparse_matrix_mass(asm::AbstractAssembler, coo_storage)
  pattern = asm.matrix_pattern
  return _sparse_matrix(pattern, _sparse_matrix_type(asm), coo_storage, _mass_values(pattern))
end

function _sparse_matrix_stiffness(asm::AbstractAssembler, coo_storage)
  pattern = asm.matrix_pattern
  return _sparse_matrix(pattern, _sparse_matrix_type(asm), coo_storage, _stiffness_values(pattern))
end

"""
$(TYPEDSIGNATURES)
"""
function _surface_interpolants(ref_fe::R, q::Int, side::Int) where R <: AbstractReferenceFE
  return @inbounds surface_interpolants(ref_fe, q, side)
end

# sort of public API
function function_space(assembler::AbstractAssembler)
  return function_space(assembler.dof)
end

"""
$(TYPEDSIGNATURES)
The Hessian operator currently aliases the assembled stiffness — no FE code
path in this repository writes a separate Hessian buffer.  If a future caller
needs `H ≠ K`, add a dedicated `hessian_storage` field on the assembler and
specialize this method accordingly.
"""
function hessian(asm::AbstractAssembler)
  return stiffness(asm)
end

# Adds the values of the periodic side b dofs to those of side a. They are then set to
# zero, so that it can be called again.
function _fold_periodic_dofs!(storage, dof::DofManager)
  side_as, side_bs = dof.periodic_side_a_dofs, dof.periodic_side_b_dofs
  storage_k = _kernel_field(storage)
  # atomic since corners can have several side b dofs for one side a dof
  fec_foreach(side_as) do n
    fec_atomic_add!(storage_k, side_as[n], storage_k[side_bs[n]])
  end
  fec_foreach(side_bs) do n
    storage_k[side_bs[n]] = zero(eltype(storage_k))
  end
  return nothing
end

# new approach requiring access to the v that makes Hv
"""
$(TYPEDSIGNATURES)
"""
function hvp(asm::AbstractAssembler, v)
  if _is_condensed(asm.dof)
    _adjust_matrix_action_entries_for_constraints!(
      asm.stiffness_action_storage, asm.constraint_storage, v
    )
    return asm.stiffness_action_storage.data
  else
    _fold_periodic_dofs!(asm.stiffness_action_storage, asm.dof)
    extract_field_unknowns!(
      asm.stiffness_action_unknowns,
      asm.dof,
      asm.stiffness_action_storage
    )
    return asm.stiffness_action_unknowns
  end
end

"""
$(TYPEDSIGNATURES)
The returned matrix can share its values with the assembler, so ```copy``` it to
keep it past the next call.
"""
function mass(asm::AbstractAssembler)
  if isempty(asm.mass_storage)
    return _zero_sparse_matrix(asm)
  end

  M = _sparse_matrix_mass(asm, asm.mass_storage)

  if _is_condensed(asm.dof)
    _adjust_matrix_entries_for_constraints!(M, asm.constraint_storage)
  end

  return M
end

"""
$(TYPEDSIGNATURES)
assumes assemble_vector! has already been called
"""
function residual(asm::AbstractAssembler)
  if _use_sparse_vector(asm)
    return sparsevec(asm.vector_pattern, asm.residual_unknowns)
  else
    if _is_condensed(asm.dof)
      _adjust_vector_entries_for_constraints!(
        asm.residual_storage, asm.constraint_storage
      )
      return asm.residual_storage.data
    else
      _fold_periodic_dofs!(asm.residual_storage, asm.dof)
      extract_field_unknowns!(
        asm.residual_unknowns, 
        asm.dof, 
        asm.residual_storage
      )
      return asm.residual_unknowns
    end
  end
end

"""
$(TYPEDSIGNATURES)
The returned matrix can share its values with the assembler, so ```copy``` it to
keep it past the next call.
"""
function stiffness(asm::AbstractAssembler)
  if isempty(asm.stiffness_storage)
    return _zero_sparse_matrix(asm)
  end

  K = _sparse_matrix_stiffness(asm, asm.stiffness_storage)

  if _is_condensed(asm.dof)
    _adjust_matrix_entries_for_constraints!(K, asm.constraint_storage)
  end

  return K
end

# Zero sparse matrix of the right shape for an assembler that hasn't (yet)
# assembled.  Matches the shape `_sparse_matrix` would produce: condensed →
# full ND*NN; uncondensed → length(unknown_dofs).
function _zero_sparse_matrix(asm::AbstractAssembler)
  n = _num_system_dofs(asm.dof)
  return SparseArrays.spzeros(n, n)
end

function _assemble_block!(
  field,
  func::F,
  b::Int, # block index
  physics::AbstractPhysics, #ref_fe::ReferenceFE,
  t::T, dt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  fspace, ref_fe::RefFEOrRefFEs,
  X::FieldOrFields, U::Solution, U_old::Solution, 
  return_type::R;
  gpu_block_size = 256
) where {
  F        <: Function,
  T        <: Number,
  Solution <: FieldOrFields,
  R        <: AssembledReturnType
}
  dofs, nodes, signs = _element_connectivities(fspace, b)
  field_b, U_b, U_old_b = _kernel_field(field, b), _kernel_field(U, b), _kernel_field(U_old, b)
  foreach_element(fspace, b; block_size = gpu_block_size) do e
    dofs_e, nodes_e, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, e)
    x_el, u_el, u_el_old = element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U_b, U_old_b)
    props_el = properties(props, e, b)
    val_el = _element_quantity(
      assembly_granularity(physics), return_type, field_b, func, physics, ref_fe,
      x_el, t, dt, u_el, u_el_old, state_old, state_new, e, b, props_el, U_b
    )
    _assemble_element!(field_b, _signed_value(return_type, val_el, signs_e), dofs_e, e)
  end
end

function _assemble_block!(
  field,
  func!::F,
  b::Int, # block index
  physics::AbstractPhysics,
  t::T, Δt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  fspace, ref_fe::RefFEOrRefFEs,
  X::FieldOrFields, U::Solution, U_old::Solution;
  gpu_block_size = 256
) where {
  F        <: Function,
  T        <: Number,
  Solution <: FieldOrFields
}
  dofs, nodes, signs = _element_connectivities(fspace, b)
  field_b, U_b, U_old_b = _kernel_field(field, b), _kernel_field(U, b), _kernel_field(U_old, b)
  foreach_element(fspace, b; block_size = gpu_block_size) do e
    dofs_e, nodes_e, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, e)
    x_el, u_el, u_el_old = element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U_b, U_old_b)
    props_el = properties(props, e, b)
    states = ElementState(state_old, state_new, e, b)
    K_el = _element_storage(AssembledMatrix(), field_b, ref_fe, U_b, dofs_e, signs_e, e)
    func!(K_el, physics, ref_fe, x_el, t, Δt, props_el, states, u_el, u_el_old)
  end
end

function create_assembler_cache(
  asm::AbstractAssembler, 
  ::AssembledMatrix
)
  return zeros(num_entries(asm.matrix_pattern))
end

function create_assembler_cache(
  asm::AbstractAssembler,
  ::AssembledScalar
)
  fspace = function_space(asm.dof)
  field = L2Field(undef, Float64, 1, block_quadrature_sizes(fspace))
  fill!(field, 0.0)
  return field
end

function create_assembler_cache(
  asm::AbstractAssembler, 
  ::AssembledVector
)
  return create_field(asm)
end

# some utilities
include("SparsityPatterns.jl")

# types
include("MatrixFreeOperator.jl")
include("MatrixFreeAction.jl")
include("MatrixFreeAssembler.jl")
include("SparseMatrixAssembler.jl")
include("BlockMatrixAssemblers.jl")

# methods
include("Vector.jl")

include("Diagonal.jl")
include("LumpedMass.jl")
include("Matrix.jl")
include("MatrixAction.jl")
include("QuadratureQuantity.jl")
include("Source.jl")
include("Utils.jl")
include("WeaklyEnforcedBCs.jl")
