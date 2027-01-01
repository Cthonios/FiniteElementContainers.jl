"""
$(TYPEDEF)
Assembler without storage for matrices. It is used like a [`SparseMatrixAssembler`](@ref),
but is created with the [`MatrixFreeOperator`](@ref)s of its mass and stiffness. There is nothing to assemble for
them, `stiffness(asm, Uu, p)` and `mass(asm, Uu, p)` evaluate products with a vector element by element.
"""
struct MatrixFreeAssembler{
  Condensed,
  UseInPlaceMethods,
  IV           <: AbstractArray{Int, 1},
  RV           <: AbstractArray{Float64, 1},
  Var          <: AbstractFunction,
  FieldStorage,
  M            <: MatrixFreeOperator,
  K            <: MatrixFreeOperator,
  TangentField <: Union{Nothing, L2Field}
} <: AbstractAssembler
  dof::DofManager{Condensed, Int, IV, Var}
  vector_pattern::SparseVectorPattern{IV}
  constraint_storage::RV
  residual_storage::FieldStorage
  residual_unknowns::RV
  scalar_quadrature_storage::L2Field{Int, Float64, Vector{Int}, RV, 1}
  stiffness_action_storage::FieldStorage
  stiffness_action_unknowns::RV
  mass_operator::M
  stiffness_operator::K
  tangent_storage::TangentField

  function MatrixFreeAssembler{Condensed, UseInPlaceMethods}(
    dof, vector_pattern, constraint_storage,
    residual_storage, residual_unknowns,
    scalar_quadrature_storage,
    stiffness_action_storage, stiffness_action_unknowns,
    mass_operator, stiffness_operator, tangent_storage
  ) where {Condensed, UseInPlaceMethods}
    new{
      Condensed, UseInPlaceMethods,
      _ids_type(dof), typeof(residual_unknowns),
      typeof(dof.var), typeof(residual_storage),
      typeof(mass_operator), typeof(stiffness_operator), typeof(tangent_storage)
    }(
      dof, vector_pattern, constraint_storage,
      residual_storage, residual_unknowns,
      scalar_quadrature_storage,
      stiffness_action_storage, stiffness_action_unknowns,
      mass_operator, stiffness_operator, tangent_storage
    )
  end
end

"""
$(TYPEDSIGNATURES)
The operators use the kernels `mass` and `stiffness` by default, or `mass_action!` and
`stiffness_action!` with `use_inplace_methods = true`. With
`stiffness_operator = MatrixFreeOperator(flux_tangent)` the stiffness stores the tangent at the
quadrature points, see [`flux_tangent`](@ref) and [`symmetric_flux_tangent`](@ref). Its actions share this storage, so only the last one is valid.
"""
function MatrixFreeAssembler(
  dof::DofManager;
  use_inplace_methods::Bool = false,
  mass_operator::MatrixFreeOperator = MatrixFreeOperator(use_inplace_methods ? mass_action! : mass),
  stiffness_operator::MatrixFreeOperator = MatrixFreeOperator(use_inplace_methods ? stiffness_action! : stiffness)
)
  vector_pattern = SparseVectorPattern(dof)
  constraint_storage = zeros(length(dof))
  constraint_storage[dof.dirichlet_dofs] .= 1.
  scalar_quadrature_storage = L2Field{Int, Float64, Vector{Int}, Vector{Float64}, 1}(
    undef, block_quadrature_sizes(function_space(dof))
  )
  fill!(scalar_quadrature_storage, 0.0)

  residual_storage = create_field(dof)

  return MatrixFreeAssembler{_is_condensed(dof), use_inplace_methods}(
    dof, vector_pattern, constraint_storage,
    residual_storage, create_unknowns(dof),
    scalar_quadrature_storage,
    create_field(dof), create_unknowns(dof),
    mass_operator, stiffness_operator,
    _create_tangent_storage(stiffness_operator.func, function_space(dof), residual_storage)
  )
end

function MatrixFreeAssembler(var::AbstractFunction; use_condensed::Bool = false, kwargs...)
  return MatrixFreeAssembler(DofManager(var; use_condensed = use_condensed); kwargs...)
end

function Base.show(io::IO, asm::MatrixFreeAssembler)
  println(io, "MatrixFreeAssembler")
  println(io, "  ", asm.dof)
end

_is_matrix_free(::MatrixFreeAssembler) = true
_use_inplace_methods(::MatrixFreeAssembler{C, U}) where {C, U} = U
_use_sparse_vector(::MatrixFreeAssembler) = false

"""
$(TYPEDSIGNATURES)
The stiffness at `Uu` as a [`MatrixFreeAction`](@ref), including the tangent of the Robin conditions of `p`.
"""
stiffness(asm::MatrixFreeAssembler, Uu, p) = MatrixFreeAction(asm.stiffness_operator, asm, Uu, p)

"""
$(TYPEDSIGNATURES)
The mass at `Uu` as a [`MatrixFreeAction`](@ref).
"""
mass(asm::MatrixFreeAssembler, Uu, p) = MatrixFreeAction(asm.mass_operator, asm, Uu, p)

# what the linear solvers need
_solver_stiffness!(asm::MatrixFreeAssembler, Uu, p) = stiffness(asm, Uu, p)
# there is no operator without parameters
_krylov_workspace(::MatrixFreeAssembler, sym, R) = krylov_workspace(Val(sym), KrylovConstructor(R))

#######################################################################
# Tangents stored at the quadrature points
#######################################################################
# With J = ∂X/∂ξ, ∇_X u = ∇_ξ u J⁻¹. Storing the tangent with respect to ∇_ξ u,
#   Â = (J⁻¹ ⊗ I) A (J⁻ᵀ ⊗ I),
# includes the geometry, so that products only need Â and the gradients ∇_ξ N of the reference element.

_tangent_type(::typeof(flux_tangent), ::Val{N}) where N = SMatrix{N, N, Float64, N * N}
_tangent_type(::typeof(symmetric_flux_tangent), ::Val{N}) where N = SHermitianCompact{N, Float64, (N * (N + 1)) ÷ 2}

_create_tangent_storage(::Function, fspace, field) = nothing
function _create_tangent_storage(func::StoredTangentKernel, fspace, field)
  throw(ArgumentError("$func is only supported for H1 fields."))
end
function _create_tangent_storage(func::StoredTangentKernel, fspace, field::H1Field)
  T = _tangent_type(func, Val(num_fields(field) * num_fields(coordinates(fspace))))
  return _create_tangent_storage(T, fspace)
end
function _create_tangent_storage(::Type{T}, fspace) where T <: StaticMatrix
  storage = L2Field{Int, T, Vector{Int}, Vector{T}, 1}(undef, block_quadrature_sizes(fspace))
  fill!(storage, zero(T))
  return storage
end

function _setup_operator!(asm::MatrixFreeAssembler, func::StoredTangentKernel, Uu, p)
  asm.stiffness_operator.func === func || throw(ArgumentError(
    "Create the assembler with stiffness_operator = MatrixFreeOperator($func)."
  ))
  any(physics -> assembly_granularity(physics) isa ByElement, values(p.physics)) && throw(ArgumentError(
    "$func does not support physics with coupled quadrature points (ByElement)."
  ))
  assemble_quadrature_quantity!(
    asm.tangent_storage, nothing, asm.dof, _reference_flux_tangent, Uu, p,
    AssembledStruct{eltype(asm.tangent_storage)}()
  )
  return nothing
end

@inline function _reference_flux_tangent(physics, interps, x_el::SVector{L, T}, args...) where {L, T}
  A = flux_tangent(physics, interps, x_el, args...)
  ∇N_ξ = interps.∇N_ξ
  return _reference_tangent(A, inv(_reference_gradient(x_el, ∇N_ξ)), Val(num_fields(physics)))
end

@inline function _reference_tangent(
  A::SMatrix{N, N, T, L}, J_inv::SMatrix{ND, ND, T, NDxND}, ::Val{NF}
) where {N, T, L, ND, NDxND, NF}
  B = kron(J_inv, one(SMatrix{NF, NF, T, NF * NF}))
  return SMatrix{N, N, T, L}(B * A * B')
end

@inline function _reference_gradient(v_el::SVector{L, T}, ∇N_ξ::SMatrix{NN, ND}) where {L, T, NN, ND}
  NF = L ÷ NN
  return SMatrix{NF, NN, T, L}(v_el) * ∇N_ξ
end

@inline _full_tangent(Â::SMatrix) = Â
@inline _full_tangent(Â::SHermitianCompact{N, T}) where {N, T} = SMatrix{N, N, T, N * N}(Â)

@inline function _tangent_action(Â::SMatrix{N, N, T}, ∇N_ξ::SMatrix{NN, ND}, v_el::SVector{L, T}) where {N, T, NN, ND, L}
  NF = L ÷ NN
  ∇v = _reference_gradient(v_el, ∇N_ξ)
  P = SMatrix{NF, ND, T, N}(Â * SVector{N, T}(∇v))
  return SVector{L, T}(P * ∇N_ξ')
end

@inline function _tangent_diagonal(Â::SMatrix{N, N, T}, ∇N_ξ::SMatrix{NN, ND}, ::SVector{L, T}) where {N, T, NN, ND, L}
  NF = L ÷ NN
  return SVector{L, T}(ntuple(Val(L)) do n
    i, a = (n - 1) % NF + 1, (n - 1) ÷ NF + 1
    d = zero(T)
    for l in 1:ND, j in 1:ND
      d += ∇N_ξ[a, j] * Â[i + NF * (j - 1), i + NF * (l - 1)] * ∇N_ξ[a, l]
    end
    d
  end)
end

function _assemble_operator_action!(asm::MatrixFreeAssembler, ::StoredTangentKernel, Uu, Vu, p)
  _update_for_assembly!(p, asm.dof, Uu, Vu)
  _assemble_stored_tangent!(_tangent_action, asm, p)
  _assemble_operator_robin_bc!(_assemble_block_action_robin_bc!, asm, p)
  return nothing
end

function _assemble_operator_diagonal!(asm::MatrixFreeAssembler, ::StoredTangentKernel, Uu, p)
  _update_for_assembly!(p, asm.dof, Uu)
  _assemble_stored_tangent!(_tangent_diagonal, asm, p)
  _assemble_operator_robin_bc!(_assemble_block_diagonal_robin_bc!, asm, p)
  return nothing
end

function _assemble_stored_tangent!(func::F, asm, p) where F <: Function
  storage = asm.stiffness_action_storage
  fill!(storage, zero(eltype(storage)))
  fspace = function_space(asm.dof)
  backend = KA.get_backend(storage)
  for color in 1:num_colors(fspace)
    foreach_block(color, fspace, p) do block_elem_ids, _, ref_fe, b
      _assemble_block_stored_tangent!(
        storage, func, block_view(asm.tangent_storage, b), b, block_elem_ids, fspace, ref_fe, p.hvp_scratch_field
      )
    end
    _synchronize_color(fspace, backend)
  end
  return nothing
end

function _assemble_block_stored_tangent!(
  field, func::F, tangents, b::Int, block_elem_ids, fspace, ref_fe, V
) where F <: Function
  dofs, nodes, signs = _element_connectivities(fspace, b)
  field_b = _scatter_field(fspace, field, b)
  foreach_element(
    block_elem_ids, b, KA.get_backend(field); block_size = ASSEMBLE_MATRIX_FREE_ACTION_GPU_BLOCK_SIZE
  ) do e
    dofs_e, _, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, e)
    v_el = _element_values(V, ref_fe, dofs_e, signs_e)
    f_el = zero(v_el)
    for q in 1:_num_quadrature_points(ref_fe)
      f_el += func(_full_tangent(tangents[1, q, e]), _cell_interpolants(ref_fe, q).∇N_ξ, v_el)
    end
    _assemble_element!(field_b, f_el, dofs_e, e)
  end
  return nothing
end
