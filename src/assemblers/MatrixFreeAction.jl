"""
$(TYPEDEF)
The action of a [`MatrixFreeOperator`](@ref) on vectors at the unknowns `Uu`. It has the methods
`mul!`, `*`, `size`, `eltype` and `diag`, which is what Krylov.jl needs.

Every product reads `Uu` and `p`, so changes to them also change the result. The exceptions are
[`flux_tangent`](@ref) and [`symmetric_flux_tangent`](@ref), whose values are stored when the action is created. Create it
again after changes to `Uu` or `p`. If `p` has Robin conditions, their tangent is included, see
[`has_robin_tangent`](@ref). Products write to the storage of the assembler and the scratch fields of `p`, so
actions that share these cannot be used from several threads at the same time.

Any assembler will do, except for operators of `flux_tangent` and `symmetric_flux_tangent`, which need the storage of a
[`MatrixFreeAssembler`](@ref). With Dirichlet conditions and `use_condensed = true` the matrix is the identity on the
constrained dofs.
"""
struct MatrixFreeAction{O <: MatrixFreeOperator, A, U <: AbstractVector, P}
  operator::O
  assembler::A
  Uu::U
  p::P

  function MatrixFreeAction(operator::O, assembler::A, Uu::U, p::P) where {O <: MatrixFreeOperator, A, U <: AbstractVector, P}
    _setup_operator!(assembler, operator.func, Uu, p)
    return new{O, A, U, P}(operator, assembler, Uu, p)
  end
end

# what is computed once for all products
_setup_operator!(assembler, func::Function, Uu, p) = nothing
function _setup_operator!(assembler, func::StoredTangentKernel, Uu, p)
  throw(ArgumentError("$func needs a MatrixFreeAssembler created with stiffness_operator = MatrixFreeOperator($func)."))
end

function Base.show(io::IO, A::MatrixFreeAction)
  print(io, join(size(A), "×"), " MatrixFreeAction of ", A.operator.func)
end

Base.eltype(::Type{<:MatrixFreeAction{O, A, U}}) where {O, A, U} = eltype(U)
Base.size(A::MatrixFreeAction) = (size(A, 1), size(A, 2))
Base.size(A::MatrixFreeAction, d::Integer) = d <= 2 ? _num_system_dofs(A.assembler.dof) : 1
KA.get_backend(A::MatrixFreeAction) = KA.get_backend(A.assembler)

Base.:*(A::MatrixFreeAction, x::AbstractVector) = mul!(similar(x), A, x)

function LinearAlgebra.mul!(y::AbstractVector, A::MatrixFreeAction, x::AbstractVector)
  asm = A.assembler
  _assemble_operator_action!(asm, A.operator.func, A.Uu, x, A.p)
  copyto!(y, hvp(asm, x))
  return y
end

function LinearAlgebra.mul!(y::AbstractVector, A::MatrixFreeAction, x::AbstractVector, α::Number, β::Number)
  if iszero(β)
    mul!(y, A, x)
    isone(α) || (y .= α .* y)
  else
    Ax = A * x
    y .= α .* Ax .+ β .* y
  end
  return y
end

"""
$(TYPEDSIGNATURES)
The diagonal of the matrix, computed element by element. With periodic conditions, the
entries that couple both sides within one element are left out.
"""
LinearAlgebra.diag(A::MatrixFreeAction) = _diagonal!(create_unknowns(A.assembler), A)

function _diagonal!(d, A::MatrixFreeAction)
  asm = A.assembler
  _assemble_operator_diagonal!(asm, A.operator.diagonal_func, A.Uu, A.p)
  storage = asm.stiffness_action_storage
  if _is_condensed(asm.dof)
    d .= (1. .- asm.constraint_storage) .* get_data(storage) .+ asm.constraint_storage
  else
    _fold_periodic_dofs!(storage, asm.dof)
    extract_field_unknowns!(d, asm.dof, storage)
  end
  return d
end

function _assemble_operator_action!(asm, func::F, Uu, Vu, p) where F <: Function
  if _is_action_kernel(func) && !_use_inplace_methods(asm)
    assemble_matrix_free_action!(asm, func, Uu, Vu, p)
  else
    assemble_matrix_action!(asm, func, Uu, Vu, p)
  end
  has_robin_tangent(func) && _assemble_operator_robin_bc!(_assemble_block_action_robin_bc!, asm, p)
  return nothing
end

# not in the residual storage, so that a preconditioner can be made after the residual
function _assemble_operator_diagonal!(asm, func::F, Uu, p) where F <: Function
  assemble_diagonal!(
    asm.stiffness_action_storage, asm.vector_pattern, asm.dof, func, Uu, p;
    use_inplace_methods = _use_inplace_methods(asm)
  )
  has_robin_tangent(func) && _assemble_operator_robin_bc!(_assemble_block_diagonal_robin_bc!, asm, p)
  return nothing
end

# Adds to the storage. The fields of p are those of the assembly of the elements, and the
# tangent is updated since residuals at other unknowns overwrite it.
function _assemble_operator_robin_bc!(assemble_block!::F, asm, p) where F <: Function
  length(p.robin_bcs) == 0 && return nothing
  X = coordinates(p)
  update_bc_values!(p.robin_bcs, asm, X, current_time(p), p.field)
  _foreach_weakly_enforced_bc(p.robin_bcs, function_space(asm.dof)) do ref_fe, _, cache, _
    assemble_block!(
      asm.stiffness_action_storage, X, p.hvp_scratch_field,
      cache.element_conns.data, ref_fe, cache.sides, cache.dvalsdu
    )
  end
  return nothing
end

function _assemble_block_action_robin_bc!(field, X, V, conns, ref_fe, sides, dvalsdu)
  fec_foreach(sides; block_size = ASSEMBLE_MATRIX_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE) do e
    side = sides[e]
    conn = connectivity(ref_fe, conns, e, 1)
    surf_conns = surface_connectivity(ref_fe, conns, side, e, 1)
    x_el = _element_level_fields(X, ref_fe, conn)
    v_el = _element_level_fields(V, ref_fe, conn)
    for q in 1:num_surface_quadrature_points(ref_fe)
      interps = MappedH1OrL2SurfaceInterpolants(ref_fe, x_el, q, side)
      df_q = dvalsdu[q, e] * (v_el * interps.N)
      _scatter_surface_values!(field, surf_conns, interps.N_reduced, interps.JxW * df_q)
    end
  end
  return nothing
end

function _assemble_block_diagonal_robin_bc!(field, X, V, conns, ref_fe, sides, dvalsdu)
  fec_foreach(sides; block_size = ASSEMBLE_MATRIX_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE) do e
    side = sides[e]
    conn = connectivity(ref_fe, conns, e, 1)
    surf_conns = surface_connectivity(ref_fe, conns, side, e, 1)
    x_el = _element_level_fields(X, ref_fe, conn)
    for q in 1:num_surface_quadrature_points(ref_fe)
      interps = MappedH1OrL2SurfaceInterpolants(ref_fe, x_el, q, side)
      N = interps.N_reduced
      _scatter_surface_values!(field, surf_conns, N .* N, interps.JxW * diag(dvalsdu[q, e]))
    end
  end
  return nothing
end
