"""
$(TYPEDEF)
$(TYPEDFIELDS)
"""
abstract type AbstractAssembler end
"""
$(TYPEDSIGNATURES)
"""
KA.get_backend(asm::AbstractAssembler) = KA.get_backend(asm.dof)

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
  n_dofs = size(storage, 1)
  for d in axes(storage, 1)
    for n in axes(conns, 1)
      global_id = n_dofs * (conns[n] - 1) + d
      local_id = n_dofs * (n - 1) + d
      storage[global_id] += R_el[local_id]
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
@inline function _cell_interpolants(ref_fe::R, q::Int) where R <: ReferenceFE
  return @inbounds ref_fe.cell_interps[q]
end

"""
$(TYPEDSIGNATURES)
Cell interpolants of quadrature point ```q``` of ```ref_fe``` mapped to the
element with nodal coordinates ```X_el```, for the quadrature loops of the
in-place kernels.
"""
@inline function map_interpolants(ref_fe::R, X_el, q::Int) where R <: ReferenceFE
  return map_interpolants(_cell_interpolants(ref_fe, q), X_el)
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
  for q in 1:num_cell_quadrature_points(ref_fe)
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

@inline function _element_level_fields_flat(U::H1Field{T, D, NF}, ref_fe, conns) where {T, D, NF}
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  u_el = @views SVector{NxNDof, eltype(U)}(U[:, conns])
  return u_el
end

@inline function element_level_fields(ref_fe, conn, X, U, U_old)
  x_el = _element_level_fields_flat(X, ref_fe, conn)
  u_el = _element_level_fields_flat(U, ref_fe, conn)
  u_el_old = _element_level_fields_flat(U_old, ref_fe, conn)
  return x_el, u_el, u_el_old
end

@inline function element_level_fields(ref_fe, conn, X, U, U_old, V)
  x_el = _element_level_fields_flat(X, ref_fe, conn)
  u_el = _element_level_fields_flat(U, ref_fe, conn)
  u_el_old = _element_level_fields_flat(U_old, ref_fe, conn)
  v_el = _element_level_fields_flat(V, ref_fe, conn)
  return x_el, u_el, u_el_old, v_el
end

"""
$(TYPEDSIGNATURES)
"""
@inline function _element_scratch(::AssembledMatrix, ref_fe, U::H1Field{T, D, NF}) where {T, D, NF}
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
@inline function _element_scratch(::AssembledVector, ref_fe, U::H1Field{T, D, NF}) where {T, D, NF}
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  R_el = zeros(SVector{NxNDof, eltype(U)})
  return R_el
end

@inline function _element_scratch(::AssembledDiagonal, ref_fe, U::H1Field{T, D, NF}) where {T, D, NF}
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
  ::AssembledMatrix, storage, ref_fe, U::H1Field{T, D, NF}, conn, e
) where {T, D, NF}
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  NxNDof = NNPE * NF
  return ElementMatrix(storage, Val(NxNDof), e)
end

"""
$(TYPEDSIGNATURES)
Element level storage of element ```e``` for an in-place vector assembly,
an ```ElementVector``` over the field.
"""
@inline function _element_storage(
  ::AssembledVector, storage::AbstractField, ref_fe, U, conn, e
)
  return ElementVector(storage, conn)
end

# element level sparse vector storage of a block, element e owns a
# contiguous chunk of NNPE * NF values
@inline function _element_storage(
  ::AssembledVector, storage::AbstractVector, ref_fe, U::H1Field{T, D, NF}, conn, e
) where {T, D, NF}
  NNPE = ReferenceFiniteElements.num_cell_dofs(ref_fe)
  return _contiguous_element_vector(storage, Val(NNPE * NF), e)
end

# fields are vectors too, but are always assembled into through the connectivity
@inline function _element_storage(
  ::AssembledVector, storage::AbstractField, ref_fe, U::H1Field{T, D, NF}, conn, e
) where {T, D, NF}
  return ElementVector(storage, conn)
end

@inline function _contiguous_element_vector(storage, ::Val{NDOF}, e::Int) where NDOF
  offset = (e - 1) * NDOF
  return ElementVector(storage, SVector{NDOF, Int}(ntuple(i -> offset + i, Val(NDOF))))
end

@inline function _element_scratch(
  ::AssembledMatrix,
  ref_fe_row,
  U_row::H1Field{T, D, NFr},
  ref_fe_col,
  U_col::H1Field{T, D, NFc},
) where {T, D, NFr, NFc}
  nr = num_cell_dofs(ref_fe_row) * NFr
  nc = num_cell_dofs(ref_fe_col) * NFc
  return zeros(SMatrix{nr, nc, T, nr * nc})
end

function _sparse_matrix_mass(asm::AbstractAssembler, coo_storage)
  type = _sparse_matrix_type(asm)
  if isa(type, COOMatrix)
    return _coo_matrix(asm.matrix_pattern, asm.dof, coo_storage)
  elseif isa(type, CSCMatrix)
    csc_storage = asm.matrix_pattern.cscnzval_mass
    return _csc_matrix(asm.matrix_pattern, asm.dof, coo_storage, csc_storage)
  elseif isa(type, CSRMatrix)
    csc_storage = asm.matrix_pattern.cscnzval_mass
    return _csr_matrix(asm.matrix_pattern, asm.dof, coo_storage, csc_storage)
  else
    @assert false "Should never happen. Handle this case better. Type is $(_sparse_matrix_type(asm))"
  end
end

function _sparse_matrix_stiffness(asm::AbstractAssembler, coo_storage)
  type = _sparse_matrix_type(asm)
  if isa(type, COOMatrix)
    return _coo_matrix(asm.matrix_pattern, asm.dof, coo_storage)
  elseif isa(type, CSCMatrix)
    csc_storage = asm.matrix_pattern.cscnzval_stiffness
    return _csc_matrix(asm.matrix_pattern, asm.dof, coo_storage, csc_storage)
  elseif isa(type, CSRMatrix)
    csc_storage = asm.matrix_pattern.cscnzval_stiffness
    return _csr_matrix(asm.matrix_pattern, asm.dof, coo_storage, csc_storage)
  else
    @assert false "Should never happen. Handle this case better. Type is $(_sparse_matrix_type(asm))"
  end
end

"""
$(TYPEDSIGNATURES)
"""
function _surface_interpolants(ref_fe::R, q::Int, side::Int) where R <: ReferenceFE
  return @inbounds ref_fe.surf_interps[q, side]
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
      # need to adjust for PBCs
      dof = asm.dof
      side_as = dof.periodic_side_a_dofs
      side_bs = dof.periodic_side_b_dofs
      res_storage = asm.residual_storage
      fec_foreach(side_as) do n
        # still need this lock to be safe in the case where we hit
        # corner nodes potentially. Without it, simple regression tests fail
        fec_atomic_add!(res_storage, side_as[n], res_storage[side_bs[n]])
      end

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
  if _is_condensed(asm.dof)
    n = length(asm.dof)
  else
    n = length(asm.dof.unknown_dofs)
  end
  return SparseArrays.spzeros(n, n)
end

function _assemble_block!(
  field,
  func::Function,
  b::Int, # block index
  physics::AbstractPhysics, #ref_fe::ReferenceFE,
  t::T, dt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  conns_all, ref_fe::ReferenceFE,
  X::AbstractField, U::Solution, U_old::Solution, 
  return_type::R;
  gpu_block_size = 256
) where {
  T        <: Number,
  Solution <: AbstractField,
  R        <: AssembledReturnType
}
  conns = conns_all.data
  coffset = block_offset(conns_all, b)
  foreach_element(conns_all, b; block_size = gpu_block_size) do e
    conn = connectivity(ref_fe, conns, e, coffset)
    x_el, u_el, u_el_old = element_level_fields(ref_fe, conn, X, U, U_old)
    props_el = properties(props, e, b)
    val_el = _element_quantity(
      assembly_granularity(physics), return_type, field, func, physics, ref_fe,
      x_el, t, dt, u_el, u_el_old, state_old, state_new, e, b, props_el, U
    )
    _assemble_element!(field, val_el, conn, e)
  end
end

function _assemble_block!(
  field,
  func!::Function,
  b::Int, # block index
  physics::AbstractPhysics,
  t::T, Δt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  conns_all, ref_fe::ReferenceFE,
  X::AbstractField, U::Solution, U_old::Solution;
  gpu_block_size = 256
) where {
  T        <: Number,
  Solution <: AbstractField
}
  conns = conns_all.data
  coffset = block_offset(conns_all, b)
  foreach_element(conns_all, b; block_size = gpu_block_size) do e
    conn = connectivity(ref_fe, conns, e, coffset)
    x_el, u_el, u_el_old = element_level_fields(ref_fe, conn, X, U, U_old)
    props_el = properties(props, e, b)
    states = ElementState(state_old, state_new, e, b)
    K_el = _element_storage(AssembledMatrix(), field, ref_fe, U, conn, e)
    func!(K_el, physics, ref_fe, x_el, t, Δt, props_el, states, u_el, u_el_old)
  end
end

function create_assembler_cache(
  asm::AbstractAssembler, 
  ::AssembledMatrix
)
  return zeros(length(asm.matrix_pattern.Is))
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
include("BlockMatrixAssemblers.jl")
include("MatrixFreeAssembler.jl")
include("SparseMatrixAssembler.jl")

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
