"""
$(TYPEDSIGNATURES)
"""
function assemble_vector!(
  assembler::AbstractAssembler, func::F, Uu, p
) where F <: Function
  if _use_sparse_vector(assembler)
    storage = assembler.residual_unknowns
  else
    storage = assembler.residual_storage
  end
  assemble_vector!(
    storage,
    assembler.vector_pattern, assembler.dof,
    func, Uu, p;
    use_inplace_methods = _use_inplace_methods(assembler),
    use_sparse_vector = _use_sparse_vector(assembler),
  )
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
function assemble_vector!(
  storage, pattern, dof, func::F, Uu, p;
  use_inplace_methods::Bool = false,
  use_sparse_vector::Bool = false
) where F <: Function
  fill!(storage, zero(eltype(storage)))
  fspace = function_space(dof)
  X = coordinates(p)
  t = current_time(p)
  Δt = time_step(p)
  U = p.field
  U_old = p.field_old
  _update_for_assembly!(p, dof, Uu)
  return_type = AssembledVector()
  backend = KA.get_backend(storage)
  for color in 1:num_colors(fspace)
    foreach_block(color, fspace, p) do block_elem_ids, physics, ref_fe, b
      field = _vector_block_storage(storage, pattern, b)

      if use_inplace_methods
        _assemble_vector_block!(
          field,
          func,
          b,
          physics,
          t, Δt,
          p.properties, p.state_old, p.state_new,
          block_elem_ids, fspace, ref_fe, X, U, U_old;
          gpu_block_size = ASSEMBLE_VECTOR_GPU_BLOCK_SIZE
        )
      else
        _assemble_vector_block!(
          field,
          func,
          b,
          physics,
          t, Δt,
          p.properties, p.state_old, p.state_new,
          block_elem_ids, fspace, ref_fe, X, U, U_old,
          return_type;
          gpu_block_size = ASSEMBLE_VECTOR_GPU_BLOCK_SIZE
        )
      end
    end
    _synchronize_color(fspace, backend)
  end
  return nothing
end

# a field is assembled into directly, while element level sparse vector
# storage holds each block contiguously with block local element ids
@inline _vector_block_storage(storage::AbstractField, pattern, b::Int) = storage
@inline function _vector_block_storage(storage::AbstractVector, pattern::SparseVectorPattern, b::Int)
  return block_view(storage, pattern, b)
end
@inline _vector_block_storage(storage::AbstractField, ::SparseVectorPattern, b::Int) = storage

function _assemble_vector_block!(
  field,
  func::F,
  b::Int, # block index
  physics::AbstractPhysics,
  t::T, dt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  block_elem_ids, fspace, ref_fe::RefFEOrRefFEs,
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
  field_b, U_b, U_old_b = _scatter_field(fspace, field, b), _kernel_field(U, b), _kernel_field(U_old, b)
  foreach_element(block_elem_ids, b, KA.get_backend(field); block_size = gpu_block_size) do e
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

function _assemble_vector_block!(
  field,
  func!::F,
  b::Int, # block index
  physics::AbstractPhysics,
  t::T, Δt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  block_elem_ids, fspace, ref_fe::RefFEOrRefFEs,
  X::FieldOrFields, U::Solution, U_old::Solution;
  gpu_block_size = 256, storage_type = AssembledVector()
) where {
  F        <: Function,
  T        <: Number,
  Solution <: FieldOrFields
}
  dofs, nodes, signs = _element_connectivities(fspace, b)
  field_b, U_b, U_old_b = _scatter_field(fspace, field, b), _kernel_field(U, b), _kernel_field(U_old, b)
  foreach_element(block_elem_ids, b, KA.get_backend(field); block_size = gpu_block_size) do e
    dofs_e, nodes_e, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, e)
    x_el, u_el, u_el_old = element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U_b, U_old_b)
    props_el = properties(props, e, b)
    states = ElementState(state_old, state_new, e, b)
    R_el = _element_storage(storage_type, field_b, ref_fe, U_b, dofs_e, signs_e, e)
    func!(R_el, physics, ref_fe, x_el, t, Δt, props_el, states, u_el, u_el_old)
  end
end
