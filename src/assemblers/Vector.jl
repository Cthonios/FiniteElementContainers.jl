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
  conns = fspace.elem_conns
  backend = KA.get_backend(storage)
  for color in 1:num_colors(fspace)
    foreach_block(color, fspace, p) do block_elem_ids, physics, ref_fe, b
      # if use_sparse_vector
      #   field = block_view(storage, pattern, b)
      # else
      #   field = storage
      # end
      field = storage

      if use_inplace_methods
        _assemble_vector_block!(
          field,
          func,
          b,
          physics,
          t, Δt,
          p.properties, p.state_old, p.state_new,
          block_elem_ids, conns, ref_fe, X, U, U_old;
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
          block_elem_ids, conns, ref_fe, X, U, U_old,
          return_type;
          gpu_block_size = ASSEMBLE_VECTOR_GPU_BLOCK_SIZE
        )
      end
    end
    KA.synchronize(backend)
  end
  return nothing
end

function _assemble_vector_block!(
  field,
  func::Function,
  b::Int, # block index
  physics::AbstractPhysics,
  t::T, dt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  block_elem_ids, conns_all, ref_fe::ReferenceFE,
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
  foreach_element(block_elem_ids, b; block_size = gpu_block_size) do e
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

function _assemble_vector_block!(
  field,
  func!::Function,
  b::Int, # block index
  physics::AbstractPhysics,
  t::T, Δt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  block_elem_ids, conns_all, ref_fe::ReferenceFE,
  X::AbstractField, U::Solution, U_old::Solution;
  gpu_block_size = 256
) where {
  T        <: Number,
  Solution <: AbstractField
}
  _check_element_assembly_supported(physics, "_assemble_block!")
  conns = conns_all.data
  coffset = block_offset(conns_all, b)
  foreach_element(block_elem_ids, b; block_size = gpu_block_size) do e
    conn = connectivity(ref_fe, conns, e, coffset)
    x_el, u_el, u_el_old = element_level_fields(ref_fe, conn, X, U, U_old)
    props_el = properties(props, e, b)
    for q in 1:num_cell_quadrature_points(ref_fe)
      interps = _cell_interpolants(ref_fe, q)
      state_old_q = state_variables(state_old, q, e, b)
      state_new_q = state_variables(state_new, q, e, b)
      func!(
        field, e, physics, t, Δt, 
        props_el, state_old_q, state_new_q,
        conn, interps, x_el, u_el, u_el_old
      )
    end
  end
end
