"""
$(TYPEDSIGNATURES)
Matrix-free action assembly. `func_action` has signature
  func_action(physics, interps, x_el, t, Δt, u_el, u_el_old, v_el,
              state_old_q, state_new_q, props_el) → SVector
and returns the element-level product K_q·v_el directly, avoiding
formation of the full element stiffness/mass matrix.
"""
function assemble_matrix_free_action!(
  assembler, func_action::F, Uu, Vu, p
) where F <: Function
  assemble_matrix_free_action!(
    assembler.stiffness_action_storage,
    assembler.vector_pattern, assembler.dof,
    func_action, Uu, Vu, p
  )
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
function assemble_matrix_free_action!(
  storage, pattern, dof, func_action::F, Uu, Vu, p
) where F <: Function
  fill!(storage, zero(eltype(storage)))
  fspace = function_space(dof)
  X = coordinates(p)
  t = current_time(p)
  Δt = time_step(p)
  U = p.field
  U_old = p.field_old
  V = p.hvp_scratch_field
  _update_for_assembly!(p, dof, Uu, Vu)
  backend = KA.get_backend(storage)
  for color in 1:num_colors(fspace)
    foreach_block(color, fspace, p) do block_elem_ids, physics, ref_fe, b
      _assemble_block_matrix_free_action!(
        storage,
        func_action,
        b,
        physics,
        t, Δt,
        p.properties, p.state_old, p.state_new,
        block_elem_ids, fspace, ref_fe, X, U, U_old, V,
        gpu_block_size = ASSEMBLE_MATRIX_FREE_ACTION_GPU_BLOCK_SIZE
      )
    end
    _synchronize_color(fspace, backend)
  end
end

function _assemble_block_matrix_free_action!(
  field::Union{AbstractField, BlockField},
  func_action::F,
  b::Int,
  physics::AbstractPhysics,
  t::T, Δt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  block_elem_ids, fspace, ref_fe::RefFEOrRefFEs, 
  X::FieldOrFields, U::Solution, U_old::Solution, V::Solution;
  gpu_block_size = 256
) where {
  F        <: Function,
  T        <: Number,
  Solution <: FieldOrFields
}
  dofs, nodes, signs = _element_connectivities(fspace, b)
  field_b, U_b, U_old_b = _scatter_field(fspace, field, b), _kernel_field(U, b), _kernel_field(U_old, b)
  V_b = _kernel_field(V, b)
  foreach_element(block_elem_ids, b, KA.get_backend(field); block_size = gpu_block_size) do e
    dofs_e, nodes_e, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, e)
    x_el, u_el, u_el_old, v_el = element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U_b, U_old_b, V_b)
    props_el = properties(props, e, b)
    Kv_el = _element_action(
      assembly_granularity(physics), func_action, physics, ref_fe,
      x_el, t, Δt, u_el, u_el_old, v_el, state_old, state_new, e, b, props_el, U_b)
    _assemble_element!(field_b, _signed_value(AssembledVector(), Kv_el, signs_e), dofs_e, e)
  end
end

# The element action K_el * v_el, at either granularity.
@inline function _element_action(
  ::ByElement, func_action, physics, ref_fe, x_el, t, Δt, u_el, u_el_old, v_el,
  state_old, state_new, e, b, props_el, U
)
  states = ElementState(state_old, state_new, e, b)
  return func_action(physics, ref_fe, x_el, t, Δt, u_el, u_el_old, v_el, states, props_el)
end

@inline function _element_action(
  ::ByQuadraturePoint, func_action, physics, ref_fe, x_el, t, Δt, u_el, u_el_old, v_el,
  state_old, state_new, e, b, props_el, U
)
  Kv_el = _element_scratch(AssembledVector(), ref_fe, U)
  for q in 1:_num_quadrature_points(ref_fe)
    interps = _cell_interpolants(ref_fe, q)
    state_old_q = state_variables(state_old, q, e, b)
    state_new_q = state_variables(state_new, q, e, b)
    Kv_q = func_action(physics, interps, x_el, t, Δt, u_el, u_el_old, v_el, state_old_q, state_new_q, props_el)
    Kv_el = _accumulate_q_value(AssembledVector(), U, Kv_q, Kv_el, q, e)
  end
  return Kv_el
end

"""
$(TYPEDSIGNATURES)
Full-DOF variant of `assemble_matrix_free_action!`.  Distinct from the
free-DOF variant in that the BC slots of `v_full` are honored as part
of the action — used for residual-style evaluations where `v_full`
carries a real BC contribution (e.g., the Newmark inertial residual
`c_M * M * dU` with `dU_BC ≠ 0` when the Dirichlet BC is time-varying).

In the free-DOF variant `assemble_matrix_free_action!(..., Uu, Vu, p)`,
`Vu` is interpreted as a perturbation of the unknowns and the BC slots
of `p.hvp_scratch_field` are implicitly zero — correct for Krylov-style
Jacobian-action calls, where `v` ranges over unknowns only.

For this full-DOF variant the caller is responsible for assembling
`U_full = [Uu; U_BC]` and `v_full = [v_free; v_BC]` themselves; both
vectors must have length equal to the underlying field data, and the
field's Dirichlet slots are NOT overwritten from `bc_cache.vals` (doing
so would clobber the BC contribution the caller deliberately placed
in `U_full`).
"""
function assemble_matrix_free_action_full!(
  assembler, func_action::F, U_full, v_full, p
) where F <: Function
  assemble_matrix_free_action_full!(
    assembler.stiffness_action_storage,
    assembler.vector_pattern, assembler.dof,
    func_action, U_full, v_full, p
  )
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
function assemble_matrix_free_action_full!(
  storage, pattern, dof, func_action::F, U_full, v_full, p
) where F <: Function
  fill!(storage, zero(eltype(storage)))
  fspace = function_space(dof)
  X = coordinates(p)
  t = current_time(p)
  Δt = time_step(p)
  U = p.field
  U_old = p.field_old
  V = p.hvp_scratch_field
  _update_for_assembly_full!(p, U_full, v_full)
  backend = KA.get_backend(storage)
  for color in 1:num_colors(fspace)
    foreach_block(color, fspace, p) do block_elem_ids, physics, ref_fe, b
      _assemble_block_matrix_free_action!(
        storage,
        func_action,
        b,
        physics,
        t, Δt,
        p.properties, p.state_old, p.state_new,
        block_elem_ids, fspace, ref_fe, X, U, U_old, V;
        gpu_block_size = ASSEMBLE_MATRIX_FREE_ACTION_GPU_BLOCK_SIZE
      )
    end
    _synchronize_color(fspace, backend)
  end
  # The free-DOF entry point above relies on `p.hvp_scratch_field`'s BC
  # slots being zero (it never writes them, and the kernel reads them as
  # part of v_el).  Restore that invariant after we deliberately put
  # v_BC into the scratch — otherwise a subsequent Krylov J·v call that
  # comes through the free-DOF entry point silently gets contaminated
  # by leftover v_BC values.
  cache = p.dirichlet_bcs.bc_cache
  data = p.hvp_scratch_field.data
  Z = zero(eltype(data))
  fec_foreach(cache.dofs; block_size = ASSEMBLE_MATRIX_FREE_ACTION_GPU_BLOCK_SIZE) do I
    data[cache.dofs[I]] = Z
  end
end

"""
$(TYPEDSIGNATURES)
"""
function assemble_matrix_action!(
  assembler, func::F, Uu, Vu, p
) where F <: Function
  assemble_matrix_action!(
    assembler.stiffness_action_storage,
    assembler.vector_pattern, assembler.dof,
    func, Uu, Vu, p;
    use_inplace_methods = _use_inplace_methods(assembler)
  )
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
function assemble_matrix_action!(
  storage, pattern, dof, func::F, Uu, Vu, p;
  use_inplace_methods::Bool = false
) where F <: Function
  fill!(storage, zero(eltype(storage)))
  fspace = function_space(dof)
  X = coordinates(p)
  t = current_time(p)
  Δt = time_step(p)
  U = p.field
  U_old = p.field_old
  V = p.hvp_scratch_field
  _update_for_assembly!(p, dof, Uu, Vu)
  return_type = AssembledMatrix()
  backend = KA.get_backend(storage)
  for color in 1:num_colors(fspace)
    foreach_block(color, fspace, p) do block_elem_ids, physics, ref_fe, b
      if use_inplace_methods
        _assemble_block_matrix_action!(
          storage,
          func,
          b,
          physics,
          t, Δt,
          p.properties, p.state_old, p.state_new,
          block_elem_ids, fspace, ref_fe, X, U, U_old, V;
          gpu_block_size = ASSEMBLE_MATRIX_ACTION_GPU_BLOCK_SIZE
        )
      else
        _assemble_block_matrix_action!(
          storage,
          func,
          b,
          physics,
          t, Δt,
          p.properties, p.state_old, p.state_new,
          block_elem_ids, fspace, ref_fe, X, U, U_old, V,
          return_type;
          gpu_block_size = ASSEMBLE_MATRIX_ACTION_GPU_BLOCK_SIZE
        )
      end
    end
    _synchronize_color(fspace, backend)
  end
end

function _assemble_block_matrix_action!(
  field::Union{AbstractField, BlockField}, 
  func::F,
  b::Int,
  physics::AbstractPhysics,
  t::T, Δt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  block_elem_ids, fspace, ref_fe::RefFEOrRefFEs,
  X::FieldOrFields, U::Solution, U_old::Solution, V::Solution,
  return_type;
  gpu_block_size = 256
) where {
  F        <: Function,
  T        <: Number,
  Solution <: FieldOrFields
}
  dofs, nodes, signs = _element_connectivities(fspace, b)
  field_b, U_b, U_old_b = _scatter_field(fspace, field, b), _kernel_field(U, b), _kernel_field(U_old, b)
  V_b = _kernel_field(V, b)
  foreach_element(block_elem_ids, b, KA.get_backend(field); block_size = gpu_block_size) do e
    dofs_e, nodes_e, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, e)
    x_el, u_el, u_el_old, v_el = element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U_b, U_old_b, V_b)
    props_el = properties(props, e, b)
    K_el = _element_quantity(
      assembly_granularity(physics), return_type, field_b, func, physics, ref_fe,
      x_el, t, Δt, u_el, u_el_old, state_old, state_new, e, b, props_el, U_b)
    Kv_el = _element_matvec(K_el, v_el)

    _assemble_element!(field_b, _signed_value(AssembledVector(), Kv_el, signs_e), dofs_e, e)
  end
end

function _assemble_block_matrix_action!(
  field,
  func!::F,
  b::Int,
  physics::AbstractPhysics,
  t::T, Δt::T,
  props::PropertyField, state_old::StateVariableField, state_new::StateVariableField,
  block_elem_ids, fspace, ref_fe::RefFEOrRefFEs,
  X::FieldOrFields, U::Solution, U_old::Solution, V::Solution;
  gpu_block_size = 256
) where {
  F        <: Function,
  T        <: Number,
  Solution <: FieldOrFields
}
  dofs, nodes, signs = _element_connectivities(fspace, b)
  field_b, U_b, U_old_b = _scatter_field(fspace, field, b), _kernel_field(U, b), _kernel_field(U_old, b)
  V_b = _kernel_field(V, b)
  foreach_element(block_elem_ids, b, KA.get_backend(field); block_size = gpu_block_size) do e
    dofs_e, nodes_e, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, e)
    x_el, u_el, u_el_old, v_el = element_level_fields(ref_fe, dofs_e, nodes_e, signs_e, X, U_b, U_old_b, V_b)
    props_el = properties(props, e, b)
    states = ElementState(state_old, state_new, e, b)
    Kv_el = _element_storage(AssembledVector(), field_b, ref_fe, U_b, dofs_e, signs_e, e)
    func!(Kv_el, physics, ref_fe, x_el, t, Δt, props_el, states, u_el, u_el_old, v_el)
  end
end
