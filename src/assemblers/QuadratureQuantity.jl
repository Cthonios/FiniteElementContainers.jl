"""
$(TYPEDSIGNATURES)
"""
function assemble_scalar!(
  assembler, func::F, Uu, p
) where F <: Function
  # the nothing below is because
  # there is no needed sparsity pattern
  assemble_quadrature_quantity!(
    assembler.scalar_quadrature_storage, 
    nothing, assembler.dof,
    func, Uu, p
  )
end

"""
$(TYPEDSIGNATURES)
"""
function assemble_quadrature_quantity!(
  storage::L2Field, pattern, dof,
  func::F, Uu, p,
  return_type::AssembledReturnType = AssembledScalar()
) where F <: Function
  fspace = function_space(dof)
  X = coordinates(p)
  t = current_time(p)
  Δt = time_step(p)
  U = p.field
  U_old = p.field_old
  _update_for_assembly!(p, dof, Uu)
  conns = connectivity(fspace)
  foreach_block(fspace, p) do physics, ref_fe, b
    _assemble_block!(
      block_view(storage, b),
      func,
      b,
      physics,
      t, Δt,
      p.properties, p.state_old, p.state_new,
      conns, ref_fe, X, U, U_old,
      return_type;
      gpu_block_size = ASSEMBLE_QUADRATURE_QUANTITY_GPU_BLOCK_SIZE
    )
  end
end

"""
$(TYPEDSIGNATURES)
Consider deprecating
"""
function assemble_quadrature_quantity!(
  storage::NamedTuple, pattern, dof,
  func::F, Uu, p,
  return_type::AssembledReturnType = AssembledScalar()
) where F <: Function
  fspace = function_space(dof)
  X = coordinates(p)
  t = current_time(p)
  Δt = time_step(p)
  U = p.field
  U_old = p.field_old
  _update_for_assembly!(p, dof, Uu)
  conns = connectivity(fspace)
  for (b, (
    block_storage,
    block_physics, ref_fe
  )) in enumerate(zip(
    values(storage),
    values(p.physics), values(fspace.ref_fes)
  ))
    _assemble_block!(
      block_storage,
      func,
      b,
      block_physics,
      t, Δt,
      p.properties, p.state_old, p.state_new,
      conns, ref_fe, X, U, U_old,
      return_type;
      gpu_block_size = ASSEMBLE_QUADRATURE_QUANTITY_GPU_BLOCK_SIZE
    )
  end
end
