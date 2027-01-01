"""
$(TYPEDSIGNATURES)
Assemble the diagonal of a matrix (e.g., stiffness or mass) into the
assembler's residual storage field.  Uses the same physics function as
`assemble_stiffness!` / `assemble_mass!` but extracts only the diagonal
entries of the element matrix at each quadrature point, avoiding full
sparse matrix assembly.

The result is stored in the assembler's residual storage and can be
retrieved via `diagonal(asm)`.

This is essential for GPU-friendly Jacobi preconditioning: `diag(K)`
gives the true diagonal, whereas the row-sum approximation `K·1` can
be zero at interior nodes of uniform meshes.
"""
function assemble_diagonal!(
  assembler::AbstractAssembler, func::F, u, p
) where F <: Function
  assemble_diagonal!(
    assembler.residual_storage,
    assembler.vector_pattern, assembler.dof,
    func, u, p;
    use_inplace_methods = _use_inplace_methods(assembler)
  )
end

function assemble_diagonal!(
  storage, pattern, dof, func, Uu, p;
  use_inplace_methods::Bool = false
)
  fill!(storage, zero(eltype(storage)))
  fspace = function_space(dof)
  X = coordinates(p)
  t = current_time(p)
  Δt = time_step(p)
  U = p.field
  U_old = p.field_old
  _update_for_assembly!(p, dof, Uu)
  return_type = AssembledDiagonal()
  backend = KA.get_backend(storage)
  for color in 1:num_colors(fspace)
    foreach_block(color, fspace, p) do block_elem_ids, physics, ref_fe, b
      if use_inplace_methods
        _assemble_vector_block!(
          storage,
          func,
          b,
          physics,
          t, Δt,
          p.properties, p.state_old, p.state_new,
          block_elem_ids, fspace, ref_fe, X, U, U_old;
          gpu_block_size = ASSEMBLE_DIAGONAL_GPU_BLOCK_SIZE, storage_type = return_type
        )
      else
        _assemble_vector_block!(
          storage,
          func,
          b,
          physics,
          t, Δt,
          p.properties, p.state_old, p.state_new,
          block_elem_ids, fspace, ref_fe, X, U, U_old,
          return_type;
          gpu_block_size = ASSEMBLE_DIAGONAL_GPU_BLOCK_SIZE
        )
      end
    end
    _synchronize_color(fspace, backend)
  end
  return nothing
end

"""
$(TYPEDSIGNATURES)
Return the assembled diagonal vector after a call to `assemble_diagonal!`.
Extracts the unknown DOF subset (non-condensed) or the full vector (condensed).
"""
function diagonal(asm::AbstractAssembler)
  if _is_condensed(asm.dof)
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
