"""
$(TYPEDSIGNATURES)
"""
function assemble_vector_neumann_bc!(
  assembler, Uu, p
)
  # TODO should below method call be assumed to have
  # been conducted previously?
  _update_for_assembly!(p, assembler.dof, Uu)
  assemble_vector_weakly_enforced_bc!(
    assembler.residual_storage, assembler.dof,
    p.field, coordinates(p), p.neumann_bcs
  )
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
function assemble_vector_robin_bc!(
  assembler, Uu, p
)
  length(p.robin_bcs) == 0 && return nothing
  # Robin values depend on the solution so the field must be current
  _update_for_assembly!(p, assembler.dof, Uu)
  update_bc_values!(p.robin_bcs, assembler, coordinates(p), current_time(p), p.field)
  assemble_vector_weakly_enforced_bc!(
    assembler.residual_storage, assembler.dof,
    p.field, coordinates(p), p.robin_bcs
  )
  return nothing
end

# below method implicitly will not zero out arrays
"""
$(TYPEDSIGNATURES)
"""
function assemble_vector_weakly_enforced_bc!(
  storage, dof, U, X, bcs
)
  fspace = function_space(dof)
  _foreach_weakly_enforced_bc(bcs, fspace) do ref_fe, b, cache, _
    _assemble_block_vector_weakly_enforced_bc!(storage, fspace, b, cache, ref_fe, U, X)
  end
  return nothing
end

function _assemble_block_vector_weakly_enforced_bc!(storage, ::FunctionSpace, b, cache, ref_fe, U, X)
  return _assemble_block_vector_weakly_enforced_bc!(
    storage, U, X, cache.element_conns.data, ref_fe, cache.sides, cache.vals
  )
end

function _assemble_block_vector_weakly_enforced_bc!(
  storage, fspace::FunctionSpace{B, HdivField}, b, cache, ref_fe, U, X
) where B
  dofs, nodes, signs = _element_connectivities(fspace, b)
  (; elements, sides, vals) = cache
  fec_foreach(sides; block_size = ASSEMBLE_VECTOR_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE) do e
    dofs_e, nodes_e, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, elements[e])
    side_dofs = ReferenceFiniteElements.boundary_dofs(ref_fe, sides[e])
    X_el = _element_coordinates_matrix(X, nodes_e)
    for q in 1:num_surface_quadrature_points(ref_fe)
      interps = ReferenceFiniteElements.MappedHdivSurfaceInterpolants(ref_fe, X_el, q, sides[e])
      N = signs_e[side_dofs] .* interps.N_reduced
      _scatter_surface_values!(storage, dofs_e[side_dofs], N, interps.JxW * vals[q, e])
    end
  end
end

"""
$(TYPEDSIGNATURES)
TODO this method needs to be updated to allow for
sparse vectors
This method is for H1 or L2 spaces
"""
function _assemble_block_vector_weakly_enforced_bc!(
  field::AbstractField, 
  U::AbstractField, X::AbstractField,
  conns, ref_fe, sides, vals
)
  fec_foreach(sides; block_size = ASSEMBLE_VECTOR_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE) do e
    side = sides[e]
    conn = connectivity(ref_fe, conns, e, 1) # 1 for coffset
    surf_conns = surface_connectivity(ref_fe, conns, side, e, 1) # 1 for coffset
    x_el = _element_level_fields(X, ref_fe, conn)
  
    for q in 1:num_surface_quadrature_points(ref_fe)
      interps = MappedH1OrL2SurfaceInterpolants(ref_fe, x_el, q, side)
      Nvec = interps.N_reduced
      JxW = interps.JxW
  
      f_val = vals[q, e]
      _scatter_surface_values!(field, surf_conns, Nvec, JxW * f_val)
    end
  end
end

# f[(a, i)] += N[a] * vals[i] on the nodes of a side. Atomic since the sides
# are not colored and neighboring sides share nodes.
@inline function _scatter_surface_values!(
  field::AbstractField, surf_conns, N, vals::SVector{NROW, T}
) where {NROW, T <: Number}
  NF = num_fields(field)
  for n in eachindex(N)
    global_base = NF * (surf_conns[n] - 1)
    for d in 1:NROW
      fec_atomic_add!(field, global_base + d, N[n] * vals[d])
    end
  end
  return nothing
end

"""
$(TYPEDSIGNATURES)
Adds the Robin BC tangent to the stiffness storage. This does not zero
the storage, so it must be called after ```assemble_stiffness!```.
"""
function assemble_matrix_robin_bc!(assembler, Uu, p)
  length(p.robin_bcs) == 0 && return nothing
  _check_matrix_assembly_supported(assembler, "assemble_matrix_robin_bc!")
  _update_for_assembly!(p, assembler.dof, Uu)
  update_bc_values!(p.robin_bcs, assembler, coordinates(p), current_time(p), p.field)
  _assemble_matrix_weakly_enforced_bc!(
    assembler.stiffness_storage, assembler.matrix_pattern, assembler.dof,
    coordinates(p), p.robin_bcs
  )
  return nothing
end

# storage_block maps an element block to its block of the pattern
function _assemble_matrix_weakly_enforced_bc!(
  storage, pattern, dof, X, bcs::RobinBCs, storage_block::F = identity
) where F
  _foreach_weakly_enforced_bc(bcs, function_space(dof)) do ref_fe, b, cache, _
    _assemble_block_matrix_weakly_enforced_bc!(
      block_view(storage, pattern, storage_block(b)), X,
      cache.element_conns.data, ref_fe, cache.elements, cache.sides, cache.dvalsdu
    )
  end
  return nothing
end

function _assemble_block_matrix_weakly_enforced_bc!(
  storage, X::AbstractField,
  conns, ref_fe, elements, sides, dvalsdu
)
  fec_foreach(sides; block_size = ASSEMBLE_MATRIX_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE) do e
    side = sides[e]
    conn = connectivity(ref_fe, conns, e, 1) # 1 for coffset
    x_el = _element_level_fields(X, ref_fe, conn)

    for q in 1:num_surface_quadrature_points(ref_fe)
      interps = MappedH1OrL2SurfaceInterpolants(ref_fe, x_el, q, side)
      _scatter_robin_tangent!(storage, elements[e], interps.N, interps.JxW * dvalsdu[q, e])
    end
  end
  return nothing
end

# K_el[(a, i), (b, j)] += N[a] * dfdu[i, j] * N[b], column major to match
# SparseMatrixPattern. Shape functions of nodes off of the side are zero.
# Atomic since an element can have several sides in a side set, e.g. at corners.
@inline function _scatter_robin_tangent!(
  storage, el_id, N::SVector{NNPE}, dfdu::SMatrix{NF, NF}
) where {NNPE, NF}
  NDPE = NNPE * NF
  offset = (el_id - 1) * NDPE * NDPE
  for b in 1:NNPE, j in 1:NF
    col = NF * (b - 1) + j
    for a in 1:NNPE, i in 1:NF
      row = NF * (a - 1) + i
      Atomix.@atomic storage[offset + NDPE * (col - 1) + row] += N[a] * dfdu[i, j] * N[b]
    end
  end
  return nothing
end
