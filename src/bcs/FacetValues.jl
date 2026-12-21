# Values of Hdiv dofs, which are fluxes through facets. 2D only, where a facet is
# the edge between two nodes.

# points and weights on [0, 1], enough for polynomials up to degree 5
const _EDGE_QUADRATURE = let
  el = ReferenceFiniteElements.Edge{Lagrange, 1}(; shifted = true)
  ξs, ws = ReferenceFiniteElements.cell_quadrature_points_and_weights(el, GaussLobattoLegendre(3))
  ntuple(q -> (ξs[1, q], ws[q]), 3)
end

@inline function _node_coordinates(X::H1Field{T, D, 2}, node) where {T, D}
  return SVector{2, T}(X[1, node], X[2, node])
end

"""
$(TYPEDSIGNATURES)
``∫ f(x, n) dA`` over the edge from node `a` to node `b`, with the unit normal `n`
to the right of it, which is the outward normal for an edge of an element.
"""
@inline function _integrate_edge(f::F, X::H1Field, a, b) where F
  x_a, x_b = _node_coordinates(X, a), _node_coordinates(X, b)
  t = x_b - x_a
  len = norm(t)
  n = typeof(t)(t[2], -t[1]) / len
  return len * sum(map(q -> q[2] * f(x_a + q[1] * t, n), _EDGE_QUADRATURE))
end

function _check_2d_facets(fspace)
  size(coordinates(fspace), 1) == 2 && return nothing
  throw(ArgumentError("Values of Hdiv fields on facets are only supported in 2D"))
end

# calls f(b, e, side) for the sides in a side set, e is local to block b
function _foreach_side(f::F, mesh, sset_name::String) where F
  elems, sides = mesh.sideset_elems[sset_name], mesh.sideset_sides[sset_name]
  for (b, id_map) in enumerate(block_id_maps(mesh))
    columns = Dict(id => e for (e, id) in enumerate(id_map))
    for (elem, side) in zip(elems, sides)
      haskey(columns, elem) && f(b, columns[elem], side)
    end
  end
  return nothing
end

function _sideset_facets(mesh, fspace, sset_name::String)
  facets = Int[]
  _foreach_side((b, e, side) -> push!(facets, connectivity(fspace, b)[side, e]), mesh, sset_name)
  return facets
end

# facet, its sign and its two nodes in the order of the element
function _element_facet(fspace, b, e, side)
  nodes = coordinate_connectivity(fspace, b)
  return connectivity(fspace, b)[side, e], connectivity(fspace.dof_signs, b)[side, e],
    nodes[side, e], nodes[mod1(side + 1, size(nodes, 1)), e]
end

"""
$(TYPEDSIGNATURES)
Unique facets of a side set or block and their nodes, two for each facet, ordered
such that the normal of [`_integrate_edge`](@ref) is the positive direction of the facet.
"""
function _facets_and_nodes(mesh, fspace; block_name = nothing, sset_name = nothing)
  _check_2d_facets(fspace)
  facet_nodes = Dict{Int, NTuple{2, Int}}()
  function add!(b, e, side)
    facet, sign, n_1, n_2 = _element_facet(fspace, b, e, side)
    facet_nodes[facet] = sign > 0 ? (n_1, n_2) : (n_2, n_1)
  end
  if block_name !== nothing
    b = findfirst(==(block_name), block_names(mesh))
    foreach(I -> add!(b, I[2], I[1]), CartesianIndices(connectivity(fspace, b)))
  elseif sset_name !== nothing
    _foreach_side(add!, mesh, sset_name)
  else
    throw(ArgumentError("Hdiv fields require a block_name or sideset_name"))
  end
  facets = sort!(collect(keys(facet_nodes)))
  return facets, Int[n for facet in facets for n in facet_nodes[facet]]
end

# flux of the vector valued func in the positive direction of each facet
function _update_facet_fluxes!(vals, nodes, func::F, X) where F
  fec_foreach(vals) do i
    vals[i] = _integrate_edge((x, n) -> dot(func(x), n), X, nodes[2 * i - 1], nodes[2 * i])
  end
  return nothing
end
