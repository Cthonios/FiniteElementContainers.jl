# Values of Hdiv dofs, which are fluxes through facets, and of Hcurl dofs, which are
# circulations along edges. In 2D both are on the edge between two nodes. The facets in 3D
# are quadrilaterals, where triangles repeat their last node, so that all have four nodes.

# points and weights on [0, 1], enough for polynomials up to degree 5
const _EDGE_QUADRATURE = let
  el = ReferenceFiniteElements.Edge{Lagrange, 1}(; shifted = true)
  ξs, ws = ReferenceFiniteElements.cell_quadrature_points_and_weights(el, GaussLobattoLegendre(3))
  ntuple(q -> (ξs[1, q], ws[q]), 3)
end

@inline function _node_coordinates(X::H1Field{T, D, ND}, node) where {T, D, ND}
  return SVector{ND, T}(ntuple(d -> X[d, node], Val(ND)))
end

_nodes_per_facet(::H1Field{T, D, 2}) where {T, D} = 2
_nodes_per_facet(::H1Field{T, D, 3}) where {T, D} = 4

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

"""
$(TYPEDSIGNATURES)
``∫ f(x, n) dA`` over the bilinear face with corners `x_a`, `x_b`, `x_c` and `x_d`, with the
unit normal `n` from which they are seen counterclockwise. `x_c == x_d` for a triangle.
"""
@inline function _integrate_face(f::F, x_a::V, x_b::V, x_c::V, x_d::V) where {F, V <: SVector{3}}
  return sum(map(_EDGE_QUADRATURE) do (r, w_r)
    sum(map(_EDGE_QUADRATURE) do (s, w_s)
      x = (1 - s) * ((1 - r) * x_a + r * x_b) + s * ((1 - r) * x_d + r * x_c)
      ∂x_r = (1 - s) * (x_b - x_a) + s * (x_c - x_d)
      ∂x_s = (1 - r) * (x_d - x_a) + r * (x_c - x_b)
      n_da = cross(∂x_r, ∂x_s)
      # not zero for a triangle since the points are inside of the face
      da = norm(n_da)
      w_r * w_s * da * f(x, n_da / da)
    end)
  end)
end

# integral over facet i of the list of nodes of the facets
@inline _integrate_facet(f::F, X::H1Field{T, D, 2}, nodes, i) where {F, T, D} =
  _integrate_edge(f, X, nodes[2 * i - 1], nodes[2 * i])
@inline function _integrate_facet(f::F, X::H1Field{T, D, 3}, nodes, i) where {F, T, D}
  return _integrate_face(f, ntuple(k -> _node_coordinates(X, nodes[4 * (i - 1) + k]), Val(4))...)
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

const _HEX_FACES = face_vertices(Hex{Lagrange, 1}())
const _TET_FACES = face_vertices(Tet{Lagrange, 1}())[[1, 2, 3, 3], :]

function _side_nodes(::H1Field{T, D, 2}, conns, e, side) where {T, D}
  return conns[side, e], conns[mod1(side + 1, size(conns, 1)), e]
end
function _side_nodes(::H1Field{T, D, 3}, conns, e, side) where {T, D}
  faces = size(conns, 1) == 4 ? _TET_FACES : _HEX_FACES
  return ntuple(k -> conns[faces[k, side], e], Val(4))
end

# facet, its sign and its nodes in the order of the element, i.e. with an outward normal
function _element_facet(fspace, b, e, side)
  return connectivity(fspace, b)[side, e], connectivity(fspace.dof_signs, b)[side, e],
    _side_nodes(coordinates(fspace), coordinate_connectivity(fspace, b), e, side)
end

"""
$(TYPEDSIGNATURES)
Unique facets of a side set or block and their nodes, two for each facet in 2D and four in
3D, ordered such that the normal of the integral over the facet is its positive direction,
which for an `HcurlField` is from the first to the second node.
"""
function _facets_and_nodes(mesh, fspace; block_name = nothing, sset_name = nothing)
  facet_nodes = Dict{Int, NTuple{_nodes_per_facet(coordinates(fspace)), Int}}()
  function add!(b, e, side)
    facet, sign, nodes = _element_facet(fspace, b, e, side)
    facet_nodes[facet] = sign > 0 ? nodes : reverse(nodes)
  end
  if block_name !== nothing
    b = findfirst(==(block_name), block_names(mesh))
    foreach(I -> add!(b, I[2], I[1]), CartesianIndices(connectivity(fspace, b)))
  elseif sset_name !== nothing
    _foreach_side(add!, mesh, sset_name)
  else
    throw(ArgumentError("Hcurl and Hdiv fields require a block_name or sideset_name"))
  end
  facets = sort!(collect(keys(facet_nodes)))
  return facets, Int[n for facet in facets for n in facet_nodes[facet]]
end

# flux of the vector valued func in the positive direction of each facet
# or its circulation if tangential
function _update_facet_values!(vals, nodes, func::F, X, tangential::Bool = false) where F
  fec_foreach(vals) do i
    vals[i] = _integrate_facet((x, n) -> dot(func(x), _facet_direction(n, tangential)), X, nodes, i)
  end
  return nothing
end

@inline _facet_direction(n::SVector{2, T}, tangential) where T = tangential ? SVector{2, T}(-n[2], n[1]) : n
@inline _facet_direction(n::SVector{3}, tangential) = n

# the N_reduced of both are the components that func of a NeumannBC multiplies
@inline function _side_interpolants(
  ref_fe::TypedReferenceFE{<:ReferenceFiniteElements.AbstractElementType{2, NedelecFirstKind}}, X_el, q, side
)
  return ReferenceFiniteElements.MappedHcurlSurfaceInterpolants(ref_fe, X_el, q, side)
end
@inline function _side_interpolants(
  ref_fe::TypedReferenceFE{<:ReferenceFiniteElements.AbstractElementType{ND, RaviartThomas}}, X_el, q, side
) where ND
  return ReferenceFiniteElements.MappedHdivSurfaceInterpolants(ref_fe, X_el, q, side)
end
