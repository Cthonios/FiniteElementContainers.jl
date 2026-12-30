"""
$(TYPEDEF)
$(TYPEDFIELDS)
The edges or the faces of a mesh. Per-element data is stored in block order, see
[`block_names`](@ref), as matrices of size entities per element × elements. The
entities of an element are numbered as in `edge_vertices` and `face_vertices` of
ReferenceFiniteElements, so faces (edges in 2D) follow the Exodus side numbers.

Each entity has a direction that only depends on the global ids of its vertices:
an edge points from its lower to its higher id, and the vertices of a face start
at its lowest id and continue to the lower of the two neighbors. All elements,
and all ranks of a decomposed mesh, therefore agree on it. `orientations` is `1`
where the local vertex order of the element follows this direction and `-1`
where it opposes it.
"""
struct MeshEntities{I <: Integer}
    vertices::Vector{Vector{I}}
    elem_to_entities::Vector{Matrix{I}}
    orientations::Vector{Matrix{I}}
end

Base.length(entities::MeshEntities) = length(entities.vertices)

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Connectivity of the edges and facets of a mesh, as needed for H(curl) and H(div)
spaces. Facets are faces in 3D and edges in 2D, where `facets === edges`.

The vertices of a facet in an element are ordered such that its normal points
out of the element, so the orientation of a facet is also the sign of the
outward normal relative to the normal of the facet. This assumes elements with
a positive Jacobian.

`facet_to_elem` holds the `(block, element, side)` of each element on a facet.
On a decomposed mesh these are only the elements of this rank.
"""
struct MeshTopology{I <: Integer}
    edges::MeshEntities{I}
    facets::MeshEntities{I}
    facet_to_elem::Vector{Vector{NTuple{3, I}}}
end

function MeshTopology(mesh::AbstractMesh)
    types = map(name -> mesh.element_types[name], block_names(mesh))
    dims = unique(map(type -> _topology_element(ReferenceFiniteElements.dimension, type), types))
    length(dims) == 1 || throw(ArgumentError(
        "MeshTopology requires blocks of the same dimension but got dimensions $(join(dims, ", "))"
    ))

    conns = block_conns(mesh)
    edges = _mesh_entities(conns, map(type -> _topology_element(edge_vertices, type), types), mesh.node_id_map)
    facets = only(dims) == 2 ? edges :
        _mesh_entities(conns, map(type -> _topology_element(face_vertices, type), types), mesh.node_id_map)
    return MeshTopology(edges, facets, _entity_to_elem(facets))
end

"""
$(TYPEDSIGNATURES)
Facets with a single element. On one rank of a decomposed mesh this includes the
facets shared with other ranks, use the topology of the distributed mesh to
exclude them.
"""
boundary_facets(topology::MeshTopology) = findall(x -> length(x) == 1, topology.facet_to_elem)

# only the vertices matter here so linear elements represent all orders
const _topology_elements = (Quad{Lagrange, 1}(), Tri{Lagrange, 1}(), Hex{Lagrange, 1}(), Tet{Lagrange, 1}())

# Calls f with the element of a type, which is known to the compiler
function _topology_element(f::F, type::String, elements::Tuple = _topology_elements) where F
    if get(elem_type_map, uppercase(type), nothing) === Base.typename(typeof(first(elements))).wrapper
        return f(first(elements))
    end
    return _topology_element(f, type, Base.tail(elements))
end
_topology_element(f::F, type::String, ::Tuple{}) where F =
    throw(ArgumentError("MeshTopology does not support the element type $type"))

# the vertices come first in every element type
function _vertex_connectivity(mesh::AbstractMesh)
    return Connectivity(map(block_conns(mesh), block_names(mesh)) do conn, name
        conn[1:_topology_element(num_vertices_per_cell, mesh.element_types[name]), :]
    end)
end

# positions of the vertices in the direction of the entity and the orientation
_entity_direction(ids::NTuple{2, I}) where I <: Integer =
    ids[1] < ids[2] ? ((1, 2), 1) : ((2, 1), -1)

function _entity_direction(ids::NTuple{N, I}) where {N, I <: Integer}
    start = argmin(ids)
    step = ids[mod1(start + 1, N)] < ids[mod1(start - 1, N)] ? 1 : -1
    return ntuple(i -> mod1(start + step * (i - 1), N), Val(N)), step
end

function _mesh_entities(
    conns::Vector{Matrix{I}}, local_vertices::Vector{Matrix{Int}}, node_ids::Vector{I}
) where I <: Integer
    entities = MeshEntities{I}(Vector{I}[], Matrix{I}[], Matrix{I}[])
    # triangles are padded with a zero
    ids = Dict{NTuple{4, I}, I}()
    for (conn, verts) in zip(conns, local_vertices)
        if size(verts, 1) == 2
            _add_block_entities!(entities, ids, conn, verts, node_ids, Val(2))
        elseif size(verts, 1) == 3
            _add_block_entities!(entities, ids, conn, verts, node_ids, Val(3))
        else
            _add_block_entities!(entities, ids, conn, verts, node_ids, Val(4))
        end
    end
    return entities
end

function _add_block_entities!(
    entities::MeshEntities{I}, ids, conn, local_vertices, node_ids, ::Val{N}
) where {I, N}
    elem_to_entities = Matrix{I}(undef, size(local_vertices, 2), size(conn, 2))
    orientations = similar(elem_to_entities)
    for e in axes(conn, 2), k in axes(local_vertices, 2)
        nodes = ntuple(i -> conn[local_vertices[i, k], e], Val(N))
        order, orientation = _entity_direction(map(n -> node_ids[n], nodes))
        key = ntuple(i -> i <= N ? node_ids[nodes[order[i]]] : zero(I), Val(4))
        elem_to_entities[k, e] = get!(ids, key) do
            push!(entities.vertices, I[nodes[i] for i in order])
            length(entities)
        end
        orientations[k, e] = orientation
    end
    push!(entities.elem_to_entities, elem_to_entities)
    push!(entities.orientations, orientations)
    return nothing
end

function _entity_to_elem(entities::MeshEntities{I}) where I
    entity_to_elem = [NTuple{3, I}[] for _ in 1:length(entities)]
    for (b, ids) in enumerate(entities.elem_to_entities)
        for e in axes(ids, 2), k in axes(ids, 1)
            push!(entity_to_elem[ids[k, e]], (b, e, k))
        end
    end
    return entity_to_elem
end
