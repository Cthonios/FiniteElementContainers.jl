module GmshExt

import FiniteElementContainers.GmshMesh
using DocStringExtensions
using FiniteElementContainers
using Gmsh: Gmsh, gmsh
using PrecompileTools: @compile_workload, @setup_workload

"""
$(TYPEDEF)
$(TYPEDFIELDS)
"""
const GmshFile = FileMesh{Nothing, GmshMesh}

# TODO flesh this out more
# should we really do anything beyond linear elements?
const gmsh_to_exo = Dict{String, String}(
    "Quadrilateral 4" => "Quad4",
    "Quadrilateral 9" => "Quad9",
    "Triangle 3"      => "Tri3",
    "Triangle 6"      => "Tri6",
    "Tetrahedron 4"   => "Tet4",
    "Tetrahedron 10"  => "Tetra10",
    "Hexahedron 8"    => "Hex8",
)
# nodes in the Exodus order, for the types that gmsh numbers differently
const gmsh_node_order = Dict{String, Vector{Int}}(
    "Tetrahedron 10" => [1, 2, 3, 4, 5, 6, 7, 8, 10, 9]
)
const gmsh_local_sides = Dict{String, Vector{Vector{Int}}}(
    # 2D: edges of Tri3 / Quad4 -- matches FiniteElementContainers._create_local_edges
    "Quadrilateral 4" => [[1, 2], [2, 3], [3, 4], [4, 1]],
    "Quadrilateral 9" => [[1, 2, 5], [2, 3, 6], [3, 4, 7], [4, 1, 8]],
    "Triangle 3"      => [[1, 2], [2, 3], [3, 1]],
    "Triangle 6"      => [[1, 2, 4], [2, 3, 5], [3, 1, 6]],
    # 3D: faces of Tet4 / Hex8, standard Exodus face/node ordering
    "Hexahedron 8"    => [[1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7],
                          [1, 5, 8, 4], [1, 4, 3, 2], [5, 6, 7, 8]],
    "Tetrahedron 4"   => [[1, 2, 4], [2, 3, 4], [1, 4, 3], [1, 3, 2]],
    # vertices are enough to identify a face
    "Tetrahedron 10"  => [[1, 2, 4], [2, 3, 4], [1, 4, 3], [1, 3, 2]],
)

# gmsh boundary element type names that can appear as the *boundary*
# entities of a given parent dimension. Used only to know how many nodes
# to expect / sanity check; the actual matching is purely by node-set.
const gmsh_boundary_types_by_dim = Dict{Int, Vector{String}}(
    1 => ["Line 2", "Line 3"],
    2 => ["Triangle 3", "Triangle 6", "Quadrilateral 4"],
)

"""
$(TYPEDEF)
$(TYPEDFIELDS)
"""
function FiniteElementContainers.FileMesh(::GmshMesh, file_name::String)
    Gmsh.initialize()
    gmsh.open(file_name)

    if splitext(file_name)[2] == ".geo"
        @info "Generating mesh using $file_name"
        dim = Int64(gmsh.model.getDimension())
        gmsh.model.mesh.generate(dim)
    end

    gmsh.model.mesh.renumberNodes()
    gmsh.model.mesh.renumberElements()
    return FileMesh{Nothing, GmshMesh}(file_name, nothing)
end 

function FiniteElementContainers.copy_mesh(mesh, file_2::String, ::Type{GmshMesh})
    FiniteElementContainers.write_to_file(mesh, file_2)
    return nothing
end

"""
$(TYPEDEF)
"""
function FiniteElementContainers.element_blocks(mesh::GmshFile)
    dim = num_dimensions(mesh)
    phys_groups = gmsh.model.getPhysicalGroups()
    temp = filter(pg -> pg[1] == dim, phys_groups)
    block_ids = map(x -> x[2], temp)
    names = map(x -> gmsh.model.getPhysicalName(dim, x), block_ids)
    conns = Dict{String, Matrix{Int}}()
    el_types = Dict{String, String}()
    el_id_maps = Dict{String, Vector{Int}}()

    for (block_id, name) in zip(block_ids, names)
        temp_el_types = String[]
        temp_conns = Matrix{Int}[]
        temp_elem_tags = Vector{Int}[]
        for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, block_id)
            ent_type, elem_tags, node_tags = gmsh.model.mesh.getElements(dim, ent)
            @assert length(ent_type) == 1 "Not supporting mixed element blocks right now" 
            node_tags = convert(Vector{Int}, node_tags[1])
            elem_tags = convert(Vector{Int}, elem_tags[1])
            el_type, _, _, num_nodes, _, _ = gmsh.model.mesh.getElementProperties(ent_type[1]) 
            conn = reshape(node_tags, Int(num_nodes), length(node_tags) ÷ num_nodes)
            push!(temp_conns, conn[get(gmsh_node_order, el_type, axes(conn, 1)), :])
            push!(temp_el_types, el_type)
            push!(temp_elem_tags, elem_tags)
        end
        @assert length(temp_conns) == 1 && length(temp_el_types) == 1
        conns[name] = temp_conns[1]
        el_types[name] = gmsh_to_exo[temp_el_types[1]]

        # global element tags for this block, in the same column order as
        # conns[name] -- this is what _setup_sideset uses via indexin to
        # convert global sideset element tags into local block-column indices
        el_id_maps[name] = temp_elem_tags[1]
    end
    block_ids = convert(Vector{Int}, block_ids)
    names_map = Dict(zip(block_ids, names))
    return conns, el_id_maps, names, names_map, el_types
end

"""
$(TYPEDEF)
"""
function FiniteElementContainers.element_ids(mesh::GmshFile)
    dim = num_dimensions(mesh)
    _, elem_tags, _ = gmsh.model.mesh.getElements(dim, -1)
    return convert(Vector{Int}, elem_tags[1])
end

function FiniteElementContainers.finalize(::GmshFile)
    Gmsh.finalize()
end

"""
$(TYPEDEF)
"""
function FiniteElementContainers.nodal_coordinates_and_ids(mesh::GmshFile)
    ids, coords = gmsh.model.mesh.getNodes()
    dim = num_dimensions(mesh)
    coords = reshape(coords, 3, length(coords) ÷ 3)[1:dim, :]
    coords = H1Field(coords)
    ids = convert(Vector{Int}, ids)
    return coords, ids
end

"""
$(TYPEDEF)
"""
function FiniteElementContainers.nodesets(mesh::GmshFile)
    dim = num_dimensions(mesh) - 1
    phys_groups = gmsh.model.getPhysicalGroups()
    temp = filter(pg -> pg[1] == dim, phys_groups)
    ids = map(x -> x[2], temp)
    names = map(x -> gmsh.model.getPhysicalName(dim, x), ids)

    # pre-allocate stuff
    nodes = Dict{String, Vector{Int}}()

    for (id, name) in zip(ids, names)
        temp = Vector{Int}(undef, 0)
        for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, id)
            _, _, node_tags = gmsh.model.mesh.getElements(dim, ent)
            node_tags = convert(Vector{Int}, node_tags[1])
            # sort!(unique!(node_tags))
            append!(temp, node_tags)
        end
        sort!(unique!(temp))
        nodes[name] = temp
    end

    ids = convert(Vector{Int}, ids)
    names = Dict(zip(ids, names))

    return names, nodes
end

function FiniteElementContainers.num_dimensions(::GmshFile)
    return Int64(gmsh.model.getDimension())
end

# sides have at most 4 nodes, shorter ones are padded with zeros
const SideKey = NTuple{4, Int}

# nodes of a boundary element with n nodes used to find its parent, the
# vertices for a quadratic triangle
_key_nodes(n::Int) = Base.OneTo(n == 6 ? 3 : n)

# The sorted nodes of a side. A boundary element and the matching side of its
# parent have the same nodes but not necessarily in the same order.
function _side_key(conn, side)
    a, b, c, d = ntuple(i -> i <= length(side) ? conn[side[i]] : 0, Val(4))
    a, b = minmax(a, b)
    c, d = minmax(c, d)
    a, c = minmax(a, c)
    b, d = minmax(b, d)
    b, c = minmax(b, c)
    return (a, b, c, d)
end

"""
$(TYPEDSIGNATURES)

Finds the parent element tag and local side number, the way Exodus side sets
are defined, of each boundary element in `boundary_conns`, whose matrices have
the nodes of one boundary element per column. The parents are keyed by
`_side_key` and those of boundary elements without a parent are `(0, 0)`.

Works for both:
- `dim == 2`: boundary = edges of Tri3 / Quad4
- `dim == 3`: boundary = faces of Tet4 / Tet10 / Hex8

Only element sides whose nodes are all on the boundary are looked up, since
few sides of a mesh are in a side set.

Higher order or otherwise unsupported parent element types are skipped
with a warning rather than silently mismatched.
"""
function _find_boundary_parents(dim::Int, boundary_conns::Vector{Matrix{Int}})
    parents = Dict{SideKey, Tuple{Int, Int}}()
    on_boundary = falses(maximum(c -> maximum(c; init = 0), boundary_conns; init = 0))
    for conns in boundary_conns
        # no supported side has more nodes
        side = _key_nodes(size(conns, 1))
        length(side) > 4 && continue
        for conn in eachcol(conns)
            parents[_side_key(conn, side)] = (0, 0)
            on_boundary[conn] .= true
        end
    end
    isempty(parents) && return parents

    elem_types, elem_tags_by_type, node_tags_by_type = gmsh.model.mesh.getElements(dim, -1)
    for (et, tags, nds) in zip(elem_types, elem_tags_by_type, node_tags_by_type)
        el_type, _, _, num_nodes, _, _ = gmsh.model.mesh.getElementProperties(et)
        local_sides = get(gmsh_local_sides, el_type, nothing)
        if local_sides === nothing
            @warn "Element type \"$el_type\" is not supported for sideset construction; boundary elements bordering this type will not be matched"
            continue
        end
        conns = reshape(convert(Vector{Int}, nds), Int(num_nodes), length(tags))
        _match_sides!(parents, on_boundary, convert(Vector{Int}, tags), conns, local_sides)
    end
    return parents
end

function _match_sides!(parents, on_boundary, tags, conns, local_sides)
    for (conn, tag) in zip(eachcol(conns), tags)
        for (side_num, side) in enumerate(local_sides)
            all(n -> get(on_boundary, conn[n], false), side) || continue
            key = _side_key(conn, side)
            if haskey(parents, key)
                parents[key] = (tag, side_num)
            end
        end
    end
    return nothing
end

"""
$(TYPEDEF)

Constructs side sets (for e.g. Neumann BCs) from gmsh physical groups
of dimension `num_dimensions(mesh) - 1`. Each boundary element in the
physical group is matched against its parent volume/area element via
shared nodes, using `_find_boundary_parents`, to recover the
(element, side) pairs Exodus-style side sets require.

Supports:
- 2D meshes (boundary = edges of Tri3 / Tri6 / Quad4 / Quad9)
- 3D meshes (boundary = faces of Tet4 / Tet10 / Hex8)

Other parent elements (e.g. Hex27) are not yet supported and will
produce a warning + skipped boundary elements rather than a hard failure.
"""
function FiniteElementContainers.sidesets(mesh::GmshFile)
    dim = num_dimensions(mesh)
    bdim = dim - 1

    if dim != 2 && dim != 3
        @warn "Gmsh sidesets are only supported for 2D (edge) and 3D (face) meshes. Returning empty sidesets."
        return (
            Dict{String, Vector{Int}}(), Dict{Int, String}(),
            Dict{String, Vector{Int}}(), Dict{String, Vector{Int}}(),
            Dict{String, Matrix{Int}}()
        )
    end

    phys_groups = gmsh.model.getPhysicalGroups()
    temp = filter(pg -> pg[1] == bdim, phys_groups)
    sset_ids = map(x -> x[2], temp)
    names = map(x -> gmsh.model.getPhysicalName(bdim, x), sset_ids)

    elems = Dict{String, Vector{Int}}()
    nodes = Dict{String, Vector{Int}}()
    sides = Dict{String, Vector{Int}}()
    side_nodes = Dict{String, Matrix{Int}}()

    # element type and connectivity of the boundary elements in each side set
    boundary = map(sset_ids) do sset_id
        blocks = Tuple{String, Matrix{Int}}[]
        for ent in gmsh.model.getEntitiesForPhysicalGroup(bdim, sset_id)
            ent_types, _, ent_node_tags = gmsh.model.mesh.getElements(bdim, ent)
            for (et, nds) in zip(ent_types, ent_node_tags)
                bnd_type, _, _, num_nodes, _, _ = gmsh.model.mesh.getElementProperties(et)
                nn = Int(num_nodes)
                push!(blocks, (bnd_type, reshape(convert(Vector{Int}, nds), nn, length(nds) ÷ nn)))
            end
        end
        return blocks
    end
    parents = _find_boundary_parents(dim, Matrix{Int}[c for blocks in boundary for (_, c) in blocks])

    for (blocks, name) in zip(boundary, names)
        temp_elems = Int[]
        temp_sides = Int[]
        temp_side_nodes = Vector{Vector{Int}}(undef, 0)
        temp_nodes = Int[]

        for (bnd_type, conns) in blocks
            for conn in eachcol(conns)
                side = _key_nodes(length(conn))
                parent_tag, side_num = length(side) > 4 ? (0, 0) : parents[_side_key(conn, side)]
                if parent_tag == 0
                    @warn "Could not find a parent element for boundary $(bnd_type) with nodes $conn in sideset \"$name\"; skipping this boundary element"
                    continue
                end

                push!(temp_elems, parent_tag)
                push!(temp_sides, side_num)
                push!(temp_side_nodes, conn)
                append!(temp_nodes, conn)
            end
        end

        perm = sortperm(temp_elems)
        elems[name] = temp_elems[perm]
        sides[name] = temp_sides[perm]

        if length(temp_elems) == 0
            side_nodes[name] = Matrix{Int}(undef, 0, 0)
        else
            num_nodes_per_side = length(temp_side_nodes[1])
            # all boundary elements in a physical group should share the
            # same face/edge node count; warn (don't crash) if not
            if !all(x -> length(x) == num_nodes_per_side, temp_side_nodes)
                @warn "Mixed boundary element node-counts found in sideset \"$name\"; side_nodes matrix may be malformed"
            end
            sn = reduce(hcat, temp_side_nodes)
            # match the (1, N) flattened convention used in the Exodus ext
            side_nodes[name] = reshape(sn[:, perm], 1, length(temp_nodes))
        end

        nodes[name] = sort(unique(temp_nodes))
    end

    sset_ids = convert(Vector{Int}, sset_ids)
    names_map = Dict(zip(sset_ids, names))

    return elems, names_map, nodes, sides, side_nodes
end

@setup_workload begin
    mesh_dir = joinpath(pkgdir(FiniteElementContainers), "test", "gmsh")
    @compile_workload begin
        # quiet, and the calls in FileMesh then do nothing
        Gmsh.initialize(["-v", "0"])
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            UnstructuredMesh(joinpath(mesh_dir, "square_meshed_with_tris.msh"))
            Gmsh.initialize(["-v", "0"])
            UnstructuredMesh(joinpath(mesh_dir, "cube_hex.geo"))
        end
    end
end

end # module
