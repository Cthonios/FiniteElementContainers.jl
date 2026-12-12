"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)

Mesh of a rectangle or box with corners `mins` and `maxs` and `counts` nodes in
each direction. `element_type` is one of `"quad"`, `"tri"`, `"hex"` or `"tet"`
(or `"quad4"`, `"tri3"`, `"hex8"`, `"tet4"`), in any case.

There is a single block, `"block_1"`, and a node set and a side set for each of
`"left"`, `"right"` (x), `"bottom"`, `"top"` (y) and, in 3D, `"back"`,
`"front"` (z).
"""
struct StructuredMesh{
    ND,
    RT <: Number,
    IT <: Integer
} <: AbstractMesh
    nodal_coords::H1Field{RT, Vector{RT}, ND}
    element_block_names::Vector{String}
    element_block_names_map::Dict{Int, String}
    element_types::Dict{String, String}
    element_conns::Dict{String, Matrix{IT}}
    element_id_map::Vector{IT}
    element_id_maps::Dict{String, Vector{IT}}
    node_id_map::Vector{IT}
    nodeset_names::Dict{IT, String}
    nodeset_nodes::Dict{String, Vector{IT}}
    sideset_names::Dict{IT, String}
    sideset_elems::Dict{String, Vector{IT}}
    sideset_nodes::Dict{String, Vector{IT}}
    sideset_sides::Dict{String, Vector{IT}}
    sideset_side_nodes::Dict{String, Matrix{IT}}
end

function StructuredMesh(element_type, mins, maxs, counts)
    @assert length(mins) == length(maxs)
    @assert length(maxs) == length(counts)
    for (n, (m1, m2)) in enumerate(zip(mins, maxs))
        if m1 >= m2
            @error "Dimension $n has negative or zero length"
            throw(BoundsError())
        end
    end
    element_type = uppercase(element_type)
    if element_type in ("HEX", "HEX8")
        element_type = "HEX8"
        num_dims = 3
        nodal_coords, element_conns, nodeset_nodes,
        sideset_elems, sideset_nodes, sideset_sides, sideset_side_nodes = 
            _hex8_structured_mesh_data(mins, maxs, counts)
    elseif element_type in ("QUAD", "QUAD4")
        element_type = "QUAD4"
        num_dims = 2
        nodal_coords, element_conns, nodeset_nodes,
        sideset_elems, sideset_nodes, sideset_sides, sideset_side_nodes = 
            _quad4_structured_mesh_data(mins, maxs, counts)
    elseif element_type in ("TET", "TET4")
        element_type = "TET4"
        num_dims = 3
        nodal_coords, element_conns, nodeset_nodes,
        sideset_elems, sideset_nodes, sideset_sides, sideset_side_nodes = 
            _tet4_structured_mesh_data(mins, maxs, counts)
    elseif element_type in ("TRI", "TRI3")
        element_type = "TRI3"
        num_dims = 2
        nodal_coords, element_conns, nodeset_nodes,
        sideset_elems, sideset_nodes, sideset_sides, sideset_side_nodes = 
            _tri3_structured_mesh_data(mins, maxs, counts)
    else
        throw(ArgumentError("Unsupported element type $element_type"))
    end

    nodal_coords = H1Field(nodal_coords)
    element_block_names = ["block_1"]
    element_block_names_map = Dict(1 => "block_1")
    element_types = Dict("block_1" => element_type)
    element_id_map = 1:size(element_conns, 2) |> collect
    element_id_maps = Dict("block_1" => 1:size(element_conns, 2) |> collect)
    element_conns = Dict("block_1" => element_conns)
    node_id_map = 1:size(nodal_coords, 2) |> collect
    nodeset_names = Dict(zip(1:length(nodeset_nodes), keys(nodeset_nodes)))
    sideset_names = Dict(zip(1:length(sideset_elems), keys(sideset_elems)))

    return StructuredMesh(
        nodal_coords,
        element_block_names, element_block_names_map,
        element_types, element_conns, 
        element_id_map, element_id_maps,
        node_id_map,
        nodeset_names, nodeset_nodes,
        sideset_names, sideset_elems, sideset_nodes,
        sideset_sides, sideset_side_nodes
    )
end

"""
$(TYPEDSIGNATURES)
There is no file to copy so the mesh is written to `new_file`.
"""
copy_mesh(mesh::StructuredMesh, new_file::String) = write_to_file(mesh, new_file)

function _hex8_structured_mesh_data(mins, maxs, counts)
    N_x, N_y, N_z = counts
    E_x = N_x - 1
    E_y = N_y - 1
    E_z = N_z - 1
  
    coords = Matrix{Float64}(undef, 3, N_x * N_y * N_z)
    _three_dimensional_coords!(coords, mins, maxs, counts)
  
    node(i, j, k) = i + N_x * (j - 1) + N_x * N_y * (k - 1)

    conns = Matrix{Int64}(undef, 8, E_x * E_y * E_z)
    n = 1
    # for ez in 1:E_z
    #     for ey in 1:E_y
    #         for ex in 1:E_x
    #             conns[1, n] = node(ex, ey, ez)
    #             conns[2, n] = node(ex+1, ey, ez)
    #             conns[3, n] = node(ex+1, ey+1, ez)
    #             conns[4, n] = node(ex, ey+1, ez)
    #             conns[5, n] = node(ex, ey, ez+1)
    #             conns[6, n] = node(ex+1, ey, ez+1)
    #             conns[7, n] = node(ex+1, ey+1, ez+1)
    #             conns[8, n] = node(ex, ey+1, ez+1)
    #             n += 1
    #         end
    #     end
    # end
    for ex in 1:E_x
        for ey in 1:E_y
            for ez in 1:E_z
                conns[1, n] = node(ex, ey, ez)
                conns[2, n] = node(ex + 1, ey, ez)
                conns[3, n] = node(ex + 1, ey + 1, ez)
                conns[4, n] = node(ex, ey + 1, ez)
                conns[5, n] = node(ex, ey, ez + 1)
                conns[6, n] = node(ex + 1, ey, ez + 1)
                conns[7, n] = node(ex + 1, ey + 1, ez + 1)
                conns[8, n] = node(ex, ey + 1, ez + 1)
                n = n + 1
            end
        end
    end
    nodeset_nodes = _three_dimensional_nsets(N_x, N_y, N_z)

    return coords, conns, nodeset_nodes, _hex8_ssets(conns, N_x, N_y, N_z)...
end

# `elems` and `sides` hold the elements and the local side of each side set
function _structured_ssets(element, conns, elems, sides)
    side_dofs = ReferenceFiniteElements.boundary_dofs(element)
    sideset_elems = Dict{String, Vector{Int}}()
    sideset_nodes = Dict{String, Vector{Int}}()
    sideset_sides = Dict{String, Vector{Int}}()
    sideset_side_nodes = Dict{String, Matrix{Int}}()
    for (name, side) in sides
        sideset_elems[name] = vec(elems[name])
        sideset_sides[name] = fill(side, length(elems[name]))
        sideset_side_nodes[name] = conns[side_dofs[:, side], sideset_elems[name]]
        sideset_nodes[name] = unique(sideset_side_nodes[name])
    end
    return sideset_elems, sideset_nodes, sideset_sides, sideset_side_nodes
end

function _hex8_ssets(conns, N_x, N_y, N_z)
    E_x = N_x - 1
    E_y = N_y - 1
    E_z = N_z - 1
    elem(i, j, k) = (i - 1) * E_y * E_z + (j - 1) * E_z + k

    elems = Dict(
        "bottom" => [elem(i, 1, k) for i in 1:E_x, k in 1:E_z],
        "right"  => [elem(E_x, j, k) for j in 1:E_y, k in 1:E_z],
        "front"  => [elem(i, j, E_z) for i in 1:E_x, j in 1:E_y],
        "top"    => [elem(i, E_y, k) for i in 1:E_x, k in 1:E_z],
        "left"   => [elem(1, j, k) for j in 1:E_y, k in 1:E_z],
        "back"   => [elem(i, j, 1) for i in 1:E_x, j in 1:E_y]
    )
    sides = Dict("bottom" => 1, "right" => 2, "top" => 3, "left" => 4, "back" => 5, "front" => 6)
    return _structured_ssets(Hex{Lagrange, 1}(), conns, elems, sides)
end

function _quad4_structured_mesh_data(mins, maxs, counts)
    N_x, N_y = counts
    E_x = N_x - 1
    E_y = N_y - 1
  
    coords = Matrix{Float64}(undef, 2, N_x * N_y)
    _two_dimensional_coords!(coords, mins, maxs, counts)
  
    node(i, j) = i + (j - 1) * N_x

    conns = Matrix{Int64}(undef, 4, E_x * E_y)
    n = 1
    for ex in 1:E_x
        for ey in 1:E_y
            conns[1, n] = node(ex, ey)
            conns[2, n] = node(ex + 1, ey)
            conns[3, n] = node(ex + 1, ey + 1)
            conns[4, n] = node(ex, ey + 1)
            n = n + 1
        end
    end
    nodeset_nodes = _two_dimensional_nsets(N_x, N_y)
    return coords, conns, nodeset_nodes, _quad4_ssets(conns, N_x, N_y)...
end

function _quad4_ssets(conns, N_x, N_y)
    E_x = N_x - 1
    E_y = N_y - 1
    elem(i, j) = (i - 1) * E_y + j

    elems = Dict(
        "bottom" => [elem(i, 1) for i in 1:E_x],
        "right"  => [elem(E_x, j) for j in 1:E_y],
        "top"    => [elem(i, E_y) for i in 1:E_x],
        "left"   => [elem(1, j) for j in 1:E_y]
    )
    sides = Dict("bottom" => 1, "right" => 2, "top" => 3, "left" => 4)
    return _structured_ssets(Quad{Lagrange, 1}(), conns, elems, sides)
end

# Each hex is split into the six tets that contain its diagonal from node 1 to
# node 7, one for each order of the axes in which the edges from node 1 to node 7
# can be walked. Opposite hex faces are split along parallel diagonals, so the
# tets of neighboring hexes match.
const _hex8_to_tet4s = [
    1 1 1 1 1 1
    2 4 5 6 8 3
    3 8 6 2 5 4
    7 7 7 7 7 7
]

function _tet4_structured_mesh_data(mins, maxs, counts)
    coords, hex_conns, nodeset_nodes, hex_sideset_elems, _... =
        _hex8_structured_mesh_data(mins, maxs, counts)
    conns = reshape(hex_conns[vec(_hex8_to_tet4s), :], 4, :)
    return coords, conns, nodeset_nodes, _tet4_ssets(conns, hex_sideset_elems)...
end

function _tet4_ssets(conns, hex_sideset_elems)
    # the two tets of a hex on each of its faces
    tets = Dict(
        "bottom" => [3, 4], "right" => [1, 4], "top" => [2, 6],
        "left" => [2, 5], "back" => [1, 6], "front" => [3, 5]
    )
    elems = Dict(
        name => [6 * (e - 1) + t for t in tets[name], e in hex_elems]
        for (name, hex_elems) in hex_sideset_elems
    )
    # faces through node 7 of the hex are opposite to node 1 of the tet and
    # those through node 1 are opposite to node 4
    sides = Dict("bottom" => 4, "right" => 2, "top" => 2, "left" => 4, "back" => 4, "front" => 2)
    return _structured_ssets(Tet{Lagrange, 1}(), conns, elems, sides)
end

function _tri3_structured_mesh_data(mins, maxs, counts)
    N_x, N_y = counts
    E_x = N_x - 1
    E_y = N_y - 1
  
    coords = Matrix{Float64}(undef, 2, N_x * N_y)
    _two_dimensional_coords!(coords, mins, maxs, counts)
  
    conns = Matrix{Int64}(undef, 3, 2 * E_x * E_y)
    n = 1
    for ex in 1:E_x
        for ey in 1:E_y
            conns[1, n] = (ex - 1) + N_x * (ey - 1) + 1
            conns[2, n] = ex + N_x * (ey - 1) + 1
            conns[3, n] = ex + N_x * ey + 1
            conns[1, n + 1] = (ex - 1) + N_x * (ey - 1) + 1
            conns[2, n + 1] = ex + N_x * ey + 1
            conns[3, n + 1] = (ex - 1) + N_x * ey + 1
            n = n + 2
        end
    end
    nodeset_nodes = _two_dimensional_nsets(N_x, N_y)
    return coords, conns, nodeset_nodes, _tri3_ssets(conns, N_x, N_y)...
end

# each quad is split into a lower right triangle followed by an upper left one
function _tri3_ssets(conns, N_x, N_y)
    E_x = N_x - 1
    E_y = N_y - 1
    upper(i, j) = 2 * ((i - 1) * E_y + j)
    lower(i, j) = upper(i, j) - 1

    elems = Dict(
        "bottom" => [lower(i, 1) for i in 1:E_x],
        "right"  => [lower(E_x, j) for j in 1:E_y],
        "top"    => [upper(i, E_y) for i in 1:E_x],
        "left"   => [upper(1, j) for j in 1:E_y]
    )
    sides = Dict("bottom" => 1, "right" => 2, "top" => 2, "left" => 3)
    return _structured_ssets(Tri{Lagrange, 1}(), conns, elems, sides)
end

function _three_dimensional_coords!(coords, mins, maxs, counts)
    xs = LinRange(mins[1], maxs[1], counts[1])
    ys = LinRange(mins[2], maxs[2], counts[2])
    zs = LinRange(mins[3], maxs[3], counts[3])
    n = 1
    for nz in 1:counts[3]
        for ny in 1:counts[2]
            for nx in 1:counts[1]
                coords[1, n] = xs[nx]
                coords[2, n] = ys[ny]
                coords[3, n] = zs[nz]
                n = n + 1
            end
        end
    end
    return nothing
end

# TODO
function _three_dimensional_nsets(N_x, N_y, N_z)
    node(i, j, k) = i + (j - 1) * N_x + (k - 1) * N_x * N_y

    bottom = [node(i, 1, k) for i in 1:N_x, k in 1:N_z] |> vec
    right  = [node(N_x, j, k) for j in 1:N_y, k in 1:N_z] |> vec
    front  = [node(i, j, N_z) for i in 1:N_x, j in 1:N_y] |> vec
    top    = [node(i, N_y, k) for i in 1:N_x, k in 1:N_z] |> vec
    left   = [node(1, j, k) for j in 1:N_y, k in 1:N_z] |> vec
    back   = [node(i, j, 1) for i in 1:N_x, j in 1:N_y] |> vec

    return Dict{String, Vector{Int}}(
        "bottom" => bottom,
        "right"  => right,
        "front"  => front,
        "top"    => top,
        "left"   => left,
        "back"   => back
    )
end

function _two_dimensional_coords!(coords, mins, maxs, counts)
    xs = LinRange(mins[1], maxs[1], counts[1])
    ys = LinRange(mins[2], maxs[2], counts[2])
    n = 1
    for ny in 1:counts[2]
        for nx in 1:counts[1]
            coords[1, n] = xs[nx]
            coords[2, n] = ys[ny]
            n = n + 1
        end
    end
    return nothing
end

function _two_dimensional_nsets(N_x, N_y)
    node(i, j) = i + (j - 1) * N_x

    bottom = [node(i, 1) for i in 1:N_x]
    right  = [node(N_x, j) for j in 1:N_y]
    top    = [node(i, N_y) for i in 1:N_x]
    left   = [node(1, j) for j in 1:N_y]

    return Dict{String, Vector{Int}}(
        "bottom" => bottom,
        "right"  => right,
        "top"    => top,
        "left"   => left
    )
end
