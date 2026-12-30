"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
"""
struct UnstructuredMesh{
  MeshObj,
  ND,
  RT <: Number,
  IT <: Integer
} <: AbstractMesh
  mesh_obj::MeshObj
  nodal_coords::H1Field{RT, Vector{RT}, ND}
  # element_block_names::Dict{IT, Symbol}
  element_block_names::Vector{String}
  element_block_names_map::Dict{IT, String}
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
  # nodes on one rank of a decomposed mesh whose elements of a block are on other ranks
  ghost_block_nodes::Dict{String, Vector{IT}}
end

function UnstructuredMesh(
  mesh_obj, nodal_coords, el_block_names, el_block_names_map, el_types, el_conns,
  el_id_map, el_id_maps, n_id_map::Vector{IT}, nset_names, nset_nodes,
  sset_names, sset_elems, sset_nodes, sset_sides, sset_side_nodes
) where IT <: Integer
  return UnstructuredMesh(
    mesh_obj, nodal_coords, el_block_names, el_block_names_map, el_types, el_conns,
    el_id_map, el_id_maps, n_id_map, nset_names, nset_nodes,
    sset_names, sset_elems, sset_nodes, sset_sides, sset_side_nodes,
    Dict{String, Vector{IT}}()
  )
end

function _block_nodes(mesh::UnstructuredMesh, name::String)
  nodes = unique(mesh.element_conns[name])
  haskey(mesh.ghost_block_nodes, name) && union!(nodes, mesh.ghost_block_nodes[name])
  return sort!(nodes)
end

"""
$(TYPEDSIGNATURES)
"""
function UnstructuredMesh(file_type::AbstractMeshFileType, file_name::String; kwargs...)
  file = FileMesh(file_type, file_name)
  mesh = UnstructuredMesh(file; kwargs...)
  finalize(file)
  return mesh
end

"""
$(TYPEDSIGNATURES)
TODO change the interface so we don't need
create_edges/create_faces. We should parse the 
interpolation/space type and determine this
change in behavior from these inputs...
"""
function UnstructuredMesh(
  file::FileMesh{T, V}; 
  create_edges::Bool                = false, 
  create_faces::Bool                = false,
  interp_type                       = Lagrange, # TODO further type me
  p_order::Union{Nothing, Int}      = nothing,
  space_type                        = H1Field                   
) where {T, V}
  # read nodal coords and ids
  nodal_coords, n_id_map = nodal_coordinates_and_ids(file)
  
  # read element block types, conn, etc.
  el_id_map = element_ids(file)
  el_conns, el_id_maps, el_block_names, el_block_names_map, el_types = element_blocks(file)

  # read nodesets
  nset_names, nset_nodes = nodesets(file)

  # read sidesets 
  sset_elems, sset_names, sset_nodes, sset_sides, sset_side_nodes = sidesets(file)

  mesh = UnstructuredMesh(
    file,
    nodal_coords, 
    el_block_names, el_block_names_map,
    el_types, el_conns, 
    el_id_map, el_id_maps, 
    n_id_map,
    nset_names, nset_nodes,
    sset_names, sset_elems, sset_nodes, 
    sset_sides, sset_side_nodes
  )
  return mesh
end

num_dimensions(mesh::UnstructuredMesh) = num_dimensions(mesh.mesh_obj)

include("Exodus.jl")

# dispatch based on file extension
"""
$(TYPEDSIGNATURES)
"""
function UnstructuredMesh(file_name::String; kwargs...)
  if !isfile(file_name)
    throw(ErrorException("Failed to find file $file_name"))
  end

  ext = splitext(file_name)
  if occursin(".geo", file_name) # special case where we generate mesh via gmsh
    return UnstructuredMesh(GmshMesh(), file_name; kwargs...) 
  elseif occursin(".g", file_name) || occursin(".e", file_name) || occursin(".exo", file_name)
    return UnstructuredMesh(ExodusMesh(), file_name; kwargs...)
  elseif occursin(".i", file_name) || occursin(".inp", file_name)
    # return UnstructuredMesh(AbaqusMesh(), file_name, create_edges, create_faces)
    @assert false "TODO finish me"
  elseif occursin(".msh", file_name)
    return UnstructuredMesh(GmshMesh(), file_name; kwargs...)
  else
    throw(ErrorException("Unsupported file type with extension $ext"))
  end
end

function copy_mesh(mesh::UnstructuredMesh, new_file::String)
  mt = mesh_type(mesh.mesh_obj)
  copy_mesh(mesh, new_file, mt)
  return nothing
end

# a mesh that was not read from a file
copy_mesh(mesh::UnstructuredMesh{Nothing}, new_file::String) = write_to_file(mesh, new_file)
num_dimensions(mesh::UnstructuredMesh{Nothing}) = size(mesh.nodal_coords, 1)

# linear element type and its number of nodes
const _linear_element = Dict{String, Tuple{String, Int}}(
  "QUAD9"   => ("QUAD4", 4),
  "TRI6"    => ("TRI3", 3),
  "TETRA10" => ("TETRA4", 4),
  "TETRA15" => ("TETRA4", 4)
)
# number of vertices of a side from its number of nodes
const _num_side_vertices = Dict(3 => 2, 6 => 3, 7 => 3, 9 => 4)

"""
$(TYPEDSIGNATURES)
The mesh with the same elements as the quadratic `mesh` but only their vertices as nodes. Both
meshes number their elements the same way, as needed for the fields of a
[`BlockSparseMatrixAssembler`](@ref), e.g. the pressure of a Taylor-Hood element.
"""
function linear_mesh(mesh::UnstructuredMesh{M, ND, RT, IT}) where {M, ND, RT, IT}
  el_types, el_conns = empty(mesh.element_types), empty(mesh.element_conns)
  for name in block_names(mesh)
    type = uppercase(mesh.element_types[name])
    haskey(_linear_element, type) || throw(ArgumentError(
      "linear_mesh does not support the element type $type of block $name"
    ))
    el_types[name], n_vertices = _linear_element[type]
    el_conns[name] = mesh.element_conns[name][1:n_vertices, :]
  end

  nodes = IT[]
  foreach(conn -> append!(nodes, conn), values(el_conns))
  unique!(sort!(nodes))
  new_ids = zeros(eltype(mesh.node_id_map), size(mesh.nodal_coords, 2))
  new_ids[nodes] .= eachindex(nodes)
  map!(conn -> new_ids[conn], values(el_conns))
  keep_vertices(ids) = filter!(!iszero, new_ids[ids])

  side_nodes = empty(mesh.sideset_side_nodes)
  for (name, sides) in mesh.sideset_sides
    old = mesh.sideset_side_nodes[name]
    n_nodes = isempty(sides) ? 0 : length(old) ÷ length(sides)
    n_vertices = get(_num_side_vertices, n_nodes, n_nodes)
    vertices = reshape(old, n_nodes, length(sides))[1:n_vertices, :]
    side_nodes[name] = reshape(new_ids[vertices], 1, length(vertices))
  end

  return UnstructuredMesh(
    nothing,
    H1Field{RT, Vector{RT}, ND}(vec(mesh.nodal_coords[:, nodes])),
    mesh.element_block_names, mesh.element_block_names_map,
    el_types, el_conns,
    mesh.element_id_map, mesh.element_id_maps,
    mesh.node_id_map[nodes],
    mesh.nodeset_names,
    Dict(name => keep_vertices(ids) for (name, ids) in mesh.nodeset_nodes),
    mesh.sideset_names, mesh.sideset_elems,
    Dict(name => keep_vertices(ids) for (name, ids) in mesh.sideset_nodes),
    mesh.sideset_sides, side_nodes,
    typeof(mesh.ghost_block_nodes)(
      name => keep_vertices(ids) for (name, ids) in mesh.ghost_block_nodes
    )
  )
end

# TODO write a show method
