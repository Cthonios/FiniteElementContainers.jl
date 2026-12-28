const _default_p = Dict{String, Int}(
  "HEX"     => 1,
  "HEX8"    => 1,
  "QUAD"    => 1,
  "QUAD4"   => 1,
  "QUAD9"   => 2,
  "TRI"     => 1,
  "TRI3"    => 1,
  "TRI6"    => 2,
  "TET"     => 1,
  "TET4"    => 1,
  "TETRA"   => 1,
  "TETRA4"  => 1,
  "TETRA10" => 2,
  "TETRA15" => 2
)
# The polynomial type an element name requires regardless of the type passed
# to FunctionSpace.  TETRA15 is the quadratic tetrahedron enriched with one
# cubic bubble per face and one quartic interior bubble, in a nodal basis;
# its fifteen nodes exist only for that basis.
const _required_interp_type = Dict{String, Any}(
  "TETRA15" => EnrichedLagrange
)
# The lowest quadrature degree that integrates the stiffness of an element
# exactly for a constant material; a lower degree leaves spurious zero-energy
# modes (21 of them on TETRA15 with the 4- or 5-point rules).
const _default_q = Dict{String, Int}(
  "HEX"     => 2,
  "HEX8"    => 2,
  "QUAD"    => 2,
  "QUAD4"   => 2,
  "QUAD9"   => 2,
  "TRI"     => 2,
  "TRI3"    => 2,
  "TRI6"    => 2,
  "TET"     => 2,
  "TET4"    => 2,
  "TETRA"   => 2,
  "TETRA4"  => 2,
  "TETRA10" => 2,
  "TETRA15" => 5
)
const _el_name_to_juliac_safe_id = Dict{String, Int}(
  "HEX"     => 1,
  "HEX8"    => 1,
  "QUAD"    => 2,
  "QUAD4"   => 2,
  "QUAD9"   => 3,
  "TRI"     => 4,
  "TRI3"    => 4,
  "TRI6"    => 5,
  "TET"     => 6,
  "TET4"    => 6,
  "TETRA"   => 6,
  "TETRA4"  => 6,
  "TETRA10" => 7,
  "TETRA15" => 8
)
const _juliac_safe_ref_fes = (
  ReferenceFE(Hex{Lagrange, 1}(), GaussLobattoLegendre(2, 2)),  # HEX8 for Lagrange
  ReferenceFE(Quad{Lagrange, 1}(), GaussLobattoLegendre(2, 2)), # QUAD4 for Lagrange
  ReferenceFE(Quad{Lagrange, 2}(), GaussLobattoLegendre(2, 2)), # QUAD9 for Lagrange
  ReferenceFE(Tri{Lagrange, 1}(), GaussLobattoLegendre(2, 2)),  # Tri3 for Lagrange
  ReferenceFE(Tri{Lagrange, 2}(), GaussLobattoLegendre(2, 2)),  # Tri3 for Lagrange
  ReferenceFE(Tet{Lagrange, 1}(), GaussLobattoLegendre(2, 2)),  # Tri3 for Lagrange
  ReferenceFE(Tet{Lagrange, 2}(), GaussLobattoLegendre(2, 2)),  # Tri3 for Lagrange
  ReferenceFE(Tet{EnrichedLagrange, 2}(), GaussLegendre(5, 5))  # TETRA15
)
const MAX_BLOCKS = 16

function _setup_juliac_safe_block_to_ref_fe_id(mesh::AbstractMesh)
  names = block_names(mesh)
  el_types = map(x -> _el_name_to_juliac_safe_id[uppercase(mesh.element_types[x])], names)
  N = length(names)
  return ntuple(i -> i <= N ? el_types[i] : -1, Val(MAX_BLOCKS))  # replace `i` with your actual block value
end

function _setup_block_to_ref_fe_id(mesh::AbstractMesh)
  return 1:length(block_names(mesh)) |> collect
end

function _setup_block_to_ref_fe_id(mesh::AbstractMesh, ::Val{is_juliac_safe}) where is_juliac_safe
  if is_juliac_safe
    return _setup_juliac_safe_block_to_ref_fe_id(mesh)
  else
    return _setup_block_to_ref_fe_id(mesh)
  end
end

# The polynomial type of a block: the one the element name requires when it
# requires one, otherwise the one passed to FunctionSpace.  A conflicting
# request is an error rather than a silent substitution.
function _block_interp_type(elem_name::String, interp_type)
  required = get(_required_interp_type, elem_name, nothing)
  required === nothing && return interp_type
  if !(interp_type === Lagrange || interp_type === required)
    error("Element type $elem_name requires the $(required) basis; " *
          "FunctionSpace was asked for $(interp_type).")
  end
  return required
end

"""
default code path that sets up ref fes as a namedtuple
"""
function _setup_ref_fes(
  mesh::AbstractMesh,
  interp_type, p_degree,
  q_type::Type{<:ReferenceFiniteElements.AbstractQuadratureType}, q_degree;
  interps_type = nothing
)
  names = block_names(mesh)
  ref_fes = ReferenceFE[]
  for block_name in names
    elem_name = uppercase(mesh.element_types[block_name])
    elem_type = elem_type_map[elem_name]
    # Defaults are per block: a mesh may mix element types.
    interp = _block_interp_type(elem_name, interp_type)
    default_p = interp === RaviartThomas || interp === NedelecFirstKind ? 0 : _default_p[elem_name]
    p = p_degree === nothing ? default_p : p_degree
    q = q_degree === nothing ? _default_q[elem_name] : q_degree
    element = elem_type{interp, p}()
    ref_fe = interps_type === nothing ? ReferenceFE(element, q_type(q)) : ReferenceFE(element, q_type(q), interps_type)
    push!(ref_fes, ref_fe)
  end
  ref_fes = NamedTuple{tuple(Symbol.(names)...)}(tuple(ref_fes...))
  return ref_fes
end

function _setup_ref_fes(
  mesh, interp_type, p_degree, q_type, q_degree, ::Val{is_juliac_safe}
) where is_juliac_safe
  if is_juliac_safe
    return _juliac_safe_ref_fes
  else
    return _setup_ref_fes(mesh, interp_type, p_degree, q_type, q_degree)
  end
end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
"""
abstract type AbstractFunctionSpace end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
`elem_conns` has the nodes that define the coordinates of each element and
`dof_conns` the entities that carry its dofs, e.g. its facets for an `HdivField` and
its edges for an `HcurlField`.
They are the same for an `H1Field`. `dof_signs` is `1` or `-1` for each entry of
`dof_conns` if the dofs have a direction, and `nothing` otherwise.
`elem_colors` is an [`AbstractColoring`](@ref) of the elements.
"""
struct FunctionSpace{
  IsJuliaCSafe,
  FieldType,
  IT            <: Integer,
  IV            <: AbstractVector{IT},
  RT            <: Number,
  RV            <: AbstractVector{RT},
  ND,
  BTRE,
  RefFEs,
  C             <: AbstractColoring
} <: AbstractFunctionSpace
  block_names::Vector{String}
  block_to_ref_fe_id::BTRE
  coords::H1Field{RT, RV, ND}
  dof_conns::Connectivity{IT, IV}
  dof_signs::Union{Nothing, Connectivity{IT, IV}}
  elem_colors::C
  elem_conns::Connectivity{IT, IV}
  # need to remove this mabye?
  elem_id_maps::Vector{Vector{IT}} # TODO create new type for ID map similar to connectivity
  # need to remove this mabye?
  node_id_map::IV
  ref_fes::RefFEs

  function FunctionSpace{is_juliac_safe, FT}(
    block_names, block_to_ref_fe_id, coords, dof_conns, dof_signs,
    elem_colors, elem_conns, elem_id_maps, node_id_map, ref_fes
  ) where {is_juliac_safe, FT}
    new{
      is_juliac_safe, FT, eltype(elem_conns.data), typeof(elem_conns.data), 
      eltype(coords), typeof(coords.data), size(coords, 1),
      typeof(block_to_ref_fe_id), typeof(ref_fes), typeof(elem_colors)
    }(
      block_names, block_to_ref_fe_id, coords, dof_conns, dof_signs,
      elem_colors, elem_conns, elem_id_maps, node_id_map, ref_fes
    )
  end
end

function FunctionSpace(
  mesh::AbstractMesh, field_type::Type{FT}, interp_type,
  ::Type{QT} = GaussLobattoLegendre;
  is_juliac_safe::Bool = false,
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {FT, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  return FunctionSpace{is_juliac_safe}(
    mesh, field_type, interp_type, QT;
    p_degree = p_degree, q_degree = q_degree, coloring = coloring
  )
end

# the type of the coloring is otherwise not inferred when it is given as a keyword
Base.@constprop :aggressive function FunctionSpace{is_juliac_safe}(
  mesh::AbstractMesh, ::Type{H1Field}, interp_type,
  q_type::Type{QT} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {is_juliac_safe, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  ref_fes = _setup_ref_fes(mesh, interp_type, p_degree, q_type, q_degree, Val{is_juliac_safe}())
  coords = mesh.nodal_coords
  conns = Connectivity(block_conns(mesh))
  elem_id_maps = block_id_maps(mesh)
  block_to_ref_fe_id = _setup_block_to_ref_fe_id(mesh, Val{is_juliac_safe}())

  return FunctionSpace{is_juliac_safe, H1Field}(
    mesh.element_block_names, block_to_ref_fe_id, coords, conns, nothing,
    coloring(conns), conns, elem_id_maps, mesh.node_id_map, ref_fes
  )
end

"""
$(TYPEDSIGNATURES)
Space of vector fields with continuous normal components and one dof per facet, the
flux through it. Use `RaviartThomas` as `interp_type`, which supports 2D and 3D meshes.
The geometry is linear, i.e. higher order nodes of the mesh are not used.
"""
function FunctionSpace{is_juliac_safe}(
  mesh::AbstractMesh, ::Type{HdivField}, interp_type,
  q_type::Type{QT} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {is_juliac_safe, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  elements = map(name -> _topology_element(mesh.element_types[name]), block_names(mesh))
  if interp_type === RaviartThomas && is_juliac_safe
    throw(ArgumentError("RaviartThomas is not juliac-safe"))
  end
  # TODO one dof per facet, i.e. only the lowest order space
  return _entity_function_space(
    FunctionSpace{is_juliac_safe, HdivField}, mesh, elements, MeshTopology(mesh).facets,
    interp_type, q_type, p_degree, q_degree, coloring
  )
end

"""
$(TYPEDSIGNATURES)
Space of vector fields with continuous tangential components and one dof per edge, the
circulation along it from its lower to its higher global node id. `interp_type` has to
be `NedelecFirstKind`, which supports 2D meshes. The geometry is linear, i.e. higher
order nodes of the mesh are not used.
"""
function FunctionSpace{is_juliac_safe}(
  mesh::AbstractMesh, ::Type{HcurlField}, interp_type,
  q_type::Type{QT} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {is_juliac_safe, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  elements = map(name -> _topology_element(mesh.element_types[name]), block_names(mesh))
  if interp_type !== NedelecFirstKind || is_juliac_safe || any(e -> ReferenceFiniteElements.dimension(e) != 2, elements)
    throw(ArgumentError("Hcurl spaces require NedelecFirstKind and a 2D mesh and are not juliac-safe"))
  end
  return _entity_function_space(
    FunctionSpace{is_juliac_safe, HcurlField}, mesh, elements, MeshTopology(mesh).edges,
    interp_type, q_type, p_degree, q_degree, coloring
  )
end

# one dof for each of the entities, with a sign for each element
function _entity_function_space(
  type::Type{<:FunctionSpace{is_juliac_safe}}, mesh, elements, entities::MeshEntities,
  interp_type, q_type, p_degree, q_degree, coloring::Type{<:AbstractColoring}
) where is_juliac_safe
  ref_fes = _setup_ref_fes(mesh, interp_type, p_degree, q_type, q_degree, Val{is_juliac_safe}())
  coords = mesh.nodal_coords
  # vertices come first in every element type
  conns = Connectivity(map(block_conns(mesh), elements) do conn, element
    conn[1:ReferenceFiniteElements.num_vertices_per_cell(element), :]
  end)
  elem_id_maps = block_id_maps(mesh)
  block_to_ref_fe_id = _setup_block_to_ref_fe_id(mesh, Val{is_juliac_safe}())
  dof_conns = Connectivity(entities.elem_to_entities)

  return type(
    block_names(mesh), block_to_ref_fe_id, coords,
    dof_conns, Connectivity(entities.orientations),
    coloring(dof_conns), conns, elem_id_maps, mesh.node_id_map, ref_fes
  )
end

"""
$(TYPEDSIGNATURES)
Space of discontinuous functions, e.g. the pressure of a mixed formulation. The dofs
are those of `interp_type` of degree `p_degree`, which can be `0`, and are numbered
element by element, so elements share none. The geometry is linear, i.e. only the
vertices of the mesh are used.
"""
function FunctionSpace{is_juliac_safe}(
  mesh::AbstractMesh, ::Type{L2Field}, interp_type,
  q_type::Type{QT} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {is_juliac_safe, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  is_juliac_safe && throw(ArgumentError("L2 spaces are not juliac-safe"))
  ref_fes = _setup_ref_fes(
    mesh, interp_type, p_degree, q_type, q_degree; interps_type = StaticL2Interpolants
  )
  elements = map(name -> _topology_element(mesh.element_types[name]), block_names(mesh))
  conns = Connectivity(map(block_conns(mesh), elements) do conn, element
    conn[1:ReferenceFiniteElements.num_vertices_per_cell(element), :]
  end)
  block_dofs = similar.(block_conns(mesh), Int.(map(num_cell_dofs, values(ref_fes))), size.(block_conns(mesh), 2))
  offset = 0
  for dofs in block_dofs
    dofs .= reshape(offset .+ eachindex(dofs), size(dofs))
    offset += length(dofs)
  end
  elem_id_maps = block_id_maps(mesh)
  block_to_ref_fe_id = _setup_block_to_ref_fe_id(mesh)
  dof_conns = Connectivity(block_dofs)

  return FunctionSpace{false, L2Field}(
    block_names(mesh), block_to_ref_fe_id, mesh.nodal_coords, dof_conns, nothing,
    coloring(dof_conns), conns, elem_id_maps, mesh.node_id_map, ref_fes
  )
end

function Base.show(io::IO, fspace::FunctionSpace)
  println(io, "FunctionSpace:")
  println(io, "  Type: $(typeof(fspace.coords).name.name)")
  for (block_name, block_id) in zip(fspace.block_names, fspace.block_to_ref_fe_id)
    println(io, "  $block_name:")
    # println(io, "    Element type = $(fspace.ref_fes[block_id].element)")
  end
end

function _field_type(::FunctionSpace{B, FT, I, V, BTRE, C, R}) where {B, FT, I, V, BTRE, C, R}
  return FT
end

function _is_juliac_safe(::FunctionSpace{B, FT, I, V, BTRE, C, R}) where {B, FT, I, V, BTRE, C, R}
  return B
end

"""
$(TYPEDSIGNATURES)
Names of the element blocks, in block order: `block_names(fspace)[b]` is the
name of the block whose connectivity, reference element, physics and properties
all live at index `b`.
"""
block_names(fspace::FunctionSpace) = fspace.block_names

function block_entity_size(fspace::FunctionSpace, b::Int)
  return (num_entities_per_element(fspace, b), num_elements(fspace, b))
end

function block_reference_element(fspace::FunctionSpace{false}, block_id::Int)
  return fspace.ref_fes[block_id]
end

_coord_dim(::Type{<:FunctionSpace{B, FT, IT, IV, RT, RV, ND}}) where {B, FT, IT, IV, RT, RV, ND} = ND

# indices into a juliac-safe ref_fes tuple whose element dimension matches
# the coordinate dimension, i.e. the only ones a block can map to
function _juliac_safe_ref_fe_ids(fspace::Type{<:FunctionSpace{true}})
  ref_fes_type = fieldtype(fspace, :ref_fes)
  ND = _coord_dim(fspace)
  return filter(1:fieldcount(ref_fes_type)) do j
    el_type = fieldtype(ref_fes_type, j).parameters[1]
    ReferenceFiniteElements.dimension(el_type()) == ND
  end
end

block_reference_element(f::F, fspace::FunctionSpace{false}, block_id::Int) where F =
  f(block_reference_element(fspace, block_id))

# On a juliac-safe space the block to ref_fe map is runtime data, so the
# ref_fe type is only known inside a branch. f is called there, which avoids
# returning a Union; the result is concrete whenever f's return type is.
@generated function block_reference_element(
  f,
  fspace::FunctionSpace{true},
  block_id::Int
)
  cases = map(_juliac_safe_ref_fe_ids(fspace)) do j
    quote
      if id == $j
        return f(fspace.ref_fes[$j])
      end
    end
  end

  quote
    id = fspace.block_to_ref_fe_id[block_id]
    if id == -1
      error("Inactive block ", block_id)
    end
    $(cases...)
    error("Invalid ref_fe id ", id)
  end
end

function block_reference_element(::FunctionSpace{true}, ::Int)
  error(
    "block_reference_element(fspace, block_id) is not type stable on a " *
    "juliac-safe FunctionSpace. Use block_reference_element(f, fspace, block_id)."
  )
end

# this does not work behind juliac
function block_quadrature_size(fspace::FunctionSpace{false}, b::Int)
  ref_fe = block_reference_element(fspace, b)
  nq = num_cell_quadrature_points(ref_fe)::Int
  ne = num_elements(fspace, b)
  return (nq, ne)
end

function block_quadrature_size(fspace::FunctionSpace{true}, b::Int)
  nq = block_reference_element(num_cell_quadrature_points, fspace, b)::Int
  ne = num_elements(fspace, b)
  return (nq, ne)
end

function block_quadrature_sizes(fspace::FunctionSpace)
  sizes = Vector{Tuple{Int, Int}}(undef, num_blocks(fspace))
  for b in 1:num_blocks(fspace)
    sizes[b] = block_quadrature_size(fspace, b)
  end
  return sizes
end

"""
$(TYPEDSIGNATURES)
Average of the nodal coordinates. This is not the center of volume unless the
nodes are evenly distributed.
"""
centroid(fspace::FunctionSpace) = _centroid(fspace.coords)

"""
$(TYPEDSIGNATURES)
Centroid in the current configuration, i.e. with the nodes displaced by `U`.
`U` has to be on the same backend as `fspace`.
"""
centroid(fspace::FunctionSpace, U::H1Field) = _centroid(_current_coordinates(fspace, U))

function _centroid(coords::H1Field{RT, RV, ND}) where {RT, RV, ND}
  total = sum(reshape(coords.data, ND, :); dims = 2)
  return SVector{ND, RT}(Array(total)) / size(coords, 2)
end

"""
$(TYPEDSIGNATURES)
Entities that carry the dofs of each element, e.g. nodes for an `H1Field`, edges for an
`HcurlField` and facets for an `HdivField`. See [`coordinate_connectivity`](@ref) for the nodes.
"""
function connectivity(fspace::FunctionSpace)
  return fspace.dof_conns
end

function connectivity(fspace::FunctionSpace, b::Int)
  return connectivity(fspace.dof_conns, b)
end

function connectivity(fspace::FunctionSpace, e::Int, b::Int)
  return connectivity(fspace.dof_conns, e, b)
end

"""
$(TYPEDSIGNATURES)
Nodes that define the coordinates of each element.
"""
function coordinate_connectivity(fspace::FunctionSpace)
  return fspace.elem_conns
end

function coordinate_connectivity(fspace::FunctionSpace, b::Int)
  return connectivity(fspace.elem_conns, b)
end

function coordinates(fspace::FunctionSpace)
  return fspace.coords
end

function _current_coordinates(fspace::FunctionSpace, U::H1Field)
  if size(U) != size(fspace.coords)
    throw(DimensionMismatch(
      "displacement field has size $(size(U)) but the coordinates have size $(size(fspace.coords))"
    ))
  end
  x = fspace.coords.data .+ U.data
  return H1Field{eltype(x), typeof(x), size(U, 1)}(x)
end

function get_elements_by_color(fspace::FunctionSpace, block::Integer, color::Integer)
  return get_elements_by_color(fspace.elem_colors, block, color)
end

function num_blocks(fspace::FunctionSpace)
  return num_blocks(fspace.elem_conns)
end

function num_colors(fspace::FunctionSpace)
  return num_colors(fspace.elem_colors)
end

function num_elements(fspace::FunctionSpace, b::Int)
  return num_elements(fspace.elem_conns, b)
end

function num_entities(fspace::FunctionSpace)
  if _field_type(fspace) == H1Field
    return size(fspace.coords, 2)
  elseif _field_type(fspace) <: HcurlOrHdivField || _field_type(fspace) == L2Field
    # numbered contiguously
    return Int(maximum(fspace.dof_conns.data; init = 0))
  else
    throw(ArgumentError("num_entities does not support this field type"))
  end
end

# for code that assumes that the dofs are on the nodes
function _check_nodal_dofs(fspace::FunctionSpace, what::String)
  if _field_type(fspace) <: HcurlOrHdivField || _field_type(fspace) == L2Field
    throw(ArgumentError(what * " not yet supported for Hdiv, Hcurl and L2 fields"))
  end
  return nothing
end

# for the element loops
function _check_assembly_supported(fspace::FunctionSpace)
  if _field_type(fspace) == HdivField && !all(_is_raviart_thomas, values(fspace.ref_fes))
    throw(ArgumentError("Assembly for Hdiv fields requires a function space with RaviartThomas elements"))
  end
  return nothing
end

_is_raviart_thomas(ref_fe) =
  ReferenceFiniteElements.polynomial_type(ReferenceFiniteElements.element(ref_fe)) === RaviartThomas

function num_entities_per_element(fspace::FunctionSpace, b::Int)
  return num_entities_per_element(fspace.dof_conns, b)
end

"""
$(TYPEDSIGNATURES)
Rigid body modes of a displacement field with one component per dimension, with
rotations about [`centroid`](@ref). Each row is a mode and each column a dof,
numbered node by node. The rows are

- 1D: Tx
- 2D: Tx, Ty, Rz
- 3D: Tx, Ty, Tz, Rx, Ry, Rz

The result is a dense matrix on the backend of `fspace`.
"""
rigid_body_modes(fspace::FunctionSpace) = _rigid_body_modes(fspace.coords)

"""
$(TYPEDSIGNATURES)
Rigid body modes in the current configuration, i.e. with the nodes displaced by `U`.
`U` has to be on the same backend as `fspace`.
"""
function rigid_body_modes(fspace::FunctionSpace, U::H1Field)
  return _rigid_body_modes(_current_coordinates(fspace, U))
end

function _rigid_body_modes(coords::H1Field{RT, RV, ND}) where {RT, RV, ND}
  xc = _centroid(coords)
  n_modes = ND * (ND + 1) ÷ 2
  modes = KA.zeros(KA.get_backend(coords), RT, n_modes, length(coords))
  fec_foraxes(coords, 2) do n
    dx = SVector{ND, RT}(ntuple(d -> coords[d, n], Val(ND))) - xc
    offset = ND * (n - 1)
    for d in 1:ND
      modes[d, offset + d] = one(RT)
    end
    _rotation_modes!(modes, offset, dx)
  end
  return modes
end

# the displacement due to a unit angular velocity ω is ω × dx
_rotation_modes!(modes, offset, ::SVector{1}) = nothing

function _rotation_modes!(modes, offset, dx::SVector{2})
  # ω_z
  modes[3, offset + 1] = -dx[2]
  modes[3, offset + 2] = dx[1]
  return nothing
end

function _rotation_modes!(modes, offset, dx::SVector{3})
  # ω_x
  modes[4, offset + 2] = -dx[3]
  modes[4, offset + 3] = dx[2]
  # ω_y
  modes[5, offset + 1] = dx[3]
  modes[5, offset + 3] = -dx[1]
  # ω_z
  modes[6, offset + 1] = -dx[2]
  modes[6, offset + 2] = dx[1]
  return nothing
end
