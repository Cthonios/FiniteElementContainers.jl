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
const _required_interp_type = Dict{String, DataType}(
  "TETRA15" => EnrichedLagrange
)
# The lowest quadrature degree that integrates the stiffness of an element
# exactly for a constant material; a lower degree leaves spurious zero-energy
# modes (21 of them on TETRA15 with the 4- or 5-point rules).
_default_q_degree(::ReferenceFiniteElements.AbstractElementType) = 2
_default_q_degree(::Tet{EnrichedLagrange}) = 5

"""
    supported_elements(Val(D))

The elements of dimension `D` that a block of an `H1Field` space with `Lagrange` polynomials
can have. Pass them to [`FunctionSpace`](@ref) in executables built with `--trim`.
"""
supported_elements(::Val{2}) = (
  Quad{Lagrange, 1}(), Quad{Lagrange, 2}(), Tri{Lagrange, 1}(), Tri{Lagrange, 2}()
)
supported_elements(::Val{3}) = (
  Hex{Lagrange, 1}(), Tet{Lagrange, 1}(), Tet{Lagrange, 2}(), Tet{EnrichedLagrange, 2}()
)

# The polynomial type of a block: the one the element name requires when it
# requires one, otherwise the one passed to FunctionSpace.  A conflicting
# request is an error rather than a silent substitution.
function _block_interp_type(elem_name::String, interp_type)
  required = get(_required_interp_type, elem_name, nothing)
  required === nothing && return interp_type
  if !(interp_type === Lagrange || interp_type === required)
    error("Element type $elem_name requires the $(nameof(required)) basis; " *
          "FunctionSpace was asked for $(nameof(interp_type)).")
  end
  return required
end

# Defaults are per block: a mesh may mix element types.
function _block_p_degree(elem_name, interp_type, p_degree)
  p_degree === nothing || return p_degree
  return interp_type === RaviartThomas || interp_type === NedelecFirstKind ? 0 : _default_p[elem_name]
end

# the different elements of the mesh
function _mesh_elements(mesh, interp_type, p_degree)
  return Tuple(unique(map(block_names(mesh)) do name
    elem_name = uppercase(mesh.element_types[name])
    interp = _block_interp_type(elem_name, interp_type)
    elem_type_map[elem_name]{interp, _block_p_degree(elem_name, interp, p_degree)}()
  end))
end

# One ReferenceFE per block. `q_rule` gives the quadrature rule of an element. Everything is
# inferred if the types of `elements` and `q_rule` are, even though the element types of the
# mesh are only known at run time.
function _setup_ref_fes(
  create_ref_fe::F, mesh, ::Type{PT}, elements::Tuple, p_degree, q_rule
) where {F, PT}
  return map(block_names(mesh)) do name
    elem_name = uppercase(mesh.element_types[name])
    interp = _block_interp_type(elem_name, PT)
    p = _block_p_degree(elem_name, interp, p_degree)
    _block_ref_fe(create_ref_fe, elements, elem_name, interp, p, q_rule)
  end
end

function _block_ref_fe(create_ref_fe::F, elements::Tuple, elem_name, interp_type, p, q_rule) where F
  el = first(elements)
  if elem_type_map[elem_name] === Base.typename(typeof(el)).wrapper &&
     ReferenceFiniteElements.polynomial_type(el) === interp_type &&
     ReferenceFiniteElements.polynomial_degree(el) == p
    return create_ref_fe(el, q_rule(el))
  end
  return _block_ref_fe(create_ref_fe, Base.tail(elements), elem_name, interp_type, p, q_rule)
end

function _block_ref_fe(create_ref_fe::F, ::Tuple{}, elem_name, interp_type, p, q_rule) where F
  throw(ArgumentError("The mesh has a block of type $elem_name, which is not one of the elements given to FunctionSpace"))
end

# a function, since a type would not be specialized on
_default_ref_fe(el, q_rule) = ReferenceFE(el, q_rule)

_quadrature_rule(::Type{QT}, ::Nothing) where QT = el -> QT(_default_q_degree(el))
Base.@constprop :aggressive @inline function _quadrature_rule(::Type{QT}, q_degree::Int) where QT
  q_rule = QT(q_degree)
  return el -> q_rule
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
`ref_fes` has the reference element of each block. `elements` are the different elements that
they can have, for which kernels are compiled, see [`block_reference_element`](@ref).
"""
struct FunctionSpace{
  FieldType,
  IT            <: Integer,
  IV            <: AbstractVector{IT},
  RT            <: Number,
  RV            <: AbstractVector{RT},
  ND,
  RE            <: ReferenceFE,
  Elements      <: Tuple,
  C             <: AbstractColoring
} <: AbstractFunctionSpace
  block_names::Vector{String}
  coords::H1Field{RT, RV, ND}
  dof_conns::Connectivity{IT, IV}
  dof_signs::Union{Nothing, Connectivity{IT, IV}}
  elem_colors::C
  elem_conns::Connectivity{IT, IV}
  # need to remove this mabye?
  elem_id_maps::Vector{Vector{IT}} # TODO create new type for ID map similar to connectivity
  # need to remove this mabye?
  node_id_map::IV
  ref_fes::Vector{RE}
  elements::Elements

  function FunctionSpace{FT}(
    block_names, coords, dof_conns, dof_signs,
    elem_colors, elem_conns, elem_id_maps, node_id_map, ref_fes, elements
  ) where FT
    new{
      FT, eltype(elem_conns.data), typeof(elem_conns.data),
      eltype(coords), typeof(coords.data), size(coords, 1),
      eltype(ref_fes), typeof(elements), typeof(elem_colors)
    }(
      block_names, coords, dof_conns, dof_signs,
      elem_colors, elem_conns, elem_id_maps, node_id_map, ref_fes, elements
    )
  end
end

"""
    FunctionSpace(mesh, field_type, interp_type, [elements,] q_type = GaussLobattoLegendre; kwargs...)

`elements` is a tuple of the elements that the blocks of the mesh can have, by default those
that they do have. It has to be given in executables built with `--trim`, where the kernels are
compiled before the mesh is known, e.g. as [`supported_elements`](@ref) or as
`(Quad{Lagrange, 1}(),)`. Kernels are compiled for all of them.

The keyword arguments are `p_degree` and `q_degree`, by default those of the element types of
the mesh, and `coloring`.
"""
function FunctionSpace(
  mesh::AbstractMesh, field_type::Type, interp_type,
  q_type::Type{<:ReferenceFiniteElements.AbstractQuadratureType} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing, kwargs...
)
  elements = _mesh_elements(mesh, interp_type, p_degree)
  return FunctionSpace(mesh, field_type, interp_type, elements, q_type; p_degree = p_degree, kwargs...)
end

# the types of the coloring and the quadrature rule are otherwise not inferred from the keywords,
# in executables built with `--trim` only if these methods are also inlined
Base.@constprop :aggressive @inline function FunctionSpace(
  mesh::AbstractMesh, ::Type{H1Field}, interp_type::Type{PT}, elements::Tuple,
  ::Type{QT} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {PT, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  return _h1_function_space(
    mesh, interp_type, elements, p_degree, _quadrature_rule(QT, q_degree), coloring
  )
end

function _h1_function_space(
  mesh, interp_type::Type{PT}, elements, p_degree, q_rule::Q, ::Type{C}
) where {PT, Q, C <: AbstractColoring}
  ref_fes = _setup_ref_fes(_default_ref_fe, mesh, interp_type, elements, p_degree, q_rule)
  coords = mesh.nodal_coords
  conns = Connectivity(block_conns(mesh))
  elem_id_maps = block_id_maps(mesh)

  return FunctionSpace{H1Field}(
    mesh.element_block_names, coords, conns, nothing,
    C(conns), conns, elem_id_maps, mesh.node_id_map, ref_fes, elements
  )
end

"""
$(TYPEDSIGNATURES)
Space of vector fields with continuous normal components and one dof per facet, the
flux through it. Use `RaviartThomas` as `interp_type`, which supports 2D and 3D meshes.
The geometry is linear, i.e. higher order nodes of the mesh are not used.
"""
Base.@constprop :aggressive @inline function FunctionSpace(
  mesh::AbstractMesh, ::Type{HdivField}, interp_type::Type{PT}, elements::Tuple,
  ::Type{QT} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {PT, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  # TODO one dof per facet, i.e. only the lowest order space
  return _entity_function_space(
    HdivField, mesh, MeshTopology(mesh).facets,
    interp_type, elements, p_degree, _quadrature_rule(QT, q_degree), coloring
  )
end

"""
$(TYPEDSIGNATURES)
Space of vector fields with continuous tangential components and one dof per edge, the
circulation along it from its lower to its higher global node id. `interp_type` has to
be `NedelecFirstKind`, which supports 2D meshes. The geometry is linear, i.e. higher
order nodes of the mesh are not used.
"""
Base.@constprop :aggressive @inline function FunctionSpace(
  mesh::AbstractMesh, ::Type{HcurlField}, interp_type::Type{PT}, elements::Tuple,
  ::Type{QT} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {PT, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  if interp_type !== NedelecFirstKind || size(mesh.nodal_coords, 1) != 2
    throw(ArgumentError("Hcurl spaces require NedelecFirstKind and a 2D mesh"))
  end
  return _entity_function_space(
    HcurlField, mesh, MeshTopology(mesh).edges,
    interp_type, elements, p_degree, _quadrature_rule(QT, q_degree), coloring
  )
end

# one dof for each of the entities, with a sign for each element
function _entity_function_space(
  ::Type{FT}, mesh, entities::MeshEntities,
  interp_type::Type{PT}, elements, p_degree, q_rule::Q, ::Type{C}
) where {FT, PT, Q, C <: AbstractColoring}
  ref_fes = _setup_ref_fes(
    _default_ref_fe, mesh, interp_type, elements, p_degree, q_rule
  )
  coords = mesh.nodal_coords
  conns = _vertex_connectivity(mesh)
  elem_id_maps = block_id_maps(mesh)
  dof_conns = Connectivity(entities.elem_to_entities)

  return FunctionSpace{FT}(
    block_names(mesh), coords,
    dof_conns, Connectivity(entities.orientations),
    C(dof_conns), conns, elem_id_maps, mesh.node_id_map, ref_fes, elements
  )
end

"""
$(TYPEDSIGNATURES)
Space of discontinuous functions, e.g. the pressure of a mixed formulation. The dofs
are those of `interp_type` of degree `p_degree`, which can be `0`, and are numbered
element by element, so elements share none. The geometry is linear, i.e. only the
vertices of the mesh are used.
"""
Base.@constprop :aggressive @inline function FunctionSpace(
  mesh::AbstractMesh, ::Type{L2Field}, interp_type::Type{PT}, elements::Tuple,
  ::Type{QT} = GaussLobattoLegendre;
  p_degree::Union{Int, Nothing} = nothing,
  q_degree::Union{Int, Nothing} = nothing,
  coloring::Type{C} = DofColoring
) where {PT, QT <: ReferenceFiniteElements.AbstractQuadratureType, C <: AbstractColoring}
  return _l2_function_space(
    mesh, interp_type, elements, p_degree, _quadrature_rule(QT, q_degree), coloring
  )
end

function _l2_function_space(
  mesh, interp_type::Type{PT}, elements, p_degree, q_rule::Q, ::Type{C}
) where {PT, Q, C <: AbstractColoring}
  ref_fes = _setup_ref_fes(mesh, interp_type, elements, p_degree, q_rule) do el, el_q_rule
    ReferenceFE(el, el_q_rule, L2Interpolants)
  end
  conns = _vertex_connectivity(mesh)
  block_dofs = map((conn, ref_fe) -> similar(conn, num_cell_dofs(ref_fe), size(conn, 2)), block_conns(mesh), ref_fes)
  offset = 0
  for dofs in block_dofs
    dofs .= reshape(offset .+ eachindex(dofs), size(dofs))
    offset += length(dofs)
  end
  elem_id_maps = block_id_maps(mesh)
  dof_conns = Connectivity(block_dofs)

  return FunctionSpace{L2Field}(
    block_names(mesh), mesh.nodal_coords, dof_conns, nothing,
    C(dof_conns), conns, elem_id_maps, mesh.node_id_map, ref_fes, elements
  )
end

function Base.show(io::IO, fspace::FunctionSpace)
  println(io, "FunctionSpace:")
  println(io, "  Type: $(typeof(fspace.coords).name.name)")
  for (block_name, ref_fe) in zip(fspace.block_names, fspace.ref_fes)
    println(io, "  $block_name:")
    println(io, "    Element type = $(ReferenceFiniteElements.element(ref_fe))")
  end
end

function _field_type(::FunctionSpace{FT}) where FT
  return FT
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

"""
    block_reference_element(fspace, b)

The `ReferenceFE` of block `b`.
"""
function block_reference_element(fspace::FunctionSpace, block_id::Int)
  return fspace.ref_fes[block_id]
end

"""
    block_reference_element(f, fspace, b)

Call `f` with the `TypedReferenceFE` of block `b`, whose size is known to the compiler, unlike
that of `block_reference_element(fspace, b)`.
"""
@inline function block_reference_element(f::F, fspace::FunctionSpace, block_id::Int) where F
  return with_typed_reference_fe(f, block_reference_element(fspace, block_id), fspace.elements)
end

function block_quadrature_size(fspace::FunctionSpace, b::Int)
  nq = num_cell_quadrature_points(block_reference_element(fspace, b))
  return (nq, num_elements(fspace, b))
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
_has_nodal_dofs(::FunctionSpace{FT}) where FT = !(FT <: HcurlOrHdivField || FT == L2Field)

function _check_nodal_dofs(fspace::FunctionSpace, what::String)
  if !_has_nodal_dofs(fspace)
    throw(ArgumentError(what * " not yet supported for Hdiv, Hcurl and L2 fields"))
  end
  return nothing
end

# for the element loops
function _check_assembly_supported(fspace::FunctionSpace)
  if _field_type(fspace) == HdivField && !all(_is_raviart_thomas, fspace.ref_fes)
    throw(ArgumentError("Assembly for Hdiv fields requires a function space with RaviartThomas elements"))
  end
  return nothing
end

_is_raviart_thomas(ref_fe) = ref_fe.cell_interps isa HdivInterpolants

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
