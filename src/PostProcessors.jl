abstract type AbstractPostProcessor end

# TODO add a csv file for global stuff

# shoudl change the whole struct to allow for 
# for set up all at once or sequentially
#
# need to store var names, and also allocate some memory
# here in the form of a Dict{String, Any} that can
# map simple keys like "displ" => H1Field for instance
# then this struct can handle all host side memory
# and give a Pair of key => DeviceArray we can copy
# into the host side and then write
#
"""
$(TYPEDEF)
$(TYPEDFIELDS)
Writer for simulation results in the Exodus format.
"""
struct PostProcessor{O}
  output_file_name::String
  field_output_db::O
  nodal_names::Vector{String}
  element_names::Vector{String}
  global_names::Vector{String}

  function PostProcessor(f, db::O, nn, en, gn) where O
    new{O}(f, db, nn, en, gn)
  end
end

"""
    PostProcessor(mesh, output_file, vars...; extra_nodal_names = String[])

Create `output_file`, with extension `.e` or `.exo`, from `mesh`. The functions `vars` and
`extra_nodal_names` declare the variables that can be written. `close` it when done.
"""
function PostProcessor(
  mesh, output_file::String, vars...;
  extra_nodal_names::Vector{String} = String[]
)
  copy_mesh(mesh, output_file)

  # if length(vars) < 1
  #   @warn "no variables provided to post-processor"
  # end

  ext = splitext(output_file)
  if occursin(".e", output_file) || occursin(".exo", output_file)
    pp = PostProcessor(ExodusMesh, output_file, vars...; extra_nodal_names = extra_nodal_names)
  else
    throw(ErrorException("Unsupported file type with extension $ext"))
  end

  return pp
end

# TODO move below stuff to PostProcessor.jl since we'll always want to output
# to exodus.
# PostProcessor implementations
function PostProcessor(
  ::Type{<:ExodusMesh},
  file_name::String,
  vars...;
  extra_nodal_names::Vector{String} = String[]
)
  exo = ExodusDatabase(file_name, "rw")
  pp = PostProcessor(file_name, exo, String[], String[], String[])

  try
    foreach(var -> add_function!(pp, var), vars)
    append!(pp.nodal_names, extra_nodal_names)
    finalize_setup!(pp)
    Exodus.write_time(exo, 1, 0.0)
  catch
    close(pp)
    rethrow()
  end

  return pp
end

function PostProcessor{O}(::Type{<:ExodusMesh}, mesh, output_file) where O <: ExodusDatabase
  copy_mesh(mesh, output_file, ExodusMesh, O)
  exo = O(output_file, "rw")
  # return PostProcessor{O}(output_file, exo, String[], String[], String[])
  return PostProcessor(output_file, exo, String[], String[], String[])
end

Base.close(pp::PostProcessor{O}) where O <: ExodusDatabase = Base.close(pp.field_output_db)

"""
    add_function!(pp, u)

Declare the variables of `u`. Call `finalize_setup!` after the last one. The variables are

- `H1Field`: the nodal variables `names(u)`
- `L2Field`: an element variable `name_q` for each name and quadrature point `q`
- `HcurlField` and `HdivField`: element variables `name_x_q`, `name_y_q` and in 3D `name_z_q`
"""
add_function!(pp::PostProcessor, u::AbstractFunction) = _add_names!(pp, function_space(u), names(u))

function _add_names!(pp, ::FunctionSpace{B, H1Field}, names) where B
  append!(pp.nodal_names, names)
  return nothing
end

function _add_names!(pp, fspace::FunctionSpace, names)
  # blocks can have different numbers of quadrature points
  nq = maximum(first, block_quadrature_sizes(fspace))
  for name in _component_names(fspace, names), q in 1:nq
    push!(pp.element_names, "$(name)_$q")
  end
  return nothing
end

_component_names(::FunctionSpace{B, L2Field}, names) where B = names
function _component_names(fspace::FunctionSpace{B, FT}, names) where {B, FT <: HcurlOrHdivField}
  exts = ("_x", "_y", "_z")[1:size(fspace.coords, 1)]
  return [name * ext for name in names for ext in exts]
end

"""
    finalize_setup!(pp)

Write the names of all variables declared so far to the output file. Call it once, before
the first `write_field`.
"""
function finalize_setup!(pp::PostProcessor{O}) where O <: ExodusDatabase
  if length(pp.nodal_names) > 0
    write_names(pp.field_output_db, NodalVariable, pp.nodal_names)
  end

  if length(pp.element_names) > 0
    write_names(pp.field_output_db, ElementVariable, pp.element_names)
  end
  return nothing
end

"""
    write_field(pp, n, names, field)
    write_field(pp, n, u, field)

Write the components of `field` as the nodal variables `names` at time index `n`.

With the function `u` instead of its names, `field` holds the dofs of `u` in any function
space. All but `H1Field`s are evaluated at the quadrature points, see [`add_function!`](@ref).
"""
function write_field end

function write_field(
  pp::PostProcessor{O}, time_index, block_name, field_name, field::Matrix{T}
) where {O <: ExodusDatabase, T <: Number}
  for q in axes(field, 1)
    var_name = "$(field_name)_$q"
    write_values(pp.field_output_db, ElementVariable, time_index, block_name, var_name, field[q, :])
  end
end

function write_field(
  pp::PostProcessor{O}, time_index, block_name, field_name, field::Matrix{T}
) where {O <: ExodusDatabase, T <: SymmetricTensor{2, 3, <:Number, 6}}
  # SymmetricTensor{2,3} data order (column-major): xx, xy, xz, yy, yz, zz
  exts = ("(XX)", "(XY)", "(XZ)", "(YY)", "(YZ)", "(ZZ)")
  for (n, ext) in enumerate(exts)
    for q in axes(field, 1)
      var_name = "$(field_name)_$(ext)_$q"
      temp = map(x -> x.data[n], field[q, :])
      write_values(pp.field_output_db, ElementVariable, time_index, block_name, var_name, temp)
    end
  end
end

function write_field(
  pp::PostProcessor{O}, time_index, block_name, field_name, field::Matrix{T}
) where {O <: ExodusDatabase, T <: Tensor{2, 3, <:Number, 9}}
  # Tensor{2,3} data order (column-major): xx, yx, zx, xy, yy, zy, xz, yz, zz
  exts = ("(XX)", "(YX)", "(ZX)", "(XY)", "(YY)", "(ZY)", "(XZ)", "(YZ)", "(ZZ)")
  for (n, ext) in enumerate(exts)
    for q in axes(field, 1)
      var_name = "$(field_name)_$(ext)_$q"
      temp = map(x -> x.data[n], field[q, :])
      write_values(pp.field_output_db, ElementVariable, time_index, block_name, var_name, temp)
    end
  end
end

function write_field(
  pp::PostProcessor{O}, time_index, block_name, field_name, field::T
) where {O <: ExodusDatabase, T <: AbstractArray{<:Number, 3}}
  for q in axes(field, 2)
    for n in axes(field, 1)
      var_name = "$(field_name)_$(n)_$q"
      write_values(pp.field_output_db, ElementVariable, time_index, block_name, var_name, field[n, q, :])
    end
  end
end

function write_field(pp::PostProcessor{O}, time_index::Int, field_names, field::H1Field) where O <: ExodusDatabase
  @assert length(field_names) == num_fields(field)
  for n in axes(field, 1)
    name = field_names[n]
    write_values(pp.field_output_db, NodalVariable, time_index, name, field[n, :])
  end
end

function write_field(
  ::PostProcessor{O}, ::Int, field_names, field::Union{L2Field, HcurlOrHdivField}
) where O <: ExodusDatabase
  throw(ArgumentError("Pass the function instead of its names to write a field that is not an H1Field"))
end

function write_field(
  pp::PostProcessor{O}, time_index::Int, u::AbstractFunction, field::H1Field
) where O <: ExodusDatabase
  return write_field(pp, time_index, names(u), field)
end

function write_field(
  pp::PostProcessor{O}, time_index::Int, u::AbstractFunction, field::Union{L2Field, HcurlOrHdivField}
) where O <: ExodusDatabase
  fspace = function_space(u)
  if !(field isa _field_type(fspace))
    throw(ArgumentError("The field is not of the type of the function space"))
  elseif length(field) != num_fields(u) * num_entities(fspace)
    throw(DimensionMismatch("The field does not have the number of dofs of the function"))
  end
  component_names = _component_names(fspace, names(u))
  for (b, block_name) in enumerate(block_names(fspace))
    vals = _quadrature_values(block_reference_element(fspace, b), fspace, field, b)
    for (n, name) in enumerate(component_names)
      write_field(pp, time_index, block_name, name, vals[n, :, :])
    end
  end
  return nothing
end

# components × quadrature points × elements of block b
function _quadrature_values(ref_fe::ReferenceFE, fspace, field, b::Int)
  nq, ne = block_quadrature_size(fspace, b)
  nc = length(_component_names(fspace, ntuple(_ -> "", num_fields(field))))
  vals = Array{eltype(field), 3}(undef, nc, nq, ne)
  dofs, nodes, signs = _element_connectivities(fspace, b)
  field_b = _kernel_field(field, b)
  for e in 1:ne
    dofs_e, nodes_e, signs_e = _element_connectivity(ref_fe, dofs, nodes, signs, e)
    x_el = _element_coordinates(fspace.coords, nodes_e)
    u_el = _element_values(field_b, ref_fe, dofs_e, signs_e)
    for q in 1:nq
      interps = map_interpolants(ref_fe, x_el, q)
      vals[:, q, e] = _interpolate_components(u_el, interps.N)
    end
  end
  return vals
end

# the components of the first field come first
@inline function _interpolate_components(u_el::SVector{L, T}, N::SVector{NN}) where {L, T, NN}
  return SMatrix{L ÷ NN, NN, T, L}(u_el.data) * N
end
@inline function _interpolate_components(u_el::SVector{L, T}, N::SMatrix{NN, ND}) where {L, T, NN, ND}
  return vec(N' * SMatrix{L ÷ NN, NN, T, L}(u_el.data)')
end

"""
    write_times(pp, n, t)

Write the time `t` of time index `n`, starting from 1.
"""
function write_times end

function write_times(pp::PostProcessor{O}, time_index::Int, time_val::Float64) where O <: ExodusDatabase
  Exodus.write_time(pp.field_output_db, time_index, time_val)
end
