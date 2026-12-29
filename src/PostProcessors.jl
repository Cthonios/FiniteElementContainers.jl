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

  # scratch arrays for var names
  element_var_names = String[]
  nodal_var_names = String[]
  quadrature_var_names = String[]

  for var in vars
    if var.fspace isa FunctionSpace && _field_type(var.fspace) != H1Field
      throw(ArgumentError("Output of $(_field_type(var.fspace)) fields is not supported yet"))
    end
    if isa(var.fspace.coords, H1Field)
      append!(nodal_var_names, names(var))
    elseif isa(var.fspace.coords, L2Field)
      append!(element_var_names, names(var))
    # L2QuadratureField case below
    elseif isa(var.fspace.coords, NamedTuple)
      max_q_points = map(num_quadrature_points, values(var.fspace.ref_fes)) |> maximum
      temp_names = Symbol[]
      for name in names(var)
        for q in 1:max_q_points
          # push!(temp_names, Symbol(String(name) * "_$q"))
          push!(temp_names, "$(name)_$q")
        end
      end
      append!(quadrature_var_names, temp_names)
    else
      @assert false "Unsupported variable type currently $(typeof(var.fspace.coords))"
    end
  end

  # convert symbols to strings and append extra nodal names
  append!(nodal_var_names, extra_nodal_names)
  all_el_var_names = element_var_names
  append!(all_el_var_names, quadrature_var_names)

  # TODO need to add all the quadrature values labelled by block id

  exo = ExodusDatabase(file_name, "rw")

  # TODO setup element and quadrature fields as well
  if length(all_el_var_names) > 0
    write_names(exo, ElementVariable, all_el_var_names)
  end

  if length(nodal_var_names) > 0
    write_names(exo, NodalVariable, nodal_var_names)
  end
  Exodus.write_time(exo, 1, 0.0)
  
  return PostProcessor(
    file_name, exo,
    nodal_var_names, all_el_var_names, String[]
  )
end

function PostProcessor{O}(::Type{<:ExodusMesh}, mesh, output_file) where O <: ExodusDatabase
  copy_mesh(mesh, output_file, ExodusMesh, O)
  exo = O(output_file, "rw")
  # return PostProcessor{O}(output_file, exo, String[], String[], String[])
  return PostProcessor(output_file, exo, String[], String[], String[])
end

Base.close(pp::PostProcessor{O}) where O <: ExodusDatabase = Base.close(pp.field_output_db)

# TODO finish me...
# also start using me in the exodus pp
function add_function!(pp::PostProcessor, u)
  if isa(u.fspace.coords, H1Field)
    append!(pp.nodal_names, names(u))
  # elseif isa(u.fspace.coords, L2Field)
  #   append!(pp.element_names, names(u))
  # below will be deprecated soon
  # elseif isa(u.fspace.coords, NamedTuple)
  #   max_q_points = map(num_quadrature_points, values(u.fspace.ref_fes)) |> maximum
  #   temp_names = Symbol[]
  #   for name in names(var)
  #     for q in 1:max_q_points
  #       # push!(temp_names, Symbol(String(name) * "_$q"))
  #       push!(temp_names, "$(name)_$q")
  #     end
  #   end
  else
    @assert false "Unsupported variable type"
  end
end

function finalize_setup!(pp::PostProcessor{O}) where O <: ExodusDatabase
  if length(pp.nodal_names) > 0
    write_names(pp.field_output_db, NodalVariable, pp.nodal_names)
  end

  if length(pp.element_names) > 0
    write_names(pp.field_output_db, ElementVariable, pp.element_names)
  end
end

"""
    write_field(pp, n, names, field)

Write the components of `field` as the nodal variables `names` at time index `n`.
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
      var_name = "$(field_name)_$n_$q"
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

"""
    write_times(pp, n, t)

Write the time `t` of time index `n`, starting from 1.
"""
function write_times end

function write_times(pp::PostProcessor{O}, time_index::Int, time_val::Float64) where O <: ExodusDatabase
  Exodus.write_time(pp.field_output_db, time_index, time_val)
end
