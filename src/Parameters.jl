struct BlockMismatchError <: AbstractFECError
  msg::String
end
_block_mismatch_error(msg::String) = throw(BlockMismatchError(msg))

function _check_block_keys(given, expected, what)
  extra  = filter(x -> !(x in expected), collect(given))
  absent = filter(x -> !(x in given), collect(expected))
  if !isempty(extra) || !isempty(absent)
    msg = "$what must have exactly one entry per element block.\n" *
          "  element blocks : $(join(expected, ", "))\n" *
          "  $what entries : $(join(given, ", "))"
    isempty(extra)  || (msg *= "\n  not element blocks   : $(join(extra, ", "))")
    isempty(absent) || (msg *= "\n  blocks with no entry : $(join(absent, ", "))")
    _block_mismatch_error(msg)
  end
  return nothing
end

"""
Align a user-supplied `physics`/`properties` argument with the element blocks of
`fspace`, returning a `NamedTuple` keyed by block name and ordered by block
index, so that entry `b` always belongs to block `b`.

Everything downstream -- `_setup_state_variables`, `foreach_block`, the
assembly kernels -- pairs entry `b` with block `b` positionally. A `NamedTuple`
supplied in a different order than the mesh's blocks would therefore hand each
block another block's material without any error, so it is permuted here, and
its keys are required to be exactly the block names.
"""
function _align_blocks(fspace, x::NamedTuple, what)
  names = tuple(Symbol.(block_names(fspace))...)
  _check_block_keys(keys(x), names, what)
  return NamedTuple{names}(map(name -> getfield(x, name), names))
end

# A bare `Tuple` carries no block names, so there is no way to tell whether it
# is in block order or not. Rejecting is the only safe reading.
function _align_blocks(fspace, x::Tuple, what)
  _block_mismatch_error(
    "$what was given as an unnamed Tuple, which cannot be matched to element " *
    "blocks. Supply a NamedTuple keyed by block name " *
    "($(join(block_names(fspace), ", "))), or a single value to share across " *
    "all blocks."
  )
end

function _align_blocks(fspace, x::Dict{String, T}, what) where T
  b_names = block_names(fspace)
  _check_block_keys(keys(x), b_names, what)
  out = T[]
  for block in b_names
    push!(out, x[block])
  end
  return out
end

# a single physics/properties object shared by every block
function _align_blocks(fspace, x, what)
  names = tuple(Symbol.(block_names(fspace))...)
  return NamedTuple{names}(ntuple(_ -> x, length(names)))
end

# a single properties object shared by every block
# needs to be constant props, can't be element level
# unless we have one block, but let's not specialize that muc
# Any AbstractVector of numbers, so an SVector works here too.
function _setup_properties(fspace, props::AbstractVector{<:Number})
  return PropertyField(map(_ -> props, block_names(fspace)))
end

function _setup_properties(fspace, props::Vector{<:AbstractVector{T}}) where T <: Number
  return PropertyField(props)
end

# namedtuple case that should become deprecated soon
function _setup_properties(fspace, props::NamedTuple)
  names = tuple(Symbol.(block_names(fspace))...)
  _check_block_keys(keys(props), names, "properties")
  return PropertyField([map(x -> getfield(props, x), names)...])
end

function _setup_properties(fspace, props::Dict{String})
  names = block_names(fspace)
  _check_block_keys(keys(props), names, "properties")
  return PropertyField([map(x -> props[x], names)...])
end

# juliac-safe, concretely typed per block properties
function _setup_properties(fspace, props::Dict{String, <:AbstractVector{<:Number}})
  return _setup_properties(fspace, _align_blocks(fspace, props, "properties"))
end

function _setup_state_variables(fspace, physics)
  state_old = Array{Float64, 3}[]
  state_new = Array{Float64, 3}[]
  for (b, val) in enumerate(values(physics))
    # create state variables for this block physics
    NS = num_states(val)
    NQ, NE = block_quadrature_size(fspace, b)

    state_old_temp = zeros(NS, NQ, NE)
    state_new_temp = zeros(NS, NQ, NE)
    for e in 1:NE
      for q in 1:NQ
        state_old_temp[:, q, e] = create_initial_state(val)
        state_new_temp[:, q, e] = create_initial_state(val)
      end
    end
    push!(state_old, state_old_temp)
    push!(state_new, state_new_temp)
  end
  state_old = StateVariableField(state_old)
  state_new = StateVariableField(state_new)
  return state_old, state_new
end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
"""
abstract type AbstractParameters end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
"""
struct Parameters{
  D,        # dimension
  IT        <: Integer,
  RT        <: Number,
  IV        <: AbstractVector{IT},
  RV        <: AbstractVector{RT},
  RM1       <: AbstractMatrix,
  RM2       <: AbstractMatrix,
  RM3       <: AbstractMatrix,
  RM4       <: AbstractMatrix,
  ICFuncs   <: AbstractVector,
  DBCFuncs  <: AbstractVector,
  NBCFuncs  <: AbstractVector,
  PBCFuncs  <: AbstractVector,
  PSRCFuncs <: AbstractVector,
  RBCFuncs  <: AbstractVector,
  SRCFuncs  <: AbstractVector,
  Phys,
  Field     <: AbstractField 
} <: AbstractParameters
  ics::InitialConditions{ICFuncs, IV, RV}
  dirichlet_bcs::DirichletBCs{DBCFuncs, IV, RV}
  neumann_bcs::NeumannBCs{NBCFuncs, IT, IV, RM1}
  periodic_bcs::PeriodicBCs{PBCFuncs, IV, RV}
  point_source_bcs::PointSourceBCs{PSRCFuncs, IV, RV}
  robin_bcs::RobinBCs{RBCFuncs, IT, IV, RM2, RM3}
  sources::Sources{SRCFuncs, RM4}
  times::TimeStepper{RT}
  physics::Phys
  properties::PropertyField{IT, RT, IV, RV}
  state_old::StateVariableField{IT, RT, IV, RV}
  state_new::StateVariableField{IT, RT, IV, RV}
  coords::H1Field{RT, RV, D}
  field::Field
  field_old::Field
  # scratch fields
  hvp_scratch_field::Field
end
  
function Parameters(
  mesh, assembler,
  physics, properties,
  ics,
  dbcs, nbcs, pbcs, point_source_bcs, rbcs,
  sources,
  times
)
  dof = assembler.dof
  fspace = function_space(dof)
  coords = coordinates(fspace)

  ics = InitialConditions(mesh, dof, ics)
  dbcs = DirichletBCs(mesh, dof, dbcs)
  nbcs = NeumannBCs(mesh, dof, nbcs)
  pbcs = PeriodicBCs(mesh, dof, pbcs)
  point_source_bcs = PointSourceBCs(mesh, dof, point_source_bcs)
  rbcs = RobinBCs(mesh, dof, rbcs)
  sources = Sources(mesh, dof, sources)

  if times === nothing
    times = TimeStepper(0., 0., 1)
  end

  # for mixed spaces we'll need to do this more carefully
  physics = _align_blocks(fspace, physics, "physics")
  properties = _setup_properties(fspace, properties)

  # setup state variables
  state_old, state_new = _setup_state_variables(fspace, physics)

  # scratch
  field = create_field(dof)
  field_old = create_field(dof)
  hvp_scratch_field = create_field(dof)

  # update assembler, where should this really live?
  update_dofs!(assembler, dbcs, pbcs)

  return Parameters(
    ics, dbcs, nbcs, pbcs, point_source_bcs, rbcs, sources, times,
    physics, properties,
    state_old, state_new,
    coords, field, field_old, hvp_scratch_field
  )
end

function Base.show(io::IO, parameters::Parameters)
  println(io, "Parameters:")
  println(io, "Initial Conditions:")
  println(io, parameters.ics)
  println(io, "Dirichlet Boundary Conditions:")
  println(io, parameters.dirichlet_bcs)
  println(io, "Neumann Boundary Conditions:")
  println(io, parameters.neumann_bcs)
  println(io, "Periodic Boundary Conditions:")
  println(io, parameters.periodic_bcs)
  println(io, "Point Source Boundary Conditions:")
  println(io, parameters.point_source_bcs)
  println(io, "Robin Boundary Conditions:")
  println(io, parameters.robin_bcs)
  println(io, "Sources:")
  println(io, parameters.sources)
  println(io, parameters.times)
  println(io, "Physics:")
  for (physics, props) in zip(parameters.physics, parameters.properties)
    println(io, physics)
    println(io, "Props = $props")
  end
  println("Number of active state variables = $(length(get_data(parameters.state_old)))")
end

function KA.get_backend(p::Parameters)
  return KA.get_backend(p.field)
end

"""
    create_parameters(mesh, assembler, physics, props; kwargs...)

Collect everything needed to evaluate a problem. This also marks the dofs
constrained by `dirichlet_bcs` and `periodic_bcs` in `assembler`, so create
solvers afterwards.

`physics` and `props` are either one object shared by all element blocks or a
`NamedTuple` or `Dict` keyed by block name. The properties of a block are a vector,
or a matrix with one column per element.

# Keywords
- `ics`: vector of [`InitialCondition`](@ref), applied by `initialize!`
- `dirichlet_bcs`: vector of [`DirichletBC`](@ref)
- `neumann_bcs`: vector of [`NeumannBC`](@ref)
- `periodic_bcs`: vector of [`PeriodicBC`](@ref)
- `point_source_bcs`: vector of [`PointSourceBC`](@ref)
- `robin_bcs`: vector of [`RobinBC`](@ref)
- `sources`: vector of [`Source`](@ref)
- `times`: a [`TimeStepper`](@ref). Without one the time stays at zero.
"""
function create_parameters(
  mesh, assembler, physics, props;
  ics                  = InitialCondition[],
  dirichlet_bcs        = DirichletBC[],
  neumann_bcs          = NeumannBC[],
  periodic_bcs         = PeriodicBC[],
  point_source_bcs     = PointSourceBC[],
  robin_bcs            = RobinBC[],
  sources              = Source[],
  times                = nothing
)
  return Parameters(
    mesh, assembler, physics, props, ics, 
    dirichlet_bcs, neumann_bcs, periodic_bcs, point_source_bcs,
    robin_bcs, sources, times
  )
end

"""
$(TYPEDSIGNATURES)
"""
function coordinates(p::AbstractParameters)
  return p.coords
end

"""
$(TYPEDSIGNATURES)
"""
function current_time(p::AbstractParameters)
  return current_time(p.times)
end

"""
$(TYPEDSIGNATURES)
"""
function dirichlet_dofs(p::AbstractParameters)
  return dirichlet_dofs(p.dirichlet_bcs)
end

"""
$(TYPEDSIGNATURES)
"""
function periodic_dofs(p::AbstractParameters)
  return periodic_dofs(p.periodic_dofs)
end

"""
$(TYPEDSIGNATURES)
"""
function point_source_dofs(p::AbstractParameters)
  return point_source_dofs(p.periodic_dofs)
end

"""
$(TYPEDSIGNATURES)
"""
function initialize!(p::AbstractParameters)
  update_ic_values!(p.ics, coordinates(p))
  update_field_ics!(p.field, p.ics)
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
function time_step(p::AbstractParameters)
  return time_step(p.times)
end

"""
$(TYPEDSIGNATURES)
This method is used to update the stored bc values.
This should be called at the beginning of any load step

This method only handles updating bc values
for Dirichlet and Neumann BCs

Robin BC updates are handled in robin assembly method
"""
function update_bc_values!(p::AbstractParameters, assembler)
  X = coordinates(p)
  t = current_time(p)
  update_bc_values!(p.dirichlet_bcs, X, t)
  update_bc_values!(p.neumann_bcs, assembler, X, t)
  update_bc_values!(p.periodic_bcs, X, t)
  update_bc_values!(p.point_source_bcs, X, t)
  # update_bc_values!(p.robin_bcs, assembler, X, t, p.field)
  update_source_values!(p.sources, assembler, X, t)

  # TODO how to handle Robin BCs?
  # currently assembly methods handle updating the field
  # in parameters with the current unknown dofs
  # we need field here to reflect that for the robin bcs
  # to be correct...

  # order of operations goes
  return nothing
end

"""
$(TYPEDSIGNATURES)
this doesn't appear to be used.
"""
function update_dofs!(asm::AbstractAssembler, p::Parameters)
  update_dofs!(asm, p.dirichlet_bcs, p.periodic_bcs)
  return nothing
end

function _update_field!(p::AbstractParameters)
  set_data!(p.field_old, get_data(p.field))
  return nothing
end

function _update_for_assembly!(p::AbstractParameters, dof::DofManager, Uu)
  update_field_dirichlet_bcs!(p.field, p.dirichlet_bcs)
  update_field_unknowns!(p.field, dof, Uu)
  # below needs to occur after update_field_unknowns!
  update_field_periodic_bcs!(p.field, p.periodic_bcs)

  # # Robin BC values need to be updated here to be correct
  # update_bc_values!(p.robin_bcs, p.coords, current_time(p), p.field)
  return nothing
end

function _update_for_assembly!(p::AbstractParameters, dof::DofManager, Uu, Vu)
  update_field_dirichlet_bcs!(p.field, p.dirichlet_bcs)
  update_field_unknowns!(p.field, dof, Uu)
  update_field_unknowns!(p.hvp_scratch_field, dof, Vu)
  # below needs to occur after update_field_unknowns!
  update_field_periodic_bcs!(p.field, p.periodic_bcs)
  _update_periodic_action_dofs!(p.hvp_scratch_field, dof)

  # # Robin BC values need to be updated here to be correct
  # update_bc_values!(p.robin_bcs, p.coords, current_time(p), p.field)
  return nothing
end

# A variation is the same on both sides, also if the field has a jump
function _update_periodic_action_dofs!(V, dof::DofManager)
  side_as, side_bs = dof.periodic_side_a_dofs, dof.periodic_side_b_dofs
  V_k = _kernel_field(V)
  fec_foreach(side_bs) do n
    V_k[side_bs[n]] = V_k[side_as[n]]
  end
  return nothing
end

# Full-DOF flavor: caller is responsible for assembling the merged
# vectors U_full = [Uu; U_BC] and v_full = [v_free; v_BC] themselves.
# Unlike the free-DOF flavors above, we do NOT call
# update_field_dirichlet_bcs! — overwriting BC slots would silently
# erase the BC contribution the caller intentionally placed in U_full.
function _update_for_assembly_full!(
  p::AbstractParameters,
  U_full::AbstractVector{<:Number},
  v_full::AbstractVector{<:Number}
)
  @assert length(U_full) == length(get_data(p.field))
  @assert length(v_full) == length(get_data(p.hvp_scratch_field))
  copyto!(get_data(p.field), U_full)
  copyto!(get_data(p.hvp_scratch_field), v_full)
  return nothing
end

"""
$(TYPEDSIGNATURES)
"""
function update_time!(p::AbstractParameters)
  p.times.time_current = current_time(p.times) + time_step(p.times)
  return nothing
end

#######################################################################
# Block assemblers
#######################################################################
"""
$(TYPEDEF)
$(TYPEDFIELDS)
Parameters of a mixed problem, created by `create_parameters` for a `BlockSparseMatrixAssembler`.

`field_parameters` has the [`Parameters`](@ref) of each field with its boundary conditions. The
time, physics, properties and state variables are those of the first field, and `coords`, `field`,
`field_old` and `hvp_scratch_field` are tuples over the fields.
"""
struct BlockParameters{
  P <: Tuple{Parameters, Vararg{Parameters}}, T, Phys, Props, State, X, U, PSRC
} <: AbstractParameters
  field_parameters::P
  point_source_bcs::PSRC
  times::T
  physics::Phys
  properties::Props
  state_old::State
  state_new::State
  coords::X
  field::U
  field_old::U
  hvp_scratch_field::U
end

function BlockParameters(ps::Tuple{Parameters, Vararg{Parameters}})
  p = first(ps)
  return BlockParameters(
    ps, map(x -> x.point_source_bcs, ps),
    p.times, p.physics, p.properties, p.state_old, p.state_new,
    map(x -> x.coords, ps), map(x -> x.field, ps),
    map(x -> x.field_old, ps), map(x -> x.hvp_scratch_field, ps)
  )
end

KA.get_backend(p::BlockParameters) = KA.get_backend(first(p.field_parameters))

function Base.show(io::IO, p::BlockParameters)
  println(io, "BlockParameters:")
  foreach(x -> println(io, x), p.field_parameters)
end

# the entries of bcs on the variables of each field
function _split_by_field(vars::Tuple, bcs)
  for bc in bcs
    n = count(var -> _find_var_index(var, bc.var_name) !== nothing, vars)
    n == 0 && _var_not_found_err()
    n == 1 || _incompatible_block_fields("Several fields have a variable named $(bc.var_name).")
  end
  return map(var -> filter(bc -> _find_var_index(var, bc.var_name) !== nothing, bcs), vars)
end

"""
    create_parameters(meshes, assembler::BlockSparseMatrixAssembler, physics, props; kwargs...)

`meshes` is a tuple with the mesh of each field, or a single mesh if they share it. The keywords
are those of a single field. Each boundary condition, initial condition and source is applied to
the field that has a variable with its name.
"""
function create_parameters(
  meshes::Tuple, assembler::BlockSparseMatrixAssembler, physics, props;
  times = nothing, kwargs...
)
  dofs = assembler.dof
  length(meshes) == length(dofs) ||
    _incompatible_block_fields("Got $(length(meshes)) meshes for $(length(dofs)) fields.")
  field_times = something(times, TimeStepper(0., 0., 1))
  vars = map(dof -> dof.var, dofs)
  split_kwargs = map(bcs -> _split_by_field(vars, bcs), values(kwargs))
  field_kwargs = ntuple(i -> map(bcs -> bcs[i], split_kwargs), Val(length(dofs)))
  field_parameters = map(meshes, assembler.field_assemblers, field_kwargs) do mesh, field_assembler, bcs
    create_parameters(mesh, field_assembler, physics, props; times = field_times, bcs...)
  end
  _update_system!(assembler)
  return BlockParameters(field_parameters)
end

function create_parameters(mesh, assembler::BlockSparseMatrixAssembler, physics, props; kwargs...)
  return create_parameters(map(_ -> mesh, assembler.dof), assembler, physics, props; kwargs...)
end

function initialize!(p::BlockParameters)
  _foreach_field(initialize!, p.field_parameters)
  return nothing
end

function update_bc_values!(p::BlockParameters, assembler::BlockSparseMatrixAssembler)
  _foreach_field(update_bc_values!, p.field_parameters, assembler.field_assemblers)
  return nothing
end

function update_dofs!(asm::BlockSparseMatrixAssembler, p::BlockParameters)
  update_dofs!(
    asm, map(x -> x.dirichlet_bcs, p.field_parameters), map(x -> x.periodic_bcs, p.field_parameters)
  )
  return nothing
end

function _update_field!(p::BlockParameters)
  _foreach_field(_update_field!, p.field_parameters)
  return nothing
end

function _update_for_assembly!(p::BlockParameters, dofs::DofManagers, Uu)
  _foreach_field(_update_for_assembly!, p.field_parameters, dofs, _field_views(Uu, dofs))
  return nothing
end

function _update_for_assembly!(p::BlockParameters, dofs::DofManagers, Uu, Vu)
  _foreach_field(_update_for_assembly!, p.field_parameters, dofs, _field_views(Uu, dofs), _field_views(Vu, dofs))
  return nothing
end
