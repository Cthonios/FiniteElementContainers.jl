"""
$(TYPEDEF)

Supertype of all physics, with `NF` fields per node, `NP` material properties
and `NS` state variables per quadrature point.

A physics implements the kernels its problem needs, usually [`residual`](@ref) and
[`stiffness`](@ref), and, if `NS > 0`, [`create_initial_state`](@ref). The values
of the properties are not part of the physics. They are passed to
[`create_parameters`](@ref) and can differ between blocks and elements.
"""
abstract type AbstractPhysics{NF, NP, NS} end
num_fields(::AbstractPhysics{NF, NP, NS}) where {NF, NP, NS} = NF
"""
$(TYPEDSIGNATURES)
Number of material properties of a physics.
"""
num_properties(::AbstractPhysics{NF, NP, NS}) where {NF, NP, NS} = NP
"""
$(TYPEDSIGNATURES)
Number of state variables of a physics at each quadrature point.
"""
num_states(::AbstractPhysics{NF, NP, NS}) where {NF, NP, NS} = NS

"""
    ByQuadraturePoint()
    ByElement()

The two granularities at which the assemblers call the kernels of a physics:
once per quadrature point (the default) or once per element.
"""
struct ByQuadraturePoint end
struct ByElement end

"""
    assembly_granularity(physics) -> ByQuadraturePoint() | ByElement()

The granularity at which the assemblers call the kernels of `physics`.  It
is a function of the physics type alone, so the assemblers dispatch on it and
no run-time branch remains.  The default is `ByQuadraturePoint()`.

A physics that returns `ByElement()` defines each kernel it uses
(`residual`, `energy`, `stiffness`, `stiffness_action`, `mass`, ... and any
functor passed to an assembler) with the element signature

    kernel(physics, ref_fe, x_el, t, dt, u_el, u_el_old, states, props_el)

or, for actions, with `v_el` after `u_el_old`.  `ref_fe` is the block's
`ReferenceFE`, whose quadrature-point interpolants the kernel reads with
`_cell_interpolants(ref_fe, q)`, and `states::ElementState` gives the old and
new state variables of quadrature point `q` through `state_variables(states, q)`.
The kernel returns the element quantity: the element vector, matrix or
diagonal for the additive assemblies, and a tuple or `SVector` with one entry
per quadrature point for the quadrature-point assemblies (`assemble_scalar!`,
`assemble_quadrature_quantity!`).  This is the path for formulations in which
the quadrature points of an element are coupled, such as a volumetric strain
projected over the element.

The in-place kernels (`residual!`, `stiffness!`, ...) are always called once
per element, so they do not depend on the granularity.
"""
assembly_granularity(::AbstractPhysics) = ByQuadraturePoint()

# physics like methods
function damping end
"""
    energy(physics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el)

Kernel returning the energy at a quadrature point, a scalar already multiplied
by `JxW`. Pass it to [`assemble_scalar!`](@ref).
"""
function energy end
"""
    mass(physics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el)
    mass(assembler)

As a kernel, returns the element mass matrix contribution of a quadrature point.
Called on an assembler, returns the sparse matrix assembled by [`assemble_mass!`](@ref).
"""
function mass end
"""
    mass!(M_el, physics, ref_fe, x_el, t, dt, props_el, states, u_el, u_el_old)

In-place version of [`mass`](@ref), called once per element. The kernel loops over the
quadrature points itself and accumulates with `M_el += ...`. Used by assemblers
created with `use_inplace_methods = true`.
"""
function mass! end
"""
    mass_action(
        physics, interps, x_el, t, dt, u_el, u_el_old, v_el,
        state_old_q, state_new_q, props_el
    )

Kernel returning the product of the element mass matrix and `v_el` without forming
the matrix. Pass it to [`assemble_matrix_free_action!`](@ref).
"""
function mass_action end
"""
    mass_action!(Kv_el, physics, ref_fe, x_el, t, dt, props_el, states, u_el, u_el_old, v_el)

In-place version of [`mass_action`](@ref), called once per element.
"""
function mass_action! end
"""
    residual(physics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el)
    residual(assembler)

As a kernel, returns the element residual contribution of a quadrature point as
an `SVector` of length `NF * NNPE`, ordered node by node and already multiplied by `JxW`.
Called on an assembler, returns the vector assembled by [`assemble_vector!`](@ref).

# Arguments
- `physics`: the physics object, whose type selects the method
- `interps`: reference interpolants, see [`map_interpolants`](@ref)
- `x_el`: nodal coordinates of the element
- `t`, `dt`: current time and time step
- `u_el`, `u_el_old`: element dofs at the current and previous step
- `state_old_q`, `state_new_q`: state variables at the quadrature point
- `props_el`: material properties
"""
function residual end
"""
    residual!(R_el, physics, ref_fe, x_el, t, dt, props_el, states, u_el, u_el_old)

In-place version of [`residual`](@ref), called once per element. The kernel loops over the
quadrature points itself and accumulates with `R_el += ...`. Used by assemblers
created with `use_inplace_methods = true`.
"""
function residual! end
"""
    stiffness(physics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el)
    stiffness(assembler)

As a kernel, returns the derivative of [`residual`](@ref) with respect to `u_el` as an
`SMatrix`. Called on an assembler, returns the sparse matrix assembled by
[`assemble_stiffness!`](@ref).
"""
function stiffness end
"""
    stiffness!(K_el, physics, ref_fe, x_el, t, dt, props_el, states, u_el, u_el_old)

In-place version of [`stiffness`](@ref), called once per element. The kernel loops over the
quadrature points itself and accumulates with `K_el += ...`. Used by assemblers
created with `use_inplace_methods = true`.
"""
function stiffness! end
"""
    stiffness_action(
        physics, interps, x_el, t, dt, u_el, u_el_old, v_el,
        state_old_q, state_new_q, props_el
    )

Kernel returning the product of the element stiffness matrix and `v_el` without forming
the matrix. Pass it to [`assemble_matrix_free_action!`](@ref).
"""
function stiffness_action end
"""
    stiffness_action!(Kv_el, physics, ref_fe, x_el, t, dt, props_el, states, u_el, u_el_old, v_el)

In-place version of [`stiffness_action`](@ref), called once per element.
"""
function stiffness_action! end

# optimization like methods
function gradient end
function hessian end
function value end

# default
function create_function(fspace, physics::AbstractPhysics{NF, NP, NS}) where {NF, NP, NS}
  names = field_names(physics)
  return GeneralFunction(fspace, names)
end

# default
"""
$(TYPEDSIGNATURES)
Initial values of the state variables at a quadrature point. Physics with
`NS > 0` must implement this and return `NS` values.
"""
function create_initial_state(::AbstractPhysics{NF, NP, 0}) where {NF, NP}
  return zeros(0)
end

"""
$(TYPEDSIGNATURES)
Properties of a physics without any (`NP = 0`). Otherwise pass the values to
[`create_parameters`](@ref), or define a method `create_properties(physics, inputs)`
that computes them from other constants.
"""
function create_properties(physics::AbstractPhysics{NF, NP, NS}) where {NF, NP, NS}
  @assert false "You need to implement the create_properties method for physics $(physics) or 
  type $(typeof(physics))!"
end

# default
function create_properties(::AbstractPhysics{NF, 0, NS}) where {NF, NS}
  return zeros(0)
end

# default
function field_names(::AbstractPhysics{NF, NP, NS}) where {NF, NP, NS}
  if NF == 0
    field_names = String[]
  else
    field_names = map(x -> "field_$x", 1:NF)
  end
  return field_names
end

"""
    interpolate_field_values(physics, interps, u_el)

Field values at a quadrature point, an `SVector` with one entry per field.
`interps` has to come from [`map_interpolants`](@ref).
"""
@inline function interpolate_field_values(
  physics::P, interps::M, U_el::SVector{N, T}
) where {P <: AbstractPhysics, M <: MappedH1OrL2Interpolants, N, T}
  U_el = reshape_element_level_field(physics, U_el)
  return U_el * interps.N
end

"""
    interpolate_field_values(physics, interps, u_el)

For Hcurl and Hdiv fields each field is a vector. Returns an `NF × ND` `SMatrix` whose rows
are the values of the fields.
"""
@inline function interpolate_field_values(
  physics::P, interps::M, U_el::SVector{N, T}
) where {P <: AbstractPhysics, M <: Union{MappedHcurlInterpolants, MappedHdivInterpolants}, N, T}
  U_el = reshape_element_level_field(physics, U_el)
  return U_el * interps.N
end

"""
    interpolate_field_curls(physics, interps, u_el)

Scalar curls ``∂u_2/∂X_1 - ∂u_1/∂X_2`` of Hcurl fields at a quadrature point, an `SVector`
with one entry per field.
"""
@inline function interpolate_field_curls(
  physics::P, interps::M, U_el::SVector{N, T}
) where {P <: AbstractPhysics, M <: MappedHcurlInterpolants, N, T}
  U_el = reshape_element_level_field(physics, U_el)
  return U_el * interps.curlN_X
end

"""
    interpolate_field_divergences(physics, interps, u_el)

Divergences of Hdiv fields at a quadrature point, an `SVector` with one entry per field.
"""
@inline function interpolate_field_divergences(
  physics::P, interps::M, U_el::SVector{N, T}
) where {P <: AbstractPhysics, M <: MappedHdivInterpolants, N, T}
  U_el = reshape_element_level_field(physics, U_el)
  return U_el * interps.divN_X
end

"""
    interpolate_field_gradients(physics, interps, u_el)

Field gradients at a quadrature point, an `NF × ND` `SMatrix` whose rows are the
gradients of the fields. See [`unpack_field`](@ref) to extract one of them.
`interps` has to come from [`map_interpolants`](@ref).
"""
@inline function interpolate_field_gradients(
  physics::P, interps::M, U_el::SVector{N, T}
) where {P <: AbstractPhysics, M <: MappedH1OrL2Interpolants, N, T}
  U_el = reshape_element_level_field(physics, U_el)
  return U_el * interps.∇N_X
end

"""
    interpolate_field_values_and_gradients(physics, interps, u_el)

The results of [`interpolate_field_values`](@ref) and
[`interpolate_field_gradients`](@ref) as a tuple.
"""
@inline function interpolate_field_values_and_gradients(
  physics::P, interps::M, U_el::SVector{N, T}
) where {P <: AbstractPhysics, M <: MappedH1OrL2Interpolants, N, T}
  U_el = reshape_element_level_field(physics, U_el)
  return U_el * interps.N, U_el * interps.∇N_X
end

"""
    map_interpolants(interps, x_el)
    map_interpolants(ref_fe, x_el, q)

Map reference element interpolants to the physical element with nodal
coordinates `x_el`. The result has the fields

- `X_q`: coordinates of the quadrature point
- `N`: shape function values, one per node
- `∇N_X`: shape function gradients with respect to `X`, one row per node
- `JxW`: Jacobian determinant times the quadrature weight

For Hdiv fields `N` has the vector valued shape functions as rows, one per dof, and
`divN_X` with their divergences takes the place of `∇N_X`. For Hcurl fields it is `curlN_X`
with their scalar curls.

Use the first form in quadrature point kernels and the second in in-place kernels.
"""
@inline function map_interpolants(
  interps::I, x_el::SVector{NxD, T}
) where {I <: ReferenceFiniteElements.AbstractInterpolants, NxD, T <: Number}
  x_el = reshape_element_level_coordinates(interps, x_el)
  interps = MappedH1OrL2Interpolants(interps, x_el)
  return interps
end

# Hcurl and Hdiv dofs are those of the reference element, the assemblers apply the signs of the element
@inline function map_interpolants(
  interps::StaticHcurlInterpolants, x_el::SVector{NxD, T}
) where {NxD, T <: Number}
  return MappedHcurlInterpolants(interps, reshape_element_level_coordinates(interps, x_el))
end

@inline function map_interpolants(
  interps::StaticHdivInterpolants, x_el::SVector{NxD, T}
) where {NxD, T <: Number}
  return MappedHdivInterpolants(interps, reshape_element_level_coordinates(interps, x_el))
end

# TODO to make bcs a little clenaer
# @inline function map_surface_interpolants(
#   interps::I, x_el::SVector{NxD, T}
# ) where {I <: ReferenceFiniteElements.AbstractInterpolants, NxD, T <: Number}
#   x_el = reshape_element_level_coordinates(interps, x_el)
#   interps = MappedH1OrL2Interpolants(interps, x_el)
#   return interps
# end

# default
function property_names(::AbstractPhysics{NF, NP, NS}) where {NF, NP, NS}
  if NP == 0
    prop_names = String[]
  else
    prop_names = map(x -> "property_$x", 1:NP)
  end
  return prop_names
end

"""
$(TYPEDSIGNATURES)
"""
@inline function reshape_element_level_coordinates(
  interps::I, x_el::SVector{NxD, T}
) where {I <: ReferenceFiniteElements.AbstractInterpolants, NxD, T <: Number}
  ND = dimension(interps)
  N = NxD ÷ ND
  return SMatrix{ND, N, T, NxD}(x_el)
end

"""
$(TYPEDSIGNATURES)
"""
@inline function reshape_element_level_field(
  physics::P, u_el::SVector{NxNDof, T}
) where {P <: AbstractPhysics, NxNDof, T <: Number}
  NDof = num_fields(physics)
  N = NxNDof ÷ NDof
  return SMatrix{NDof, N, T, NxNDof}(u_el)
end

# default
function state_variable_names(::AbstractPhysics{NF, NP, NS}) where {NF, NP, NS}
  if NS == 0
    state_var_names = String[]
  else
    state_var_names = map(x -> "state_variable_$x", 1:NS)
  end
  return state_var_names
end

"""
$(TYPEDSIGNATURES)
Unpacks a single fields values from a SMatrix.
This is useful for extracting specific components
from an interpolated field gradient at a
quadrature point ∇u_q.

Return a SVector
"""
@inline function unpack_field(field::SMatrix{M, N, T, L}, dof::Int) where {M, N, T <: Number, L}
  ids = SVector{N, Int}(1:N)
  return SVector{N, T}(field[dof, ids])
end

"""
$(TYPEDSIGNATURES)
Unpacks a range of fields values from a SMatrix.
This is useful for extracting specific components
from an interpolated field gradient at a
quadrature point ∇u_q.

returns a SMatrix.

Note the Val{D} that is a necessary input. This is
crucial for performance with ```StaticArrays```.
"""
@inline function unpack_field(
  field::SMatrix{M, N, T, L}, dof_start::Int, dof_end::Int,
  ::Val{D}
) where {M, N, T <: Number, L, D}
  @assert D == dof_end - dof_start + 1 "Number of expected dofs wrapped in Val is not equal to dof_end - dof_start"
  ids = SVector{N, Int}(1:N)
  dofs = SVector{D, Int}(dof_start:dof_end)
  return SMatrix{D, N, T, D * N}(field[dofs, ids])
end
