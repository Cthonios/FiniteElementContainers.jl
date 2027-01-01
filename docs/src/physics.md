```@meta
CurrentModule = FiniteElementContainers
```

# Physics

A physics defines the equations to solve through *kernels*, functions that compute the
contribution of one quadrature point. The package does the loops over elements, the assembly and the
parallelism. The [tutorials](@ref "Tutorial 1: Poisson equation") derive several kernels step by step.
This page is the complete description of the interface.

## Defining a physics

```julia
struct MyPhysics <: AbstractPhysics{NF, NP, NS}
end
```

| Parameter | Meaning | If nonzero, implement |
|:--|:--|:--|
| `NF` | fields per node | |
| `NP` | material properties | nothing, pass the values to [`create_parameters`](@ref) |
| `NS` | state variables per quadrature point | `create_initial_state(physics)` |

!!! tip "Keep properties out of the physics"
    Store only what defines the equations in the struct, e.g. a formulation or a source function. Pass the values of material properties as
    `props`, so that they can differ between blocks and elements, see [Parameters](@ref). To convert them from other constants, you can define a
    method `create_properties(physics, inputs)` as in [Tutorial 5](@ref "Tutorial 5: Solid mechanics").

## Kernels

All quadrature point kernels have the same arguments:

```julia
function FiniteElementContainers.residual(
    physics::MyPhysics, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
```

| Argument | Content |
|:--|:--|
| `physics` | your physics object |
| `interps` | shape functions on the reference element, see `map_interpolants` |
| `x_el` | nodal coordinates of the element |
| `t`, `dt` | current time and time step |
| `u_el`, `u_el_old` | nodal values of the element at the current and previous step |
| `state_old_q`, `state_new_q` | state variables at this quadrature point |
| `props_el` | material properties |

You only need to write the kernels that you use:

| Kernel | Returns | Assembled by |
|:--|:--|:--|
| `energy` | scalar | `assemble_scalar!` |
| `residual` | vector of length `NF * NNPE` | `assemble_vector!` |
| `stiffness`, `mass` | square matrix of the same size | `assemble_stiffness!`, `assemble_mass!` |
| `stiffness_action`, `mass_action` | vector, matrix times `v_el` | `assemble_matrix_free_action!` |
| `flux_tangent` | matrix of size `NF * ND`, the derivative of the flux with respect to ``∇u`` | `stiffness` of a [`MatrixFreeAssembler`](@ref "Stored tangents") |
| `lumped_mass` | vector | `assemble_lumped_mass!` |

`NNPE` is the number of nodes per element. The solvers of this package need `residual` and `stiffness`.
The action kernels have one more argument, `v_el`, after `u_el_old`.

!!! note "Rules for kernels"
    - Qualify the name: `function FiniteElementContainers.residual(...)`. Without the
      prefix you define an unrelated function and get a `MethodError` during assembly.
    - Multiply the result by `JxW`.
    - Return static arrays and do not allocate.
    - Mark kernels `@inline` if you want to run them on a GPU.

## Ordering of degrees of freedom

Element vectors are ordered node by node. With fields ``u`` and ``v`` the order is
``(u_1, v_1, u_2, v_2, \dots)``. A matrix with one row per field and one column per node
has this order when flattened with `[:]`, for example

```julia
R = vcat(R_u', R_v')
return JxW * R[:]
```

## Helpers

- `map_interpolants(interps, x_el)` returns `X_q`, `N`, `∇N_X` and `JxW`. `∇N_X` has one
  row per node and one column per dimension.
- `interpolate_field_values(physics, interps, u_el)` returns a vector with one entry per field.
- `interpolate_field_gradients(physics, interps, u_el)` returns a matrix with one row per field.
- `unpack_field(∇u_q, i)` returns row `i` as a vector, and `unpack_field(∇u_q, i, j, Val(j - i + 1))`
  returns rows `i` to `j` as a matrix.

`map_interpolants` and the `interpolate_field_*` methods without `physics` are part of
ReferenceFiniteElements and work with any arrays.

For mechanics, see [Formulations](@ref).

## An example with everything

This scalar conduction problem has a conductivity (`NP = 1`) and remembers the largest
gradient that each point has seen (`NS = 1`). It derives the residual and the stiffness from the
energy with ForwardDiff.

```@example physics
using FiniteElementContainers
using ForwardDiff
using LinearAlgebra

struct Conduction <: AbstractPhysics{1, 1, 1}
end

FiniteElementContainers.create_initial_state(::Conduction) = [0.0]

@inline function FiniteElementContainers.energy(
    physics::Conduction, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps = map_interpolants(interps, x_el)
    ∇u_q = interpolate_field_gradients(physics, interps, u_el)
    return interps.JxW * props_el[1] * dot(∇u_q, ∇u_q) / 2
end

@inline function FiniteElementContainers.residual(
    physics::Conduction, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    ∇u_q = interpolate_field_gradients(physics, map_interpolants(interps, x_el), u_el)
    state_new_q[1] = max(state_old_q[1], norm(∇u_q))
    return ForwardDiff.gradient(
        z -> energy(
            physics, interps, x_el, t, dt,
            z, u_el_old, state_old_q, state_new_q, props_el
        ), u_el
    )
end

@inline function FiniteElementContainers.stiffness(
    physics::Conduction, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    return ForwardDiff.hessian(
        z -> energy(
            physics, interps, x_el, t, dt,
            z, u_el_old, state_old_q, state_new_q, props_el
        ), u_el
    )
end

mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (5, 5))
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
physics = Conduction()
props = [3.0] # conductivity
dbcs = [
    DirichletBC("u", (x, t) -> 0.0; sideset_name = "left"),
    DirichletBC("u", (x, t) -> t; sideset_name = "right")
]
asm = SparseMatrixAssembler(u)
p = create_parameters(
    mesh, asm, physics, props;
    dirichlet_bcs = dbcs, times = TimeStepper(0.0, 2.0, 2)
)
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
for n in 1:2
    evolve!(integrator, p)
    p.state_old.data .= p.state_new.data
end
@assert all(≈(2.0), p.state_old.data) # hide
extrema(p.state_old.data)
```

!!! warning "State variables"
    `evolve!` does not copy the new state to the old state. Do it after each converged
    step, as in the loop above. Never write to `state_old_q` in a kernel.

The total energy of ``u = 2x`` is ``3 \cdot 2^2/2 = 6``:

```@example physics
assemble_scalar!(asm, energy, integrator.solution, p)
total = sum(asm.scalar_quadrature_storage.data)
@assert total ≈ 6 # hide
total
```

## In-place kernels

In-place kernels add to the global arrays directly and never form a static array of the size of the element.
[Tutorial 6](@ref "Tutorial 6: In-place kernels") explains them step by step and compares their speed.
The in-place kernels `residual!`, `stiffness!`, `mass!`, `stiffness_action!` and `mass_action!` are called once per *element*
and loop over the quadrature points themselves. Their argument order is different:

```@example physics
using ReferenceFiniteElements: num_cell_quadrature_points

struct Laplace <: AbstractPhysics{1, 0, 0}
end

@inline function FiniteElementContainers.residual!(
    R_el, physics::Laplace, ref_fe, x_el, t, dt,
    props_el, states, u_el, u_el_old
)
    for q in 1:num_cell_quadrature_points(ref_fe)
        interps = map_interpolants(ref_fe, x_el, q)
        ∇u_q = unpack_field(interpolate_field_gradients(physics, interps, u_el), 1)
        R_el += interps.JxW * (interps.∇N_X * ∇u_q)
    end
    return nothing
end

@inline function FiniteElementContainers.stiffness!(
    K_el, physics::Laplace, ref_fe, x_el, t, dt,
    props_el, states, u_el, u_el_old
)
    for q in 1:num_cell_quadrature_points(ref_fe)
        (; ∇N_X, JxW) = map_interpolants(ref_fe, x_el, q)
        K_el += JxW * ∇N_X * ∇N_X'
    end
    return nothing
end

physics = Laplace()
asm = SparseMatrixAssembler(u; use_inplace_methods = true)
p = create_parameters(
    mesh, asm, physics, create_properties(physics);
    dirichlet_bcs = dbcs, times = TimeStepper(0.0, 1.0, 1)
)
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
evolve!(integrator, p)
@assert p.field[1, :] ≈ mesh.nodal_coords[1, :] # hide
p.field[1, :] ≈ mesh.nodal_coords[1, :] # the solution is u = x
```

`R_el` is a view of the global vector. `R_el += ...` adds to it in place, and is the only way it should be used.
In these kernels, get the state variables of quadrature point `q` with
`state_old_q, state_new_q = FiniteElementContainers.state_variables(states, q)`.

## Element level kernels

If the quadrature points of an element are coupled, for example by a projected volumetric strain, define
`assembly_granularity(::MyPhysics) = ByElement()`. See [`assembly_granularity`](@ref) for the kernel signature.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["src/Physics.jl"]
Order = [:module, :type, :function]
```
