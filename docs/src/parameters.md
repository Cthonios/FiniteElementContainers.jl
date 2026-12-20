```@meta
CurrentModule = FiniteElementContainers
```

# Parameters

`Parameters` bundles everything an assembly needs: the physics and properties of each
block, boundary and initial conditions, sources, the time stepper, state variables and the solution.
Create it with [`create_parameters`](@ref).

```julia
p = create_parameters(
    mesh, asm, physics, props;
    dirichlet_bcs = dbcs,
    times = TimeStepper(0.0, 1.0, 10)
)
```

Commonly used contents:

| Expression | Content |
|:--|:--|
| `p.field`, `p.field_old` | current and previous solution, fields × nodes |
| `p.coords` | nodal coordinates |
| `p.state_old`, `p.state_new` | state variables |
| `current_time(p)` | current time |

!!! note
    `create_parameters` also updates the assembler with the constrained degrees of freedom. Call it before
    creating a solver. Without `times`, the time and the time step stay zero.

## Several materials

The physics contains the equations and `props` the values of the `NP` material properties. They are separate on purpose: the same physics can
be used with different properties in every block and even in every element.

A single `physics` and a single vector `props` are used for all blocks. To distinguish blocks, pass a `NamedTuple` or a `Dict` with one entry per block.

```@example parameters
using FiniteElementContainers
using Gmsh
using LinearAlgebra

struct Conduction <: AbstractPhysics{1, 1, 0}
end

function FiniteElementContainers.residual(
    physics::Conduction, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    ∇u_q = unpack_field(interpolate_field_gradients(physics, interps, u_el), 1)
    return JxW * props_el[1] * ∇N_X * ∇u_q
end

function FiniteElementContainers.stiffness(
    physics::Conduction, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * props_el[1] * ∇N_X * ∇N_X'
end

mesh = UnstructuredMesh("two_materials.geo")
```

The mesh file is [`two_materials.geo`](assets/two_materials.geo). Heat flows through copper and then steel, which conducts eight times less. The flux is the same in both,
so the gradients have the ratio 1 to 8 and the temperature at the interface is 8/9.

```@example parameters
physics = Conduction()
props = (copper = [400.0], steel = [50.0])

u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
dbcs = [
    DirichletBC("u", (x, t) -> 1.0; sideset_name = "left"),
    DirichletBC("u", (x, t) -> 0.0; sideset_name = "right")
]
asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)
evolve!(QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm))), p)

interface = findfirst(≈(1.0), p.coords[1, :])
@assert p.field[1, interface] ≈ 8 / 9 # hide
p.field[1, interface]
```

The names have to be exactly the names of the blocks, in any order. A missing or additional name raises a
`BlockMismatchError`. The blocks may use different physics types, as long as they have the same
number of fields.

## Properties of elements

Properties can also vary between the elements of a block. Pass a matrix with one row per property and one column per element for that block. Here the conductivity of the
steel is random:

```@example parameters
n_steel = size(mesh.element_conns["steel"], 2)
props = (copper = [400.0], steel = 50.0 .+ 10.0 .* rand(1, n_steel))
p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)
evolve!(QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm))), p)
@assert 400 / 460 - 1e-3 < p.field[1, interface] < 8 / 9 # hide
p.field[1, interface]
```

[Tutorial 5](@ref "Tutorial 5: Solid mechanics") computes the properties from the position of the elements.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Parameters.jl", "TimeSteppers.jl"]
Order = [:module, :type, :function]
```
