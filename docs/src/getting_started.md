```@meta
CurrentModule = FiniteElementContainers
```

# Getting started

This page solves a complete problem in about 40 lines and then explains how the pieces
fit together. We solve Poisson's equation on the unit square,

```math
-\Delta u = 2\pi^2 \sin(\pi x)\sin(\pi y), \qquad u = 0 \text{ on the boundary},
```

whose exact solution is ``u = \sin(\pi x)\sin(\pi y)``.

## A complete example

```@example quickstart
using FiniteElementContainers
using LinearAlgebra

# 1. The physics: one field, no material properties, no state variables
struct Poisson{F <: Function} <: AbstractPhysics{1, 0, 0}
    f::F
end

function FiniteElementContainers.residual(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; X_q, N, ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    ∇u_q = unpack_field(interpolate_field_gradients(physics, interps, u_el), 1)
    return JxW * (∇N_X * ∇u_q - physics.f(X_q, t) * N)
end

function FiniteElementContainers.stiffness(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * ∇N_X * ∇N_X'
end

# 2. The mesh and the unknown
mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (21, 21))
V = FunctionSpace(mesh, H1Field, Lagrange)
u = ScalarFunction(V, "u")

# 3. The problem data
f(x, t) = 2 * π^2 * sin(π * x[1]) * sin(π * x[2])
zero_bc(x, t) = 0.0

physics = Poisson(f)
dbcs = [
    DirichletBC("u", zero_bc; sideset_name = side)
    for side in ("left", "right", "bottom", "top")
]

# 4. Assemble and solve
asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
evolve!(integrator, p)

# 5. Write the solution for ParaView
pp = PostProcessor(mesh, "poisson.e", u)
write_times(pp, 1, 0.0)
write_field(pp, 1, names(u), p.field)
close(pp)
```

The solution is in `p.field`. Compare it to the exact solution at the nodes:

```@example quickstart
X = mesh.nodal_coords
u_exact = [sin(π * X[1, n]) * sin(π * X[2, n]) for n in axes(X, 2)]
error = maximum(abs, p.field[1, :] - u_exact)
@assert error < 5e-3 # hide
error
```

Open `poisson.e` in [ParaView](https://www.paraview.org) to look at it.

## How the pieces fit together

```text
 mesh ──> FunctionSpace ──> function(s) ──> assembler ──┐
                                                        ├──> parameters ──> solver ──> integrator
 physics, properties, BCs, ICs, sources, times ─────────┘
```

| Object | What it holds | Page |
|:--|:--|:--|
| `StructuredMesh`, `UnstructuredMesh` | Nodes, element blocks, node sets and side sets | [Meshes](@ref) |
| `FunctionSpace` | Shape functions and quadrature rule of each block | [Function spaces](@ref) |
| `ScalarFunction`, `VectorFunction`, ... | The names of the unknowns | [Functions](@ref) |
| Your `AbstractPhysics` | The equations, as kernels | [Physics](@ref) |
| `DirichletBC`, `NeumannBC`, ... | Boundary conditions and sources | [Boundary conditions](@ref) |
| `SparseMatrixAssembler` | Storage for vectors and matrices | [Assemblers](@ref) |
| `Parameters` | Everything the kernels read, and the solution | [Parameters](@ref) |
| Solvers and integrators | The solution procedure | [Solvers and integrators](@ref) |

Create the objects in this order. In particular, `create_parameters` tells the assembler
which degrees of freedom are constrained, so the solver has to be created after it.

## Names connect everything

Blocks, node sets, side sets and variables are all referred to by name, as `String`s.
Printing a mesh or a function shows the names you can use:

```@example quickstart
mesh
```

```@example quickstart
u
```

Next, the [first tutorial](@ref "Tutorial 1: Poisson equation") derives these kernels from the weak form.
