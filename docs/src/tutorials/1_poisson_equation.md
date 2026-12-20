```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 1: Poisson equation

You will learn how to

- turn a weak form into `residual` and `stiffness` kernels,
- read a mesh made with Gmsh,
- apply Dirichlet boundary conditions, solve, and write the result,
- check a solution against an exact one,
- reuse the same physics on a 3D mesh.

## The problem

Find ``u`` such that

```math
\begin{aligned}
-\Delta u &= f && \text{in } \Omega = (0, 1)^2 \\
u &= 0 && \text{on } \partial\Omega
\end{aligned}
\qquad\text{with}\qquad
f = 2\pi^2\sin(2\pi x)\sin(2\pi y).
```

The exact solution is ``u = \tfrac{1}{4}\sin(2\pi x)\sin(2\pi y)``.

## From the weak form to kernels

Multiply by a test function ``v`` that vanishes on the boundary and integrate by parts:

```math
\int_\Omega \nabla v \cdot \nabla u \,\mathrm{d}\Omega - \int_\Omega v f \,\mathrm{d}\Omega = 0.
```

Inserting ``v = N_a`` gives the residual, and differentiating with respect to the nodal
values ``u_b`` gives the stiffness:

```math
R_a = \int_\Omega \left(\nabla N_a \cdot \nabla u - N_a f\right)\mathrm{d}\Omega,
\qquad
K_{ab} = \frac{\partial R_a}{\partial u_b} = \int_\Omega \nabla N_a \cdot \nabla N_b \,\mathrm{d}\Omega.
```

The package evaluates the integrals with quadrature and calls your kernel once per
quadrature point. A kernel returns the integrand for all nodes of the element, multiplied
by the integration weight `JxW`.

## Defining the physics

A physics is a subtype of `AbstractPhysics{NF, NP, NS}`, with `NF` fields per node, `NP`
material properties and `NS` state variables. Poisson's equation has one field and nothing
else. The function ``f`` is part of the equation, so we store it in the struct.

Values of material properties do *not* belong in the struct. They are passed separately, so that they can differ between
blocks and elements. [Tutorial 2](@ref "Tutorial 2: Advection-diffusion equation") is the first one with properties.

```@example poisson
using FiniteElementContainers
using Gmsh
using LinearAlgebra

struct Poisson{F <: Function} <: AbstractPhysics{1, 0, 0}
    f::F
end
```

The kernels are methods of functions owned by `FiniteElementContainers`, so their names have to
be qualified.

```@example poisson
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
```

Line by line:

- `map_interpolants` maps the shape functions from the reference element to the physical
  one. It provides the position `X_q`, the values `N`, the gradients `∇N_X` (one row per node)
  and the weight `JxW`.
- `interpolate_field_gradients` returns the gradients of all fields as a matrix with one
  row per field. `unpack_field(..., 1)` extracts the first as a vector.
- `∇N_X * ∇u_q` is ``\nabla N_a \cdot \nabla u`` for every node ``a`` at once.

[Physics](@ref) describes all the arguments.

## Reading the mesh

The mesh is described by this Gmsh file, [`square.geo`](../assets/square.geo):

```@example poisson
print(read("square.geo", String)) # hide
```

The physical groups matter most: the physical surface becomes an element block and the
physical curve a side set, with the names given there. With Gmsh loaded, the file is meshed
and read in one step.

```@example poisson
mesh = UnstructuredMesh("square.geo")
```

## Setting up the problem

The function space defines the shape functions and the quadrature rule, and the function
names the unknown.

```@example poisson
V = FunctionSpace(mesh, H1Field, Lagrange)
u = ScalarFunction(V, "u")
```

Boundary condition functions take the position `x` and the time `t`, even for steady problems.

```@example poisson
f(x, t) = 2 * π^2 * sin(2π * x[1]) * sin(2π * x[2])
zero_bc(x, t) = 0.0

physics = Poisson(f)
props = create_properties(physics) # empty, because NP = 0
dbcs = [DirichletBC("u", zero_bc; sideset_name = "boundary")]
nothing # hide
```

The assembler allocates the storage, and the parameters collect everything the kernels need.

```@example poisson
asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)
asm
```

## Solving

```@example poisson
solver = NewtonSolver(DirectLinearSolver(asm))
integrator = QuasiStaticIntegrator(solver)
evolve!(integrator, p)
integrator.failed[]
```

`failed[]` is `false` when the solver converged. The solution is in `p.field`, a matrix with
one row per field and one column per node.

```@example poisson
@assert !integrator.failed[] # hide
X = mesh.nodal_coords
u_exact = [sin(2π * X[1, n]) * sin(2π * X[2, n]) / 4 for n in axes(X, 2)]
error = maximum(abs, p.field[1, :] - u_exact)
@assert error < 3e-3 # hide
error
```

## Writing the result

```@example poisson
pp = PostProcessor(mesh, "poisson.e", u)
write_times(pp, 1, 0.0)
write_field(pp, 1, names(u), p.field)
close(pp)
```

Opened in ParaView, `poisson.e` looks like this:

![Solution on the unit square](assets/poisson_two_dimensional_dirichlet.png)

## The same physics in 3D

Nothing in the kernels depends on the dimension. Here they solve Laplace's equation
on a mug, [`mug.e`](https://github.com/Cthonios/FiniteElementContainers.jl/raw/main/examples/moose-tutorials-clone/ex01/mug.e),
with ``u = 1`` at the bottom and ``u = 0`` at the top. Only the data change.

```@example poisson
mesh = UnstructuredMesh("mug.e")
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")

one_bc(x, t) = 1.0
physics = Poisson(zero_bc)
dbcs = [
    DirichletBC("u", one_bc; sideset_name = "bottom"),
    DirichletBC("u", zero_bc; sideset_name = "top")
]

asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
integrator = QuasiStaticIntegrator(NewtonSolver(IterativeLinearSolver(asm, :cg)))
evolve!(integrator, p)
@assert !integrator.failed[] # hide
@assert all(x -> -1e-8 < x < 1 + 1e-8, p.field) # hide
extrema(p.field)
```

This time we used the conjugate gradient method, which suits larger symmetric problems.

![Solution on the mug](assets/poisson_mug.png)

## Exercises

- Refine the mesh by halving `h` in `square.geo`. The error should drop by about four.
- Solve on a different shape by editing the points in `square.geo`.
- Write an [`energy`](@ref) kernel and assemble the total energy, see [Physics](@ref).
