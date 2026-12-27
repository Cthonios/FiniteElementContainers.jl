```@meta
CurrentModule = FiniteElementContainers
```

# Boundary conditions

| Type | Condition | Function returns | Applied to |
|:--|:--|:--|:--|
| `DirichletBC` | ``u = g`` | scalar | block, node set or side set |
| `NeumannBC` | adds ``\int v \cdot h`` | `SVector`, one entry per field | side set |
| `RobinBC` | adds ``\int v \cdot h(u)`` | `SVector`, one entry per field | side set |
| `PeriodicBC` | ``u_b = u_a + g`` | scalar | pair of side sets |
| `PointSourceBC` | force on each node | scalar | node set or side set |
| `Source` | ``-\int v \cdot b`` in a block | `SVector`, one entry per field | block |

All of them refer to variables and sets by name, and all functions are called as `func(x, t)` except for
`RobinBC`, which uses `func(x, t, u)`. Pass them to [`create_parameters`](@ref) as vectors.

!!! warning "Signs"
    The residual is *internal minus external* force. `NeumannBC` and `RobinBC` **add**
    their function to the residual, so a traction or an inflow needs a minus sign. `Source` and `PointSourceBC` **subtract** theirs,
    so loads are positive.

!!! note "Vector or scalar"
    `NeumannBC`, `RobinBC` and `Source` return the values of all fields at once. Add one
    per set. Adding one per component applies the load several times.

The examples below solve Laplace's equation on the unit square with a small helper:

```@example bcs
using FiniteElementContainers
using StaticArrays

struct Laplace <: AbstractPhysics{1, 0, 0}
end

function FiniteElementContainers.residual(
    physics::Laplace, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    return JxW * ∇N_X * unpack_field(interpolate_field_gradients(physics, interps, u_el), 1)
end

function FiniteElementContainers.stiffness(
    physics::Laplace, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * ∇N_X * ∇N_X'
end

mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (21, 21))
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")

function solve(; linear_solver = DirectLinearSolver, kwargs...)
    asm = SparseMatrixAssembler(u)
    p = create_parameters(mesh, asm, Laplace(), create_properties(Laplace()); kwargs...)
    integrator = QuasiStaticIntegrator(NewtonSolver(linear_solver(asm)))
    evolve!(integrator, p)
    return p.field
end

# maximum difference to an exact solution at the nodes
function max_error(U, exact)
    X = mesh.nodal_coords
    return maximum(n -> abs(U[1, n] - exact(X[:, n])), axes(X, 2))
end
nothing # hide
```

## Dirichlet

Prescribes the value of one variable. Give exactly one of `nodeset_name`, `sideset_name`
and `block_name`.

```@example bcs
fixed = [
    DirichletBC("u", (x, t) -> 0.0; sideset_name = "left"),
    DirichletBC("u", (x, t) -> 1.0; nodeset_name = "right")
]
U = solve(; dirichlet_bcs = fixed)
@assert max_error(U, x -> x[1]) < 1e-10 # hide
max_error(U, x -> x[1])
```

The first and second time derivatives needed for dynamics are computed by automatic differentiation.

## Neumann

`NeumannBC(variable, func, side_set)` adds ``\int_\Gamma v \cdot h(x, t)\,\mathrm{d}\Gamma`` to the residual. For this problem that means
``-\nabla u \cdot \mathbf{n} = h``. To get ``u = x`` we need ``\nabla u\cdot\mathbf{n} = 1`` on the right, so ``h = -1``.

```@example bcs
left = [DirichletBC("u", (x, t) -> 0.0; sideset_name = "left")]
h(x, t) = SVector{1, Float64}(-1.0)
U = solve(; dirichlet_bcs = left, neumann_bcs = [NeumannBC("u", h, "right")])
@assert max_error(U, x -> x[1]) < 1e-10 # hide
max_error(U, x -> x[1])
```

A side without a boundary condition has ``\nabla u \cdot \mathbf{n} = 0``.

The elements of a side set used by `NeumannBC` or `RobinBC` have to be in a single element block. Split the side set
if they are not.

## Robin

`RobinBC` has the same sign as `NeumannBC`, with a function that also depends on the solution. The condition
``\nabla u\cdot\mathbf{n} + \alpha u = g`` becomes ``h(u) = \alpha u - g``. With
``\alpha = 1`` and ``g = 2`` on the right the solution is again ``u = x``.

```@example bcs
h_robin(x, t, u) = SVector(1.0 * u[1] - 2.0)
U = solve(; dirichlet_bcs = left, robin_bcs = RobinBC[RobinBC("u", h_robin, "right")])
@assert max_error(U, x -> x[1]) < 1e-10 # hide
max_error(U, x -> x[1])
```

- The function is differentiated with respect to `u`. Let the element type follow from `u`: a hard coded
  `SVector{1, Float64}` raises an error.
- The vector has to have the element type `RobinBC`, hence `RobinBC[...]`.

## Sources

`Source(variable, func, block)` adds a body force or heat source ``b``. Here
``-\Delta u = 2`` with ``u = 0`` on the left and right gives ``u = x(1 - x)``.

```@example bcs
sides = [DirichletBC("u", (x, t) -> 0.0; sideset_name = s) for s in ("left", "right")]
b(x, t) = SVector{1, Float64}(2.0)
U = solve(; dirichlet_bcs = sides, sources = Source[Source("u", b, "block_1")])
@assert max_error(U, x -> x[1] * (1 - x[1])) < 1e-10 # hide
max_error(U, x -> x[1] * (1 - x[1]))
```

As for `RobinBC`, the vector has to be typed: `Source[...]`. You can also put the source
in the kernel, as in tutorial 1. A `Source` is more flexible because it does not need to be part of the physics.

## Periodic

`PeriodicBC(variable, direction, func, side_a, side_b)` enforces ``u_b = u_a + g(x, t)``.
`direction` is the coordinate along which the nodes of the two sides are matched, *not* the direction
of periodicity. To tie the bottom to the top, nodes are matched by their ``x`` coordinate.

Here both directions are periodic. The solution is then only defined up to a constant and the matrix is singular. The
conjugate gradient method handles this, and a direct solver does not.

```@example bcs
no_jump(x, t) = 0.0
b_periodic(x, t) = SVector{1, Float64}(8 * π^2 * sin(2π * x[1]) * sin(2π * x[2]))
U = solve(;
    linear_solver = asm -> IterativeLinearSolver(asm, :cg),
    periodic_bcs = [
        PeriodicBC("u", "x", no_jump, "bottom", "top"),
        PeriodicBC("u", "y", no_jump, "left", "right")
    ],
    sources = Source[Source("u", b_periodic, "block_1")]
)
@assert max_error(U, x -> sin(2π * x[1]) * sin(2π * x[2])) < 2e-2 # hide
max_error(U, x -> sin(2π * x[1]) * sin(2π * x[2]))
```

- Both sides need matching nodes.
- A dof cannot be both periodic and constrained by a `DirichletBC`. This also applies to the corners where a periodic side meets
  a Dirichlet side, and raises an `AssertionError` or `ArgumentError`.
- Periodic conditions are not available with `use_condensed = true` or MPI.

## Point sources

`PointSourceBC` applies a concentrated load to *every node* of a set. The total load is the value times the number of nodes.

```@example bcs
load(x, t) = 1 / 21
U = solve(;
    dirichlet_bcs = left,
    point_source_bcs = [PointSourceBC("u", load; nodeset_name = "right")]
)
@assert maximum(U) > 0.9 # hide
extrema(U)
```

## Hdiv fields

The dofs of an `HdivField` are fluxes through the sides of the elements, so boundary values are
integrated over the sides, which are edges in 2D and faces in 3D.

| Type | Value of the function |
|:--|:--|
| `DirichletBC` | scalar, the component of the field along the outward normal. Only side sets. |
| `NeumannBC` | `SVector` with one entry ``h`` per field, adds ``\int (\mathbf{v}\cdot\mathbf{n}) h \, dA`` to the residual |
| `PeriodicBC` | `SVector`, the jump of the field. Only in 2D. |

`RobinBC`, `Source` and `PointSourceBC` raise an `ArgumentError`.

## Hcurl fields

The dofs of an `HcurlField` are circulations along the edges of the elements. Boundary values use the
unit tangent ``\mathbf{t}`` of a side, which points counterclockwise around its element. This is implemented in 2D.

| Type | Value of the function |
|:--|:--|
| `DirichletBC` | scalar, the component of the field along ``\mathbf{t}``. Only side sets. |
| `NeumannBC` | `SVector` with one entry ``h`` per field, adds ``\int (\mathbf{v}\cdot\mathbf{t}) h \, dA`` to the residual |

The other types, including `PeriodicBC`, raise an `ArgumentError`.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["bcs/BoundaryConditions.jl", "bcs/FacetValues.jl", "bcs/DirichletBC.jl", "bcs/NeumannBC.jl", "bcs/RobinBC.jl", "bcs/Source.jl", "bcs/PeriodicBC.jl", "bcs/PointSource.jl"]
Order = [:module, :type, :function]
```
