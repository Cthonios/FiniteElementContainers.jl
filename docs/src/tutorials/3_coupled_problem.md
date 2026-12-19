```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 3: Coupled problem

You will learn how to

- solve for several fields at once,
- order the entries of a multi-field residual,
- get the stiffness of a nonlinear problem by automatic differentiation.

This is the same problem as [example 3](https://mooseframework.inl.gov/examples/ex03_coupling.html)
of MOOSE.

## The problem

Find ``u`` and ``v`` such that

```math
\begin{aligned}
-\Delta u + \nabla v \cdot \nabla u &= 0 \\
-\Delta v &= 0
\end{aligned}
```

with ``u = 2``, ``v = 1`` at the bottom of the mug and ``u = v = 0`` at the top. The product
``\nabla v\cdot\nabla u`` makes the problem nonlinear. The residuals are

```math
R^u_a = \int_\Omega \left(\nabla N_a\cdot\nabla u + N_a \nabla v\cdot\nabla u\right)\mathrm{d}\Omega,
\qquad
R^v_a = \int_\Omega \nabla N_a\cdot\nabla v \,\mathrm{d}\Omega.
```

## Defining the physics

With two fields per node, the element vector is ordered node by node:
``(R^u_1, R^v_1, R^u_2, R^v_2, \dots)``. The easiest way to get this order is to build a matrix
with one *row* per field and one *column* per node and to flatten it with `[:]`, since Julia
arrays are column major.

```@example coupled
using FiniteElementContainers
using ForwardDiff
using LinearAlgebra

struct Coupled <: AbstractPhysics{2, 0, 0}
end

function FiniteElementContainers.residual(
    physics::Coupled, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; N, ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    ∇U_q = interpolate_field_gradients(physics, interps, u_el)
    ∇u_q = unpack_field(∇U_q, 1)
    ∇v_q = unpack_field(∇U_q, 2)

    R_u = ∇N_X * ∇u_q + dot(∇v_q, ∇u_q) * N
    R_v = ∇N_X * ∇v_q
    return JxW * vcat(R_u', R_v')[:]
end
```

Instead of deriving the stiffness by hand, differentiate the residual with respect to `u_el`.
The arrays have static sizes, so this is efficient.

```@example coupled
function FiniteElementContainers.stiffness(
    physics::Coupled, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    return ForwardDiff.jacobian(
        z -> residual(
            physics, interps, x_el, t, dt,
            z, u_el_old, state_old_q, state_new_q, props_el
        ),
        u_el
    )
end
```

## Solving

`GeneralFunction` combines functions on the same function space. Its names are the names of
the parts, which the boundary conditions refer to.

```@example coupled
mesh = UnstructuredMesh("mug.e")
V = FunctionSpace(mesh, H1Field, Lagrange)
u = GeneralFunction(ScalarFunction(V, "u"), ScalarFunction(V, "v"))
```

```@example coupled
zero_bc(x, t) = 0.0
one_bc(x, t) = 1.0
two_bc(x, t) = 2.0
dbcs = [
    DirichletBC("u", two_bc; sideset_name = "bottom"),
    DirichletBC("u", zero_bc; sideset_name = "top"),
    DirichletBC("v", one_bc; sideset_name = "bottom"),
    DirichletBC("v", zero_bc; sideset_name = "top")
]

physics = Coupled()
asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)

integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
evolve!(integrator, p)
@assert !integrator.failed[] # hide
integrator.failed[]
```

Row 1 of the solution is ``u`` and row 2 is ``v``.

```@example coupled
@assert maximum(p.field[1, :]) ≈ 2 && maximum(p.field[2, :]) ≈ 1 # hide
extrema(p.field[1, :]), extrema(p.field[2, :])
```

```@example coupled
pp = PostProcessor(mesh, "coupled.e", u)
write_times(pp, 1, 0.0)
write_field(pp, 1, names(u), p.field)
close(pp)
```

| ``u`` | ``v`` |
|:--:|:--:|
| ![u](assets/coupled_problem_u.png) | ![v](assets/coupled_problem_v.png) |

## Exercises

- Derive the four blocks of the stiffness by hand and compare with ForwardDiff.
- Make the second equation depend on ``u``, e.g. ``-\Delta v = u``.
