```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 4: Transient problem

You will learn how to

- discretize a time derivative in a kernel,
- step through time and write every step,
- start from a nonzero initial condition.

This is the same problem as [example 6](https://mooseframework.inl.gov/examples/ex06_transient.html)
of MOOSE.

## The problem

```math
c\,\frac{\partial u}{\partial t} - \Delta u = 0, \qquad c = 20,
```

on a cylinder, with ``u = 0`` at the bottom, ``u = 1`` at the top and ``u = 0`` initially.

The backward Euler method replaces the time derivative by a difference quotient and evaluates
everything else at the new time:

```math
R_a = \int_\Omega \left(N_a\, c\,\frac{u - u_\text{old}}{\Delta t} + \nabla N_a \cdot \nabla u\right)\mathrm{d}\Omega,
\qquad
K_{ab} = \int_\Omega \left(\frac{c}{\Delta t} N_a N_b + \nabla N_a\cdot\nabla N_b\right)\mathrm{d}\Omega.
```

## Defining the physics

The kernels receive the time step `dt` and the element values `u_el_old` of the previous step.
The coefficient ``c`` is a material property (`NP = 1`), which arrives in `props_el`.

```@example transient
using FiniteElementContainers
using LinearAlgebra

struct TransientDiffusion <: AbstractPhysics{1, 1, 0}
end

function FiniteElementContainers.residual(
    physics::TransientDiffusion, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; N, ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    u_q, ∇u_q = interpolate_field_values_and_gradients(physics, interps, u_el)
    u_q_old = interpolate_field_values(physics, interps, u_el_old)
    dudt = (u_q[1] - u_q_old[1]) / dt
    return JxW * (props_el[1] * dudt * N + ∇N_X * unpack_field(∇u_q, 1))
end

function FiniteElementContainers.stiffness(
    physics::TransientDiffusion, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; N, ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * (props_el[1] / dt * N * N' + ∇N_X * ∇N_X')
end
```

## Stepping through time

`TimeStepper(t_start, t_end, n_steps)` defines the time steps. It is passed to
`create_parameters`. The mesh is
[`cyl-tet.e`](https://github.com/Cthonios/FiniteElementContainers.jl/raw/main/examples/moose-tutorials-clone/ex06/cyl-tet.e).

```@example transient
mesh = UnstructuredMesh("cyl-tet.e")
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")

zero_bc(x, t) = 0.0
one_bc(x, t) = 1.0
dbcs = [
    DirichletBC("u", zero_bc; sideset_name = "bottom"),
    DirichletBC("u", one_bc; sideset_name = "top")
]

n_steps = 75
times = TimeStepper(0.0, 75.0, n_steps)

physics = TransientDiffusion()
props = [20.0] # c
asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs, times = times)
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
nothing # hide
```

Each call to `evolve!` advances the time by one step, solves, and keeps the solution as the old
solution of the next step. It does not stop at the end time by itself.

```@example transient
pp = PostProcessor(mesh, "transient.e", u)
for n in 1:n_steps
    evolve!(integrator, p)
    integrator.failed[] && error("Step $n did not converge")
    write_times(pp, n, current_time(p))
    write_field(pp, n, names(u), p.field)
end
close(pp)

@assert current_time(p) ≈ 75 # hide
current_time(p)
```

![Transient solution](assets/transient.gif)

The same at four times:

![Solution at t = 5, 15, 35 and 75](assets/transient.png)

The heat spreads quickly at first and then ever slower, as the solution approaches the steady state.

## Starting from an initial condition

To check the time integration we use a problem with a known solution. On the unit square
with ``u = 0`` on the boundary and ``u = \sin(\pi x)\sin(\pi y)`` at ``t = 0``, the exact
solution is the initial condition times ``e^{-2\pi^2 t / c}``.

Initial condition functions take only the position.

```@example transient
mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (21, 21))
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")

u_0(x) = sin(π * x[1]) * sin(π * x[2])
ics = [InitialCondition("u", u_0; block_name = "block_1")]
dbcs = [
    DirichletBC("u", zero_bc; sideset_name = side)
    for side in ("left", "right", "bottom", "top")
]

asm = SparseMatrixAssembler(u)
p = create_parameters(
    mesh, asm, physics, props;
    dirichlet_bcs = dbcs, ics = ics, times = TimeStepper(0.0, 0.5, 50)
)
nothing # hide
```

Initial conditions are applied with `initialize!`, which sets `p.field`. The kernel reads the
old solution, so copy it to `p.field_old` too.

```@example transient
FiniteElementContainers.initialize!(p)
p.field_old .= p.field

integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
for n in 1:50
    evolve!(integrator, p)
end
@assert isapprox(maximum(p.field), exp(-2 * π^2 * 0.5 / 20); rtol = 5e-3) # hide
maximum(p.field), exp(-2 * π^2 * 0.5 / 20)
```

!!! warning
    `evolve!` does not apply initial conditions. Without the two lines above the
    simulation silently starts from zero.

## Exercises

- Halve the time step. Backward Euler is first order, so the time error halves as well.
- Let the top value increase with time, e.g. `ramp(x, t) = min(t / 10, 1.0)`.
