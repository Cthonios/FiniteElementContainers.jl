```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 8: Cahn-Hilliard equation

You will learn how to

- split a fourth-order equation into two coupled ones,
- use the ``\theta``-method for a time derivative,
- start from a random initial condition,
- integrate quantities over the domain to check a simulation.

This is the same problem as the
[Cahn-Hilliard demo](https://fenics.readthedocs.io/projects/dolfin/en/2017.2.0/demos/cahn-hilliard/python/demo_cahn-hilliard.py.html)
of FEniCS. It builds on [Tutorial 3](@ref "Tutorial 3: Coupled problem") and [Tutorial 4](@ref "Tutorial 4: Transient problem").

## The problem

The Cahn-Hilliard equation describes how a mixture of two substances separates. The unknown is the concentration ``c`` of one of them:

```math
\frac{\partial c}{\partial t} - \nabla\cdot M\nabla\left(\frac{\mathrm{d}f}{\mathrm{d}c} - \lambda\Delta c\right) = 0
\quad\text{in } \Omega = (0, 1)^2, \qquad f = 100\,c^2(1 - c)^2.
```

The energy ``f`` has two minima, ``c = 0`` and ``c = 1``, which are the two separated phases. The term with ``\lambda`` penalizes
the interfaces between them. There is no flux through the boundary, ``M\nabla(\mathrm{d}f/\mathrm{d}c - \lambda\Delta c)\cdot\mathbf{n} = 0``,
and ``M\lambda\nabla c\cdot\mathbf{n} = 0``.

## Mixed form

The weak form of a fourth-order equation has second derivatives, which Lagrange elements cannot represent. So we make the chemical
potential ``\mu`` a second unknown, which gives two second-order equations:

```math
\frac{\partial c}{\partial t} - \nabla\cdot M\nabla\mu = 0, \qquad
\mu - \frac{\mathrm{d}f}{\mathrm{d}c} + \lambda\Delta c = 0.
```

The ``\theta``-method evaluates ``\mu`` in the first equation between the old and the new time, at
``\mu_\theta = (1 - \theta)\,\mu_\text{old} + \theta\,\mu``. Here ``\theta = 1`` is the backward Euler method of Tutorial 4, and we use
``\theta = 1/2``, the Crank-Nicolson method. The residuals are

```math
R^c_a = \int_\Omega \left(N_a\,(c - c_\text{old}) + \Delta t\,M\,\nabla N_a\cdot\nabla\mu_\theta\right)\mathrm{d}\Omega, \qquad
R^\mu_a = \int_\Omega \left(N_a\left(\mu - \frac{\mathrm{d}f}{\mathrm{d}c}\right) - \lambda\,\nabla N_a\cdot\nabla c\right)\mathrm{d}\Omega.
```

Both boundary conditions are natural, so nothing has to be done for them.

## Defining the physics

``\lambda`` and ``M`` are properties of the material and are passed separately. ``\theta`` is not a property but selects the time integration
method, so it is part of the physics.

```@example cahn_hilliard
using FiniteElementContainers
using ForwardDiff
using Gmsh
using LinearAlgebra
using Random

struct CahnHilliard <: AbstractPhysics{2, 2, 0}
    θ::Float64
end

f(c) = 100 * c^2 * (1 - c)^2
nothing # hide
```

`ForwardDiff` computes ``\mathrm{d}f/\mathrm{d}c``, so another ``f`` only needs a change in one place.

```@example cahn_hilliard
function FiniteElementContainers.residual(
    physics::CahnHilliard, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; N, ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    θ, λ, M = physics.θ, props_el[1], props_el[2]
    (c, μ), ∇u_q = interpolate_field_values_and_gradients(physics, interps, u_el)
    (c_old, _), ∇u_q_old = interpolate_field_values_and_gradients(physics, interps, u_el_old)
    ∇c, ∇μ = unpack_field(∇u_q, 1), unpack_field(∇u_q, 2)
    ∇μ_θ = (1 - θ) * unpack_field(∇u_q_old, 2) + θ * ∇μ

    R_c = (c - c_old) * N + dt * M * ∇N_X * ∇μ_θ
    R_μ = (μ - ForwardDiff.derivative(f, c)) * N - λ * ∇N_X * ∇c
    return JxW * vcat(R_c', R_μ')[:]
end
```

FEniCS derives the Jacobian from the form with `derivative(L, u, du)`. The counterpart is to differentiate the
residual, as in Tutorial 3:

```@example cahn_hilliard
function FiniteElementContainers.stiffness(
    physics::CahnHilliard, interps, x_el, t, dt,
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

## Mesh and functions

The mesh file [`square_quads.geo`](../assets/square_quads.geo) divides the unit square into ``96 \times 96`` quadrilaterals. Both unknowns use
the same linear elements, so a `GeneralFunction` combines them.

```@example cahn_hilliard
mesh = UnstructuredMesh("square_quads.geo")
V = FunctionSpace(mesh, H1Field, Lagrange; q_degree = 3)
u = GeneralFunction(ScalarFunction(V, "c"), ScalarFunction(V, "mu"))
nothing # hide
```

!!! note "When to use a block assembler"
    `GeneralFunction` needs the same function space for all fields. For different ones, use the `BlockSparseMatrixAssembler` of
    [Tutorial 7](@ref "Tutorial 7: Mixed formulation").

## Initial condition

The mixture is uniform except for a small random disturbance. Without it nothing would happen, because a uniform concentration is an
equilibrium, although an unstable one. ``\mu`` starts from zero, which is the default.

```@example cahn_hilliard
Random.seed!(2)
c_0(x) = 0.63 + 0.02 * (0.5 - rand())
ics = [InitialCondition("c", c_0; block_name = "domain")]

dt = 5e-6
n_steps = 50
physics = CahnHilliard(0.5)
props = [1e-2, 1.0] # λ, M
asm = SparseMatrixAssembler(u)
p = create_parameters(
    mesh, asm, physics, props;
    ics = ics, times = TimeStepper(0.0, n_steps * dt, n_steps)
)
FiniteElementContainers.initialize!(p)
p.field_old .= p.field
extrema(p.field[1, :])
```

Newton's method starts from `integrator.solution`, which is zero at first. The initial condition is a much better guess:

```@example cahn_hilliard
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
FiniteElementContainers.extract_field_unknowns!(integrator.solution, asm.dof, p.field)
nothing # hide
```

## Quantities to check

Two properties of the exact solution are useful to test the simulation. The total concentration is constant, because nothing flows through the
boundary, and the free energy never increases:

```math
\frac{\mathrm{d}}{\mathrm{d}t}\int_\Omega c\,\mathrm{d}\Omega = 0, \qquad
\frac{\mathrm{d}}{\mathrm{d}t}\int_\Omega \left(f + \frac{\lambda}{2}|\nabla c|^2\right)\mathrm{d}\Omega \le 0.
```

`assemble_scalar!` evaluates any function with the arguments of a kernel at the quadrature points. The sum of the values is the integral.

```@example cahn_hilliard
function FiniteElementContainers.energy(
    physics::CahnHilliard, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps = map_interpolants(interps, x_el)
    (c, _), ∇u_q = interpolate_field_values_and_gradients(physics, interps, u_el)
    ∇c = unpack_field(∇u_q, 1)
    return interps.JxW * (f(c) + props_el[1] / 2 * dot(∇c, ∇c))
end

function concentration(
    physics, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps = map_interpolants(interps, x_el)
    return interps.JxW * interpolate_field_values(physics, interps, u_el)[1]
end

function integrate(func)
    assemble_scalar!(asm, func, integrator.solution, p)
    return sum(asm.scalar_quadrature_storage.data)
end
nothing # hide
```

## Stepping through time

```@example cahn_hilliard
totals, energies = [integrate(concentration)], [integrate(energy)]

pp = PostProcessor(mesh, "cahn_hilliard.e", u)
write_times(pp, 1, 0.0)
write_field(pp, 1, names(u), p.field)
for n in 1:n_steps
    evolve!(integrator, p)
    integrator.failed[] && error("Step $n did not converge")
    write_times(pp, n + 1, current_time(p))
    write_field(pp, n + 1, names(u), p.field)
    push!(totals, integrate(concentration))
    push!(energies, integrate(energy))
end
close(pp)
extrema(p.field[1, :])
```

The total concentration stays the same up to roundoff, and the energy decreases in every step:

```@example cahn_hilliard
@assert maximum(abs, totals .- totals[1]) < 1e-10 && all(<(0), diff(energies)) # hide
maximum(abs, totals .- totals[1]) < 1e-10, all(<(0), diff(energies))
```

## Plotting the result

![Concentration in all 50 steps](assets/cahn_hilliard.gif)

The same at four steps:

![Concentration at four time steps](assets/cahn_hilliard.png)

The disturbance grows first, with a wave length of its own that does not depend on the mesh. By step 10 the mixture has separated into drops
with ``c \approx 0`` in a surrounding with ``c \approx 1``. From then on small drops vanish and others merge, because this shortens the
interfaces and lowers the energy.

Open `cahn_hilliard.e` in ParaView, click *Apply*, color by `c` and press play. The random numbers depend on the version of Julia, so
your drops can be in other places.

## Exercises

- Use ``\theta = 1`` and compare the energies.
- Start from ``0.5`` instead of ``0.63``. Which pattern do you get when there is the same amount of both phases?
- Continue for another 200 steps and watch the drops merge.
- Make ``\lambda`` four times smaller. The interfaces become half as wide, so check that the mesh still resolves them. The disturbance
  also grows four times as fast, and Newton's method fails unless you reduce the time step by the same factor.
