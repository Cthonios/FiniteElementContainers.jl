```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 10: Navier-Stokes equations

You will learn how to

- add convection and a time derivative to the Stokes equations,
- write a Newton loop with your own tolerances,
- compute the drag and lift of an obstacle from the residual.

This is the same problem as the Navier-Stokes example of
[FiniteElementMethod.jl](https://github.com/SciML/FiniteElementMethod.jl): the flow past a cylinder in a long channel, known as the
[DFG benchmark](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html) 2D-2.
It builds on [Tutorial 7](@ref "Tutorial 7: Mixed formulation") and [Tutorial 8](@ref "Tutorial 8: Cahn-Hilliard equation").

![Speed and vorticity of the flow past a cylinder, starting from rest](assets/navier_stokes.gif)

## The problem

Find the velocity ``\mathbf{u}`` and the pressure ``p`` (divided by the density) such that

```math
\frac{\partial\mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u} - \nu\Delta\mathbf{u} + \nabla p = \mathbf{0}, \qquad
\nabla\cdot\mathbf{u} = 0
```

in a channel of length 2.2 and height ``H = 0.41`` around a cylinder of diameter ``D = 0.1`` centered at ``(0.2, 0.2)``.

| Boundary | Condition |
|:--|:--|
| inlet | ``u_x = 4 U y (H - y)/H^2\,(1 - e^{-t^2})``, ``u_y = 0`` with ``U = 1.5`` |
| walls and cylinder | ``\mathbf{u} = \mathbf{0}`` |
| outlet | ``\nu\nabla\mathbf{u}\,\mathbf{n} - p\,\mathbf{n} = \mathbf{0}``, open |

The flow starts from rest. With ``\nu = 10^{-3}`` and the mean inflow velocity ``\bar{U} = 2U/3 = 1`` the Reynolds number is
``\bar{U}D/\nu = 100``, enough for vortices to separate from the cylinder in turns. The open outlet also fixes the level of the pressure.

## Discretization

The weak form is integrated in time with the ``\theta``-method of Tutorial 8. With

```math
\mathbf{r}(\mathbf{v}, \mathbf{u}) = \int_\Omega \mathbf{v}\cdot(\mathbf{u}\cdot\nabla)\mathbf{u} + \nu\nabla\mathbf{v}:\nabla\mathbf{u}\,\mathrm{d}\Omega
```

the equations of a step are

```math
\int_\Omega \mathbf{v}\cdot\frac{\mathbf{u} - \mathbf{u}_\text{old}}{\Delta t} - p\,\nabla\cdot\mathbf{v}\,\mathrm{d}\Omega
+ \theta\,\mathbf{r}(\mathbf{v}, \mathbf{u}) + (1 - \theta)\,\mathbf{r}(\mathbf{v}, \mathbf{u}_\text{old}) = 0, \qquad
\int_\Omega q\,\nabla\cdot\mathbf{u}\,\mathrm{d}\Omega = 0.
```

Pressure and incompressibility are always taken at the new time. We use ``\theta = 1/2``, because the
backward Euler method would damp the vortices.

## Defining the physics

The viscosity ``\nu`` is a property, while ``\theta`` selects the time integration method and is part of the physics.

```@example navier_stokes
using FiniteElementContainers
using Gmsh
using LinearAlgebra
using SparseArrays
using StaticArrays

struct NavierStokes <: AbstractPhysics{3, 1, 0}
    θ::Float64
end

struct Velocity <: AbstractPhysics{2, 0, 0} end
struct Pressure <: AbstractPhysics{1, 0, 0} end
nothing # hide
```

The velocity gradient `∇u` has one row per component. An element vector is ordered node by node, so a matrix with one row per component
and one column per node is flattened with `[:]`, as in Tutorial 3.

```@example navier_stokes
function FiniteElementContainers.residual(
    physics::NavierStokes, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    (; N, ∇N_X, JxW) = interps_u
    θ, ν = physics.θ, props_el[1]
    u, ∇u = interpolate_field_values_and_gradients(Velocity(), interps_u, u_el[1])
    u_old, ∇u_old = interpolate_field_values_and_gradients(Velocity(), interps_u, u_el_old[1])
    p = interpolate_field_values(Pressure(), interps_p, u_el[2])[1]

    acceleration = (u - u_old) / dt + θ * ∇u * u + (1 - θ) * ∇u_old * u_old
    stress = ν * (θ * ∇u + (1 - θ) * ∇u_old) - p * one(∇u)
    R_u = JxW * (acceleration * N' + stress * ∇N_X')[:]
    R_p = JxW * tr(∇u) * interps_p.N
    return R_u, R_p
end
nothing # hide
```

`vector_values(N)` is the matrix with the values of all velocity shape functions, so that `vector_values(N)' * u_el` is the velocity.

```@example navier_stokes
vector_values(N::SVector{NN, Float64}) where NN =
    kron(SMatrix{NN, 1, Float64, NN}(N), one(SMatrix{2, 2, Float64, 4}))

function FiniteElementContainers.stiffness(
    physics::NavierStokes, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    (; N, ∇N_X, JxW) = interps_u
    θ, ν = physics.θ, props_el[1]
    u, ∇u = interpolate_field_values_and_gradients(Velocity(), interps_u, u_el[1])

    H, H_x, H_y = vector_values(N), vector_values(∇N_X[:, 1]), vector_values(∇N_X[:, 2])
    convection = H * (∇u * H' + u[1] * H_x' + u[2] * H_y')
    diffusion = ν * (H_x * H_x' + H_y * H_y')
    K_uu = JxW * (H * H' / dt + θ * (convection + diffusion))
    K_pu = JxW * interps_p.N * ∇N_X'[:]'
    return (K_uu, -K_pu'), (K_pu, zero(interps_p.N * interps_p.N'))
end
nothing # hide
```

The derivative of the convection ``(\mathbf{u}\cdot\nabla)\mathbf{u}`` has two terms, one for each ``\mathbf{u}``. It makes the matrix
non-symmetric.

## Mesh and boundary conditions

The mesh file [`cylinder.geo`](../assets/cylinder.geo) describes the channel with smaller elements at the cylinder. Their sides are curved, because
the elements are quadratic.

```@example navier_stokes
mesh_u = UnstructuredMesh("cylinder.geo")
mesh_p = linear_mesh(mesh_u)
u = VectorFunction(FunctionSpace(mesh_u, H1Field, Lagrange; q_degree = 3), "velocity")
pressure = ScalarFunction(FunctionSpace(mesh_p, H1Field, Lagrange; q_degree = 3), "pressure")

zero_bc(x, t) = 0.0
inflow(x, t) = 4 * 1.5 * x[2] * (0.41 - x[2]) / 0.41^2 * (1 - exp(-t^2))
dbcs = [
    DirichletBC("velocity_x", inflow; sideset_name = "inlet");
    DirichletBC("velocity_y", zero_bc; sideset_name = "inlet");
    [
        DirichletBC(component, zero_bc; sideset_name = side)
        for side in ("bottom", "top", "cylinder") for component in ("velocity_x", "velocity_y")
    ]
]

n_steps = 300
physics = NavierStokes(0.5)
props = [1e-3] # ν
asm = BlockSparseMatrixAssembler((u, pressure))
p = create_parameters(
    (mesh_u, mesh_p), asm, physics, props;
    dirichlet_bcs = dbcs, times = TimeStepper(0.0, 6.0, n_steps)
)
Uu = create_unknowns(asm)
length(Uu)
```

## A time step

A relative tolerance of ``10^{-8}`` is enough here and saves iterations compared to the fixed ones of `NewtonSolver`, so we write the loop ourselves.
`p.field_old` has the solution of the previous step.

```@example navier_stokes
control = SparseArrays.UMFPACK.get_umfpack_control(Float64, Int)
control[6] = 3 # UMFPACK_STRATEGY = UMFPACK_STRATEGY_SYMMETRIC

function step!(asm, Uu, p, control)
    foreach(copyto!, p.field_old, p.field)
    FiniteElementContainers.update_time!(p)
    update_bc_values!(p, asm)
    for iter in 1:10
        assemble_vector!(asm, residual, Uu, p)
        assemble_stiffness!(asm, stiffness, Uu, p)
        ΔUu = lu(stiffness(asm); control = control) \ residual(asm)
        Uu .-= ΔUu
        norm(ΔUu) < 1e-8 * norm(Uu) && return iter
    end
    error("Newton's method did not converge")
end
nothing # hide
```

!!! warning "Check the linear solver"
    `K \ R` chooses the pivoting strategy of the LU factorization itself. Because of the zero block ``\mathbf{K}_{pp}`` it chooses badly here: the
    solution is wrong, without an error, and Newton's method struggles. The symmetric strategy is accurate. If Newton's method behaves strangely although the
    stiffness is correct, look at `norm(K * x - R)`.

## Drag and lift

The residual at a constrained dof is the force needed to hold it, as in Tutorial 6. Summed over the nodes of the cylinder it gives the force of the
fluid on the cylinder with the opposite sign. The drag and lift coefficients are

```math
c_D = \frac{2 F_x}{\bar{U}^2 D}, \qquad c_L = \frac{2 F_y}{\bar{U}^2 D}.
```

```@example navier_stokes
cylinder = mesh_u.sideset_nodes["cylinder"]
function force_coefficients(asm, Uu, p)
    assemble_vector!(asm, residual, Uu, p)
    return -2 / 0.1 * vec(sum(asm.residual_storage[1][:, cylinder]; dims = 2))
end
nothing # hide
```

## Stepping through time

```@example navier_stokes
pp_u = PostProcessor(mesh_u, "cylinder_velocity.e", u)
pp_p = PostProcessor(mesh_p, "cylinder_pressure.e", pressure)
coefficients = zeros(2, n_steps)
for n in 1:n_steps
    step!(asm, Uu, p, control)
    coefficients[:, n] = force_coefficients(asm, Uu, p)
    for (pp, func, U) in zip((pp_u, pp_p), (u, pressure), p.field)
        write_times(pp, n, FiniteElementContainers.current_time(p))
        write_field(pp, n, names(func), U)
    end
end
close(pp_u)
close(pp_p)
```

The vortices separate from the two sides of the cylinder in turns, so the lift oscillates. The *Strouhal number* ``\mathrm{St} = D/(\bar{U}T)`` is the
dimensionless frequency, with the period ``T`` of the lift. We measure it between the times at which the lift becomes positive, once the vortices are established:

```@example navier_stokes
times = range(0, 6; length = n_steps + 1)[2:end]
c_D, c_L = coefficients[1, :], coefficients[2, :]
crossings = [
    times[n] - c_L[n] * step(times) / (c_L[n + 1] - c_L[n])
    for n in 1:(n_steps - 1) if times[n] > 4.5 && c_L[n] < 0 <= c_L[n + 1]
]
period = (crossings[end] - crossings[1]) / (length(crossings) - 1)
@assert isapprox(maximum(c_D), 3.19; atol = 0.03) && isapprox(0.1 / period, 0.291; atol = 0.005) # hide
(drag = maximum(c_D), lift = maximum(c_L), strouhal = 0.1 / period)
```

| | Unknowns | Largest ``c_D`` | Largest ``c_L`` | ``\mathrm{St}`` |
|:--|:--|:--|:--|:--|
| This mesh, 300 steps | 6664 | 3.19 | 0.88 | 0.291 |
| This mesh, until ``t = 10`` | 6664 | 3.22 | 1.00 | 0.290 |
| This mesh, 600 steps | 6664 | 3.20 | 0.92 | 0.293 |
| Elements 0.6 times as large, 300 steps | 17834 | 3.21 | 0.93 | 0.298 |
| [Benchmark](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html), finest level | 667264 | 3.22 | 0.99 | 0.302 |

The benchmark lists the values of the periodic flow. Ours is not completely periodic yet at ``t = 6``, so the lift is still too small.

## Plotting the result

![Speed and vorticity at three times](assets/navier_stokes.png)

*Speed ``|\mathbf{u}|`` and vorticity ``\partial u_y/\partial x - \partial u_x/\partial y``. The animation at the top shows the same.*

First two long vortices form behind the cylinder. They are unstable, and from about ``t = 3`` the wake starts to swing until vortices separate and drift
downstream. The drag and lift show the same:

![Drag and lift coefficients over time](assets/navier_stokes_forces.png)

In ParaView, open `cylinder_velocity.e`, click *Apply*, color by the magnitude of `velocity_` and press play. For the vorticity use the filter *Gradient* with the
option *Compute Vorticity*.

## Exercises

- Set ``U = 0.3`` for a Reynolds number of 20. The flow is then steady, so take a single huge step with ``\theta = 1`` and
  `TimeStepper(0.0, 1e9, 1)`. With the mean velocity ``\bar{U} = 0.2`` in the coefficients, the benchmark values are ``c_D = 5.580`` and ``c_L = 0.0106``.
- Use ``\theta = 1`` for the original problem. The lift no longer oscillates, because the backward Euler method damps the vortices completely. Smaller time
  steps reduce the damping.
- Continue until ``t = 10`` with the same time step, which gives the periodic flow in the table. Measure the period only after ``t = 8``.
