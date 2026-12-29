```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 11: Mixed Poisson equation

You will learn how to

- make the flux an unknown of its own, in an `HdivField`,
- combine it with an `L2Field`, which is discontinuous between elements,
- measure errors by assembling them over the domain,
- write, read and plot fields that have no values at the nodes,
- write `residual!` and `stiffness!` for several fields.

It solves the problem of [Tutorial 1](@ref "Tutorial 1: Poisson equation") and uses the block kernels of
[Tutorial 7](@ref "Tutorial 7: Mixed formulation"). The last part builds on [Tutorial 6](@ref "Tutorial 6: In-place kernels").

## The problem

In Tutorial 1 the flux ``\boldsymbol{\sigma} = -\nabla u`` is only a by-product. It jumps between elements, so what flows out of one does
not flow into the next. If the flux is what you are after, solve for it directly. Find ``\boldsymbol{\sigma}`` and ``u`` such that

```math
\begin{aligned}
\boldsymbol{\sigma} + \nabla u &= \mathbf{0} && \text{in } \Omega = (0, 1)^2 \\
\nabla\cdot\boldsymbol{\sigma} &= f && \text{in } \Omega \\
u &= 0 && \text{on } \partial\Omega
\end{aligned}
\qquad\text{with}\qquad
f = 2\pi^2\sin(2\pi x)\sin(2\pi y).
```

Multiply by the test functions ``\boldsymbol{\tau}`` and ``v``, and integrate ``\boldsymbol{\tau}\cdot\nabla u`` by parts. The second equation gets a minus sign, which makes the
system symmetric:

```math
\int_\Omega \boldsymbol{\tau}\cdot\boldsymbol{\sigma} - u\,\nabla\cdot\boldsymbol{\tau}\,\mathrm{d}\Omega
+ \int_{\partial\Omega} u\,\boldsymbol{\tau}\cdot\mathbf{n}\,\mathrm{d}\Gamma = 0, \qquad
-\int_\Omega v\,(\nabla\cdot\boldsymbol{\sigma} - f)\,\mathrm{d}\Omega = 0.
```

The roles of the boundary conditions are swapped: a value of ``u`` is now a `NeumannBC` of the flux, and ``\boldsymbol{\sigma}\cdot\mathbf{n}`` would be a
`DirichletBC`. With ``u = 0`` the boundary term vanishes, so this problem needs no boundary conditions at all.

No derivative of ``u`` is left, so ``u`` may jump between elements. The flux needs a divergence, which exists if its normal component is
continuous.

## Defining the physics

Both unknowns are scalar functions, because the vectors are in the shape functions of the flux. That makes two fields.

```@example mixed_poisson
using Exodus
using FiniteElementContainers
using Gmsh
using LinearAlgebra
using StaticArrays

struct MixedPoisson{F <: Function} <: AbstractPhysics{2, 0, 0}
    f::F
end

function interpolate_fields(interps_σ, interps_u, u_el)
    σ_q = interps_σ.N' * u_el[1]
    div_σ_q = dot(interps_σ.divN_X, u_el[1])
    u_q = dot(interps_u.N, u_el[2])
    return σ_q, div_σ_q, u_q
end
nothing # hide
```

Each row of `interps_σ.N` is a vector valued shape function, and `interps_σ.divN_X` has their divergences. The kernels follow the weak form:

```@example mixed_poisson
function FiniteElementContainers.residual(
    physics::MixedPoisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_σ, interps_u = map(map_interpolants, interps, x_el)
    σ_q, div_σ_q, u_q = interpolate_fields(interps_σ, interps_u, u_el)
    JxW = interps_σ.JxW
    R_σ = JxW * (interps_σ.N * σ_q - interps_σ.divN_X * u_q)
    R_u = -JxW * (div_σ_q - physics.f(interps_σ.X_q, t)) * interps_u.N
    return R_σ, R_u
end

function FiniteElementContainers.stiffness(
    ::MixedPoisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_σ, interps_u = map(map_interpolants, interps, x_el)
    (; N, divN_X, JxW) = interps_σ
    K_σσ = JxW * N * N'
    K_σu = -JxW * divN_X * interps_u.N'
    return (K_σσ, K_σu), (K_σu', zero(interps_u.N * interps_u.N'))
end
nothing # hide
```

## Choosing the elements

As in Tutorial 7, not every pair is stable. The simplest one that is has a flux of `RaviartThomas` elements and a constant ``u`` in each element,
`p_degree = 0`. The dofs of the flux are the flows through the edges, one per edge.

```@example mixed_poisson
function mixed_functions(mesh)
    V_σ = FunctionSpace(mesh, HdivField, RaviartThomas)
    V_u = FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0)
    return ScalarFunction(V_σ, "sigma"), ScalarFunction(V_u, "u")
end
nothing # hide
```

Unlike the elements of Tutorial 7, both fields use the same mesh.

## Solving

```@example mixed_poisson
f(x, t) = 2 * π^2 * sin(2π * x[1]) * sin(2π * x[2])

function solve(mesh; use_inplace_methods = false)
    asm = BlockSparseMatrixAssembler(mixed_functions(mesh); use_inplace_methods = use_inplace_methods)
    physics = MixedPoisson(f)
    p = create_parameters(mesh, asm, physics, create_properties(physics))
    integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
    evolve!(integrator, p)
    @assert !integrator.failed[]
    return asm, p, integrator.solution
end

mesh = UnstructuredMesh("square.geo")
asm, p, Uu = solve(mesh)
map(length, p.field) # edges, elements
```

## Measuring the error

There are no nodal values to compare with the exact solution, so we integrate the squared error. `assemble_scalar!` accepts any function with the
arguments of a kernel and stores its value at each quadrature point.

```@example mixed_poisson
u_exact(x) = sin(2π * x[1]) * sin(2π * x[2]) / 4
σ_exact(x) = -π / 2 * SVector{2, Float64}(
    cos(2π * x[1]) * sin(2π * x[2]), sin(2π * x[1]) * cos(2π * x[2])
)

function squared_error_u(physics, interps, x_el, t, dt, u_el, args...)
    interps_σ, interps_u = map(map_interpolants, interps, x_el)
    _, _, u_q = interpolate_fields(interps_σ, interps_u, u_el)
    return interps_σ.JxW * (u_q - u_exact(interps_σ.X_q))^2
end

function squared_error_σ(physics, interps, x_el, t, dt, u_el, args...)
    interps_σ, interps_u = map(map_interpolants, interps, x_el)
    σ_q, _, _ = interpolate_fields(interps_σ, interps_u, u_el)
    return interps_σ.JxW * sum(abs2, σ_q - σ_exact(interps_σ.X_q))
end

function l2_norm(squared_error, asm, Uu, p)
    assemble_scalar!(asm, squared_error, Uu, p)
    return sqrt(sum(asm.scalar_quadrature_storage.data))
end

errors = map((16, 32, 64)) do n
    asm_n, p_n, Uu_n = solve(StructuredMesh("tri", (0.0, 0.0), (1.0, 1.0), (n + 1, n + 1)))
    (n = n, u = l2_norm(squared_error_u, asm_n, Uu_n, p_n), σ = l2_norm(squared_error_σ, asm_n, Uu_n, p_n))
end
@assert all(i -> 1.9 < errors[i].u / errors[i + 1].u < 2.1, 1:2) # hide
@assert all(i -> 1.9 < errors[i].σ / errors[i + 1].σ < 2.1, 1:2) # hide
errors
```

Both errors halve with the element size. For the linear elements of Tutorial 1 that is also true for the flux, while ``u`` itself converges
faster there.

## Writing and reading the result

An Exodus file has values at nodes or in elements, not on edges. `write_field` therefore evaluates both fields at the quadrature points. It needs the
function itself for that, not only its names:

```@example mixed_poisson
σ, u = mixed_functions(mesh)
pp = PostProcessor(mesh, "mixed_poisson.e", σ, u)
write_times(pp, 1, 0.0)
write_field(pp, 1, σ, p.field[1])
write_field(pp, 1, u, p.field[2])
close(pp)
pp.element_names
```

The number at the end is the quadrature point. The average over the points is a convenient value for plotting an element:

```@example mixed_poisson
function element_average(exo, block, name)
    points = filter(startswith(name * "_"), read_names(exo, ElementVariable))
    return sum(read_values(exo, ElementVariable, 1, block, point) for point in points) / length(points)
end

exo = ExodusDatabase("mixed_poisson.e", "r")
u_el = element_average(exo, "domain", "u")
σ_x = element_average(exo, "domain", "sigma_x")
σ_y = element_average(exo, "domain", "sigma_y")
close(exo)
@assert u_el ≈ p.field[2] # hide
@assert isapprox(maximum(u_el), 0.25; atol = 5e-3) && isapprox(maximum(hypot.(σ_x, σ_y)), π / 2; atol = 0.03) # hide
maximum(u_el), maximum(hypot.(σ_x, σ_y))
```

The exact maxima are ``1/4`` and ``\pi/2 \approx 1.571``.

## Plotting

We plot the averages with [CairoMakie](https://docs.makie.org/stable/). The file
[`plotting.jl`](https://github.com/Cthonios/FiniteElementContainers.jl/blob/main/docs/plotting.jl) has a few helper functions: `plot_elements!` colors each triangle by its
value. For the arrows we need values between the elements, so `average_at_nodes` makes them continuous and `sample` interpolates them on a grid.

```@example mixed_poisson
include("plotting.jl")

fig = Figure(size = (1000, 420))
ax_u = Axis(fig[1, 1]; title = "u", xlabel = "x", ylabel = "y", aspect = DataAspect())
plot_u = plot_elements!(ax_u, mesh, u_el; colormap = Reverse(:RdBu), colorrange = (-0.25, 0.25))
Colorbar(fig[1, 2], plot_u)

ax_σ = Axis(fig[1, 3]; title = "flux |σ|", xlabel = "x", ylabel = "y", aspect = DataAspect())
plot_σ = plot_elements!(ax_σ, mesh, hypot.(σ_x, σ_y); colorrange = (0, π / 2))
Colorbar(fig[1, 4], plot_σ)

xs = range(1 / 32, 31 / 32; length = 16)
arrows = map(σ_i -> sample(mesh, average_at_nodes(mesh, σ_i), xs, xs), (σ_x, σ_y))
arrows2d!(
    ax_σ, xs, xs, arrows...;
    color = :white, lengthscale = 0.03, align = :center, shaftwidth = 1.5, tipwidth = 6, tiplength = 5
)
foreach(ax -> limits!(ax, 0, 1, 0, 1), (ax_u, ax_σ))
fig
```

*The element averages. Left: ``u``, which is constant in each element. Right: magnitude and direction of the flux.*

The flux points from high to low values of ``u``, i.e. from the sources, ``f > 0``, to the sinks.

In ParaView, open `mixed_poisson.e`, select the element variables, click *Apply*, and color by `u_1`. For arrows, combine the components with the filter
*Calculator* on the cell data, `sigma_x_1*iHat + sigma_y_1*jHat`, and apply *Glyph*.

## In-place kernels

The kernels above are called once per quadrature point and return static arrays. As in Tutorial 6, `residual!` and `stiffness!` are called once per element
instead, and add to the global arrays themselves. With several fields, all arguments that belong to a field are tuples again:

| Argument | With one field | Here |
|:--|:--|:--|
| `R_el` | vector | `(R_σ, R_u)` |
| `K_el` | matrix | `((K_σσ, K_σu), (K_uσ, K_uu))` |
| `ref_fe`, `x_el`, `u_el` | one entry | one entry per field |

Take the output apart first, then add to each part:

```@example mixed_poisson
using ReferenceFiniteElements: num_cell_quadrature_points

@inline function FiniteElementContainers.residual!(
    R_el, physics::MixedPoisson, ref_fes, x_el, t, dt,
    props_el, states, u_el, u_el_old
)
    R_σ, R_u = R_el
    for q in 1:num_cell_quadrature_points(ref_fes[1])
        interps_σ, interps_u = map((ref_fe, x) -> map_interpolants(ref_fe, x, q), ref_fes, x_el)
        σ_q, div_σ_q, u_q = interpolate_fields(interps_σ, interps_u, u_el)
        JxW = interps_σ.JxW
        R_σ += JxW * (interps_σ.N * σ_q - interps_σ.divN_X * u_q)
        R_u -= JxW * (div_σ_q - physics.f(interps_σ.X_q, t)) * interps_u.N
    end
    return nothing
end

@inline function FiniteElementContainers.stiffness!(
    K_el, ::MixedPoisson, ref_fes, x_el, t, dt,
    props_el, states, u_el, u_el_old
)
    (K_σσ, K_σu), (K_uσ, _) = K_el
    for q in 1:num_cell_quadrature_points(ref_fes[1])
        interps_σ, interps_u = map((ref_fe, x) -> map_interpolants(ref_fe, x, q), ref_fes, x_el)
        (; N, divN_X, JxW) = interps_σ
        K_σσ += JxW * N * N'
        K_σu -= JxW * divN_X * interps_u.N'
        K_uσ -= JxW * interps_u.N * divN_X'
    end
    return nothing
end
nothing # hide
```

- All fields have the same number of quadrature points, so one loop is enough.
- ``\mathbf{K}_{uu}`` is zero. The static kernel has to return a block of zeros, while here we just leave it alone.
- The global dofs of the flux have a direction, and an element can see it reversed. The parts of `R_el` and `K_el` apply the signs when you add to them, so the kernels do
  not have to care.

The assembler needs `use_inplace_methods = true`. `solve` passes it on, and the solver then calls the new kernels:

```@example mixed_poisson
asm_inplace, p_inplace, Uu_inplace = solve(mesh; use_inplace_methods = true)
@assert Uu_inplace ≈ Uu # hide
maximum(abs, Uu_inplace - Uu)
```

Both versions are worth having, because they test each other. Compare the matrices and the residuals for arbitrary unknowns, not only the solution:

```@example mixed_poisson
Uu_test = sin.(eachindex(Uu))
assemble_stiffness!(asm, stiffness, Uu_test, p)
assemble_stiffness!(asm_inplace, stiffness!, Uu_test, p_inplace)
assemble_vector!(asm, residual, Uu_test, p)
assemble_vector!(asm_inplace, residual!, Uu_test, p_inplace)
errors_inplace = (
    norm(stiffness(asm) - stiffness(asm_inplace)) / norm(stiffness(asm)),
    norm(residual(asm) - residual(asm_inplace)) / norm(residual(asm))
)
@assert maximum(errors_inplace) < 1e-13 # hide
errors_inplace
```

The element matrices of this tutorial are only ``4 \times 4``, so do not expect much of a difference in speed. In-place kernels pay off for larger elements, see
[Tutorial 6](@ref "Tutorial 6: In-place kernels").

## Exercises

- Compare ``u`` with the exact solution at the centroids of the elements for several meshes. How fast does this error decrease?
- Solve with ``u = x`` on the boundary and ``f = 0``. Add `NeumannBC("sigma", (x, t) -> SVector{1, Float64}(x[1]), "boundary")`. The flux is constant and exact.
- Write `residual!` and `stiffness!` for the hyperelastic problem of Tutorial 7.
- Replace `"tri"` by `"quad"` in the convergence study. The kernels stay the same.
