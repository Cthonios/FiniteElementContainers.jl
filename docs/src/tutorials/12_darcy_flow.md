```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 12: Darcy flow

You will learn how to

- give the blocks of a mesh different material properties in a mixed formulation,
- prescribe pressures and fluxes on the boundary of an `HdivField`,
- check that no fluid is lost in any element,
- compute an effective permeability from the result file.

It uses the elements of [Tutorial 11](@ref "Tutorial 11: Mixed Poisson equation").

## The problem

Water seeps from left to right through a porous rock with a circular inclusion of another material. With the permeability ``k`` and the
viscosity ``\mu``, the flux ``\mathbf{q}`` and the pressure ``p`` satisfy

```math
\mathbf{q} = -\frac{k}{\mu}\nabla p \quad\text{(Darcy's law)}, \qquad \nabla\cdot\mathbf{q} = 0 \quad\text{(conservation of mass)}.
```

| Boundary | Condition | Type |
|:--|:--|:--|
| `inlet`, ``x = 0`` | ``p = 1`` | natural, `NeumannBC` |
| `outlet`, ``x = 2`` | ``p = 0`` | natural, nothing to do |
| `walls`, ``y = 0, 1`` | ``\mathbf{q}\cdot\mathbf{n} = 0`` | essential, `DirichletBC` |

The weak form is

```math
\int_\Omega \frac{\mu}{k}\,\mathbf{v}\cdot\mathbf{q} - p\,\nabla\cdot\mathbf{v}\,\mathrm{d}\Omega
+ \int_{\Gamma_\text{in}} \mathbf{v}\cdot\mathbf{n}\,\mathrm{d}\Gamma = 0, \qquad
-\int_\Omega w\,\nabla\cdot\mathbf{q}\,\mathrm{d}\Omega = 0.
```

At the edge of the inclusion the permeability jumps, but the flow through the interface must not. `RaviartThomas` elements guarantee this, because their
normal components are continuous.

## Defining the physics

The only difference to Tutorial 11 is the factor ``\mu/k``, with ``k`` and ``\mu`` as material properties.

```@example darcy
using Exodus
using FiniteElementContainers
using Gmsh
using LinearAlgebra
using StaticArrays

struct Darcy <: AbstractPhysics{2, 2, 0} end

function FiniteElementContainers.residual(
    ::Darcy, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_q, interps_p = map(map_interpolants, interps, x_el)
    (; N, divN_X, JxW) = interps_q
    k, μ = props_el[1], props_el[2]
    q_q = N' * u_el[1]
    p_q = dot(interps_p.N, u_el[2])
    R_q = JxW * (μ / k * N * q_q - divN_X * p_q)
    R_p = -JxW * dot(divN_X, u_el[1]) * interps_p.N
    return R_q, R_p
end

function FiniteElementContainers.stiffness(
    ::Darcy, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_q, interps_p = map(map_interpolants, interps, x_el)
    (; N, divN_X, JxW) = interps_q
    k, μ = props_el[1], props_el[2]
    K_qq = JxW * μ / k * N * N'
    K_qp = -JxW * divN_X * interps_p.N'
    return (K_qq, K_qp), (K_qp', zero(interps_p.N * interps_p.N'))
end
nothing # hide
```

## Solving

The mesh file is [`darcy_channel.geo`](../assets/darcy_channel.geo). Its two physical surfaces, `matrix` and `inclusion`, become blocks.

```@example darcy
mesh = UnstructuredMesh("darcy_channel.geo")
flux = ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "flux")
pressure = ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0), "pressure")

no_flow(x, t) = 0.0
p_in(x, t) = SVector{1, Float64}(1.0)
dbcs = [DirichletBC("flux", no_flow; sideset_name = "walls")]
nbcs = [NeumannBC("flux", p_in, "inlet")]
FiniteElementContainers.block_names(mesh)
```

The value of the `DirichletBC` is the component of the flux along the outward normal. Properties that differ between blocks are passed in a `Dict` with the
names of the blocks:

```@example darcy
function solve(k_inclusion)
    asm = BlockSparseMatrixAssembler((flux, pressure))
    props = Dict("matrix" => [1.0, 1.0], "inclusion" => [k_inclusion, 1.0]) # k, μ
    p = create_parameters(
        mesh, asm, Darcy(), props;
        dirichlet_bcs = dbcs, neumann_bcs = nbcs
    )
    integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
    evolve!(integrator, p)
    @assert !integrator.failed[]
    return p.field
end

permeabilities = (0.01, 1.0, 100.0)
solutions = map(solve, permeabilities)
nothing # hide
```

## Checking the conservation of mass

A dof of the flux is the flow through an edge. Two elements share it, and what leaves one enters the other, so each element has a sign for each of its
edges. The signed sum is the net flow out of an element:

```@example darcy
function net_outflow(V, Q)
    return mapreduce(vcat, 1:FiniteElementContainers.num_blocks(V)) do b
        edges = FiniteElementContainers.connectivity(V, b)
        signs = FiniteElementContainers.connectivity(V.dof_signs, b)
        vec(sum(signs .* Q.data[edges]; dims = 1))
    end
end

largest = maximum(solutions) do (Q, P)
    maximum(abs, net_outflow(FiniteElementContainers.function_space(flux), Q))
end
@assert largest < 1e-12 # hide
largest
```

Mass is conserved in every single element up to roundoff, not only on average and on any mesh. This is the main reason to use a mixed formulation for flow in
porous media.

## Writing the result

```@example darcy
files = ("darcy_low.e", "darcy_uniform.e", "darcy_high.e")
for (file, (Q, P)) in zip(files, solutions)
    pp = PostProcessor(mesh, file, flux, pressure)
    write_times(pp, 1, 0.0)
    write_field(pp, 1, flux, Q)
    write_field(pp, 1, pressure, P)
    close(pp)
end
```

As in Tutorial 11, the files contain the values at the quadrature points, `flux_x_1`, `flux_x_2` and so on.

## Plotting the flow

We read the average over the quadrature points of each element, one block after the other, and plot it with the helper functions of
[`plotting.jl`](https://github.com/Cthonios/FiniteElementContainers.jl/blob/main/docs/plotting.jl), as in Tutorial 11.

The streamlines need no extra solve. For ``\nabla\cdot\mathbf{q} = 0`` they are the contour lines of a stream function ``\psi``, whose difference between two points is the
flow between them. For the nodes of an edge that is the dof of the edge, so we start at one node and go from edge to edge. The
result does not depend on the way, because the net outflow of each element is zero:

```@example darcy
function stream_function(mesh, V, Q)
    ψ = fill(NaN, size(mesh.nodal_coords, 2))
    ψ[argmin(vec(sum(mesh.nodal_coords; dims = 1)))] = 0 # lower left corner
    changed = true
    while changed
        changed = false
        for b in 1:FiniteElementContainers.num_blocks(V)
            nodes = coordinate_connectivity(V, b)
            edges = FiniteElementContainers.connectivity(V, b)
            signs = FiniteElementContainers.connectivity(V.dof_signs, b)
            for e in axes(nodes, 2), i in 1:3
                n_1, n_2 = nodes[i, e], nodes[mod1(i + 1, 3), e] # counterclockwise
                if !isnan(ψ[n_1]) && isnan(ψ[n_2])
                    ψ[n_2] = ψ[n_1] + signs[i, e] * Q.data[edges[i, e]]
                    changed = true
                end
            end
        end
    end
    return ψ
end
nothing # hide
```

```@example darcy
include("plotting.jl")

function element_average(exo, block, name)
    points = filter(startswith(name * "_"), read_names(exo, ElementVariable))
    return sum(read_values(exo, ElementVariable, 1, block, point) for point in points) / length(points)
end

function read_elements(file, name)
    exo = ExodusDatabase(file, "r")
    vals = [element_average(exo, block, name) for block in FiniteElementContainers.block_names(mesh)]
    close(exo)
    return reduce(vcat, vals)
end

function plot_flow!(fig, row, file, Q, k_inclusion)
    P, q_x, q_y = map(name -> read_elements(file, name), ("pressure", "flux_x", "flux_y"))
    xs, ys = range(0, 2; length = 201), range(0, 1; length = 201)

    ax_p = Axis(fig[row, 1]; title = "pressure, inclusion with k = $k_inclusion", aspect = DataAspect())
    plot_p = plot_elements!(ax_p, mesh, P; colorrange = (0, 1))
    contour!(ax_p, xs, ys, sample(mesh, average_at_nodes(mesh, P), xs, ys); levels = 0.1:0.1:0.9, color = :white, linewidth = 1)
    Colorbar(fig[row, 2], plot_p)

    ax_q = Axis(fig[row, 3]; title = "flux |q|, inclusion with k = $k_inclusion", aspect = DataAspect())
    plot_q = plot_elements!(ax_q, mesh, hypot.(q_x, q_y); colorrange = (0, 1))
    ψ = stream_function(mesh, FiniteElementContainers.function_space(flux), Q)
    levels = maximum(ψ) * (0.5:11.5) / 12
    contour!(ax_q, xs, ys, sample(mesh, ψ, xs, ys); levels = levels, color = :white, linewidth = 1)
    Colorbar(fig[row, 4], plot_q)
    for ax in (ax_p, ax_q)
        arc!(ax, Point2f(0.8, 0.5), 0.25, 0, 2π; color = :black, linestyle = :dash)
        limits!(ax, 0, 2, 0, 1)
    end
end

fig = Figure(size = (1100, 560))
plot_flow!(fig, 1, "darcy_low.e", solutions[1][1], 0.01)
plot_flow!(fig, 2, "darcy_high.e", solutions[3][1], 100)
fig
```

*Left: pressure with contour lines. Right: magnitude of the flux with streamlines. The same amount of fluid flows between any two neighboring lines.*

An inclusion of low permeability is an obstacle. The fluid flows around it, fastest above and below, and the pressure drops mostly inside. One of high
permeability attracts the flow, and the pressure inside is almost constant.

## The effective permeability

Seen from outside, the channel behaves like a uniform material with some permeability ``k_\text{eff}``. For the total flow ``Q`` through a channel of
length ``L = 2`` and height ``H = 1`` with the pressure difference ``\Delta p = 1``, it is

```math
k_\text{eff} = \frac{\mu\,Q\,L}{H\,\Delta p}, \qquad Q = \frac{1}{L}\int_\Omega q_x\,\mathrm{d}\Omega.
```

The flow is the same through each vertical section, which gives the second formula. The integral can be computed from the result file, with the average of
``q_x`` in each triangle times its area:

```@example darcy
function areas(mesh, block)
    X = mesh.nodal_coords
    return map(eachcol(mesh.element_conns[block])) do (a, b, c)
        ((X[1, b] - X[1, a]) * (X[2, c] - X[2, a]) - (X[1, c] - X[1, a]) * (X[2, b] - X[2, a])) / 2
    end
end

element_areas = mapreduce(block -> areas(mesh, block), vcat, FiniteElementContainers.block_names(mesh))

# μ L / (H Δp) = 2 and 1 / L = 1 / 2 cancel
effective_permeability(file) = dot(element_areas, read_elements(file, "flux_x"))

k_eff = map(effective_permeability, files)
@assert k_eff[2] ≈ 1 # hide
```

Without an inclusion the result is exact. For the others there is an approximation by Maxwell for circles that are far apart and take up the fraction
``\varphi`` of the area:

```math
k_\text{eff} \approx \frac{1 + \beta\varphi}{1 - \beta\varphi}, \qquad \beta = \frac{k_\text{inclusion} - 1}{k_\text{inclusion} + 1}.
```

```@example darcy
φ = π * 0.25^2 / 2
maxwell = map(permeabilities) do k
    β = (k - 1) / (k + 1)
    (1 + β * φ) / (1 - β * φ)
end
@assert all(isapprox.(k_eff, maxwell; rtol = 0.03)) # hide
[(k_inclusion = k, computed = a, maxwell = b) for (k, a, b) in zip(permeabilities, k_eff, maxwell)]
```

The two agree within 3 %. With elements a quarter of the size we get 0.806 and 1.191, so the difference is not an error of the mesh. The formula ignores that
the walls and the ends of the channel are close to the inclusion.

## Exercises

- Let the fluid leave only through the walls: remove `dbcs` and prescribe ``\mathbf{q}\cdot\mathbf{n} = 0`` at the `outlet` instead. The pressure at the walls is then zero.
- Move the inclusion with `xc` and `yc` in `darcy_channel.geo`, and make it larger. When does Maxwell's formula become inaccurate?
- Run `examples/darcy` from the repository, which also computes the flow through the inlet and the outlet from the dofs.
