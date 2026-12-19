```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 7: Mixed formulation

You will learn how to

- solve for a displacement and a pressure with elements of different order,
- write kernels for several fields,
- assemble and solve the coupled system with a `BlockSparseMatrixAssembler`,
- write and plot both fields.

It builds on [Tutorial 5](@ref "Tutorial 5: Solid mechanics").

## The problem

Rubber hardly changes its volume. With displacements alone, low order elements for such a material are far too stiff, which is
called *volumetric locking*. A remedy is to make the pressure ``p`` a second unknown.

We load Cook's membrane from Tutorial 5 at finite strain. With ``\mathbf{F} = \mathbf{I} + \nabla\mathbf{u}`` and
``J = \det\mathbf{F}`` the solution is a stationary point of

```math
\Pi(\mathbf{u}, p) = \int_\Omega \psi(\mathbf{F}) + p\,(J - 1) - \frac{p^2}{2\kappa}\,\mathrm{d}\Omega
- \int_{\Gamma_t}\mathbf{u}\cdot\bar{\mathbf{t}}\,\mathrm{d}\Gamma, \qquad
\psi = \frac{\mu}{2}\left(J^{-2/3}\,\mathbf{F}:\mathbf{F} - 3\right).
```

Its derivatives with respect to ``\mathbf{u}`` and ``p`` are the two equations of the weak form:

```math
\int_\Omega \nabla\mathbf{v}:\mathbf{P}\,\mathrm{d}\Omega - \int_{\Gamma_t}\mathbf{v}\cdot\bar{\mathbf{t}}\,\mathrm{d}\Gamma = 0, \qquad
\int_\Omega q\left(J - 1 - \frac{p}{\kappa}\right)\mathrm{d}\Omega = 0, \qquad
\mathbf{P} = \frac{\partial\psi}{\partial\mathbf{F}} + p\,J\,\mathbf{F}^{-T}.
```

The second one states ``p = \kappa(J - 1)``, so ``p`` is positive in tension. The bulk modulus ``\kappa`` only appears as ``1/\kappa``, so a
large value does no harm.

## Defining the physics

There are three fields in total, two displacements and a pressure, and two properties. `Displacement` and `Pressure` are only used
to interpolate one field at a time.

```@example mixed
using FiniteElementContainers
using Gmsh
using StaticArrays
using Tensors

struct MixedNeoHookean <: AbstractPhysics{3, 2, 0} end
struct Displacement <: AbstractPhysics{2, 0, 0} end
struct Pressure <: AbstractPhysics{1, 0, 0} end

function strain_energy(∇u, μ)
    F = ∇u + one(∇u)
    return μ / 2 * (det(F)^(-2 / 3) * (F ⊡ F) - 3)
end
nothing # hide
```

With several fields, `interps`, `x_el` and `u_el` are tuples with one entry per field:

```@example mixed
function interpolate_fields(interps, x_el, u_el)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    ∇u_q = interpolate_field_gradients(Displacement(), interps_u, u_el[1])
    ∇u_q = modify_field_gradients(PlaneStrain(), ∇u_q)
    p_q = interpolate_field_values(Pressure(), interps_p, u_el[2])[1]
    return interps_u, interps_p, ∇u_q, p_q
end
nothing # hide
```

The residual returns a tuple with the vector of each field.

```@example mixed
function FiniteElementContainers.residual(
    ::MixedNeoHookean, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p, ∇u_q, p_q = interpolate_fields(interps, x_el, u_el)
    κ, μ = props_el[1], props_el[2]
    P_q = Tensors.gradient(z -> strain_energy(z, μ) + p_q * det(z + one(z)), ∇u_q)
    J_q = det(∇u_q + one(∇u_q))

    G_q = discrete_gradient(PlaneStrain(), interps_u.∇N_X)
    R_u = interps_u.JxW * G_q * extract_stress(PlaneStrain(), P_q)
    R_p = interps_p.JxW * (J_q - 1 - p_q / κ) * interps_p.N
    return R_u, R_p
end
nothing # hide
```

The stiffness returns a tuple of rows:

```math
\begin{bmatrix} \mathbf{K}_{uu} & \mathbf{K}_{up} \\ \mathbf{K}_{up}^T & \mathbf{K}_{pp} \end{bmatrix}
```

```@example mixed
function FiniteElementContainers.stiffness(
    ::MixedNeoHookean, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p, ∇u_q, p_q = interpolate_fields(interps, x_el, u_el)
    κ, μ = props_el[1], props_el[2]
    A_q = Tensors.hessian(z -> strain_energy(z, μ) + p_q * det(z + one(z)), ∇u_q)
    dPdp_q = Tensors.gradient(z -> det(z + one(z)), ∇u_q)

    G_q = discrete_gradient(PlaneStrain(), interps_u.∇N_X)
    N_p, JxW = interps_p.N, interps_u.JxW
    K_uu = JxW * G_q * extract_stiffness(PlaneStrain(), A_q) * G_q'
    K_up = JxW * G_q * extract_stress(PlaneStrain(), dPdp_q) * N_p'
    K_pp = -JxW / κ * N_p * N_p'
    return (K_uu, K_up), (K_up', K_pp)
end
nothing # hide
```

## Two meshes with the same elements

Not every pair of elements is stable. Quadratic displacements with linear pressures are, and are called *Taylor-Hood* elements. The
mesh file [`cooks_membrane_quadratic.geo`](../assets/cooks_membrane_quadratic.geo) is the one of Tutorial 5 with quadratic elements.
`linear_mesh` keeps only the vertices of each element:

```@example mixed
mesh_u = UnstructuredMesh("cooks_membrane_quadratic.geo")
mesh_p = linear_mesh(mesh_u)
size(mesh_u.nodal_coords, 2), size(mesh_p.nodal_coords, 2)
```

```@example mixed
V_u = FunctionSpace(mesh_u, H1Field, Lagrange; q_degree = 3)
V_p = FunctionSpace(mesh_p, H1Field, Lagrange; q_degree = 3)
u = VectorFunction(V_u, "displ")
pressure = ScalarFunction(V_p, "pressure")
nothing # hide
```

Both spaces need the same `q_degree`, because the kernels evaluate all fields at the same quadrature points. The default
of 2 gives too few points for quadratic quadrilaterals.

## Solving

We use ``\mu = 80.194``, ``\kappa = 4999\mu`` and an upward force of 100, spread over the right side and applied in ten steps. All
stresses are divided by ``\mu``, which leaves the displacements unchanged. `NewtonSolver` has absolute tolerances of ``10^{-12}``, and this keeps
roundoff below them.

Boundary conditions are assigned to the fields by name. The pressure needs none here.

```@example mixed
fixed(x, t) = 0.0
dbcs = [
    DirichletBC("displ_x", fixed; sideset_name = "left"),
    DirichletBC("displ_y", fixed; sideset_name = "left")
]
traction(x, t) = SVector{2, Float64}(0.0, t * 100 / 80.194 / 16)
nbcs = [NeumannBC("displ", (x, t) -> -traction(x, t), "right")]

physics = MixedNeoHookean()
props = [4999.0, 1.0] # κ, μ
asm = BlockSparseMatrixAssembler((u, pressure))
p = create_parameters(
    (mesh_u, mesh_p), asm, physics, props;
    dirichlet_bcs = dbcs, neumann_bcs = nbcs, times = TimeStepper(0.0, 1.0, 10)
)
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
nothing # hide
```

The fields live on different meshes, so each one gets its own file. `p.field` is the tuple of both.

```@example mixed
pp_u = PostProcessor(mesh_u, "mixed_displacement.e", u)
pp_p = PostProcessor(mesh_p, "mixed_pressure.e", pressure)
for n in 1:10
    evolve!(integrator, p)
    @assert !integrator.failed[] # hide
    for (pp, func, U) in zip((pp_u, pp_p), (u, pressure), p.field)
        write_times(pp, n, FiniteElementContainers.current_time(p))
        write_field(pp, n, names(func), U)
    end
end
close(pp_u)
close(pp_p)
integrator.failed[]
```

!!! note "Choosing a linear solver"
    The matrix has positive and negative eigenvalues, so the conjugate gradient method does not work. Use a direct solver as
    here, or an iterative one for symmetric indefinite matrices, such as MINRES.

The vertical displacement of the upper right corner ``(48, 60)`` is

```@example mixed
X = mesh_u.nodal_coords
tip = argmin(n -> hypot(X[1, n] - 48, X[2, n] - 60), axes(X, 2))
@assert isapprox(p.field[1][2, tip], 6.932; atol = 2e-3) # hide
p.field[1][2, tip]
```

It hardly depends on the mesh, so the elements do not lock:

| Elements per side | 8 | 16 | 32 | 64 |
|:--|:--|:--|:--|:--|
| Displacement | 6.927 | 6.931 | 6.932 | 6.932 |

## Plotting the fields

![Displacement and pressure on the deformed membrane](assets/cooks_membrane_mixed.png)

*Both fields at full load. The colors of the pressure end at ±0.25. Only a few nodes at the upper left corner are beyond that.*

The panel bends upwards, so the top is compressed (blue) and the bottom stretched (red). The pressure varies smoothly from element to
element. It peaks at the upper left corner, where the clamped side meets the free one. The exact solution is singular there, so this
value keeps growing as the mesh is refined.

Open `mixed_displacement.e` in ParaView, click *Apply*, and color by `displ_`. It is already drawn deformed. `mixed_pressure.e` has no displacements, so
ParaView shows the pressure on the original shape. To plot it on the deformed one, use that the vertices are nodes of both meshes
and look up their displacements:

```@example mixed
nodes = Dict(id => n for (n, id) in enumerate(mesh_u.node_id_map))
U_vertices = p.field[1][:, [nodes[id] for id in mesh_p.node_id_map]]
x_deformed = mesh_p.nodal_coords + U_vertices
@assert maximum(x_deformed[2, :]) ≈ 60 + p.field[1][2, tip] # hide
size(x_deformed)
```

Pass `x_deformed`, `p.field[2]` and the connectivity `FiniteElementContainers.connectivity(V_p, 1)` to your favorite plotting package.

## Exercises

- Use linear elements for both fields, i.e. `mesh_p` for `V_u` too, and plot the pressure. It oscillates from node to node, because this pair is not stable.
- Print `FiniteElementContainers.blocked(asm, stiffness(asm))` to see the blocks of the matrix.
- Run `examples/cooks_membrane` from the repository, which solves this problem on a GPU or with MPI.
