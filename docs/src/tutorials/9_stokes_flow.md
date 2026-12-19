```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 9: Stokes flow with an iterative solver

You will learn how to

- solve a saddle point problem with MINRES from Krylov.jl,
- assemble a second matrix with the same assembler and use it as a preconditioner,
- build an algebraic multigrid preconditioner.

This is the same problem as the
[iterative Stokes demo](https://fenics.readthedocs.io/projects/dolfin/en/2017.2.0/demos/stokes-iterative/python/demo_stokes-iterative.py.html)
of FEniCS, on tetrahedra instead of hexahedra. It builds on [Tutorial 7](@ref "Tutorial 7: Mixed formulation").

## The problem

The Stokes equations describe slow viscous flow. For a velocity ``\mathbf{u}`` and a pressure ``p`` in the unit cube they read

```math
-\nabla\cdot(\nabla\mathbf{u} + p\,\mathbf{I}) = \mathbf{0}, \qquad \nabla\cdot\mathbf{u} = 0,
```

with the boundary conditions

| Boundary | Condition |
|:--|:--|
| bottom and top, ``y = 0, 1`` | ``\mathbf{u} = \mathbf{0}``, walls |
| right, ``x = 1`` | ``\mathbf{u} = (-\sin(\pi y), 0, 0)``, inflow |
| all others | ``(\nabla\mathbf{u} + p\,\mathbf{I})\,\mathbf{n} = \mathbf{0}``, open |

!!! note "Sign of the pressure"
    Here ``p`` is *minus* the physical pressure. This sign makes the system symmetric.

The weak form with test functions ``\mathbf{v}`` and ``q`` is

```math
\int_\Omega \nabla\mathbf{v}:\nabla\mathbf{u} + p\,\nabla\cdot\mathbf{v}\,\mathrm{d}\Omega = 0, \qquad
\int_\Omega q\,\nabla\cdot\mathbf{u}\,\mathrm{d}\Omega = 0.
```

## Defining the physics

The kernels have the structure of Tutorial 7. The problem is linear and has no properties.

```@example stokes
using AlgebraicMultigrid
using FiniteElementContainers
using Gmsh
using Krylov
using LinearAlgebra
using SparseArrays
using Tensors

struct Stokes <: AbstractPhysics{4, 0, 0} end
struct Velocity <: AbstractPhysics{3, 0, 0} end
struct Pressure <: AbstractPhysics{1, 0, 0} end

const form = ThreeDimensional()
const identity_2 = one(Tensor{2, 3, Float64, 9})
const identity_4 = one(Tensor{4, 3, Float64, 81})

function FiniteElementContainers.residual(
    ::Stokes, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    ∇u_q = modify_field_gradients(form, interpolate_field_gradients(Velocity(), interps_u, u_el[1]))
    p_q = interpolate_field_values(Pressure(), interps_p, u_el[2])[1]

    G_q = discrete_gradient(form, interps_u.∇N_X)
    R_u = interps_u.JxW * G_q * extract_stress(form, ∇u_q + p_q * identity_2)
    R_p = interps_p.JxW * tr(∇u_q) * interps_p.N
    return R_u, R_p
end

function FiniteElementContainers.stiffness(
    ::Stokes, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    G_q = discrete_gradient(form, interps_u.∇N_X)
    N_p, JxW = interps_p.N, interps_u.JxW
    K_uu = JxW * G_q * extract_stiffness(form, identity_4) * G_q'
    K_up = JxW * G_q * extract_stress(form, identity_2) * N_p'
    return (K_uu, K_up), (K_up', zero(N_p * N_p'))
end
nothing # hide
```

## The preconditioner

With ``\mathbf{K}_{pp} = \mathbf{0}`` the matrix has positive and negative eigenvalues. MINRES can handle that, but needs many iterations without
a preconditioner, and the preconditioner has to be positive definite. A good choice is

```math
\mathbf{A} = \begin{bmatrix} \mathbf{K}_{uu} & \mathbf{K}_{up} \\ \mathbf{K}_{up}^T & \mathbf{0} \end{bmatrix}, \qquad
\mathbf{P} = \begin{bmatrix} \mathbf{K}_{uu} & \mathbf{0} \\ \mathbf{0} & \mathbf{M}_{p} \end{bmatrix},
```

where ``\mathbf{M}_p`` is the mass matrix of the pressure. It is another kernel with the arguments of `stiffness`:

```@example stokes
function preconditioner(
    ::Stokes, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    G_q = discrete_gradient(form, interps_u.∇N_X)
    N_p, JxW = interps_p.N, interps_u.JxW
    K_uu = JxW * G_q * extract_stiffness(form, identity_4) * G_q'
    K_up = zero(G_q * extract_stress(form, identity_2) * N_p')
    return (K_uu, K_up), (K_up', JxW * N_p * N_p')
end
nothing # hide
```

## Mesh and boundary conditions

The mesh file is [`channel.geo`](../assets/channel.geo). As in Tutorial 7, quadratic velocities and linear pressures form
Taylor-Hood elements.

```@example stokes
mesh_u = UnstructuredMesh("channel.geo")
mesh_p = linear_mesh(mesh_u)
u = VectorFunction(FunctionSpace(mesh_u, H1Field, Lagrange; q_degree = 2), "velocity")
pressure = ScalarFunction(FunctionSpace(mesh_p, H1Field, Lagrange; q_degree = 2), "pressure")

zero_bc(x, t) = 0.0
inflow(x, t) = -sin(π * x[2])
components = ("velocity_x", "velocity_y", "velocity_z")
dbcs = [
    [DirichletBC(c, zero_bc; sideset_name = side) for side in ("bottom", "top") for c in components];
    DirichletBC("velocity_x", inflow; sideset_name = "right");
    [DirichletBC(c, zero_bc; sideset_name = "right") for c in components[2:3]]
]

physics = Stokes()
asm = BlockSparseMatrixAssembler((u, pressure))
p = create_parameters(
    (mesh_u, mesh_p), asm, physics, create_properties(physics);
    dirichlet_bcs = dbcs
)
length(create_unknowns(asm))
```

## Assembling both matrices

The residual for zero unknowns contains the effect of the boundary values, so ``-\mathbf{R}`` is the right hand side.
Constrained dofs are not part of the system, which keeps both matrices symmetric.

```@example stokes
update_bc_values!(p, asm)
Uu = create_unknowns(asm)

assemble_vector!(asm, residual, Uu, p)
b = -residual(asm)

assemble_stiffness!(asm, stiffness, Uu, p)
A = copy(stiffness(asm))

assemble_stiffness!(asm, preconditioner, Uu, p)
P = dropzeros(stiffness(asm))

@assert norm(A - A') < 1e-12 * norm(A) && isposdef(Symmetric(P)) # hide
nnz(A), nnz(P)
```

The `copy` is needed, because the second assembly overwrites the storage of the first.

## Solving

Solving with ``\mathbf{P}`` exactly would be expensive. One cycle of algebraic multigrid (AMG) is a cheap approximation:

```@example stokes
multigrid = aspreconditioner(smoothed_aggregation(P))
x, stats = minres(A, b; M = multigrid, ldiv = true, atol = 0.0, rtol = 1e-10, itmax = 1000)
@assert stats.solved && stats.niter < 200 # hide
stats.solved, stats.niter
```

`ldiv = true` tells Krylov.jl that the preconditioner is applied with `ldiv!`. Assembling the residual with the solution
also writes it to `p.field`:

```@example stokes
Uu .= x
assemble_vector!(asm, residual, Uu, p)
@assert norm(residual(asm)) < 1e-7 * norm(b) # hide
norm(residual(asm)) / norm(b)
```

The preconditioner makes a large difference. These are the iterations for `n` subdivisions along each edge, which is set in
`channel.geo`:

| `n` | Unknowns | With AMG | Without preconditioner |
|:--|:--|:--|:--|
| 4 | 1637 | 102 | 1161 |
| 8 | 12969 | 156 | 2111 |
| 12 | 43597 | 179 | 1535 |
| 16 | 103121 | 189 | 1798 |

!!! note "Why not IterativeLinearSolver?"
    `IterativeLinearSolver(asm, :minres)` solves the same system, but does not take a preconditioner yet.

## Writing and plotting

```@example stokes
for (mesh, func, U, file) in (
    (mesh_u, u, p.field[1], "stokes_velocity.e"),
    (mesh_p, pressure, p.field[2], "stokes_pressure.e")
)
    pp = PostProcessor(mesh, file, func)
    write_times(pp, 1, 0.0)
    write_field(pp, 1, names(func), U)
    close(pp)
end
```

![Speed in two sections and pressure of the Stokes flow](assets/stokes_flow.png)

*Left and middle: speed and direction of the flow in the planes ``z = 1/2`` and ``y = 1/2``. Right: physical pressure ``-p`` in the plane ``z = 1/2``.*

The fluid enters on the right with the speed ``\sin(\pi y)`` and is held back by the walls. The sides ``z = 0`` and ``z = 1`` are open, so almost two thirds
of it leave there, and the rest flows straight through to the left side. The pressure is highest at the inflow.

In ParaView, open `stokes_velocity.e`, click *Apply*, and use the filters *Slice* and *Glyph*. ParaView combines the components to the vector `velocity_`.

## Exercises

- Close the sides with `DirichletBC("velocity_z", zero_bc; sideset_name = side)` for `"back"` and `"front"`, and use the inflow
  ``-4y(1 - y)``. The result is the Poiseuille flow ``u_x = -4y(1 - y)``, ``p = -8x``, which these elements represent exactly. Check it.
- Replace AMG by the diagonal of ``\mathbf{P}``, i.e. `M = Diagonal(diag(P))`, and compare the iterations.
- Solve with `A \ b` and compare the time and the solution for several `n`.
