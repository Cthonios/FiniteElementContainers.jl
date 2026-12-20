```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 2: Advection-diffusion equation

You will learn how to

- pass coefficients to the kernels as properties,
- handle a problem with a non-symmetric stiffness,
- choose a suitable iterative solver.

This is the same problem as [example 2](https://mooseframework.inl.gov/examples/ex02_kernel.html)
of MOOSE. Read [Tutorial 1](@ref "Tutorial 1: Poisson equation") first.

## The problem

```math
-\Delta u + \mathbf{v}\cdot\nabla u = 0,
```

with a constant velocity ``\mathbf{v} = (0, 0, 1)``, ``u = 1`` at the bottom of a mug and
``u = 0`` at the top. On the rest of the boundary we have the natural condition ``\nabla u \cdot \mathbf{n} = 0``.

The weak form is

```math
\int_\Omega \left(\nabla w \cdot \nabla u + w\,\mathbf{v}\cdot\nabla u\right)\mathrm{d}\Omega = 0,
```

which gives

```math
R_a = \int_\Omega \left(\nabla N_a \cdot \nabla u + N_a\, \mathbf{v}\cdot\nabla u\right)\mathrm{d}\Omega,
\qquad
K_{ab} = \int_\Omega \left(\nabla N_a \cdot \nabla N_b + N_a\, \mathbf{v}\cdot\nabla N_b\right)\mathrm{d}\Omega.
```

The second term of ``K_{ab}`` changes when ``a`` and ``b`` are swapped, so the stiffness is not symmetric.

## Defining the physics

The physics says *which* equation is solved. The values of its coefficients are *properties*. They are not stored in the physics but passed to
`create_parameters`, and the kernels receive them in `props_el`. The same physics then works for any velocity, also for one
that differs between blocks or elements, as [Tutorial 5](@ref "Tutorial 5: Solid mechanics") shows.

Here the properties are the components of the velocity, so their number `NP` is the dimension `ND`.

```@example advection
using FiniteElementContainers
using LinearAlgebra
using StaticArrays

struct AdvectionDiffusion{ND} <: AbstractPhysics{1, ND, 0}
end

function velocity(::AdvectionDiffusion{ND}, props_el) where ND
    return SVector{ND, Float64}(ntuple(i -> props_el[i], Val(ND)))
end

function FiniteElementContainers.residual(
    physics::AdvectionDiffusion, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; N, ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    ∇u_q = unpack_field(interpolate_field_gradients(physics, interps, u_el), 1)
    v = velocity(physics, props_el)
    return JxW * (∇N_X * ∇u_q + dot(v, ∇u_q) * N)
end

function FiniteElementContainers.stiffness(
    physics::AdvectionDiffusion, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; N, ∇N_X, JxW) = map_interpolants(interps, x_el)
    v = velocity(physics, props_el)
    return JxW * (∇N_X * ∇N_X' + N * (∇N_X * v)')
end
```

!!! tip "Order of the indices"
    Rows of the stiffness belong to the test function and columns to the unknown.
    `N * (∇N_X * v)'` is ``N_a (\mathbf{v}\cdot\nabla N_b)``. Its transpose
    would be wrong, which only shows in non-symmetric problems.

## Solving

```@example advection
mesh = UnstructuredMesh("mug.e")
V = FunctionSpace(mesh, H1Field, Lagrange)
u = ScalarFunction(V, "u")

physics = AdvectionDiffusion{3}()
props = [0.0, 0.0, 1.0]

one_bc(x, t) = 1.0
zero_bc(x, t) = 0.0
dbcs = [
    DirichletBC("u", one_bc; sideset_name = "bottom"),
    DirichletBC("u", zero_bc; sideset_name = "top")
]

asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)
nothing # hide
```

The conjugate gradient method requires a symmetric matrix, so we use GMRES.

```@example advection
integrator = QuasiStaticIntegrator(NewtonSolver(IterativeLinearSolver(asm, :gmres)))
evolve!(integrator, p)
@assert !integrator.failed[] # hide
@assert all(x -> -1e-6 < x < 1 + 1e-6, p.field) # hide

pp = PostProcessor(mesh, "advection_diffusion.e", u)
write_times(pp, 1, 0.0)
write_field(pp, 1, names(u), p.field)
close(pp)

extrema(p.field)
```

![Advection-diffusion solution](assets/advection_diffusion_mug.png)

Compared to the pure diffusion of tutorial 1, the flow carries the value at the bottom
further up the mug.

## Exercises

- Reverse the velocity. Which way does the solution shift?
- Increase the velocity to 50. The solution starts to oscillate because the Galerkin
  method is not stable when advection dominates on a coarse mesh.
