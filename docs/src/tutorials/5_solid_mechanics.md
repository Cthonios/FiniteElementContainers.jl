```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 5: Solid mechanics

You will learn how to

- solve for a displacement vector,
- use a formulation to write one kernel for plane strain and 3D,
- get stress and tangent by differentiating a strain energy,
- apply a traction and check the result against a benchmark,
- give every element its own material properties.

## The problem

Cook's membrane is a tapered panel, clamped on the left and loaded by a shear traction on the right. We
look for the displacement ``\mathbf{u}`` with

```math
-\nabla\cdot\boldsymbol{\sigma} = \mathbf{0}, \qquad
\boldsymbol{\sigma} = \frac{\partial\psi}{\partial\boldsymbol{\varepsilon}}, \qquad
\psi = \tfrac{1}{2}\lambda\operatorname{tr}(\boldsymbol{\varepsilon})^2 + \mu\,\boldsymbol{\varepsilon}:\boldsymbol{\varepsilon}, \qquad
\boldsymbol{\varepsilon} = \tfrac{1}{2}\left(\nabla\mathbf{u} + \nabla\mathbf{u}^T\right).
```

With a traction ``\bar{\mathbf{t}}`` on ``\Gamma_t`` the weak form is

```math
\int_\Omega \nabla\mathbf{v}:\boldsymbol{\sigma}\,\mathrm{d}\Omega - \int_{\Gamma_t}\mathbf{v}\cdot\bar{\mathbf{t}}\,\mathrm{d}\Gamma = 0.
```

The kernel only contains the first integral. The second is a boundary condition.

## Defining the physics

The physics stores a *formulation*, which relates the 2D or 3D finite element quantities to 3D
tensors. The number of fields `NF` is taken from it: two for `PlaneStrain()` and three for
`ThreeDimensional()`. The material has two properties, ``\lambda`` and ``\mu``. They are not part of the physics.

```@example mechanics
using FiniteElementContainers
using Gmsh
using StaticArrays
using Tensors

struct LinearElasticity{
    NF, Form <: AbstractElementFormulation{<:Any, NF}
} <: AbstractPhysics{NF, 2, 0}
    formulation::Form
end

function FiniteElementContainers.create_properties(::LinearElasticity, inputs)
    (; E, ν) = inputs
    λ = E * ν / ((1 + ν) * (1 - 2ν))
    μ = E / (2 * (1 + ν))
    return [λ, μ]
end

function strain_energy(∇u, props)
    λ, μ = props[1], props[2]
    ε = symmetric(∇u)
    return λ * tr(ε)^2 / 2 + μ * (ε ⊡ ε)
end
nothing # hide
```

`create_properties(physics, inputs)` converts the constants you would look up in a table to the ones the kernels use. It is optional: the
properties are just a vector of `NP` numbers.

`Tensors.jl` differentiates the energy: once for the stress and twice for the tangent.

```@example mechanics
function FiniteElementContainers.residual(
    physics::LinearElasticity, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    form = physics.formulation
    ∇u_q = modify_field_gradients(form, interpolate_field_gradients(physics, interps, u_el))
    P_q = Tensors.gradient(z -> strain_energy(z, props_el), ∇u_q)
    G_q = discrete_gradient(form, ∇N_X)
    return JxW * G_q * extract_stress(form, P_q)
end

function FiniteElementContainers.stiffness(
    physics::LinearElasticity, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    form = physics.formulation
    ∇u_q = modify_field_gradients(form, interpolate_field_gradients(physics, interps, u_el))
    A_q = Tensors.hessian(z -> strain_energy(z, props_el), ∇u_q)
    G_q = discrete_gradient(form, ∇N_X)
    return JxW * G_q * extract_stiffness(form, A_q) * G_q'
end
```

- `modify_field_gradients` expands ``\nabla\mathbf{u}`` to a 3D tensor, with zeros out of plane for plane strain.
- `extract_stress` and `extract_stiffness` pick the components the formulation needs.
- `discrete_gradient` is the matrix ``\mathbf{G}`` (often called ``\mathbf{B}^T``) that multiplies the stress.

Because only `strain_energy` knows about the material, a hyperelastic material is a one-function
change.

## Mesh and boundary conditions

The mesh file is [`cooks_membrane.geo`](../assets/cooks_membrane.geo).

```@example mechanics
mesh = UnstructuredMesh("cooks_membrane.geo")
```

`VectorFunction` appends `_x`, `_y` and `_z` to the name, one for each dimension.

```@example mechanics
u = VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "displ")
```

Each component is clamped separately. A unit force is spread over the right side, which is
16 long.

```@example mechanics
fixed(x, t) = 0.0
dbcs = [
    DirichletBC("displ_x", fixed; sideset_name = "left"),
    DirichletBC("displ_y", fixed; sideset_name = "left")
]

traction(x, t) = SVector{2, Float64}(0.0, 1 / 16)
nbcs = [NeumannBC("displ_x", (x, t) -> -traction(x, t), "right")]
nothing # hide
```

Two things are easy to get wrong here:

- `NeumannBC` *adds* ``\int \mathbf{v}\cdot\mathbf{h}`` to the residual for the function ``\mathbf{h}`` you pass,
  so a traction needs a minus sign. See [Boundary conditions](@ref).
- The function returns all components at once, so add one `NeumannBC` per side set and not one per component.

## Solving

The benchmark value is for plane *stress* with ``E = 1`` and ``\nu = 1/3``. Plane strain
gives the same in-plane solution with ``E' = E(1 + 2\nu)/(1 + \nu)^2 = 15/16`` and
``\nu' = \nu/(1 + \nu) = 1/4``.

```@example mechanics
physics = LinearElasticity(PlaneStrain())
props = create_properties(physics, (E = 15 / 16, ν = 1 / 4))

asm = SparseMatrixAssembler(u)
p = create_parameters(
    mesh, asm, physics, props;
    dirichlet_bcs = dbcs, neumann_bcs = nbcs
)
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
evolve!(integrator, p)
integrator.failed[]
```

The reference value of the vertical displacement at the middle of the right side,
``(48, 52)``, is about 23.96.

```@example mechanics
X = mesh.nodal_coords
tip = argmin(n -> hypot(X[1, n] - 48, X[2, n] - 52), axes(X, 2))
@assert isapprox(p.field[2, tip], 23.96; rtol = 1e-2) # hide
tip_uniform = p.field[2, tip]
```

```@example mechanics
pp = PostProcessor(mesh, "cooks_membrane.e", u)
write_times(pp, 1, 0.0)
write_field(pp, 1, names(u), p.field)
close(pp)
```

ParaView recognizes `displ_x` and `displ_y` as a vector and can show the deformed shape.

![Deformed membrane](assets/cooks_membrane.png)

## Different properties in every element

Because the physics does not contain the properties, each element can have its own without touching the kernels. Pass a matrix with one
*column* per element for the block. Here a disk in the middle of the membrane is ten times stiffer:

```@example mechanics
conns = mesh.element_conns["membrane"]
function young(e)
    x, y = sum(X[:, conns[:, e]]; dims = 2) / size(conns, 1) # center of the element
    return hypot(x - 24, y - 37) < 10 ? 10 * 15 / 16 : 15 / 16
end
element_props = stack(create_properties(physics, (E = young(e), ν = 1 / 4)) for e in axes(conns, 2))
size(element_props)
```

Nothing else changes:

```@example mechanics
p = create_parameters(
    mesh, asm, physics, Dict("membrane" => element_props);
    dirichlet_bcs = dbcs, neumann_bcs = nbcs
)
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
evolve!(integrator, p)
@assert !integrator.failed[] && 10 < p.field[2, tip] < 0.98 * tip_uniform # hide
tip_uniform, p.field[2, tip]
```

The stiff disk reduces the displacement. In the same way you can seed random properties or properties from a measurement. See
[Parameters](@ref) for several blocks.

## The same physics in 3D

Only the formulation, the mesh and the length of the vectors change. Here a cube is
stretched by 1 % while free to contract sideways, so the sides move by ``-0.01\,\nu``.

```@example mechanics
mesh = StructuredMesh("hex", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (4, 4, 4))
u = VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "displ")
physics = LinearElasticity(ThreeDimensional())
props = create_properties(physics, (E = 1.0, ν = 0.3))

stretch(x, t) = 0.01
dbcs = [
    DirichletBC("displ_x", fixed; sideset_name = "left"),
    DirichletBC("displ_x", stretch; sideset_name = "right"),
    DirichletBC("displ_y", fixed; sideset_name = "bottom"),
    DirichletBC("displ_z", fixed; sideset_name = "back")
]
asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)
evolve!(QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm))), p)
@assert maximum(abs, p.field[2, :]) ≈ 0.003 && maximum(abs, p.field[3, :]) ≈ 0.003 # hide
maximum(abs, p.field[2, :])
```

## Exercises

- Change `n` in `cooks_membrane.geo` and watch the tip displacement converge.
- Replace `strain_energy` by a neo-Hookean energy with ``\mathbf{F} = \mathbf{I} + \nabla\mathbf{u}`` and apply
  the load in several steps, with a traction proportional to `t`.
