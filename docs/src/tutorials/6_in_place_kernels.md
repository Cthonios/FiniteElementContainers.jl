```@meta
CurrentModule = FiniteElementContainers
```

# Tutorial 6: In-place kernels

You will learn how to

- write `residual!` and `stiffness!`, which add directly to the global arrays,
- write `stiffness_action!` for matrix-free methods,
- test kernels against each other,
- plot the deformed shape and the stress-stretch curve,
- decide when in-place kernels are worth it.

It builds on [Tutorial 5](@ref "Tutorial 5: Solid mechanics").

## Two kinds of kernels

The kernels in the previous tutorials return the contribution of *one quadrature point* as a static vector or matrix.
The package sums these and adds the result to the global arrays. For a `Hex8` with three displacements, the stiffness contribution is a
``24 \times 24`` matrix.

In-place kernels are called once per *element*. They loop over the quadrature points and add to the global arrays
themselves, so no static array of the size of the element is needed.

| | Static kernels | In-place kernels |
|:--|:--|:--|
| Functions | `residual`, `stiffness`, ... | `residual!`, `stiffness!`, ... |
| Called per | quadrature point | element |
| Result | returned | added to the first argument |
| State variables | `state_old_q`, `state_new_q` | `states`, for the whole element |
| Assembler | default | `use_inplace_methods = true` |

## The problem

A cube of neo-Hookean rubber is stretched by 50 % and can contract freely sideways. With
``\mathbf{F} = \mathbf{I} + \nabla\mathbf{u}`` and ``J = \det\mathbf{F}`` the strain energy is

```math
\psi = \frac{\kappa}{2}\left(\frac{J^2 - 1}{2} - \ln J\right) + \frac{\mu}{2}\left(J^{-2/3}\,\mathbf{F}:\mathbf{F} - 3\right).
```

```@example inplace
using FiniteElementContainers
using Gmsh
using LinearAlgebra
using ReferenceFiniteElements: num_cell_quadrature_points
using Tensors

struct NeoHookean{
    NF, Form <: AbstractElementFormulation{<:Any, NF}
} <: AbstractPhysics{NF, 2, 0}
    formulation::Form
    κ::Float64
    μ::Float64
end

FiniteElementContainers.create_properties(physics::NeoHookean) = [physics.κ, physics.μ]

@inline function strain_energy(∇u, props)
    κ, μ = props[1], props[2]
    F = ∇u + one(∇u)
    J = det(F)
    return κ / 2 * ((J^2 - 1) / 2 - log(J)) + μ / 2 * (J^(-2 / 3) * (F ⊡ F) - 3)
end
nothing # hide
```

## The residual

```@example inplace
@inline function FiniteElementContainers.residual!(
    R_el, physics::NeoHookean, ref_fe, x_el, t, dt,
    props_el, states, u_el, u_el_old
)
    form = physics.formulation
    for q in 1:num_cell_quadrature_points(ref_fe)
        (; ∇N_X, JxW) = interps = map_interpolants(ref_fe, x_el, q)
        ∇u_q = modify_field_gradients(form, interpolate_field_gradients(physics, interps, u_el))
        P_q = Tensors.gradient(z -> strain_energy(z, props_el), ∇u_q)
        R_el += gradients_contribution(form, ∇N_X, JxW * P_q)
    end
    return nothing
end
```

Compared to the static kernel of Tutorial 5:

- The output `R_el` comes first, and `props_el` and `states` come *before* `u_el`.
- `map_interpolants` takes the reference element and the number of the quadrature point.
- `gradients_contribution` replaces `discrete_gradient` and `extract_stress`. It takes the stress tensor
  and computes ``\mathbf{G}\mathbf{P}`` without forming ``\mathbf{G}``.
- The kernel returns `nothing`.

!!! warning "Only use += and -= on the output"
    `R_el` is a view of the global vector, and `R_el += ...` is overloaded to add to it in place. `R_el = ...` only
    rebinds the local name, so the contribution is silently lost.

## The stiffness

The stiffness has the same structure, with the tangent instead of the stress:

```@example inplace
@inline function FiniteElementContainers.stiffness!(
    K_el, physics::NeoHookean, ref_fe, x_el, t, dt,
    props_el, states, u_el, u_el_old
)
    form = physics.formulation
    for q in 1:num_cell_quadrature_points(ref_fe)
        (; ∇N_X, JxW) = interps = map_interpolants(ref_fe, x_el, q)
        ∇u_q = modify_field_gradients(form, interpolate_field_gradients(physics, interps, u_el))
        A_q = Tensors.hessian(z -> strain_energy(z, props_el), ∇u_q)
        K_el += gradients_and_gradients_contribution(form, ∇N_X, JxW * A_q)
    end
    return nothing
end
```

There is a contribution for each common term of a weak form:

| Function | Adds |
|:--|:--|
| `gradients_contribution(form, ∇N_X, P)` | ``\nabla\mathbf{v}:\mathbf{P}`` |
| `values_contribution(form, N, f)` | ``\mathbf{v}\cdot\mathbf{f}`` |
| `gradients_and_gradients_contribution(form, ∇N_X, A)` | ``\nabla\mathbf{v}:\mathbf{A}:\nabla\mathbf{u}`` |
| `values_and_values_contribution(form, N, ρ)` | ``\rho\,\mathbf{v}\cdot\mathbf{u}`` |

[Formulations](@ref) lists them all. You can also add an ordinary static vector or matrix, as in the scalar example in
[Physics](@ref).

## Solving

The only change to the script is `use_inplace_methods = true`. The solvers then call `residual!` and `stiffness!`.
The mesh file is [`cube.geo`](../assets/cube.geo).

```@example inplace
mesh = UnstructuredMesh("cube.geo")
u = VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "displ")
physics = NeoHookean(ThreeDimensional(), 10.0, 1.0)

fixed(x, t) = 0.0
stretch(x, t) = 0.5 * t
dbcs = [
    DirichletBC("displ_x", fixed; sideset_name = "left"),
    DirichletBC("displ_x", stretch; sideset_name = "right"),
    DirichletBC("displ_y", fixed; sideset_name = "bottom"),
    DirichletBC("displ_z", fixed; sideset_name = "back")
]

asm = SparseMatrixAssembler(u; use_inplace_methods = true)
p = create_parameters(
    mesh, asm, physics, create_properties(physics);
    dirichlet_bcs = dbcs, times = TimeStepper(0.0, 1.0, 10)
)
integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))

pp = PostProcessor(mesh, "stretched_cube.e", u)
right = findall(≈(1.0), p.coords[1, :])
stretches, forces = [1.0], [0.0]
for n in 1:10
    evolve!(integrator, p)
    @assert !integrator.failed[] # hide
    write_times(pp, n, FiniteElementContainers.current_time(p))
    write_field(pp, n, names(u), p.field)

    # reaction force on the right side
    assemble_vector!(asm, residual!, integrator.solution, p)
    push!(stretches, 1 + p.field[1, right[1]])
    push!(forces, sum(asm.residual_storage[1, right]))
end
close(pp)
integrator.failed[]
```

The stretch is applied in ten steps. With too large a step the first Newton iteration inverts elements, and `log(J)` throws a
`DomainError`.

The deformation is uniform, so the result can be checked by hand. The sideways stretch ``\lambda_t`` follows from the
displacement, and the sideways stress has to vanish because those sides are free:

```@example inplace
λt = 1 + minimum(p.field[2, :])
∇u = Tensor{2, 3, Float64, 9}((0.5, 0, 0, 0, λt - 1, 0, 0, 0, λt - 1))
P = Tensors.gradient(z -> strain_energy(z, create_properties(physics)), ∇u)
@assert abs(P[2, 2]) < 1e-8 && P[1, 1] > 0.1 # hide
(λt = λt, P_axial = P[1, 1], P_lateral_is_zero = abs(P[2, 2]) < 1e-8)
```

## Plotting the result

![Deformed cube and stress-stretch curve](assets/stretched_cube.png)

*Left: the deformed cube, with the original outline dashed. Right: nominal axial stress, i.e. force per original area.*

**The deformed shape.** Open `stretched_cube.e` in ParaView and click *Apply*. ParaView combines `displ_x`, `displ_y` and `displ_z` to the vector `displ_` and, by
default, applies it to the mesh. Choose the component *Y* of `displ_` to color by the contraction, and press play to see all ten steps.

**The curve.** `asm.residual_storage` has the internal force on *every* dof, also on constrained ones. Its sum over the right side is the
reaction force. The area is 1, so this is also the nominal stress, and the last value has to equal `P_axial`:

```@example inplace
@assert forces[end] ≈ P[1, 1] # hide
forces[end] ≈ P[1, 1]
```

Plot the curve with your favorite package, for example with [Plots.jl](https://docs.juliaplots.org):

```julia
using Plots
plot(stretches, forces; marker = :circle, xlabel = "stretch", ylabel = "nominal stress")
```

The curve gets flatter as the cube is stretched, because its cross section shrinks.

## Matrix-free action

Iterative solvers only need the product ``\mathbf{K}\mathbf{v}``. `stiffness_action!` computes it without storing ``\mathbf{K}``. It
takes the element values `v_el` as a last argument, and multiplying a matrix contribution by `v_el` gives its action:

```@example inplace
@inline function FiniteElementContainers.stiffness_action!(
    Kv_el, physics::NeoHookean, ref_fe, x_el, t, dt,
    props_el, states, u_el, u_el_old, v_el
)
    form = physics.formulation
    for q in 1:num_cell_quadrature_points(ref_fe)
        (; ∇N_X, JxW) = interps = map_interpolants(ref_fe, x_el, q)
        ∇u_q = modify_field_gradients(form, interpolate_field_gradients(physics, interps, u_el))
        A_q = Tensors.hessian(z -> strain_energy(z, props_el), ∇u_q)
        Kv_el += gradients_and_gradients_contribution(form, ∇N_X, JxW * A_q) * v_el
    end
    return nothing
end
```

Assemble it with `assemble_matrix_action!` and get the result with `hvp`. An assembler made by `as_matrix_free` does not
allocate any matrices:

```@example inplace
asm_mf = as_matrix_free(asm)
Uu = integrator.solution
Vu = rand(length(Uu))
assemble_matrix_action!(asm_mf, stiffness_action!, Uu, Vu, p)
Kv = copy(hvp(asm_mf, Vu))
length(Kv)
```

## Testing the kernels

Three kernels that describe the same physics can check each other. The action has to agree with the matrix, and the
matrix with a finite difference of the residual:

```@example inplace
assemble_stiffness!(asm, stiffness!, Uu, p)
action_error = norm(stiffness(asm) * Vu - Kv) / norm(Kv)

h = 1e-6
assemble_vector!(asm, residual!, Uu + h * Vu, p)
R_plus = copy(residual(asm))
assemble_vector!(asm, residual!, Uu - h * Vu, p)
R_minus = copy(residual(asm))
tangent_error = norm((R_plus - R_minus) / 2h - Kv) / norm(Kv)

@assert action_error < 1e-12 && tangent_error < 1e-6 # hide
action_error < 1e-12, tangent_error < 1e-6
```

Do this for every new material. A wrong tangent often still converges, only slowly.

!!! note "Match the kernel and the assembler"
    If you call the assembly functions yourself, pass `residual!` to an in-place assembler and `residual` to a default one.
    Mixing them gives a `MethodError`.

## Are they worth it?

It depends on the kernel, so measure your own. For the kernels above and static kernels of the same material, on a mesh of 8000 `Hex8`
elements and one CPU thread, `residual!` was about 1.7 times as fast as `residual`. The stiffness took
about the same time both ways, because most of it goes into differentiating the strain energy.

[Performance](@ref) has timings for kernels with a tangent derived by hand, where the stiffness also gains a little.

A good order of work is

1. write static kernels, which are shorter and easier to debug,
2. profile the application,
3. write in-place versions of the kernels that matter, and compare them to the static ones.

Some features only exist for static kernels: `energy`, `lumped_mass` and `assemble_matrix_free_action!`.

## Exercises

- Write `mass!` with `values_and_values_contribution` and a density, and check that ``\mathbf{v}^T\mathbf{M}\mathbf{v}`` is the mass of the
  cube if ``\mathbf{v}`` is a uniform motion in ``x``. Use an assembler for a problem without boundary conditions.
- Write static versions of the kernels and time both with `@elapsed`.
- Use `hvp` in a conjugate gradient solver, for example from Krylov.jl.
