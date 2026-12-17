# Physics
# Writing Your First Physics Model

The central abstraction in **FiniteElementContainers** is the `AbstractPhysics` interface.

A physics object describes **what equations should be solved**, while the finite element framework handles

* element loops,
* quadrature,
* interpolation,
* sparse assembly,
* MPI parallelism,
* and solver infrastructure.

As a developer, you only write the **local element operators**.

The easiest way to understand the interface is by implementing Poisson's equation and then extending the same ideas to nonlinear solid mechanics.

---

## Defining a new physics type

Every physics model inherits from `AbstractPhysics`.

```julia
struct Poisson{F<:Function} <: AbstractPhysics{1,0,0}
    func::F
end
```

The type parameters

```julia
AbstractPhysics{NF,NP,NS}
```

specify

| Parameter | Meaning                       |
| --------- | ----------------------------- |
| `NF`      | Number of unknown fields      |
| `NP`      | Number of material properties |
| `NS`      | Number of state variables     |

For Poisson,

```julia
AbstractPhysics{1, 0, 0}
```

means

* one scalar unknown
* no material parameters
* no internal state.

By comparison, a nonlinear solid mechanics implementation would be more complicated and
below is an example

```julia
struct SolidMechanics{NF, NP, NS, Form, Model} <: AbstractPhysics{NF,NP,NS}
    formulation::Form
    constitutive_model::Model
end
```

which contains both the kinematic formulation and constitutive law for convenience.

---

## Properties

Physics with material parameters overload

```julia
create_properties(physics, inputs)
```

For solid mechanics,

```julia
function create_properties(physics::SolidMechanics, inputs)
    density = inputs["density"]
    mat_props =
        ConstitutiveModels.initialize_props(
            physics.constitutive_model,
            inputs
        )
    return pushfirst!(Array(mat_props), density)
end
```

constructs the material property vector from the application input file.

The Poisson problem has no material properties, so no implementation is required.

---

# State variables

History-dependent constitutive models must initialize their internal variables.

In our solid mechanics example, we'll simply forward this to a constitutive model from the package [ConstitutiveModels.jl](https://github.com/cthonios/ConstitutiveModels.jl),

```julia
function create_initial_state(physics::SolidMechanics)
    return ConstitutiveModels.initialize_state(physics.constitutive_model)
end
```

while Poisson uses the default empty state,

```julia
SVector{0, Float64}()
```

because it has no history variables.

---

# Solution interpolation

Nearly every element kernel begins the same way.

```julia
interps = map_interpolants(interps, x_el)
```
which takes the reference element interpolants stored in ``interps`` and maps them to the current element coordinates. 

Once interpolants are properly mapped once can interpolate the element level solution field to the current quadrature point with one of the following methods
```julia
u_q = interpolate_field_values(physics, interps, u_el)
```
or
```julia
∇u_q = interpolate_field_gradients(physics, interps, u_el)
```
or
```julia
u_q, ∇u_q = interpolate_field_values_and_gradients(physics, interps, u_el)
```

These helper functions evaluate the finite element solution at the current quadrature point.

You never need to manually evaluate basis functions.

---

# Energy example

The Poisson energy is remarkably simple.

```julia
function energy(
    physics,
    interps,
    x_el,
    t,
    dt,
    u_el,
    u_el_old,
    state_old_q,
    state_new_q,
    props_el
)
    interps = map_interpolants(interps,x_el)
    (; X_q, JxW) = interps
    u_q, ∇u_q = interpolate_field_values_and_gradients(physics, interps, u_el)

    e_q = 0.5 * dot(∇u_q, ∇u_q) - dot(u_q,physics.func(X_q, 0))

    return JxW * e_q
end
```

The framework automatically integrates these quadrature contributions over the element.

For nonlinear solid mechanics the implementation looks almost identical, but instead we leverage ``ConstitutiveModels.jl``

```julia
∇u_q = interpolate_field_gradients(physics, interps, u_el)
ψ_q =
    ConstitutiveModels.helmholtz_free_energy(
        physics.constitutive_model,
        props,
        dt,
        ∇u_q,
        θ,
        state_old_q,
        state_new_q
    )

return JxW*ψ_q
```

The only difference is that the constitutive model supplies the strain energy density.

---

# Residual example

The residual defines the weak form of the PDE.

For Poisson,

```julia
∇u_q =
    interpolate_field_gradients(
        physics,
        interps,
        u_el
    )

R_q =
    ∇u_q*∇N_X'
    -
    N'*physics.func(X_q,0)

return JxW*R_q[:]
```

which corresponds directly to

[
\int
\nabla u\cdot\nabla v
---------------------

fv
,d\Omega.
]

For solid mechanics the same pattern appears,

```julia
P_q =
    ConstitutiveModels.pk1_stress(
        physics.constitutive_model,
        props,
        dt,
        ∇u_q,
        θ,
        state_old_q,
        state_new_q
    )

G_q =
    discrete_gradient(
        physics.formulation,
        ∇N_X
    )

return JxW*(G_q*P_q)
```

The only difference is replacing the Laplacian operator with a constitutive stress tensor.

---

# Tangent/Jacobian example

Newton solvers require the element Jacobian.

For Poisson,

```julia
K_q =
    ∇N_X*∇N_X'

return JxW*K_q
```

which is simply the Laplace operator.

Solid mechanics follows exactly the same pattern,

```julia
A_q =
    ConstitutiveModels.material_tangent(
        physics.constitutive_model,
        props,
        dt,
        ∇u_q,
        θ,
        state_old_q,
        state_new_q
    )

G_q =
    discrete_gradient(
        physics.formulation,
        ∇N_X
    )

return
    JxW*
    G_q*
    extract_stiffness(
        physics.formulation,
        A_q
    )*
    G_q'
```

The finite element framework assembles these local matrices into the global tangent matrix automatically.

---

# Mass

Transient problems implement

```julia
mass(...)
```

The Poisson implementation constructs

```julia
M_el =
    N*N'
```

while solid mechanics simply multiplies by density,

```julia
ρ = props_el[1]

return
    JxW*
    ρ*
    M_el
```

No global assembly logic is required.

---

# Matrix-Free Operators

For large-scale problems it is often preferable to compute

[
Kv
]

instead of assembling

[
K.
]

This is accomplished by implementing

```julia
stiffness_action(...)
mass_action(...)
```

The Poisson implementation,

```julia
return
    JxW*
    ∇N_X*
    (∇N_X'*v_el)
```

computes the matrix-vector product directly without ever forming the stiffness matrix.

The solid mechanics implementation follows the same pattern using the constitutive tangent tensor.

---

# Element-Level Assembly

By default the assemblers call a kernel once per quadrature point and add the
results over the element.  A physics whose quadrature points are coupled,
for instance one that projects the volumetric strain over the element, opts
out of this through the trait

```julia
FiniteElementContainers.assembly_granularity(::MyPhysics) = ByElement()
```

(the default is `ByQuadraturePoint()`).  The assemblers dispatch on the
trait, which is a function of the physics type, so no run-time branch
remains.

Its kernels are then called once per element with the signature

```julia
residual(physics, ref_fe, x_el, t, dt, u_el, u_el_old, states, props_el)
stiffness_action(physics, ref_fe, x_el, t, dt, u_el, u_el_old, v_el, states, props_el)
```

where `ref_fe` is the block's reference element (quadrature-point
interpolants from `FiniteElementContainers._cell_interpolants(ref_fe, q)`) and
`states::ElementState` yields the state variables of quadrature point `q`
through `state_variables(states, q)` as the pair `(old, new)`.  The kernel
returns the element quantity: the element vector, matrix or diagonal for
`assemble_vector!`, `assemble_matrix!`, `assemble_diagonal!` and the actions,
and a tuple with one entry per quadrature point for `assemble_scalar!` and
`assemble_quadrature_quantity!`.  The in-place kernels (`residual!`, ...) are
always called once per element, see [In-Place Assembly](#In-Place-Assembly), so
they are used the same way whatever the `assembly_granularity`.

# In-Place Assembly

Every finite element operator in **FiniteElementContainers** has two possible implementations.

The first returns a local element quantity

```julia
residual(...)
stiffness(...)
mass(...)
```

while the second accumulates contributions **directly into a view of the global assembly storage**

```julia
residual!(...)
stiffness!(...)
mass!(...)
```

The two interfaces compute exactly the same mathematical object, but they differ in how the result is assembled.

---

### Returning an Element Residual

The simplest implementation explicitly constructs the element residual vector and returns it.

For the Poisson equation,

```julia
@inline function FiniteElementContainers.residual(
    physics,
    interps,
    x_el,
    t,
    dt,
    u_el,
    u_el_old,
    state_old_q,
    state_new_q,
    props_el
)

    interps = map_interpolants(interps, x_el)

    (; X_q, N, ∇N_X, JxW) = interps

    ∇u_q =
        interpolate_field_gradients(
            physics,
            interps,
            u_el
        )

    R_q =
        ∇u_q * ∇N_X'
        -
        N' * physics.func(X_q,0)

    return JxW * R_q[:]

end
```

Conceptually, this computes

[
R_e
===

\int_{\Omega_e}
\nabla N^T \nabla u
-------------------

N^T f
,d\Omega,
]

and returns the element vector to the assembly routine.

This approach is easy to read and is often ideal for prototyping new formulations.

---

### Direct Assembly

For production simulations, the element contributions can instead be **accumulated directly into the global assembly storage**.

An in-place kernel is called **once per element** with the signature

```julia
residual!(R_el, physics, ref_fe, X_el, t, dt, props_el, state, u_el, u_el_old)
stiffness!(K_el, physics, ref_fe, X_el, t, dt, props_el, state, u_el, u_el_old)
stiffness_action!(Kv_el, physics, ref_fe, X_el, t, dt, props_el, state, u_el, u_el_old, v_el)
```

and loops over the quadrature points of the element itself.
`map_interpolants(ref_fe, X_el, q)` returns the interpolants of quadrature point `q` mapped to the element,
and, for a physics with state variables, `state_old_q, state_new_q = state_variables(state, q)` returns those of quadrature point `q`.

The first argument is element level storage that wraps the global storage, built by the assembler once per element:

- `ElementVector`, for `residual!`, `stiffness_action!` and `mass_action!`, is a vector over the global field
  that holds the global ids of the element's degrees of freedom.
- `ElementMatrix`, for `stiffness!` and `mass!`, is a matrix over the element's column major block of the
  sparse matrix values.

Both are indexed with element local degree-of-freedom ids, local dof `d` of node `n` being `NF * (n - 1) + d`.
A quadrature point contribution is added into the global storage with `+=` (or removed with `-=`), so no element
vector or matrix is ever stored. For an `ElementVector` it is an `SVector` in that ordering or an `NF × NNPE` static
matrix such as `∇u_q * ∇N_X'`, whose column major order is the same ordering; for an `ElementMatrix` it is an
`NDOF × NDOF` `SMatrix`.

The Poisson implementation becomes

```julia
@inline function FiniteElementContainers.residual!(
    R_el,
    physics,
    ref_fe,
    X_el,
    t,
    dt,
    props_el,
    state,
    u_el,
    u_el_old
)

    for q in 1:num_cell_quadrature_points(ref_fe)

        interps =
            map_interpolants(
                ref_fe,
                X_el,
                q
            )

        (; X_q, N, ∇N_X, JxW) = interps

        ∇u_q =
            interpolate_field_gradients(
                physics,
                interps,
                u_el
            )

        R_q =
            ∇u_q * ∇N_X'
            -
            N' * physics.func(X_q,0)

        R_el += JxW * R_q

    end

    return nothing

end
```

Notice that **no element residual vector is ever stored**.

The quadrature point contribution is the same quantity the return-value interface computes, and `R_el += ...`
accumulates it straight into the global residual.

---

### Why This Matters

Instead of

```
quadrature
      ↓
construct element vector
      ↓
return element vector
      ↓
assemble globally
```

the computation becomes

```
element
      ↓
for each quadrature point
      ↓
compute local contribution
      ↓
accumulate into the ElementVector over global storage
```

This removes the element level storage and its assembly pass.

---

Exactly the same idea applies to the other finite element operators.

For example, `stiffness!(...)` accumulates

[
\int_{\Omega_e}
\nabla N^T
\nabla N
,d\Omega
]

with

```julia
K_el += JxW * ∇N_X * ∇N_X'
```

directly into the element's block of the global sparse matrix values through an `ElementMatrix`.

---

### Element Contributions

For vector valued problems such as solid mechanics, a quadrature point contribution written as a static array,
e.g. `G' * K * G` with the discrete gradient `G`, is an `NDOF × NDOF` `SMatrix` that grows quickly with the element order
and dominates compile times. Instead, a quadrature point contribution can be added lazily: the helpers below only
store the shape functions and the material quantity at the quadrature point, and `+=` runs the index loops straight
into the global storage.

| Helper | Weak form | Adds into |
|---|---|---|
| `gradients_contribution(form, ∇N_X, P)` | ``R_{ai} = \sum_J P_{iJ} \partial N_a / \partial X_J`` | `ElementVector` |
| `values_contribution(form, N, f)` | ``R_{ai} = N_a f_i`` | `ElementVector` |
| `gradients_and_gradients_contribution(form, ∇N_X, A)` | ``K_{ai,bk} = \sum_{J,L} \partial N_a / \partial X_J A_{iJkL} \partial N_b / \partial X_L`` | `ElementMatrix` |
| `gradients_and_values_contribution(form, ∇N_X, N, B)` | ``K_{ai,b} = \sum_J B_{iJ} \partial N_a / \partial X_J N_b`` | `ElementMatrix` |
| `values_and_gradients_contribution(form, N, ∇N_X, B)` | ``K_{a,bk} = \sum_L N_a B_{kL} \partial N_b / \partial X_L`` | `ElementMatrix` |
| `values_and_values_contribution(form, N, ρ)` | ``M_{ai,bk} = \delta_{ik} N_a ρ N_b`` | `ElementMatrix` |

The order of the tensor picks the fields it acts on: a second order flux `P` (or fourth order tangent `A`) acts on the
`ND` components of a vector field, while a first order flux `q` (or a second order tangent `G`, or a number `k` for
``k \delta_{JL}``) acts on a single scalar field. All tensors are 3D; for a `PlaneStrain` formulation only their in-plane
components enter. The keywords `dof_start` (vectors) and `row_dof_start`, `col_dof_start` (matrices) place a block in a
coupled element, e.g. with `PlaneStrain{3}()` a displacement on dofs 1 and 2 and a phase field on dof 3.

The action of any bilinear form contribution on an element vector `v_el` is added to an `ElementVector` with
`Kv_el += c * v_el`, again without forming the element matrix.

A hyperelastic residual, stiffness and stiffness action then read

```julia
P_q = pk1_stress(...)
R_el += gradients_contribution(physics.formulation, ∇N_X, JxW * P_q)

A_q = material_tangent(...)
K_el += gradients_and_gradients_contribution(physics.formulation, ∇N_X, JxW * A_q)

Kv_el += gradients_and_gradients_contribution(physics.formulation, ∇N_X, JxW * A_q) * v_el
```

---

### Recommendation

For most new physics implementations, it is often easiest to begin by implementing the return-value interface

```julia
energy(...)
residual(...)
stiffness(...)
mass(...)
```

since these closely resemble the mathematical weak form.

Once the formulation has been verified, the corresponding in-place versions

```julia
residual!(...)
stiffness!(...)
mass!(...)
```

follow by looping over the quadrature points and accumulating the same quadrature point quantities with `+=`,
using the element contributions above in place of large static arrays.


---

# Summary

Implementing a new finite element formulation typically consists of only a handful of methods:

```text
AbstractPhysics
residual
stiffness
(optional)
create_properties
create_initial_state
energy
mass
mass_action
stiffness_action
```

The Poisson implementation demonstrates the simplest possible PDE, while the `SolidMechanics` implementation shows that the exact same interface naturally extends to nonlinear constitutive models with material parameters and history variables.

In both cases, the developer writes only the local physics. The finite element machinery—interpolation, quadrature, sparse assembly, and solver infrastructure—is completely managed by **FiniteElementContainers**.

## API
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Physics.jl"]
Order = [:type, :function]
```