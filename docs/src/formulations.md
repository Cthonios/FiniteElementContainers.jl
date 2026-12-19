```@meta
CurrentModule = FiniteElementContainers
```

# Formulations

A formulation relates the gradients at a quadrature point in 2D or 3D to the 3D tensors of a constitutive
model, so that the same kernel works for both.
[Tutorial 5](@ref "Tutorial 5: Solid mechanics") uses one in a complete problem.

| Formulation | Dimension | Fields |
|:--|:--|:--|
| `PlaneStrain()` | 2 | 2 displacements |
| `ThreeDimensional()` | 3 | 3 displacements |
| `PlaneStrain{NF}()`, `ThreeDimensional{NF}()` | 2, 3 | displacements plus further fields |
| `GeneralFormulation{ND, NF}()` | `ND` | any, not mechanics |

## Using a formulation

```@example formulations
using FiniteElementContainers
using StaticArrays
using Tensors

form = PlaneStrain()
∇u = SMatrix{2, 2, Float64, 4}(0.01, 0.0, 0.02, 0.03)
∇u_3d = modify_field_gradients(form, ∇u)
```

The out of plane entries are zero. After evaluating a constitutive model with this tensor, extract what the element
needs from the stress:

```@example formulations
stress = 2.0 * ∇u_3d + tr(∇u_3d) * one(∇u_3d)
extract_stress(form, stress)
```

The steps of a mechanics kernel are

| Step | Function |
|:--|:--|
| expand the displacement gradient | `modify_field_gradients(form, ∇u_q)` |
| evaluate the material | your constitutive model |
| extract stress and tangent | `extract_stress(form, P_q)`, `extract_stiffness(form, A_q)` |
| multiply by the gradients of the shape functions | `discrete_gradient(form, ∇N_X)` |

which give the residual `JxW * G * P` and the stiffness `JxW * G * A * G'`.

## Contributions

The functions `gradients_contribution`, `gradients_and_gradients_contribution`, `values_and_values_contribution` and so on do the last two
steps together without forming `G`. They take the tensors directly and are meant for in-place kernels:

```julia
R_el += gradients_contribution(form, ∇N_X, JxW * P_q)
K_el += gradients_and_gradients_contribution(form, ∇N_X, JxW * A_q)
M_el += values_and_values_contribution(form, N, JxW * density)
```

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Formulations.jl", "ElementStorage.jl"]
Order = [:module, :type, :function]
```
