```@meta
CurrentModule = FiniteElementContainers
```

# Assemblers

A `SparseMatrixAssembler` stores the assembled vectors and matrices. You need it directly if you write your own
solver. Otherwise the [solvers](@ref "Solvers and integrators") call it for you.

## Assembling by hand

Every assembly has two steps: `assemble_*!(asm, kernel, Uu, p)` fills the storage of the assembler, and a function
without `!` returns the result. `Uu` is the vector of unknowns. The example uses a small Poisson problem.

```@example assemblers
using FiniteElementContainers
using LinearAlgebra

struct Poisson <: AbstractPhysics{1, 0, 0}
end

function FiniteElementContainers.residual(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; N, ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    ∇u_q = unpack_field(interpolate_field_gradients(physics, interps, u_el), 1)
    return JxW * (∇N_X * ∇u_q - N)
end

function FiniteElementContainers.stiffness(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * ∇N_X * ∇N_X'
end

function FiniteElementContainers.mass(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; N, JxW) = map_interpolants(interps, x_el)
    return JxW * N * N'
end

mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (11, 11))
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
physics = Poisson()
dbcs = [DirichletBC("u", (x, t) -> 0.0; sideset_name = "left")]
asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
nothing # hide
```

A linear solve is then

```@example assemblers
update_bc_values!(p, asm)
Uu = create_unknowns(asm)

assemble_vector!(asm, residual, Uu, p)
assemble_stiffness!(asm, stiffness, Uu, p)
Uu .-= stiffness(asm) \ residual(asm)

assemble_vector!(asm, residual, Uu, p)
@assert norm(residual(asm)) < 1e-10 # hide
norm(residual(asm))
```

`update_bc_values!` evaluates the boundary conditions at the current time. Call it once per step.

!!! warning "Shared storage"
    `residual(asm)`, `stiffness(asm)` and similar functions return the storage of the
    assembler, which the next assembly overwrites. `copy` the result to keep it.
    `residual`, `diagonal` and `lumped_mass` even share the same vector.

`assemble_vector!` only evaluates the kernel. Other contributions are added by separate calls *after* it:

```julia
assemble_vector!(asm, residual, Uu, p)
assemble_vector_source!(asm, Uu, p)
assemble_vector_neumann_bc!(asm, Uu, p)
FiniteElementContainers.assemble_vector_robin_bc!(asm, Uu, p)

assemble_stiffness!(asm, stiffness, Uu, p)
FiniteElementContainers.assemble_matrix_robin_bc!(asm, Uu, p)
```

## What can be assembled

| Call | Result |
|:--|:--|
| `assemble_scalar!(asm, energy, Uu, p)` | `asm.scalar_quadrature_storage`, one value per quadrature point |
| `assemble_vector!(asm, residual, Uu, p)` | `residual(asm)` |
| `assemble_stiffness!(asm, stiffness, Uu, p)` | `stiffness(asm)` |
| `assemble_mass!(asm, mass, Uu, p)` | `mass(asm)` |
| `assemble_diagonal!(asm, stiffness, Uu, p)` | `diagonal(asm)`, for Jacobi preconditioners |
| `assemble_lumped_mass!(asm, lumped_mass, Uu, p)` | `lumped_mass(asm)` |
| `assemble_matrix_action!(asm, stiffness, Uu, Vu, p)` | `hvp(asm, Vu)`, using the matrix kernel |
| `assemble_matrix_free_action!(asm, stiffness_action, Uu, Vu, p)` | `hvp(asm, Vu)`, using the action kernel |

For example, the action of the stiffness on a vector gives the same as the product with the matrix:

```@example assemblers
Vu = rand(length(Uu))
assemble_matrix_action!(asm, stiffness, Uu, Vu, p)
@assert hvp(asm, Vu) ≈ stiffness(asm) * Vu # hide
hvp(asm, Vu) ≈ stiffness(asm) * Vu
```

## Options

| Keyword | Default | Effect |
|:--|:--|:--|
| `sparse_matrix_type` | `:csc` | matrix format, `:csc` or `:csr` |
| `use_condensed` | `false` | keep constrained dofs in the system, see below |
| `use_inplace_methods` | `false` | call `residual!`, `stiffness!`, ... instead of `residual`, `stiffness`, ... |
| `matrix_free` | `false` | do not allocate matrices, only actions are available |

By default the system contains only the unknown dofs. With `use_condensed = true` it contains all dofs, and the equations of the
constrained ones are replaced. The size of the system then does not depend on the boundary conditions:

```@example assemblers
condensed = SparseMatrixAssembler(u; use_condensed = true)
p_condensed = create_parameters(
    mesh, condensed, physics, create_properties(physics); dirichlet_bcs = dbcs
)
length(create_unknowns(asm)), length(create_unknowns(condensed))
```

## Matrix-free products

A `MatrixFreeAssembler` has no storage for matrices. It is created with the kernels of its operators, and
`stiffness(asm, Uu, p)` and `mass(asm, Uu, p)` return a [`MatrixFreeAction`](@ref), which evaluates the kernel for every product.
There is no call of `assemble_stiffness!`. Everything else works as above:

```@example assemblers
mf_asm = MatrixFreeAssembler(u)
mf_p = create_parameters(mesh, mf_asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
update_bc_values!(mf_p, mf_asm)
K = stiffness(mf_asm, Uu, mf_p)
@assert K * Vu ≈ stiffness(asm) * Vu # hide
K * Vu ≈ stiffness(asm) * Vu
```

`K` can be passed to Krylov.jl. The default kernels are `stiffness` and `mass`. Products are usually faster with `stiffness_action`, which
does not form the element matrix either:

```@example assemblers
using Krylov

function FiniteElementContainers.stiffness_action(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, v_el, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * ∇N_X * (∇N_X' * v_el)
end

mf_asm = MatrixFreeAssembler(u; stiffness_operator = MatrixFreeOperator(stiffness_action))
mf_p = create_parameters(mesh, mf_asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
update_bc_values!(mf_p, mf_asm)
mf_U = create_unknowns(mf_asm)
assemble_vector!(mf_asm, residual, mf_U, mf_p)
K = stiffness(mf_asm, mf_U, mf_p)
P = FiniteElementContainers.ChebyshevPreconditioner(K)
ΔU, stats = cg(K, -residual(mf_asm); M = P, ldiv = true)
@assert stats.solved # hide
stats.niter
```

- It saves memory, not time on a CPU. For linear hexahedra with a tangent from automatic differentiation, the assembler needed 30 times
  less memory than a `SparseMatrixAssembler`, but a product took 100 times as long as with the matrix. With [stored tangents](@ref "Stored tangents")
  these were 5 and 4 times.
- The diagonal for the [preconditioners](@ref "Preconditioners") comes from the matrix kernel, here `stiffness`, also if the
  product uses the action.
- With `use_inplace_methods = true`, the kernels are `stiffness_action!` and `mass_action!`.
- If `p` has Robin conditions, the stiffness includes their tangent.
- The action refers to `Uu` and `p`, so it changes with them. `copy` the unknowns to keep it.
- All actions of an assembler share its storage, so do not use them from several threads at once.
- Products with the transpose are not available.
- It is for one field. There is no matrix-free version of `BlockSparseMatrixAssembler` yet.

### Stored tangents

All kernels above evaluate the physics in every product. This is a waste if the constitutive model is expensive, since the tangent is the same for all
products of a linear solve. With the kernel `flux_tangent` the tangent is stored at the quadrature points when `stiffness(asm, Uu, p)` is
called, e.g. once per Newton step. A product then does not need the physics, the coordinates or the state variables:

```@example assemblers
using StaticArrays

function FiniteElementContainers.flux_tangent(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; JxW) = map_interpolants(interps, x_el)
    return JxW * one(SMatrix{2, 2, Float64, 4})
end

mf_asm = MatrixFreeAssembler(u; stiffness_operator = MatrixFreeOperator(flux_tangent))
mf_p = create_parameters(mesh, mf_asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
update_bc_values!(mf_p, mf_asm)
K = stiffness(mf_asm, Uu, mf_p)
@assert K * Vu ≈ stiffness(asm) * Vu # hide
K * Vu ≈ stiffness(asm) * Vu
```

For a residual ``\int P(\nabla u) : \nabla v`` the kernel returns ``\partial P / \partial \nabla u`` times `JxW`. In solid mechanics it is
`JxW * extract_stiffness(formulation, A)`, with the same `A` as in `stiffness`.

- Call `stiffness` again after changes to `Uu` or `p`. This overwrites the tangent of the previous action.
- It needs `(NF * ND)^2` numbers per quadrature point, 81 for solid mechanics in three dimensions.
- `MatrixFreeOperator(symmetric_flux_tangent)` only stores one triangle, 45 numbers. It uses the same method of `flux_tangent`, whose result has to be
  symmetric, as for hyperelasticity and associated plasticity. This is not checked, and products are wrong for other tangents.
- On GPUs, use `coloring = NoColoring` for the function space. See [Coloring](@ref).
- It is for H1 fields, without terms of the values of the field in the stiffness, and not for physics with `ByElement` granularity.

### Combining operators

With LinearOperators.jl loaded,
`LinearOperator(K; symmetric = true)` can be combined with others, e.g. `LinearOperator(K) + c * LinearOperator(M)`.

## Several fields

A `BlockSparseMatrixAssembler` assembles the coupled system of several fields. The kernels receive tuples
`interps` and `u_el` with one entry per field. `residual` returns a tuple with the vector of each field, and `stiffness` and `mass`
return a tuple of rows. For two diffusing fields that exchange mass:

```@example assemblers
struct CoupledDiffusion <: AbstractPhysics{2, 0, 0}
end

function FiniteElementContainers.residual(
    ::CoupledDiffusion, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    a, b = map(map_interpolants, interps, x_el)
    exchange = a.N' * u_el[1] - b.N' * u_el[2]
    R_a = a.JxW * (a.∇N_X * (a.∇N_X' * u_el[1]) + (exchange - 1) * a.N)
    R_b = b.JxW * (b.∇N_X * (b.∇N_X' * u_el[2]) - exchange * b.N)
    return R_a, R_b
end

function FiniteElementContainers.stiffness(
    ::CoupledDiffusion, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    a, b = map(map_interpolants, interps, x_el)
    K_aa = a.JxW * (a.∇N_X * a.∇N_X' + a.N * a.N')
    K_ab = -a.JxW * a.N * b.N'
    K_bb = b.JxW * (b.∇N_X * b.∇N_X' + b.N * b.N')
    return (K_aa, K_ab), (K_ab', K_bb)
end

V = FunctionSpace(mesh, H1Field, Lagrange)
block_asm = BlockSparseMatrixAssembler((ScalarFunction(V, "a"), ScalarFunction(V, "b")))
physics = CoupledDiffusion()
block_p = create_parameters(
    mesh, block_asm, physics, create_properties(physics);
    dirichlet_bcs = [
        DirichletBC("a", (x, t) -> 0.0; sideset_name = "left"),
        DirichletBC("b", (x, t) -> 0.0; sideset_name = "right")
    ]
)
nothing # hide
```

Boundary conditions, sources and initial conditions are assigned to the fields by the name of their variable. The rest is the same
as for one field: `stiffness` is an ordinary sparse matrix and the unknowns are a plain vector, with the
fields one after another.

```@example assemblers
update_bc_values!(block_p, block_asm)
Uu = create_unknowns(block_asm)
assemble_vector!(block_asm, residual, Uu, block_p)
assemble_stiffness!(block_asm, stiffness, Uu, block_p)
Uu .-= stiffness(block_asm) \ residual(block_asm)
assemble_vector!(block_asm, residual, Uu, block_p)
@assert norm(residual(block_asm)) < 1e-10 # hide
norm(residual(block_asm))
```

`blocked(asm, x)` is a view of a vector or matrix of the system that can be indexed by field, and
`block_p.field` holds the fields as a tuple.

For fields of different order, such as Taylor-Hood elements, read a quadratic mesh and use [`linear_mesh`](@ref) for the linear field.
All fields need the same elements, in the same order, and the same quadrature rule. [Tutorial 7](@ref "Tutorial 7: Mixed formulation")
uses this for nearly incompressible finite elasticity, and `examples/cooks_membrane` in the repository solves the same problem on GPUs and with MPI.

## API

### SparseMatrixAssembler

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["assemblers/SparseMatrixAssembler.jl"]
Order = [:module, :type, :function]
```

### MatrixFreeAssembler

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["assemblers/MatrixFreeAssembler.jl", "assemblers/MatrixFreeOperator.jl", "assemblers/MatrixFreeAction.jl"]
Order = [:module, :type, :function]
```

### Assembly functions

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["assemblers/Vector.jl", "assemblers/Matrix.jl", "assemblers/MatrixAction.jl", "assemblers/QuadratureQuantity.jl", "assemblers/Diagonal.jl", "assemblers/LumpedMass.jl", "assemblers/Source.jl", "assemblers/WeaklyEnforcedBCs.jl"]
Order = [:module, :type, :function]
```

### Interface and internals

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["assemblers/Assemblers.jl", "assemblers/Utils.jl", "assemblers/SparsityPatterns.jl", "assemblers/BlockMatrixAssemblers.jl", "integrals/Integrals.jl"]
Order = [:module, :type, :function]
```

### Assembly compatible with Enzyme.jl

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["src/Enzyme.jl"]
Order = [:module, :type, :function]
```
