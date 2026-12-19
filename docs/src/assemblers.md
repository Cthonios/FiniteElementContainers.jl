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

## API

### SparseMatrixAssembler

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["assemblers/SparseMatrixAssembler.jl"]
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
Pages = ["assemblers/Assemblers.jl", "assemblers/Utils.jl", "assemblers/SparsityPatterns.jl", "assemblers/MatrixFreeAssembler.jl", "assemblers/BlockMatrixAssemblers.jl", "integrals/Integrals.jl"]
Order = [:module, :type, :function]
```

### Assembly compatible with Enzyme.jl

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["src/Enzyme.jl"]
Order = [:module, :type, :function]
```
