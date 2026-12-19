```@meta
CurrentModule = FiniteElementContainers
```

# Sparse matrices

A sparse matrix is assembled in two steps. Each element first writes its matrix to its own place in a long vector. When you ask for the
matrix, the entries that belong together are summed.

## The element values

```@example sparse
using FiniteElementContainers
using LinearAlgebra
const FEC = FiniteElementContainers

struct Laplace <: AbstractPhysics{1, 0, 0}
end

function FiniteElementContainers.stiffness(
    physics::Laplace, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * ∇N_X * ∇N_X'
end

mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (3, 3))
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
asm = SparseMatrixAssembler(u)
dbcs = [DirichletBC("u", (x, t) -> 0.0; sideset_name = "left")]
p = create_parameters(mesh, asm, Laplace(), create_properties(Laplace()); dirichlet_bcs = dbcs)

assemble_stiffness!(asm, stiffness, create_unknowns(asm), p)
@assert length(asm.stiffness_storage) == 4 * 16 # hide
length(asm.stiffness_storage)
```

There are 4 elements with a ``4 \times 4`` matrix each, so 64 values. They are stored element by element, each by columns:

```@example sparse
element_matrices = reshape(asm.stiffness_storage, 4, 4, :)
@assert all(e -> norm(sum(element_matrices[:, :, e]; dims = 2)) < 1e-12, 1:4) # hide
round.(element_matrices[:, :, 1]; digits = 3)
```

Elements never write to the same entry, so this step needs no locks and gives the same result with any number of threads.

This is also a good place to check a kernel. A constant field has no gradient, so each row of this matrix has to add up to zero.

## The pattern

The pattern stores where each value goes. `Is` and `Js` are its row and column in the system of unknowns, and `unknown_dofs` is its position in
the storage. Values in rows or columns of constrained dofs are left out.

```@example sparse
K = stiffness(asm)
pattern = asm.matrix_pattern
@assert size(K) == (6, 6) && length(pattern.Is) == 40 # hide
(stored = length(asm.stiffness_storage), used = length(pattern.Is), nonzeros = length(K.nzval))
```

Of the 64 values, 40 connect two unknowns. Adding up those with the same row and column leaves the nonzeros of the matrix. The
same can be done with `SparseArrays`:

```@example sparse
using SparseArrays
K_check = sparse(pattern.Is, pattern.Js, asm.stiffness_storage[pattern.unknown_dofs], 6, 6)
@assert K ≈ K_check # hide
K ≈ K_check
```

`create_parameters` sets up the pattern when it applies the boundary conditions. It only changes when the *set* of constrained dofs does, not when their values do.

## Formats

| `sparse_matrix_type` | Returns |
|:--|:--|
| `:csc` | `SparseMatrixCSC`, the default, which Julia's direct solvers use |
| `:csr` | `SparseMatrixCSR` from SparseMatricesCSR.jl |

On a GPU the pattern is converted to a `CompressedMatrixPattern`, in which duplicates are already matched, and `stiffness(asm)` returns a matrix type of CUDA or
AMDGPU.

## Memory

The element values usually take much more memory than the matrix itself. If you never need a matrix, avoid them:

```@example sparse
matrix_free = SparseMatrixAssembler(u; matrix_free = true)
@assert isempty(matrix_free.stiffness_storage) # hide
length(matrix_free.stiffness_storage)
```

[`as_matrix_free`](@ref) does the same for an existing assembler. See [Assemblers](@ref) for the actions that are still available.

## In-place kernels

`R_el` and `K_el` in an [in-place kernel](@ref "Tutorial 6: In-place kernels") are views of this storage: `ElementMatrix` is the block of 16 values of an
element, and `ElementVector` the entries of the global vector that belong to the element.
[Formulations](@ref) has their API.
