# MPI Parallelism (`PartitionedArraysExt`)

## Overview

`PartitionedArraysExt` provides distributed-memory parallelism for **FiniteElementContainers.jl** using **MPI** through the `PartitionedArrays.jl` ecosystem.

Unlike traditional FEM frameworks that require separate serial and parallel implementations of assembly and data structures, `PartitionedArraysExt` reuses the existing serial implementation by:

* partitioning the mesh,
* constructing local serial finite element objects on each MPI rank,
* assembling local element contributions independently,
* and using `PartitionedArrays.jl` to automatically communicate ghost values and assemble global distributed vectors and matrices.

The overall workflow is

```text
                Global Mesh
                     │
             Exodus decomposition
                     │
         ┌───────────┴────────────┐
         │                        │
      Rank 0                  Rank 1
         │                        │
 Local UnstructuredMesh    Local UnstructuredMesh
         │                        │
   Local FunctionSpace      Local FunctionSpace
         │                        │
     Local DofManager        Local DofManager
         │                        │
  Local Element Assembly  Local Element Assembly
         └───────────┬────────────┘
                     │
      PartitionedArrays communication
                     │
        Distributed Matrix / Vector
                     │
              Krylov Linear Solver
```

The key design principle is that **element integration remains completely serial** while only the global algebraic objects are distributed.

---

# Mesh Distribution

## `distribute_mesh`

```julia
distribute_mesh(file_name, n_ranks, ranks)
```

Partitions an Exodus mesh into `n_ranks` subdomains using the Exodus `decomp` utility.

```julia
distribute_mesh("mesh.g", 8, ranks)
```

produces

```text
mesh.g.8.000
mesh.g.8.001
...
mesh.g.8.007
```

Each MPI process subsequently reads only its local mesh file.

Internally

```julia
map_main(ranks) do rank
    decomp(file_name, n_ranks)
end
```

ensures that decomposition occurs only once before all ranks synchronize via

```julia
PartitionedArrays.barrier(ranks)
```

---

# Parallel Mesh

## `PUnstructuredMesh`

```julia
struct PUnstructuredMesh
    mesh
    num_ranks
    ranks
end
```

A `PUnstructuredMesh` is simply a distributed collection of ordinary serial `UnstructuredMesh` objects.

Each MPI rank owns one local mesh.

```text
Global mesh

      +----------------------+
      |                      |
      |                      |
      |                      |
      +----------------------+

            decomposed

      +----------+----------+
      | Rank 0   | Rank 1   |
      |          |          |
      +----------+----------+
```

Construction is simply

```julia
mesh = UnstructuredMesh("mesh.g", 4, ranks)
```

which internally loads

```text
mesh.g.4.000
mesh.g.4.001
mesh.g.4.002
mesh.g.4.003
```

on the respective MPI processes.

---

# Parallel Function Spaces

## `PFunctionSpace`

```julia
PFunctionSpace(mesh, field_type, interp_type)
```

constructs a serial `FunctionSpace` independently on every MPI process.

Internally

```julia
map(mesh.mesh) do local_mesh
    FunctionSpace(local_mesh, field_type, interp_type)
end
```

creates

```text
Rank 0
--------

serial FunctionSpace

Rank 1
--------

serial FunctionSpace

...
```

No parallel logic is needed during finite element interpolation.

---

# Global Numberings

One of the major responsibilities of the extension is maintaining the relationship between

* global field DOFs,
* global unknowns,
* local owned values,
* ghost values.

All of this is computed with `O(local)` work and memory per rank. No rank reads the full mesh.

---

# Node Ownership

`decomp` partitions **elements**, so nodes on a partition interface appear on several ranks. Each shared node is owned by the **highest rank that touches it**.

The owners are found with a directory partition of the global node ids:

```text
1. every rank marks the global nodes it touches with its rank id
2. assemble!(max, ...) sends the marks to the directory owner of each node
3. consistent!(...) sends the maximum back to every rank touching the node
```

The global node ids come from the `node_id_map` of each decomposed file. They are indices into the nodes of the original (serial) mesh.

---

# Field Partition

The field partition represents the distribution of the **complete finite element field**, including ghost values.

```text
Global DOFs

1 2 3 4 5 6 7 8

Rank 1

1 2 3 4 5

Rank 2

4 5 6 7 8

      ghosts
```

Field DOFs are numbered node-major with field components fastest, which matches the serial `DofManager`.

```text
global field id = ND * (global node id - 1) + component
```

Each field DOF has the same owner as its node. The partition is stored with `LocalIndices` from `PartitionedArrays.jl`.

---

# Solution Partition

The solution partition stores only **active unknowns**. Only the owner of a field DOF decides whether it is an unknown, so the numbering is consistent on every rank.

Each rank numbers its owned unknowns **contiguously**:

```text
Rank 1 owns unknowns    1 … n₁
Rank 2 owns unknowns    n₁ + 1 … n₁ + n₂
...
```

This is built with `variable_partition`.

Every rank stores a local map from its field DOFs (owned and ghost) to global unknown ids:

```text
local field dof → global unknown id

1 → 1
2 → -1
3 → 2
4 → 7    (ghost, owned by another rank)
```

where `-1` (`DIRICHLET_DOF`) marks an eliminated Dirichlet degree of freedom. Owners fill in the ids of their own DOFs, and `consistent!` sends them to the ghost copies.

---

# `PDofManager`

The distributed degree-of-freedom manager stores

* `field_partition`
* `solution_partition`
* `field_to_unknown`, per rank: local field DOF → global unknown id
* `own_unknown_to_field`, per rank: owned unknown → local field DOF
* `local_dof_managers`

It is built with

```julia
dof = DofManager(u, dirichlet_bcs)
```

`PeriodicBC`s are not supported yet and raise an `ArgumentError`.

Each MPI process still owns a completely ordinary serial `DofManager`.

The distributed wrapper only manages communication and indexing.

---

# Updating Unknowns

After solving the linear system, unknown vectors must be copied back into the full finite element field.

This is accomplished by

```julia
update_field_unknowns!(U, dof, Uu)
```

Each rank copies its owned unknowns into the corresponding field entries:

```julia
for k in eachindex(own_to_field)
    U_local[own_to_field[k]] = Uu_own[k]
end
```

and `consistent!(U)` then updates the ghost entries, so elements on partition boundaries see current values.

Dirichlet values are set with

```julia
update_bc_values!(p, asm)
update_field_dirichlet_bcs!(U, p)
```

---

# Parallel Assembly

The parallel assembler is

```julia
PSparseMatrixAssembler
```

which contains

* local assemblers
* the element storage index of every matrix entry that couples two unknowns
* a cached `PSparseMatrix` and the plan used to add element matrices into it
* a cached `PVector` and the plan used to send ghost residual contributions to their owners

The local assemblers are simply ordinary serial `SparseMatrixAssembler`s.

Assembly proceeds independently on every MPI process:

```julia
map(
    asm.local_assemblers,
    partition(u),
    p.local_parameters
) do local_asm, local_u, local_p

    assemble_stiffness!(
        local_asm,
        func,
        local_u,
        local_p
    )
end
```

No MPI communication occurs during element integration.

---

# Distributed Sparse Matrix Construction

The sparsity pattern of the distributed matrix is built once, when the assembler is created, with

```julia
psparse(I, J, V, rows, rows)
```

At the same time an assembly plan is computed for every element matrix entry that couples two unknowns:

```text
row owned by this rank      add into the nonzero of the own/own or own/ghost block

row owned by another rank   add into a send slot shared by all entries
                            with the same (row, col), send the slots to the
                            owner, which adds them into its nonzeros
```

Each call to

```julia
stiffness(asm)
```

only zeroes the nonzeros, adds the element values through the plan and exchanges the send slots. It does not allocate.

---

# Distributed Residual

The residual is assembled from the local field residual of each rank:

```text
owned unknowns      R_own[k] = R_local[own field dof of k]

ghost unknowns      partial sums are packed per owning rank,
                    sent to the owner,
                    and added into its owned values
```

This plan is also built once, so

```julia
residual(asm)
```

only copies values into preallocated buffers and exchanges them. It does not allocate.

Both plans send data with the same `ExchangeGraph` and jagged buffers as `PartitionedArrays.jl`. On an MPI backend the requests are preallocated as well.

The returned `PSparseMatrix` and `PVector` are the **same objects** on every call.

---

# Distributed Parameters

## `PParameters`

`PParameters` stores one parameter object per MPI rank.

```text
Rank 0

Material
Quadrature
History

Rank 1

Material
Quadrature
History
```

Each local assembler therefore operates entirely independently.

---

# Krylov Integration

The extension provides a specialization

```julia
CgWorkspace(
    A::PSparseMatrix,
    b::PVector
)
```

allowing **Krylov.jl** iterative solvers to work directly on distributed matrices and vectors.

This avoids converting to serial matrices and enables scalable MPI linear solves while retaining the standard Krylov API.

---

# Parallel Postprocessing

`PPostProcessor` wraps multiple serial postprocessors.

```text
Rank 0

output.e.4.000

Rank 1

output.e.4.001

...

Rank N

output.e.4.N
```

Writing fields is simply

```julia
write_field(pp, step, names, u)
```

which maps over all local postprocessors.

Optionally,

```julia
close(pp)
```

can invoke

```text
epu
```

to merge all distributed Exodus files into a single output database:

```text
output.e.4.000
output.e.4.001
output.e.4.002
output.e.4.003

        │
        ▼

      epu

        │
        ▼

output.e
```

This produces a standard Exodus file that can be visualized directly in ParaView.

---

# Design Philosophy

The central idea behind `PartitionedArraysExt` is to **reuse the serial finite element implementation unchanged**. Every MPI process performs ordinary serial finite element assembly on its local mesh partition. `PartitionedArrays.jl` is responsible for managing ownership, ghost values, communication, and distributed sparse algebra, while `FiniteElementContainers.jl` continues to operate on familiar serial data structures at the element level. This separation keeps the finite element kernels simple while allowing the package to scale to distributed-memory systems with minimal duplication of code.

# API
```@autodocs
Modules = [parrays_ext]
Order = [:module, :type, :function]
```