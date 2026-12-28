```@meta
CurrentModule = FiniteElementContainers
```

# How data is organized

You can solve problems without knowing any of this. Read on if you write your own solver or assembly loop, debug a kernel, or
want to contribute.

## From mesh to matrix

Each object is built from the one before it:

| Object | Adds | Get it with |
|:--|:--|:--|
| mesh | nodes, elements, side sets | `StructuredMesh`, `UnstructuredMesh` |
| [`FunctionSpace`](@ref) | shape functions and quadrature | `function_space(dof)` |
| function | names and number of fields | `dof.var` |
| [`DofManager`](@ref) | which dofs are unknown | `asm.dof` |
| [assembler](@ref Assemblers) | sparsity patterns and storage for results | |
| [`Parameters`](@ref) | all that changes: solution, time, state, boundary values | `create_parameters` |

The assembler holds *results*, and the parameters hold *inputs*. An assembly reads `p` and writes to `asm`.

## Three numbers for a degree of freedom

The same degree of freedom has a different number in different places. Take field ``i`` of a problem with ``N_F`` fields:

| Number | Counts | Formula |
|:--|:--|:--|
| global dof | all dofs of the mesh | ``N_F (n - 1) + i`` for node ``n`` |
| element dof | dofs of one element | ``N_F (a - 1) + i`` for local node ``a`` |
| unknown | dofs that are solved for | looked up in the `DofManager` |

[`Connectivity`](@ref Connectivity) goes from element to global numbers, and the [`DofManager`](@ref) from global numbers to unknowns.

```@example organization
using FiniteElementContainers
const FEC = FiniteElementContainers

mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (3, 3))
u = VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
dof = DofManager(u)
update_dofs!(dof, [1, 2], Int[], Int[]) # constrain both dofs of node 1

conn = FEC.connectivity(u.fspace, 1, 1) # nodes of element 1 in block 1
global_dofs = [2 * (n - 1) + i for n in conn for i in 1:2]
unknowns = [FEC.dof_to_unknown_index(dof, d) for d in global_dofs]
@assert unknowns[1:2] == [-1, -1] && all(>(0), unknowns[3:end]) # hide
(nodes = collect(conn), global_dofs = global_dofs, unknowns = unknowns)
```

Constrained dofs have the number ``-1``.

## Blocks are stored one after another

A mesh can have blocks with different numbers of nodes, quadrature points and properties, so their data does not fit in one
rectangular array. All data of a kind is in a single flat vector instead, one block after another, with a table of
offsets. This has two advantages: moving it to a GPU is a single copy, and a kernel computes the position of any entry with a little arithmetic.

This is how `Connectivity`, `L2Field`, `PropertyField`, `StateVariableField` and the element matrices are stored. [Fields](@ref) shows how to
access each one.

## What an assembly does

`assemble_vector!(asm, residual, Uu, p)` takes these steps:

1. Copy the unknowns `Uu` into the full field `p.field`.
2. Loop over the blocks, and over the elements of each block.
3. Gather the coordinates and solution of the element as static arrays. These are `x_el` and `u_el`.
4. Call the kernel at each quadrature point and add up the results.
5. Add the element vector to the global vector.

In step 5, elements that share a node write to the same entry. By default the elements are colored so that those of one color share no
dofs, and the loop runs over one color at a time. With `coloring = NoColoring` the loop is over all elements and the additions are atomic,
see [Coloring](@ref). Matrix entries need neither, because every element has its own place in the storage. See [Sparse matrices](@ref).

## Looking inside

| To inspect | Use |
|:--|:--|
| nodes of element `e` in block `b` | `FiniteElementContainers.connectivity(fspace, e, b)` |
| solution at node `n` | `p.field[:, n]` |
| coordinates of node `n` | `p.coords[:, n]` |
| properties of element `e` in block `b` | `FiniteElementContainers.properties(p.properties, e, b)` |
| state at quadrature point `q` | `FiniteElementContainers.state_variables(p.state_old, q, e, b)` |
| unknown number of global dof `d` | `FiniteElementContainers.dof_to_unknown_index(asm.dof, d)` |
| value per quadrature point | `asm.scalar_quadrature_storage` after `assemble_scalar!` |
| forces on all dofs, also constrained ones | `asm.residual_storage` after `assemble_vector!` |
