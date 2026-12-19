```@meta
CurrentModule = FiniteElementContainers
```

# DofManager

A `DofManager` keeps track of which degrees of freedom are unknown and which are constrained. An assembler creates
its own, so you only need this page if you write your own assembler or solver.

```@example dof
using FiniteElementContainers
mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (3, 3))
u = VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
dof = DofManager(u)
print(dof) # hide
```

## Fields and unknowns

A *field* has all dofs, and a vector of *unknowns* only the unconstrained ones.

```@example dof
size(create_field(dof)), length(create_unknowns(dof))
```

In the beginning, all dofs are unknown. Dof `d` of node `n` has the number `NF * (n - 1) + d`. Constrain some by number, here both
components of node 1. The other arguments are for periodic dofs.

```@example dof
update_dofs!(dof, [1, 2], Int[], Int[])
@assert length(create_unknowns(dof)) == 16 # hide
length(create_unknowns(dof))
```

`create_parameters` does this for you based on the boundary conditions.

Copy unknowns into a field with `update_field_unknowns!`. Constrained dofs keep their values.

```@example dof
U = create_field(dof)
Uu = create_unknowns(dof)
Uu .= 1.0
update_field_unknowns!(U, dof, Uu)
@assert sum(U) == 16 # hide
U
```

`extract_field_unknowns!` goes the other way:

```@example dof
Uu .= 0.0
FiniteElementContainers.extract_field_unknowns!(Uu, dof, U)
@assert all(==(1), Uu) # hide
sum(Uu)
```

## Looking up a number

`dof_to_unknown_index` returns the position of a dof in the vector of unknowns, or ``-1`` for a Dirichlet dof.

```@example dof
lookup(d) = FiniteElementContainers.dof_to_unknown_index(dof, d)
@assert lookup.(1:4) == [-1, -1, 1, 2] # hide
lookup.(1:4)
```

`dof.unknown_dofs` is the inverse, the dof number of each unknown.

## Periodic dofs

The last two arguments of `update_dofs!` are pairs of periodic dofs. The dof on side B is not an unknown, but shares the
one on side A. Tie both components of node 3 to node 1, without Dirichlet conditions:

```@example dof
update_dofs!(dof, Int[], [1, 2], [5, 6])
@assert lookup(5) == lookup(1) && length(create_unknowns(dof)) == 16 # hide
lookup(1), lookup(5), length(create_unknowns(dof))
```

Every call of `update_dofs!` replaces the previous constraints.

## Condensed systems

With `use_condensed = true`, `create_unknowns` returns a vector of all dofs, so the size of a system does not change when constraints do.
The assembler then replaces the equations of the constrained dofs.

```@example dof
condensed = DofManager(u; use_condensed = true)
update_dofs!(condensed, [1, 2], Int[], Int[])
@assert length(create_unknowns(condensed)) == 18 # hide
length(create_unknowns(condensed))
```

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["DofManagers.jl"]
Order = [:module, :type, :function]
```
