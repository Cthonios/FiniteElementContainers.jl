```@meta
CurrentModule = FiniteElementContainers
```

# Fields

Fields are arrays that know how their entries are arranged. They wrap a vector, on the CPU or a GPU, and are indexed like
a matrix. The number of fields per node is part of the type, so that kernels can use static arrays.

| Type | Values at | Used for | Shape of a block |
|:--|:--|:--|:--|
| `H1Field` | nodes | solutions, coordinates | not split into blocks |
| `L2Field` | quadrature points | energies, stresses | fields × points × elements |
| `PropertyField` | blocks or elements | material properties | properties, or properties × elements |
| `StateVariableField` | quadrature points | state variables | states × points × elements |
| `Connectivity` | elements | node numbers | nodes × elements |

All of them store their values in `field.data`, a plain vector. [How data is organized](@ref) explains why.

## H1Field

```@example fields
using FiniteElementContainers
field = H1Field([1.0 3.0 5.0; 2.0 4.0 6.0])
```

Rows are components and columns are nodes.

```@example fields
field[2, 3]
```

```@example fields
field[:, 1]
```

```@example fields
num_fields(field), num_entities(field)
```

The values are stored node by node in `field.data`:

```@example fields
field.data
```

`create_field(asm)` creates a field filled with zeros of the right size and on the same device as an assembler.

It can be used like any other array, for example in broadcasts:

```@example fields
field .= 2 .* field
@assert field[2, 3] == 12 # hide
sum(field)
```

## A mesh with two blocks

The other fields are split into blocks. Their examples use [`two_materials.geo`](assets/two_materials.geo), which has the blocks
`copper` and `steel`.

```@example fields
using Gmsh
const FEC = FiniteElementContainers

mesh = UnstructuredMesh("two_materials.geo")
V = FunctionSpace(mesh, H1Field, Lagrange)
[(name, FEC.num_elements(V, b)) for (b, name) in enumerate(FEC.block_names(mesh))]
```

## Connectivity

`connectivity(V, b)` is a matrix with the node numbers of block `b`, one column per element. With an element number it
returns one column.

```@example fields
FEC.connectivity(V, 1, 2) # element 1 of block 2
```

Elements are numbered from 1 in each block, so an element is always identified by the pair `e, b`.

## L2Field

`block_view` returns the data of a block as an array with three dimensions. It is a view, so you can write to it.

```@example fields
qsizes = FEC.block_quadrature_sizes(V) # quadrature points and elements of each block
stress = L2Field(undef, Float64, 3, qsizes) # three components
fill!(stress, 0.0)

steel = FEC.block_view(stress, 2)
steel[1, :, :] .= 5.0
@assert sum(stress) == 5 * prod(qsizes[2]) # hide
size(steel)
```

The quadrature values of an assembler have the same layout, in `asm.scalar_quadrature_storage`.

## PropertyField

Each entry describes one block: a vector if the properties are constant, or a matrix with one column per element. `create_parameters` builds the
field from your properties and stores it in `p.properties`.

```@example fields
conductivity = [50.0 + e for _ in 1:1, e in 1:FEC.num_elements(V, 2)]
props = FEC.PropertyField([[400.0], conductivity])
@assert FEC.properties(props, 7, 1)[1] == 400 && FEC.properties(props, 7, 2)[1] == 57 # hide
FEC.properties(props, 7, 1)[1], FEC.properties(props, 7, 2)[1]
```

`properties(field, e, b)` returns a view for element `e` of block `b`, whichever way the block is stored. This is what a kernel receives as `props_el`.

## StateVariableField

Blocks can have different numbers of state variables. Here copper has none and steel has two:

```@example fields
state = FEC.StateVariableField(undef, Float64, [0, 2], qsizes)
fill!(state, 0.0)

state_q = FEC.state_variables(state, 1, 7, 2) # point 1 of element 7 in block 2
state_q[2] = 0.1
@assert FEC.block_view(state, 2)[2, 1, 7] == 0.1 # hide
FEC.block_view(state, 2)[2, 1, 7]
```

`state_variables` returns a view as well. Kernels receive one of the old state and one of the new. The parameters hold both as `p.state_old` and `p.state_new`.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["src/Fields.jl"]
Order = [:module, :type, :function]
```
