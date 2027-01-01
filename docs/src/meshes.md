```@meta
CurrentModule = FiniteElementContainers
```

# Meshes

A mesh holds nodal coordinates, element blocks, node sets and side sets. The rest of the package
does not depend on where a mesh came from.

## Structured meshes

`StructuredMesh(type, mins, maxs, counts)` meshes a rectangle or a box. `counts` is the number of
*nodes* in each direction, so this mesh has ``4 \times 2`` elements:

```@example meshes
using FiniteElementContainers
mesh = StructuredMesh("quad", (0.0, 0.0), (2.0, 1.0), (5, 3))
```

| `type` | Dimension | Sets |
|:--|:--|:--|
| `"quad"`, `"tri"` | 2 | `left`, `right`, `bottom`, `top` |
| `"hex"`, `"tet"` | 3 | the same, and `front`, `back` |

The only element block is `block_1`.

## Reading a mesh file

`UnstructuredMesh(file)` selects the reader from the file name:

| Extension | Format | Requires |
|:--|:--|:--|
| `.g`, `.e`, `.exo` | Exodus II | nothing |
| `.geo`, `.msh` | Gmsh | `using Gmsh` |

```@example meshes
using Gmsh
mesh = UnstructuredMesh("square.geo")
```

For Gmsh files:

- Physical groups of the highest dimension become element blocks. Those one dimension lower become
  a node set *and* a side set of the same name.
- Give every physical group a name, and put every surface (volume in 3D) in exactly one group.
- A group for a block has to consist of a single surface or volume with a single element type.
- Side sets are built only for Tri3, Tri6, Quad4, Quad9, Tet4, Tet10 and Hex8.

The keyword arguments `create_edges`, `create_faces` and `p_order` of `UnstructuredMesh` are accepted
but have no effect yet. For a higher order mesh, create one with the mesh generator.

## Refining a mesh

With `using Gmsh, T8code`, `T8codeMesh` reads a Gmsh file into a
[t8code](https://github.com/DLR-AMR/t8code) forest and `refine` splits its elements:

```@example meshes
using Gmsh, T8code
coarse = UnstructuredMesh(T8codeMesh(), "square.geo")
fine = refine(coarse) # all elements
local_fine = refine(coarse, coarse.sideset_elems["boundary"]) # by element id
map(mesh -> length(mesh.element_id_map), (coarse, fine, local_fine))
```

`refine` returns a new mesh with new element ids and keeps the blocks, node sets and side sets.
The result has no hanging nodes. t8code does create them, also for triangles and tetrahedra, but
the neighbors of refined elements are split to remove them.

`coarsen` is the inverse. It only merges elements if all that came from the same one are given.
To refine some elements and coarsen others at once, use the keyword `coarsen_elements` of `refine`.
`transfer_field!` interpolates a nodal field on another mesh from the same file:

```@example meshes
u_coarse = H1Field(sum(coarse.nodal_coords; dims = 1))
u_fine = H1Field(zeros(1, size(fine.nodal_coords, 2)))
transfer_field!(u_fine, fine, u_coarse, coarse)
@assert u_fine ≈ sum(fine.nodal_coords; dims = 1) # hide
@assert length(coarsen(fine).element_id_map) == length(coarse.element_id_map) # hide
length(coarsen(fine).element_id_map)
```

These functions also work on a mesh that is [distributed over MPI ranks](@ref "Adaptive meshes").

- Only Tri3, Tri6, Tet4 and Tet10 elements are supported.
- The refined mesh has the shape of the coarse one. New nodes on a curved boundary are on the
  curved sides of quadratic elements, or the straight sides of linear ones, not on the geometry.
- The elements of the file cannot be coarsened any further.
- Only nodal fields can be transferred, not state variables or `HcurlField`s and `HdivField`s.
- Use T8code 0.8. Later versions need MPICH 5, which the HDF5 library of Exodus.jl does not support.

## Accessing mesh data

```@example meshes
mesh = StructuredMesh("quad", (0.0, 0.0), (2.0, 1.0), (5, 3))
size(mesh.nodal_coords) # dimensions × nodes
```

```@example meshes
mesh.element_conns["block_1"] # nodes per element × elements
```

```@example meshes
mesh.nodeset_nodes["left"]
```

The elements and local side numbers of a side set are in `mesh.sideset_elems` and
`mesh.sideset_sides`.

## Block order

Per-block data is stored in `Dict`s keyed by block name, while much of the package refers to
block `b` by position. A `Dict` has no meaningful order, so always use `block_names` to
convert between the two: block `b` is `block_names(mesh)[b]`.

```@example meshes
block_names(mesh)
```

A `FunctionSpace` uses the same order.

## Writing a mesh

`write_to_file` writes any mesh as an Exodus file. An existing file is replaced.

```@example meshes
FiniteElementContainers.write_to_file(mesh, "rectangle.g")
@assert size(UnstructuredMesh("rectangle.g").nodal_coords) == size(mesh.nodal_coords) # hide
nothing # hide
```

See [Post-processing](@ref) to write results.

## Supporting another file format

Add a subtype of `AbstractMeshFileType` and a constructor `FileMesh(::MyFormat, file_name)`, then
implement these methods for the resulting `FileMesh`:

- `nodal_coordinates_and_ids`, `num_dimensions`, `element_ids`, `element_blocks`
- `nodesets`, `sidesets`
- `copy_mesh`, if `PostProcessor` should work with the format

`src/meshes/Exodus.jl` and `ext/GmshExt.jl` are complete examples.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["meshes/Meshes.jl", "meshes/StructuredMesh.jl", "meshes/UnstructuredMesh.jl", "meshes/Topology.jl", "meshes/Coloring.jl", "meshes/Exodus.jl"]
Order = [:module, :type, :function]
```

### T8code extension

```@autodocs
Modules = [Main.t8code_ext]
Order = [:module, :type, :function]
```

### Gmsh extension

```@autodocs
Modules = [Main.gmsh_ext]
Order = [:module, :type, :function]
```
