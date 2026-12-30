```@meta
CurrentModule = FiniteElementContainers
```

# Function spaces

A `FunctionSpace` combines a mesh with shape functions and a quadrature rule.

```@example fspace
using FiniteElementContainers
mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (5, 5))
V = FunctionSpace(mesh, H1Field, Lagrange)
```

The second argument is the type of field and the third the type of polynomial. The home page has a
[table](@ref "Supported function spaces") of the combinations and elements that are supported.

- `H1Field` with `Lagrange` is continuous, with dofs at the nodes of the mesh.
- `L2Field` with `Lagrange` is discontinuous between elements. Choose the degree with `p_degree`, which can be 0.
- `HdivField` with `RaviartThomas` has vectors with continuous normal components and one dof per facet.
- `HcurlField` with `NedelecFirstKind` has vectors with continuous tangential components and one dof per edge, on 2D meshes:

```@example fspace
V_curl = FunctionSpace(mesh, HcurlField, NedelecFirstKind)
FiniteElementContainers.num_entities(V_curl) # one dof per edge
```

## Polynomial and quadrature degree

The defaults follow from the element type of each block: the polynomial degree of the element, and a
quadrature degree that integrates the stiffness of an element with constant material properties. Override the
latter with `q_degree`, for example for a strongly nonlinear material:

```@example fspace
V = FunctionSpace(mesh, H1Field, Lagrange; q_degree = 3)
FiniteElementContainers.block_quadrature_size(V, 1) # quadrature points, elements
```

For an `H1Field` the polynomial degree has to match the number of nodes per element in the mesh. Setting `p_degree`
does not add nodes to the mesh. For an `L2Field` it is independent of the mesh, but from degree 2 on you also need a larger `q_degree`.

## Elements

Kernels are compiled for the elements that the mesh has. In [trimmed executables](@ref "Trimmed executables") the mesh is not
known when they are compiled, so pass the elements that it can have after the type of polynomial, either all that are
supported in a dimension or only those that you need:

```@example fspace
V_all = FunctionSpace(mesh, H1Field, Lagrange, supported_elements(Val(2)))
V_quad = FunctionSpace(mesh, H1Field, Lagrange, (Quad{Lagrange, 1}(),))
V_all.elements, V_quad.elements
```

`supported_elements` are the elements of an `H1Field` and, with the default `p_degree`, of an `L2Field`. For the other spaces
write the elements out. They are of degree 0:

```@example fspace
V_div = FunctionSpace(mesh, HdivField, RaviartThomas, (Quad{RaviartThomas, 0}(), Tri{RaviartThomas, 0}()))
V_curl = FunctionSpace(mesh, HcurlField, NedelecFirstKind, (Quad{NedelecFirstKind, 0}(), Tri{NedelecFirstKind, 0}()))
P_0 = FunctionSpace(mesh, L2Field, Lagrange, (Quad{Lagrange, 0}(), Tri{Lagrange, 0}()); p_degree = 0)
nothing # hide
```

## Coloring

Elements that share a dof must not add to it at the same time. The `coloring` of the function space
decides how the assembly of vectors, matrix actions and diagonals prevents that:

- `DofColoring`, the default, runs one kernel for each color, whose elements share no dofs. The results are
  the same in each run.
- `NoColoring` runs one kernel for all elements, which adds to the dofs atomically. The order of the additions
  varies, so results differ by round-off between runs.

```@example fspace
V_atomic = FunctionSpace(mesh, H1Field, Lagrange; coloring = NoColoring)
FiniteElementContainers.num_colors(V), FiniteElementContainers.num_colors(V_atomic)
```

A node needs as many colors as it has elements, often more than 40 in a mesh of tetrahedra, and each color is a
separate kernel on a GPU. `NoColoring` is usually faster there. On CPU threads `DofColoring` is usually as fast or
faster, in particular for in-place kernels.

All fields of a `BlockSparseMatrixAssembler` need the same choice. In-place kernels can only use `+=` and `-=` on
their element vector with `NoColoring`, not set its entries.

## Rigid body modes

`rigid_body_modes` returns the rigid body modes of a displacement field, for example to check an
elasticity kernel or to build the near null space of a multigrid preconditioner. Each row is a mode and each
column a degree of freedom. The rows are

- in 2D: translation in ``x`` and ``y``, rotation
- in 3D: translation in ``x``, ``y`` and ``z``, rotation about ``x``, ``y`` and ``z``

```@example fspace
R = FiniteElementContainers.rigid_body_modes(V)
size(R)
```

With a displacement field `U` as second argument, the modes are computed in the deformed configuration.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["FunctionSpaces.jl"]
Order = [:module, :type, :function]
```
