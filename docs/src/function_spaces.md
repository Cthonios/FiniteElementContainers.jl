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

The second argument is the type of field and the third the type of polynomial. Only
`H1Field` with `Lagrange` is fully supported for now.

Vector fields with continuous normal components (`HdivField` with `RaviartThomas`) are supported at
the lowest order on meshes of triangles, quadrilaterals, tetrahedra and hexahedra, and those with
continuous tangential components (`HcurlField` with `NedelecFirstKind`) on 2D meshes:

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

The polynomial degree has to match the number of nodes per element in the mesh. Setting `p_degree`
does not add nodes to the mesh.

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
