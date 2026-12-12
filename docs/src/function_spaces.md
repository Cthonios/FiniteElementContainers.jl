# FunctionSpace

```@repl fspace
using Exodus, FiniteElementContainers
mesh = UnstructuredMesh("../../test/poisson/poisson.g")
V = FunctionSpace(mesh, H1Field, Lagrange)
```

## API
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["FunctionSpaces.jl"]
Order = [:type, :function]
```

# Rigid Body Modes

The rigid body modes of a displacement field can be computed from a function space.

```julia
V = FunctionSpace(mesh, H1Field, Lagrange)
R = FiniteElementContainers.rigid_body_modes(V)
```

Given a displacement field `U` of the same size as the coordinates, the modes are computed in the current configuration instead.

```julia
R = FiniteElementContainers.rigid_body_modes(V, U)
```

Each row of `R` is a mode and each column a degree of freedom. In 2D the modes are

* x translation
* y translation
* rotation

while in 3D they are

* Tx
* Ty
* Tz
* Rx
* Ry
* Rz

These modes are useful for

* nullspace construction,
* multigrid methods,
* constrained optimization,
* singular stiffness matrices,
* elasticity verification tests.
