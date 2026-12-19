```@meta
CurrentModule = FiniteElementContainers
```

# Functions

A function names the unknowns on a [function space](@ref "Function spaces"). It does not store values: those are in
[`H1Field`](@ref)s. The names are used in boundary conditions and output files.

```@example functions
using FiniteElementContainers
mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (3, 3))
V = FunctionSpace(mesh, H1Field, Lagrange)

temperature = ScalarFunction(V, "temperature")
```

A `VectorFunction` has one component per dimension:

```@example functions
displacement = VectorFunction(V, "displ")
```

You can also choose the names yourself, which allows any number of components:

```@example functions
VectorFunction(V, ("a", "b", "c"))
```

Tensor functions always have 3D components, unless `use_spatial_dimension = true`:

```@example functions
names(SymmetricTensorFunction(V, "stress"))
```

```@example functions
names(TensorFunction(V, "F"; use_spatial_dimension = true))
```

## Coupled problems

`GeneralFunction` combines functions on the same function space. The order determines the order of the
fields in your kernels, here two displacements followed by the temperature.

```@example functions
GeneralFunction(displacement, temperature)
```

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["src/Functions.jl"]
Order = [:module, :type, :function]
```
