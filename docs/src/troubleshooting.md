```@meta
CurrentModule = FiniteElementContainers
```

# Troubleshooting

## Errors during setup

Names are `String`s, not `Symbol`s:

```jldoctest errors; filter = r"(ScalarFunction\().*"s => s"\1"
julia> using FiniteElementContainers

julia> mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (3, 3));

julia> V = FunctionSpace(mesh, H1Field, Lagrange);

julia> u = ScalarFunction(V, :u)
ERROR: MethodError: no method matching ScalarFunction(
[...]
```

A Dirichlet condition needs a place to act:

```jldoctest errors
julia> DirichletBC("u", (x, t) -> 0.0)
ERROR: block_name, nodeset_name, or sideset_name required as input arguments in DirichletBC
[...]
```

Output files need the extension `.e` or `.exo`:

```jldoctest errors
julia> PostProcessor(mesh, "output.vtu")
ERROR: Unsupported file type with extension ("output", ".vtu")
[...]
```

Other common errors:

| Message | Cause |
|:--|:--|
| `You need to implement the create_properties method` | The physics has `NP > 0`, so `create_properties(physics)` has no default. Pass the values of the properties to `create_parameters` instead. |
| `BlockMismatchError` | The names in `physics` or `props` are not the names of the element blocks. Compare with `block_names(mesh)`. |
| `KeyError` for a set name | The mesh has no node set or side set of that name. Print the mesh to see the names. |
| `MethodError` for `Sources` or `RobinBCs` | Write the vector with its type, `Source[...]` or `RobinBC[...]`. |
| `MethodError` for `FileMesh` with `GmshMesh` | Gmsh is not loaded. Add `using Gmsh`. |

## Errors during assembly

| Message | Cause |
|:--|:--|
| `MethodError: no method matching residual(...)` | Define the kernel as `FiniteElementContainers.residual`, not `residual`, and check the number of arguments. |
| `DimensionMismatch: Sizes (Size(4,), (1, 4))` | The residual kernel returns a matrix. Flatten it to a vector with `[:]`. |
| `MethodError: no method matching +(::SVector, ::Float64)` | The residual kernel returns a scalar. |
| `AssertionError` or `ArgumentError` in `update_dofs!` | A dof is both periodic and constrained by a `DirichletBC`. |
| `MethodError: no method matching Float64(::ForwardDiff.Dual...)` | A type is hard coded in a function that is differentiated, e.g. `SVector{1, Float64}` in a `RobinBC`. |

## Wrong results

| Symptom | Check |
|:--|:--|
| The load acts in the wrong direction | `NeumannBC` adds to the residual, see [Boundary conditions](@ref). |
| The load is too large by a factor of 2 or 3 | There should be one `NeumannBC` or `Source` per set, not one per component. |
| The solution is huge or has an arbitrary offset | There are not enough Dirichlet conditions. The direct solver may not report a singular matrix. |
| The initial condition has no effect | Call `initialize!` and set `field_old`, see [Initial conditions](@ref). |
| Nothing changes with time | Pass `times` to `create_parameters`. |
| State variables do not evolve | Copy `state_new` to `state_old` after each step, see [Physics](@ref). |
| Newton does not converge | Compare `stiffness` with `ForwardDiff.jacobian` of `residual`, as in [Tutorial 3](@ref "Tutorial 3: Coupled problem"). |
| The result is written, but the file cannot be opened | Call `close(pp)`. |

## Getting help

Please open an [issue](https://github.com/Cthonios/FiniteElementContainers.jl/issues) with a small example that can be run.
