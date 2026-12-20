```@meta
CurrentModule = FiniteElementContainers
```

# Initial conditions

An `InitialCondition` sets one variable on a block, node set or side set at the start of a simulation. The function
depends only on the position.

```@example ics
using FiniteElementContainers

struct Heat <: AbstractPhysics{1, 0, 0}
end

mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (5, 5))
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "temperature")
asm = SparseMatrixAssembler(u)

hot_spot(x) = exp(-10 * ((x[1] - 0.5)^2 + (x[2] - 0.5)^2))
ics = [InitialCondition("temperature", hot_spot; block_name = "block_1")]

p = create_parameters(mesh, asm, Heat(), create_properties(Heat()); ics = ics)
maximum(p.field)
```

`create_parameters` only stores them. Apply them with `initialize!`, and copy the result to the old solution
for kernels that use `u_el_old`:

```@example ics
FiniteElementContainers.initialize!(p)
p.field_old .= p.field
@assert maximum(p.field) ≈ 1 # hide
maximum(p.field)
```

[Tutorial 4](@ref "Tutorial 4: Transient problem") has a complete transient simulation, and
[Tutorial 8](@ref "Tutorial 8: Cahn-Hilliard equation") starts from random values.

- If several conditions set the same degree of freedom, the last one in the vector wins.
- Initial values of state variables come from [`create_initial_state`](@ref) instead.
- Dirichlet values override initial values once the first step is solved.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["InitialConditions.jl"]
Order = [:module, :type, :function]
```
