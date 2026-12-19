```@meta
CurrentModule = FiniteElementContainers
```

# Post-processing

Results are written to Exodus files, which ParaView and VisIt can open.

```@example pp
using FiniteElementContainers

mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (5, 5))
u = VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "displ")
U = create_field(DofManager(u))

pp = PostProcessor(mesh, "output.e", u)
for n in 1:3
    U[1, :] .= 0.1 * n .* mesh.nodal_coords[1, :]
    write_times(pp, n, Float64(n))
    write_field(pp, n, names(u), U)
end
close(pp)
```

- The file name has to end in `.e` or `.exo`.
- The index `n` starts at 1 and increases by one for each output.
- The file is complete only after `close`.

## Additional nodal fields

All variables have to be declared when the file is created. Pass further functions, or names with
`extra_nodal_names`:

```@example pp
pp = PostProcessor(mesh, "output.e", u; extra_nodal_names = ["distance"])
distance = H1Field(reshape([hypot(x...) for x in eachcol(mesh.nodal_coords)], 1, :))
write_times(pp, 1, 0.0)
write_field(pp, 1, names(u), U)
write_field(pp, 1, ("distance",), distance)
close(pp)
```

## Reading results

A result file is an Exodus file and can be read with [Exodus.jl](https://github.com/cmhamel/Exodus.jl):

```@example pp
using Exodus
exo = ExodusDatabase("output.e", "r")
values_read = read_values(exo, NodalVariable, 1, "distance")
close(exo)
@assert values_read ≈ distance[1, :] # hide
maximum(values_read)
```

## Integrated quantities

To integrate a quantity over the domain, write it as an `energy` kernel and assemble it with `assemble_scalar!`. See [Physics](@ref)
for an example.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["PostProcessors.jl"]
Order = [:module, :type, :function]
```
