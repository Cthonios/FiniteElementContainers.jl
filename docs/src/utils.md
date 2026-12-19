```@meta
CurrentModule = FiniteElementContainers
```

# Utilities

These functions are the building blocks of the assemblers. Use them to write loops that run on any device.

## Loops over an array

`fec_foreach(f, array)` calls `f(i)` for each index of an array. It runs on the device of the array: in a serial loop, on all threads, or
on a GPU.

```@example utils
using FiniteElementContainers
const FEC = FiniteElementContainers

x = collect(1.0:5.0)
y = zeros(5)
FEC.fec_foreach(x) do i
    y[i] = x[i]^2
end
@assert y == x .^ 2 # hide
y
```

Two iterations must not write to the same entry. If they do, as when elements add to a shared node, use `fec_atomic_add!`.

## Loops over blocks and elements

`foreach_block` loops over the blocks of a function space, and `foreach_element` over the elements of one. This counts the elements around each node:

```@example utils
mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (3, 3))
V = FunctionSpace(mesh, H1Field, Lagrange)
count = H1Field(zeros(1, 9))

FEC.foreach_block(V) do ref_fe, b
    offset = FEC.block_offset(V.elem_conns, b)
    FEC.foreach_element(V.elem_conns, b) do e
        nodes = FEC.connectivity(ref_fe, V.elem_conns.data, e, offset)
        for n in nodes
            FEC.fec_atomic_add!(count, n, 1.0)
        end
    end
end
@assert sort(vec(count.data)) == [1, 1, 1, 1, 2, 2, 2, 2, 4] # hide
Int.(reshape(count.data, 3, 3))
```

Corners belong to one element, edges to two and the node in the middle to four.

!!! tip "Why two loops?"
    Blocks can have different element types. `foreach_block` passes the reference element of each block to the function, so
    that the compiler knows the number of nodes in the inner loop. `connectivity(ref_fe, ...)` uses this to return an `SVector`, which works on GPUs.

For loops that allocate nothing and run on GPUs, follow the rules in [GPUs](@ref).

## Creating and moving data

| Function | Purpose |
|:--|:--|
| `fec_dense_array(backend, T, n)` | zeros on the device of `backend` |
| `cuda(x)`, `rocm(x)`, `cpu(x)` | move an assembler, parameters or a field |
| `to_backend(backend, x)` | the same for a KernelAbstractions backend |
| `to_host(x)` | same as `cpu(x)` |

`KernelAbstractions.get_backend(x)` tells where the data of a field, assembler or parameters is.

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["src/Utils.jl", "src/FiniteElementContainers.jl"]
Order = [:module, :type, :function]
```
