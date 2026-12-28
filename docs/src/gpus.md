```@meta
CurrentModule = FiniteElementContainers
```

# GPUs

The same kernels run on CPUs, NVIDIA GPUs and AMD GPUs. Set the problem up on the CPU, move the
parameters and the assembler to the GPU, solve, and move the parameters back for output.

```julia
using CUDA                                   # or: using AMDGPU

asm = SparseMatrixAssembler(u)
p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)

p_gpu = p |> cuda                            # or: p |> rocm
asm_gpu = asm |> cuda

solver = NewtonSolver(IterativeLinearSolver(asm_gpu, :cg))
integrator = QuasiStaticIntegrator(solver)
evolve!(integrator, p_gpu)

p = p_gpu |> cpu
write_field(pp, 1, names(u), p.field)
```

Things to know:

- Call `create_parameters` before moving the data. It sets up the constrained dofs on the CPU.
- Create the solver after moving the assembler.
- Use `IterativeLinearSolver`. `DirectLinearSolver` only works on the CPU.
- Use `coloring = NoColoring` for the function space, in particular for tetrahedra. See [Coloring](@ref).
- `cpu`, `cuda` and `rocm` return a moved copy. The original is not updated.

## Writing kernels for GPUs

- Annotate kernels with `@inline`.
- Only use static arrays. Anything that allocates fails to compile.
- The physics and the functions of boundary conditions need to be `isbits`. Use an `SVector` instead of a
  `Vector` in a physics struct.
- Avoid global variables that are not `const`.

## Tuning

The work group size of each kernel is a [preference](https://github.com/JuliaPackaging/Preferences.jl), 256 by default. This prints
the current values:

```@example gpus
using FiniteElementContainers
FiniteElementContainers.summarize_preferences()
```

Change one with the following and restart Julia:

```julia
using FiniteElementContainers, Preferences
set_preferences!(FiniteElementContainers, "assemble_vector_gpu_block_size" => 128)
```

The first example is not executed when the documentation is built, which happens without a GPU. The regression tests of the
package run the same steps on both kinds of devices.
