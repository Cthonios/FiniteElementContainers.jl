```@meta
CurrentModule = FiniteElementContainers
```

# FiniteElementContainers.jl

`FiniteElementContainers.jl` provides the building blocks for writing finite element
applications in Julia. You write the physics as small functions evaluated at a quadrature
point. The package handles meshes, degrees of freedom, boundary conditions, assembly and
output, on CPUs and GPUs.

## Highlights

- **Different physics in each block.** Blocks of a mesh can have their own physics, material properties, state variables and element type.
- **Kernels for CPUs and GPUs.** The same kernels run on CPUs and on AMD and NVIDIA GPUs. See [GPUs](@ref).
- **Made for solid mechanics.** [Formulations](@ref) let one kernel serve plane strain and 3D, and state
  variables for path-dependent materials are built in.
- **You choose how much to optimize.** Return small static arrays, add to the global arrays
  [in place](@ref "Tutorial 6: In-place kernels"), or go matrix-free.
- **Your solver, if you want.** Residuals, matrices and matrix-free actions are available directly. See [Assemblers](@ref).
- **Compiled applications.** Build a command line program that reads its mesh, boundary conditions and functions from an input
  file. See below.

### Standalone programs with `--trim`

An application can be compiled with [JuliaC](https://github.com/JuliaLang/JuliaC.jl) and `--trim` to a native executable that can run
without a Julia installation. The Poisson solver in
[`examples/app`](https://github.com/Cthonios/FiniteElementContainers.jl/tree/main/examples/app) becomes a 33 MB executable (215 MB with all libraries).
It starts, reads its input file, solves and writes the result in less than 0.1 seconds.

Boundary conditions and sources are written as [Expressions](@ref) in the input file, so they can change without compiling again.

!!! warning "Work in progress"
    Trimming is experimental in Julia and in this package. The application has to be written in a type-stable style, and some features are
    not supported. [Trimmed executables](@ref) lists what works and how.

## Comparison with other packages

Julia has several good finite element packages. This table compares the closest ones, as of December 2026:

| | This package | [Ferrite](https://github.com/Ferrite-FEM/Ferrite.jl) | [Gridap](https://github.com/gridap/Gridap.jl) | [FinEtools](https://github.com/PetrKryslUCSD/FinEtools.jl) | [LowLevelFEM](https://github.com/perebalazs/LowLevelFEM.jl) |
|:--|:--|:--|:--|:--|:--|
| You write | kernels at a quadrature point | element routines and the assembly loop | the weak form | calls to ready-made operators, or your own element loop | the weak form, or calls to ready-made operators |
| Ready-made solid mechanics | formulations, but no materials | no | no | linear and nonlinear, in add-on packages | linear, hyperelastic, shells, contact |
| Function spaces | ``H^1`` | ``H^1``, ``L^2``, ``H(\mathrm{div})``, ``H(\mathrm{curl})`` | ``H^1``, ``L^2``, ``H(\mathrm{div})``, ``H(\mathrm{curl})`` | ``H^1`` | ``H^1`` |
| Adaptive refinement | no | yes | yes | no | no |
| GPUs | AMD and NVIDIA | experimental | not in the main package | no | no |
| MPI | through PartitionedArrays, early | [FerriteDistributed](https://github.com/Ferrite-FEM/FerriteDistributed.jl), experimental | [GridapDistributed](https://github.com/gridap/GridapDistributed.jl) | not in the main package | no |
| Mesh files | Exodus, Gmsh | Gmsh through [FerriteGmsh](https://github.com/Ferrite-FEM/FerriteGmsh.jl) | Gmsh through [GridapGmsh](https://github.com/gridap/GridapGmsh.jl) | Abaqus, NASTRAN | Gmsh, built in |
| Output | Exodus | VTK | VTK | VTK | Gmsh views |
| Trimmed executables | work in progress | not documented | not documented | not documented | not documented |

[Performance](@ref) compares run times and memory on one problem.

**Use this package if** you work on solid mechanics with several materials, want to run your own kernels on GPUs, use Exodus meshes, or
want to ship a compiled application.

**Use Ferrite.jl if** you want full control over the assembly loop, or need adaptive refinement or ``H(\mathrm{div})`` and ``H(\mathrm{curl})``
elements.

**Use Gridap.jl if** you want to go from a weak form to a solution with little code, or need mixed methods or large MPI
runs. Its ecosystem also covers embedded methods and topology optimization.

**Use FinEtools.jl if** you want a mature toolkit with ready-made packages for stress analysis, heat conduction, acoustics, or beams and
shells.

**Use LowLevelFEM.jl if** you want short scripts for engineering problems, from a Gmsh geometry to loads, results and plots, with access to every matrix.

Others solve different problems:

- [ExtendableFEM.jl](https://github.com/WIAS-PDELib/ExtendableFEM.jl) describes problems through operators, with a focus on multiphysics and numerical analysis.
- [Trixi.jl](https://github.com/trixi-framework/Trixi.jl) solves conservation laws with high-order discontinuous Galerkin methods.
- [MFEM.jl](https://github.com/mfem/MFEM.jl) is an interface to the C++ library MFEM.

These packages change quickly. If something here is out of date, please open an issue.

## Installation

```julia
using Pkg
Pkg.add("FiniteElementContainers")
```

Some features are package extensions, which load when you load the package they depend on:

| To use | Also load |
|:--|:--|
| Gmsh meshes (`.geo`, `.msh`) | `Gmsh` |
| NVIDIA GPUs | `CUDA` |
| AMD GPUs | `AMDGPU` |
| MPI | `PartitionedArrays` |
| YAML input files | `YAML` |

Exodus meshes (`.g`, `.e`, `.exo`) work out of the box.

## Where to go next

- New to the package? Read [Getting started](@ref), then the tutorials in order.
- Want faster kernels? See [Tutorial 6](@ref "Tutorial 6: In-place kernels").
- Solving for several fields with different elements? See [Tutorial 7](@ref "Tutorial 7: Mixed formulation").
- Interested in fluids? See [Tutorial 9](@ref "Tutorial 9: Stokes flow with an iterative solver") and
  [Tutorial 10](@ref "Tutorial 10: Navier-Stokes equations").
- Have an error you don't understand? See [Troubleshooting](@ref).
- Writing your own equations? See [Physics](@ref) for the kernel interface and
  [Boundary conditions](@ref) for the sign conventions.
- Looking up a function? Each page of the manual ends with its API reference.

Applications built on this package include
[Cthonios.jl](https://github.com/Cthonios/Cthonios.jl) and
[Carina.jl](https://github.com/sandialabs/Carina.jl).
