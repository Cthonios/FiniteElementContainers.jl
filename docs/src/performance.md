# Performance

This page compares this package with Ferrite, FinEtools, Gridap and LowLevelFEM on one hyperelastic problem. It covers complete simulations
of 100 load steps, and the residual and stiffness assembly on their own.

!!! warning "Read this first"
    These benchmarks were written for this package's documentation, by the side that stands to gain from them. The authors of the other
    packages have not reviewed or tuned the code. They cover one problem, one element type and one CPU core. [Limits of this study](@ref) lists the choices that
    favor or hurt each package. Corrections are welcome.

In short:

- Once compiled, the in-place kernels of this package ran 100 steps the fastest on all three meshes: 17% less time than FinEtools on the smallest and 7% less
  on the largest. The default kernels are about level with FinEtools.
- This package takes about 7 seconds to load and compile, against about 4 for FinEtools and LowLevelFEM. In a short run that matters more than the run time.
- Assembly in this package allocates nothing, but the package **holds the most memory of all**: 7 times as much as Ferrite.
- For the four fastest entries, the linear solver takes 66% to 77% of the time on the largest of these meshes, and it is the same for all of them.

## The problem

A unit cube is clamped on one face. The opposite face is pulled by 10% in 100 equal, quasi-static steps, with its sideways motion fixed. The material is
compressible neo-Hookean, with ``E = 1`` and ``\nu = 0.3``:

```math
\mathbf{P} = \mu \left(\mathbf{F} - \mathbf{F}^{-T}\right) + \lambda \ln(J)\, \mathbf{F}^{-T}
```

| Mesh | 8³ | 16³ | 24³ | 32³ |
|:--|--:|--:|--:|--:|
| `Hex8` elements | 512 | 4,096 | 13,824 | 32,768 |
| Free unknowns | 1,701 | 13,005 | 43,125 | 101,277 |

Every package uses the same Gmsh meshes, 2×2×2 Gauss points, Newton loop (relative tolerance ``10^{-8}``) and linear solver: conjugate gradients from
Krylov.jl with a Jacobi preconditioner (relative tolerance ``10^{-10}``). Every package needed 300 Newton iterations, and
the norms of the final displacements agree to 15 digits, so they solve the same problem.

"Default" and "in-place" are the two ways to write kernels in this package. [Tutorial 6](tutorials/6_in_place_kernels.md) explains the difference.

The timings ran on one core of an AMD Ryzen 9 9950X in December 2026. This package was timed last, at 0.20.0 with ReferenceFiniteElements 0.18.0 and Julia 1.13.6.
The others ran earlier with Julia 1.13.5: Ferrite 1.7.0, FinEtools 8.2.13, Gridap 0.20.12 and LowLevelFEM 1.21.1. They were not timed again,
so small differences can also come from the Julia version. This package's previous code took 0.4 seconds longer to load with 1.13.6, and its assembly times stayed within 5%.

## Complete runs of 100 steps

### Run time

Each run is a new Julia process that first takes two steps on the 8³ mesh, which loads and compiles everything. Then the 100 steps are timed, including reading the
mesh and setup. Nothing was compiled during any of these timings. Each case ran twice, and the table shows both times in seconds:

| | 8³ | 16³ | 24³ |
|:--|--:|--:|--:|
| This package, in-place | 1.24 / 1.19 | 23.8 / 23.9 | 109 / 115 |
| This package, default | 1.43 / 1.42 | 25.9 / 25.7 | 116 / 114 |
| FinEtools | 1.49 / 1.45 | 26.6 / 28.1 | 118 / 122 |
| Ferrite | 2.39 / 2.35 | 31.3 / 31.0 | 136 / 135 |
| LowLevelFEM | 3.30 / 3.30 | 43.5 / 43.6 | 178 / 178 |
| Gridap | 8.86 / 8.24 | 81.5 / 78.0 | 287 / 358 |

The 32³ mesh was not run for 100 steps. Gridap's two runs on the 24³ mesh differ by about 20%, for a reason we did not find. The other pairs agree to within 8%, so smaller
differences between packages mean little.

![Stacked bars of the run time on the 8³, 16³ and 24³ meshes, split into linear solver, stiffness and residual, and of the startup time, split into loading and compiling](assets/performance_total.png)

The bars show the mean of the two runs. This is the 24³ mesh in seconds. Each run assembles 400 residuals and 300 stiffness matrices:

| | Residual | Stiffness | Linear solver | Other |
|:--|--:|--:|--:|--:|
| This package, in-place | 2.6 | 23.2 | 86.0 | 0.1 |
| This package, default | 6.6 | 26.0 | 82.7 | 0.1 |
| FinEtools | 4.0 | 33.0 | 83.1 | 0.0 |
| Ferrite | 5.1 | 40.0 | 89.8 | 0.4 |
| LowLevelFEM | with stiffness | 95.0 | 82.9 | 0.0 |
| Gridap | 19.4 | 221.1 | 81.9 | 0.1 |

LowLevelFEM computes the residual and stiffness together, so they can't be separated. "Other" includes reading the mesh, setup and applying the boundary conditions of each step.
It is part of the totals in the figure, but too small to draw. In one of the two in-place runs the linear solver took 89 seconds instead of 83, which raises that mean.
A better preconditioner would shorten all of these runs, and would make the differences between the packages matter more.

### Startup

You pay for this once per Julia session, whatever the size of the mesh. It leaves out starting Julia and installing or precompiling packages. These are means over
all runs, in seconds:

| | Load | Compile | Total |
|:--|--:|--:|--:|
| This package, in-place | 1.9 | 5.0 | 6.9 |
| This package, default | 1.9 | 5.5 | 7.4 |
| FinEtools | 0.6 | 3.7 | 4.3 |
| Ferrite | 0.4 | 6.5 | 6.9 |
| LowLevelFEM | 0.8 | 2.8 | 3.6 |
| Gridap | 1.4 | 18.9 | 20.4 |

### Memory allocated

This is everything allocated during the 100 steps, including by the linear solver. Most of it is freed again along the way, so it measures
work for the garbage collector and not the memory you need.

| | 8³ | 16³ | 24³ | GC time at 24³ |
|:--|--:|--:|--:|--:|
| This package, in-place | 0.07 GiB | 0.45 GiB | 1.62 GiB | 0.2 s |
| This package, default | 0.07 GiB | 0.45 GiB | 1.62 GiB | 0.2 s |
| FinEtools | 2.52 GiB | 20.0 GiB | 67.7 GiB | 5.2 s |
| Ferrite | 0.07 GiB | 0.52 GiB | 1.37 GiB | 0.1 s |
| LowLevelFEM | 3.65 GiB | 29.3 GiB | 98.8 GiB | 12.7 s |
| Gridap | 0.54 GiB | 0.89 GiB | 1.95 GiB | 0.2 s |

## Residual assembly

This is the best time in milliseconds for one residual, after compilation, over at least 10 samples:

| | 8³ | 16³ | 24³ | 32³ |
|:--|--:|--:|--:|--:|
| This package, in-place | 0.254 | 1.97 | 6.65 | 15.8 |
| This package, default | 0.627 | 4.83 | 16.5 | 41.2 |
| FinEtools | 0.422 | 3.03 | 10.0 | 23.9 |
| Ferrite | 0.487 | 3.83 | 13.1 | 30.8 |
| LowLevelFEM | 6.66 | 54.8 | 186 | 475 |
| Gridap | 1.88 | 12.8 | 42.8 | 101 |

And the memory allocated by each call:

| | 8³ | 16³ | 24³ | 32³ |
|:--|--:|--:|--:|--:|
| This package, in-place | 0 | 0 | 0 | 0 |
| This package, default | 0 | 0 | 0 | 0 |
| FinEtools | 43.9 KiB | 0.22 MiB | 0.7 MiB | 1.6 MiB |
| Ferrite | 1.2 KiB | 1.2 KiB | 1.2 KiB | 1.2 KiB |
| LowLevelFEM | 7.9 MiB | 63 MiB | 210 MiB | 497 MiB |
| Gridap | 0.49 MiB | 0.5 MiB | 0.49 MiB | 0.49 MiB |

LowLevelFEM's times include the stiffness, which it computes in the same call.

## Stiffness assembly

This is the best time in milliseconds for one stiffness matrix, including building the sparse matrix and applying the boundary conditions:

| | 8³ | 16³ | 24³ | 32³ |
|:--|--:|--:|--:|--:|
| This package, in-place | 2.55 | 22.1 | 77.6 | 185 |
| This package, default | 2.77 | 24.3 | 86.4 | 205 |
| FinEtools | 2.72 | 23.0 | 89.3 | 247 |
| Ferrite | 4.84 | 39.2 | 136 | 321 |
| LowLevelFEM | 7.66 | 62.9 | 221 | 566 |
| Gridap | 24.3 | 188 | 631 | 1498 |

And the memory allocated by each call:

| | 8³ | 16³ | 24³ | 32³ |
|:--|--:|--:|--:|--:|
| This package, in-place | 0 | 0 | 0 | 0 |
| This package, default | 0 | 0 | 0 | 0 |
| FinEtools | 8.4 MiB | 67 MiB | 225 MiB | 534 MiB |
| Ferrite | 6.3 KiB | 6.3 KiB | 6.3 KiB | 6.3 KiB |
| LowLevelFEM | 9.6 MiB | 77 MiB | 261 MiB | 619 MiB |
| Gridap | 0.95 MiB | 0.95 MiB | 0.95 MiB | 0.95 MiB |

LowLevelFEM's times include the residual. On the 16³ mesh FinEtools is within 4% of the in-place kernels.

## Memory held

This is the memory in MiB that the mesh, the assembler and one stiffness matrix keep in use:

| | 16³ | 24³ | 32³ |
|:--|--:|--:|--:|
| This package, in-place | 119 | 411 | 987 |
| This package, default | 119 | 411 | 987 |
| FinEtools | 69 | 235 | 559 |
| Ferrite | 18 | 61 | 141 |
| LowLevelFEM | 41 | 139 | 330 |
| Gridap | 36 | 126 | 304 |

This is the price of assembly without allocations. This package stores every element matrix entry, and the sparsity pattern and work arrays needed to turn
them into a sparse matrix. If memory is your limit, Ferrite is the better choice here.

## Limits of this study

**What applies to all packages**

- It is one problem. Other elements, materials or dimensions can change the order. In 2D, for example, small static kernels can be faster than in-place ones.
- Only one CPU thread was used. Threads and GPUs were not compared.
- The run times leave out loading and compiling, which can take longer than a small problem itself. See [Startup](@ref).

**What applies to one package**

- **This package:** its maintainers know how to make it fast, and they improved its assembly while developing this benchmark. No other package had that advantage.
- **Ferrite:** it keeps the constrained unknowns in the matrix, which is its usual approach. The others solve only for the free unknowns. This makes its linear solver
  about 9% slower here. The element routines follow the style of its tutorials and are not specially optimized.
- **FinEtools:** its package for nonlinear solids did not work with Julia 1.13 when we tried it, so the element loop was written for this benchmark on top of the FinEtools core. It
  builds a new sparse matrix in every call, and we did not try to make it reuse storage.
- **LowLevelFEM:** it derives the stiffness by automatic differentiation, while all the others were given a tangent derived by hand. You write less code,
  but the times are not for equal work. The full runs do use the stiffness that comes with each residual, so it isn't computed twice.
- **Gridap:** the weak form was written in the plainest way. Its assembly times also depended on the surrounding script: an earlier version of this benchmark measured
  133 ms for the residual and 1276 ms for the stiffness on the 32³ mesh.

## Run it yourself

The scripts and raw results are in [`docs/benchmarks/neohookean`](https://github.com/Cthonios/FiniteElementContainers.jl/tree/main/docs/benchmarks/neohookean).
From that directory:

```bash
julia setup.jl                    # installs the packages and creates the meshes
./run.sh asm 16 asm.tsv           # one residual and one stiffness, on the 16³ mesh
./run.sh time 16 time.tsv         # startup, and complete runs of 100 steps
./run.sh mem 16 mem.tsv           # memory held
julia --project=envs/plot plot.jl # the figure, from results/time.tsv
```

`run.sh` needs Linux, because it pins each run to one core with `taskset`. Keep the machine idle while it runs.
