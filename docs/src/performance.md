# Performance

This page compares this package with Ferrite, FinEtools, Gridap and LowLevelFEM on one hyperelastic problem. It covers complete simulations
of 100 load steps, and the residual and stiffness assembly on their own.

!!! warning "Read this first"
    These benchmarks were written for this package's documentation, by the side that stands to gain from them. The authors of the other
    packages have not reviewed or tuned the code. They cover one problem, one element type and one CPU core. [Limits of this study](@ref) lists the choices that
    favor or hurt each package. Corrections are welcome.

In short:

- On the largest mesh run for 100 steps, the in-place kernels of this package were the fastest, about 5% ahead of FinEtools. On the smallest mesh FinEtools
  and LowLevelFEM were faster, because they load and compile sooner. On the mesh in between, FinEtools was ahead by about 1%.
- Assembly in this package allocates nothing, but the package **holds the most memory of all**: 7 times as much as Ferrite.
- For the four fastest entries, the linear solver takes over 60% of the time on that largest mesh, and it is the same for all of them.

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

The timings ran on one core of an AMD Ryzen 9 9950X with Julia 1.13.5 in December 2026, using FiniteElementContainers 0.17.1, Ferrite 1.7.0, FinEtools 8.2.13,
Gridap 0.20.12 and LowLevelFEM 1.21.1.

## Complete runs of 100 steps

### Run time

Each run is a new Julia process. The total includes loading packages, compiling, reading the mesh, setup and all 100 steps. It leaves out
starting Julia and installing or precompiling packages. Each case ran twice, and the table shows both times in seconds:

| | 8³ | 16³ | 24³ |
|:--|--:|--:|--:|
| This package, in-place | 8.3 / 8.3 | 31.4 / 31.4 | 116 / 116 |
| This package, default | 9.4 / 9.4 | 34.6 / 34.2 | 124 / 124 |
| FinEtools | 5.9 / 5.9 | 31.2 / 31.0 | 122 / 122 |
| Ferrite | 9.5 / 9.5 | 38.7 / 38.9 | 142 / 142 |
| LowLevelFEM | 7.1 / 7.0 | 47.6 / 47.6 | 182 / 183 |
| Gridap | 28.8 / 29.3 | 98.8 / 98.6 | 280 / 325 |

The 32³ mesh was not run for 100 steps. Gridap's two runs on the 24³ mesh differ by 16%, for a reason we did not find. All other pairs agree to within 2%.

![Stacked bars of the run time on the 24³ mesh, split into linear solver, assembly, loading and compiling, and other](assets/performance_total.png)

This is the same time in seconds on the 24³ mesh, as the mean of the two runs. Each run assembles 400 residuals and 300 stiffness matrices:

| | Load and compile | Residual | Stiffness | Linear solver | Other |
|:--|--:|--:|--:|--:|--:|
| This package, in-place | 6.7 | 3.4 | 23.7 | 81.7 | 0.5 |
| This package, default | 7.5 | 7.6 | 27.2 | 81.6 | 0.5 |
| FinEtools | 4.2 | 4.0 | 31.3 | 82.3 | 0.3 |
| Ferrite | 6.9 | 5.2 | 40.3 | 89.2 | 0.7 |
| LowLevelFEM | 3.5 | with stiffness | 95.3 | 83.3 | 0.2 |
| Gridap | 20.1 | 19.9 | 179.2 | 83.2 | 0.3 |

LowLevelFEM computes the residual and stiffness together, so they can't be separated. "Other" includes setup and applying the boundary conditions of each step.
A better preconditioner would shorten all of these runs, and would make the differences between the packages matter more.

### Memory allocated

This is everything allocated during the run, including by the compiler and the linear solver. Most of it is freed again along the way, so it measures
work for the garbage collector and not the memory you need.

| | 8³ | 16³ | 24³ | GC time at 24³ |
|:--|--:|--:|--:|--:|
| This package, in-place | 1.4 GiB | 1.8 GiB | 3.0 GiB | 0.5 s |
| This package, default | 1.6 GiB | 2.0 GiB | 3.2 GiB | 0.5 s |
| FinEtools | 3.5 GiB | 21.0 GiB | 68.6 GiB | 5.4 s |
| Ferrite | 1.6 GiB | 2.1 GiB | 2.9 GiB | 0.5 s |
| LowLevelFEM | 4.4 GiB | 30.0 GiB | 99.5 GiB | 12.9 s |
| Gridap | 6.8 GiB | 7.1 GiB | 8.2 GiB | 1.5 s |

## Residual assembly

This is the best time in milliseconds for one residual, after compilation, over at least 10 samples:

| | 8³ | 16³ | 24³ | 32³ |
|:--|--:|--:|--:|--:|
| This package, in-place | 0.344 | 2.54 | 8.61 | 20.4 |
| This package, default | 0.677 | 5.48 | 18.6 | 44.3 |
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
| This package, in-place | 2.61 | 22.9 | 79.2 | 190 |
| This package, default | 2.92 | 25.8 | 90.1 | 216 |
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

LowLevelFEM's times include the residual. On the 16³ mesh FinEtools and the in-place kernels are level.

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
- Small meshes mostly measure loading and compiling. In a longer session you pay for that only once.

**What applies to one package**

- **This package:** its maintainers know how to make it fast, and they improved its assembly while developing this benchmark. No other package had that advantage.
- **Ferrite:** it keeps the constrained unknowns in the matrix, which is its usual approach. The others solve only for the free unknowns. This makes its linear solver
  about 8% slower here. The element routines follow the style of its tutorials and are not specially optimized.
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
./run.sh time 16 time.tsv         # complete runs of 100 steps
./run.sh mem 16 mem.tsv           # memory held
```

`run.sh` needs Linux, because it pins each run to one core with `taskset`. Keep the machine idle while it runs.
