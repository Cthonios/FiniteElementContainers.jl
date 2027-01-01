```@meta
CurrentModule = FiniteElementContainers
```

# Solvers and integrators

Three layers work together:

```julia
linear = DirectLinearSolver(asm)               # solves K ΔU = -R
newton = NewtonSolver(linear)                  # repeats until converged
integrator = QuasiStaticIntegrator(newton)     # advances the time
```

Create them after [`create_parameters`](@ref), because the size of the system depends on the boundary conditions.

## Linear solvers

| Solver | Use it for |
|:--|:--|
| `DirectLinearSolver(asm)` | small and medium problems on the CPU |
| `IterativeLinearSolver(asm, :cg)` | symmetric positive definite problems, GPUs |
| `IterativeLinearSolver(asm, :gmres)` | non-symmetric problems, GPUs |

The second argument of `IterativeLinearSolver` is the name of a method of
[Krylov.jl](https://jso.dev/Krylov.jl/stable/). [Tutorial 9](@ref "Tutorial 9: Stokes flow with an iterative solver") shows how to call Krylov.jl directly.

`IterativeLinearSolver` also works with a [`MatrixFreeAssembler`](@ref "Matrix-free products"), and then never forms a matrix.

## Preconditioners

The keyword `preconditioner` is a function that gets the stiffness before each linear solve. These two only need its diagonal and
products with it, so they work with and without a matrix:

```julia
const FEC = FiniteElementContainers
IterativeLinearSolver(asm, :cg; preconditioner = FEC.JacobiPreconditioner)
IterativeLinearSolver(asm, :cg; preconditioner = K -> FEC.ChebyshevPreconditioner(K; degree = 6))
```

The Chebyshev preconditioner is for symmetric positive definite problems. It needs fewer iterations than Jacobi, but several products
in each. You can return any object with a method of `LinearAlgebra.ldiv!(y, P, x)`.

## Newton's method

`NewtonSolver` assembles the residual with all boundary conditions and sources and the stiffness, and solves for an
increment. It stops after ten iterations or when one of these is satisfied:

| Quantity | Tolerance |
|:--|:--|
| norm of the increment | `1e-12` |
| norm of the residual | `1e-12` |
| residual relative to the first iteration | `1e-14` |

These values are fixed for now. If your problem needs a line search or other tolerances, write the loop yourself with
the [assembler](@ref "Assemblers").

To print the convergence history, enable debug messages with

```julia
ENV["JULIA_DEBUG"] = "FiniteElementContainers"
```

## Integrators

`evolve!(integrator, p)` does one step:

1. advance the time by the time step,
2. evaluate the boundary conditions at the new time,
3. solve, starting from the previous solution,
4. store the solution in `p.field` and `p.field_old`.

`evolve!` does not throw an error if the solver fails, so check `integrator.failed[]`:

```julia
for n in 1:n_steps
    evolve!(integrator, p)
    integrator.failed[] && error("Step $n did not converge")
end
```

It does not apply [initial conditions](@ref "Initial conditions") or update [state variables](@ref Physics).

`QuasiStaticIntegrator` can also solve first order transient problems, with the time derivative discretized in the kernel as in
[Tutorial 4](@ref "Tutorial 4: Transient problem").

## API

```@autodocs
Modules = [FiniteElementContainers]
Pages = ["src/Solvers.jl", "src/Preconditioners.jl", "integrators/Integrators.jl", "integrators/QuasiStaticIntegrator.jl"]
Order = [:module, :type, :function]
```
