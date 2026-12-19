abstract type AbstractIntegrator{
  Solution <: AbstractArray{<:Number, 1},
  Solver <: AbstractNonLinearSolver
} end
# abstract type AbstractFirstOrderIntegrator <: AbstractIntegrator end
# abstract type AbstractSecondOrderIntegrator <: AbstractIntegrator end
abstract type AbstractSecondOrderIntegrator{
  Solution,
  Solver
} <: AbstractIntegrator{Solution, Solver} end
abstract type AbstractStaticIntegrator{
  Solution,
  Solver
} <: AbstractIntegrator{Solution, Solver} end

"""
    evolve!(integrator, p)

Advance the problem by one time step: update the time and the boundary
conditions, solve, and store the solution in `p.field` and `p.field_old`.
"""
function evolve! end

function KA.get_backend(integrator::AbstractIntegrator)
  return KA.get_backend(integrator.solution)
end

include("QuasiStaticIntegrator.jl")
