"""
$(TYPEDEF)
$(TYPEDFIELDS)
Solves for equilibrium at each time step. Construct it with
`QuasiStaticIntegrator(solver)` and advance it with [`evolve!`](@ref).

`solution` holds the unknowns and `failed[]` is `true` if the last step did not converge.
"""
struct QuasiStaticIntegrator{
  Solution,
  Solver
} <: AbstractStaticIntegrator{Solution, Solver}
  solver::Solver
  solution::Solution
  failed::Base.RefValue{Bool}
end

function QuasiStaticIntegrator(solver::AbstractNonLinearSolver)
  solution = similar(solver.linear_solver.ΔUu)
  fill!(solution, zero(eltype(solution)))
  return QuasiStaticIntegrator(solver, solution, Ref(false))
end

function evolve!(integrator::QuasiStaticIntegrator, p)
  update_time!(p)
  @debug "Current Time = $(current_time(p.times))"
  update_bc_values!(p, integrator.solver.linear_solver.assembler)
  solve!(integrator.solver, integrator.solution, p)
  # the call below will ensure the return fields have bcs properly enfroced
  # before being saved as the old solution for the next step.
  _update_for_assembly!(p, integrator.solver.linear_solver.assembler.dof, integrator.solution)
  # p.field_old.data .= p.field.data
  _update_field!(p)

  # Track convergence: check if the last Newton increment is small.
  norm_ΔUu = sqrt(sum(abs2, integrator.solver.linear_solver.ΔUu))
  converged = norm_ΔUu < integrator.solver.settings.abs_increment_tol ||
              sqrt(sum(abs2, residual(integrator.solver.linear_solver.assembler))) <
              integrator.solver.settings.abs_residual_tol
  integrator.failed[] = !converged

  return nothing
end
