function _default_residual_method(use_inplace_methods::Bool)
    if use_inplace_methods
        return residual!
    else
        return residual
    end
end

function _default_stiffness_method(use_inplace_methods::Bool)
    if use_inplace_methods
        return stiffness!
    else
        return stiffness
    end
end

abstract type AbstractSolverSettings end
abstract type AbstractSolver end

abstract type AbstractLinearSolverSettings <: AbstractSolverSettings end
abstract type AbstractLinearSolver{
    A <: AbstractAssembler,
    P,
    S <: AbstractLinearSolverSettings,
    U <: AbstractVector{<:Number}
} <: AbstractSolver
end

# interface to define
function solve! end

function KA.get_backend(solver::AbstractLinearSolver)
    return KA.get_backend(solver.assembler)
end

struct DirectLinearSolverSettings <: AbstractLinearSolverSettings
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Linear solver that factorizes the assembled stiffness with `\\`. CPU only.

Construct it with `DirectLinearSolver(assembler)` after [`create_parameters`](@ref).
"""
struct DirectLinearSolver{
    A, P, U
} <: AbstractLinearSolver{A, P, DirectLinearSolverSettings, U}
    assembler::A
    preconditioner::P
    settings::DirectLinearSolverSettings
    timer::TimerOutput
    # TODO add some tolerances
    # what's the best way to do this with general solvers?
    ΔUu::U

    function DirectLinearSolver(assembler::AbstractAssembler)
        preconditioner = I
        ΔUu = similar(assembler.residual_unknowns)
        fill!(ΔUu, zero(eltype(ΔUu)))
        new{typeof(assembler), typeof(preconditioner), typeof(ΔUu)}(
            assembler, preconditioner, 
            DirectLinearSolverSettings(), 
            TimerOutput(), ΔUu
        )
    end 
end
  
function solve!(solver::DirectLinearSolver, Uu, p)
    residual_method = _default_residual_method(_use_inplace_methods(solver.assembler))
    stiffness_method = _default_stiffness_method(_use_inplace_methods(solver.assembler))
    assemble_vector!(solver.assembler, residual_method, Uu, p)
    assemble_vector_source!(solver.assembler, Uu, p)
    assemble_vector_neumann_bc!(solver.assembler, Uu, p)
    assemble_vector_robin_bc!(solver.assembler, Uu, p)
    assemble_stiffness!(solver.assembler, stiffness_method, Uu, p)
    assemble_matrix_robin_bc!(solver.assembler, Uu, p)

    update_field_bcs!(solver.assembler.residual_storage, p.point_source_bcs)

    R = residual(solver.assembler)
    K = stiffness(solver.assembler)
    # TODO specialize to backend solvers if they exists
    # solver.ΔUu .= -K \ R
    copyto!(solver.ΔUu, -K \ R) # currently doesn't work on GPU
    # update_field_unknowns!(p.field, solver.assembler.dof, solver.ΔUu, +)
    map!((x, y) -> x + y, Uu, Uu, solver.ΔUu)
    return nothing
end

struct IterativeLinearSolverSettings <: AbstractLinearSolverSettings
    # TODO add tolerances and what not.
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Krylov solver. Runs on CPUs and GPUs, and with a [`MatrixFreeAssembler`](@ref) never forms a matrix.

Construct it with `IterativeLinearSolver(assembler, method)` after
[`create_parameters`](@ref), where `method` is the name of a Krylov.jl method,
e.g. `:cg` for symmetric positive definite problems or `:gmres` otherwise.

The keyword `preconditioner` is a function that is called with the stiffness before every solve
and returns an object with a method of `ldiv!`, e.g. [`JacobiPreconditioner`](@ref). There is none by default.
"""
struct IterativeLinearSolver{
    A, P, U, W
} <: AbstractLinearSolver{A, P, IterativeLinearSolverSettings, U}
    assembler::A
    preconditioner::P
    settings::IterativeLinearSolverSettings
    timer::TimerOutput
    ΔUu::U
    workspace::W

    function IterativeLinearSolver(assembler::AbstractAssembler, solver_sym; preconditioner = I)
        R = residual(assembler)
        ΔUu = similar(R, _num_system_dofs(assembler.dof))
        fill!(ΔUu, zero(eltype(ΔUu)))
        workspace = _krylov_workspace(assembler, solver_sym, R)
        return new{typeof(assembler), typeof(preconditioner), typeof(ΔUu), typeof(workspace)}(
            assembler, preconditioner, 
            IterativeLinearSolverSettings(),
            TimerOutput(), ΔUu, workspace
        )
    end

    function IterativeLinearSolver(
        assembler::A, preconditioner::P, settings, timer, ΔUu::U, workspace::W
    ) where {A, P, U, W}
        new{A, P, U, W}(
            assembler, preconditioner, settings,
            timer, ΔUu, workspace
        )
    end
end
  
_krylov_workspace(asm::AbstractAssembler, sym, R) = krylov_workspace(Val(sym), stiffness(asm), R)

function _solver_stiffness!(asm::AbstractAssembler, Uu, p)
    assemble_stiffness!(asm, _default_stiffness_method(_use_inplace_methods(asm)), Uu, p)
    assemble_matrix_robin_bc!(asm, Uu, p)
    return stiffness(asm)
end

_krylov_solve!(workspace, K, R, ::UniformScaling) = krylov_solve!(workspace, K, R)
function _krylov_solve!(workspace, K, R, preconditioner)
    return krylov_solve!(workspace, K, R; M = preconditioner(K), ldiv = true)
end

function solve!(solver::IterativeLinearSolver, Uu, p)
    asm = solver.assembler
    residual_method = _default_residual_method(_use_inplace_methods(solver.assembler))
    # assemble relevant fields
    @timeit solver.timer "residual assembly" begin
        assemble_vector!(asm, residual_method, Uu, p)
        assemble_vector_source!(asm, Uu, p)
        assemble_vector_neumann_bc!(asm, Uu, p)
        assemble_vector_robin_bc!(asm, Uu, p)
        # update point source bcs
        update_field_bcs!(asm.residual_storage, p.point_source_bcs)
    end
    K = @timeit solver.timer "stiffness assembly" _solver_stiffness!(asm, Uu, p)
    # solve and fetch solution
    @timeit solver.timer "solve" begin
        _krylov_solve!(solver.workspace, K, residual(asm), solver.preconditioner)
    end
    @timeit solver.timer "update solution" begin
        ΔUu = -Krylov.solution(solver.workspace)
        # make necessary copies and updates
        copyto!(solver.ΔUu, ΔUu)
        map!((x, y) -> x + y, Uu, Uu, ΔUu)
    end
    return nothing
end

abstract type AbstractNonLinearSolverSettings <: AbstractSolverSettings end
abstract type AbstractNonLinearSolver{
    L <: AbstractLinearSolver,
    S <: AbstractNonLinearSolverSettings
} <: AbstractSolver
end

# interface to define
function solve! end

struct NewtonSolverSettings{T <: Number, CB} <: AbstractNonLinearSolverSettings
    max_iters::Int
    abs_increment_tol::T
    abs_residual_tol::T
    rel_residual_tol::T
    # Optional callback: (iter, norm_ΔUu, norm_R, rel_R, converged) -> nothing
    # Called after each Newton iteration. Set to `nothing` to disable.
    log_callback::CB

    function NewtonSolverSettings()
        new{Float64, Nothing}(10, 1e-12, 1e-12, 1e-14, nothing)
    end
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Newton's method with the linear solver `linear_solver`.

Construct it with `NewtonSolver(linear_solver)`.
"""
struct NewtonSolver{
    T, L
} <: AbstractNonLinearSolver{L, NewtonSolverSettings{T}}
    linear_solver::L
    settings::NewtonSolverSettings{T}
    timer::TimerOutput

    function NewtonSolver(linear_solver::AbstractLinearSolver)
        settings = NewtonSolverSettings()
        timer = TimerOutput()
        new{Float64, typeof(linear_solver)}(linear_solver, settings, timer)
    end
end

function solve!(solver::NewtonSolver, Uu, p)
    settings = solver.settings
    @timeit solver.timer "Nonlinear solver" begin
        initial_norm = Ref(0.0)
        for n in 1:settings.max_iters
            @timeit solver.timer "Linear solver" begin
                solve!(solver.linear_solver, Uu, p)
            end

            @timeit solver.timer "convergence check" begin
                norm_ΔUu = sqrt(sum(abs2, solver.linear_solver.ΔUu))
                norm_R   = sqrt(sum(abs2, residual(solver.linear_solver.assembler)))
                if n == 1
                    initial_norm[] = norm_R
                end
                rel_R     = initial_norm[] > 0.0 ? norm_R / initial_norm[] : norm_R
                converged = norm_ΔUu < settings.abs_increment_tol ||
                            norm_R   < settings.abs_residual_tol   ||
                            rel_R    < settings.rel_residual_tol
                @debug "Newton" n norm_ΔUu norm_R rel_R
                if !isnothing(solver.settings.log_callback)
                    solver.log_callback(n, norm_ΔUu, norm_R, rel_R, converged)
                end
                converged && break
            end
        end
    end
end
