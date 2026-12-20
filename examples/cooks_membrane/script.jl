# Cook's membrane at finite strain with a mixed displacement and pressure
# formulation. Run from this directory with
#   julia --project=../../test script.jl
# or to assemble on a GPU
#   julia --project=../../test script.jl --amdgpu
#   julia --project=../../test script.jl --cuda
using Gmsh
using LinearAlgebra
using SparseArrays

include("physics.jl")

if "--amdgpu" in ARGS
    using AMDGPU
    const device = rocm
elseif "--cuda" in ARGS
    using CUDA
    const device = cuda
else
    const device = identity
end

function solve_step!(asm, Uu, p; max_iters = 20, rel_tol = 1e-9)
    FiniteElementContainers.update_time!(p)
    update_bc_values!(p, asm)
    R0 = 0.0
    for iter in 1:max_iters
        assemble_vector!(asm, residual, Uu, p)
        assemble_vector_neumann_bc!(asm, Uu, p)
        R = residual(asm)
        norm_R = norm(R)
        iter == 1 && (R0 = norm_R)
        println("  iter = $iter, |R| / |R0| = $(norm_R / R0)")
        norm_R <= rel_tol * R0 && return nothing

        # the factorization of an indefinite system is done on the host
        assemble_stiffness!(asm, stiffness, Uu, p)
        ΔUu = SparseMatrixCSC(stiffness(asm)) \ Array(R)
        Uu .-= typeof(Uu)(ΔUu)
    end
    error("Newton's method did not converge")
end

function tip_displacement(mesh, U)
    tip = findfirst(x -> x ≈ [48., 60.], eachcol(mesh.nodal_coords))
    return U[2, tip]
end

function main(; n_steps = 10)
    mesh_u = UnstructuredMesh(joinpath(@__DIR__, "geometry.geo"))
    mesh_p = linear_mesh(mesh_u)
    fields = create_fields(mesh_u, mesh_p)

    physics = TwoFieldSolidMechanics()
    asm = BlockSparseMatrixAssembler(fields)
    p = create_parameters(
        (mesh_u, mesh_p), asm, physics, props;
        dirichlet_bcs = dirichlet_bcs, neumann_bcs = neumann_bcs,
        times = TimeStepper(0., 1., n_steps)
    )
    show(stdout, asm)
    asm, p = device(asm), device(p)
    Uu = create_unknowns(asm)

    pps = (
        PostProcessor(mesh_u, joinpath(@__DIR__, "displacement.e"), fields[1]),
        PostProcessor(mesh_p, joinpath(@__DIR__, "pressure.e"), fields[2])
    )
    tip = 0.
    for n in 1:n_steps
        println("Load step $n")
        solve_step!(asm, Uu, p)
        U = map(cpu, p.field)
        for (pp, field, U_field) in zip(pps, fields, U)
            write_times(pp, n, current_time(p))
            write_field(pp, n, names(field), U_field)
        end
        tip = tip_displacement(mesh_u, U[1])
        println("  vertical displacement of the tip = $tip")
    end
    foreach(close, pps)
    return tip
end

main()
