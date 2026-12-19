# The problem of script.jl on several ranks. Run from this directory with
#   mpiexec -n 4 julia --project=../../test script_mpi.jl
# where mpiexec belongs to the MPI used by MPI.jl. Run it with plain julia and
# --debug to have all ranks in one process.
using Exodus
using Gmsh
using LinearAlgebra
using PartitionedArrays

include("physics.jl")

function solve_step!(asm, U, Uu, p, ranks; max_iters = 20, rel_tol = 1e-9)
    FiniteElementContainers.update_time!(p)
    update_bc_values!(p, asm)
    update_field_dirichlet_bcs!(U, p)
    R0 = 0.0
    for iter in 1:max_iters
        # shares the unknowns with the ranks that have them as ghosts
        update_field_unknowns!(U, asm.dof, Uu)
        assemble_vector!(asm, residual, U, p)
        assemble_vector_neumann_bc!(asm, U, p)
        R = residual(asm)
        norm_R = norm(R)
        iter == 1 && (R0 = norm_R)
        map_main(_ -> println("  iter = $iter, |R| / |R0| = $(norm_R / R0)"), ranks)
        norm_R <= rel_tol * R0 && return nothing

        assemble_stiffness!(asm, stiffness, U, p)
        # gathers the system on one rank, the rest of the step is distributed
        Uu .-= stiffness(asm) \ R
    end
    error("Newton's method did not converge")
end

function main(distribute, num_ranks; n_steps = 10)
    ranks = distribute(LinearIndices((num_ranks,)))

    # decomposing needs an exodus file
    mesh_file = joinpath(@__DIR__, "cooks_membrane.g")
    map_main(ranks) do _
        mesh = UnstructuredMesh(joinpath(@__DIR__, "geometry.geo"))
        FiniteElementContainers.write_to_file(mesh, mesh_file; force = true)
    end
    PartitionedArrays.barrier(ranks)

    mesh_u = UnstructuredMesh(mesh_file, num_ranks, ranks)
    mesh_p = linear_mesh(mesh_u)
    fields = create_fields(mesh_u, mesh_p)

    physics = TwoFieldSolidMechanics()
    asm = BlockSparseMatrixAssembler(fields, dirichlet_bcs)
    p = create_parameters(
        (mesh_u, mesh_p), asm, physics, props;
        dirichlet_bcs = dirichlet_bcs, neumann_bcs = neumann_bcs,
        times = TimeStepper(0., 1., n_steps)
    )
    U, Uu = create_field(asm), create_unknowns(asm)

    for n in 1:n_steps
        map_main(_ -> println("Load step $n"), ranks)
        solve_step!(asm, U, Uu, p, ranks)
    end

    # ranks without the tip do not contribute
    tips = map(mesh_u.mesh, p.local_parameters) do mesh, p_local
        tip = findfirst(x -> x ≈ [48., 60.], eachcol(mesh.nodal_coords))
        return tip === nothing ? -Inf : p_local.field[1][2, tip]
    end
    tip = PartitionedArrays.getany(reduction(max, tips; destination = :all, init = -Inf))
    map_main(_ -> println("vertical displacement of the tip = $tip"), ranks)
    return tip
end

if "--debug" in ARGS
    main(identity, 4)
else
    MPI = PartitionedArrays.MPI
    MPI.Init()
    main(distribute_with_mpi, MPI.Comm_size(MPI.COMM_WORLD))
end
