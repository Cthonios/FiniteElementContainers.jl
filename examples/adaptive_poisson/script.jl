# Poisson's equation on a square with a hole. The source moves around the hole, and the mesh is
# refined where the solution changes fast and coarsened again once the source has moved on.
#
# Run from this directory with
#   mpiexec -n 4 julia --project=../../test script.jl
# where mpiexec belongs to the MPI used by MPI.jl, e.g. mpiexecjl. Plain julia uses one rank.
#
# Every step has its own mesh and is written to its own file. Open poisson-s001.e and the ones
# after it in ParaView as one series. The files poisson-s001.e.4.0 and so on are the parts of each
# rank that were joined.
using FiniteElementContainers
using Gmsh
using Krylov
using LinearAlgebra
using PartitionedArrays
using T8code

include("../../test/physics/Poisson.jl")

const MPI = PartitionedArrays.MPI

source_center(t) = 0.6 .* (cospi(2 * t), sinpi(2 * t))
source(x, t) = 200 * exp(-50 * ((x[1] - source_center(t)[1])^2 + (x[2] - source_center(t)[2])^2))
zero_func(_, _) = 0.
const dbcs = [DirichletBC("u", zero_func; sideset_name = name) for name in ("outer", "hole")]

create_dof(mesh) = DofManager(ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u"), dbcs)

# U is the initial guess and holds the solution afterwards
function solve!(U, mesh, dof, t)
    physics = Poisson((x, _) -> source(x, t))
    asm = SparseMatrixAssembler(dof)
    p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
    update_field_dirichlet_bcs!(U, p)

    assemble_stiffness!(asm, stiffness, U, p)
    assemble_vector!(asm, residual, U, p)
    K, R = stiffness(asm), residual(asm)
    workspace = Krylov.CgWorkspace(K, R)
    Krylov.cg!(workspace, K, -R; atol = 1e-10, rtol = 0.)
    ΔUu, stats = Krylov.results(workspace)
    stats.solved || error("CG did not converge")

    ΔU = create_field(dof)
    update_field_unknowns!(ΔU, dof, ΔUu)
    U .+= ΔU
    consistent!(U) |> wait
    return stats.niter
end

# ids of the elements of one rank to refine and to coarsen, from the change of u over each element
function mark_elements(mesh, u; tol = 0.2)
    change = map(eachcol(mesh.element_conns["domain"])) do nodes
        lo, hi = extrema(n -> u[1, n], nodes)
        hi - lo
    end
    ids = mesh.element_id_maps["domain"]
    # merging elements about doubles the change
    return ids[change .> tol], ids[change .< tol / 4]
end

function adapt(mesh, U)
    refined, coarsened = tuple_of_arrays(map(mark_elements, mesh.mesh, partition(U)))
    new_mesh = refine(mesh, refined; coarsen_elements = coarsened)
    dof = create_dof(new_mesh)
    U_new = create_field(dof)
    transfer_field!(U_new, new_mesh, U, mesh)
    return new_mesh, dof, U_new
end

function write_output(file_name, mesh, U, t)
    # which rank each node is on
    rank = map((u, r) -> fill!(similar(u), r), partition(U), mesh.ranks)
    pp = PostProcessor(file_name, mesh, true; extra_nodal_names = ["u", "rank"])
    write_times(pp, 1, t)
    write_field(pp, 1, ["u"], U)
    write_field(pp, 1, ["rank"], PVector(rank, U.index_partition))
    close(pp)
end

function main(; n_steps = 16, n_adapt = 4)
    MPI.Init()
    # by default every rank uses all cores for large vectors, which stalls the solver
    BLAS.set_num_threads(1)
    num_ranks = MPI.Comm_size(MPI.COMM_WORLD)
    ranks = distribute_with_mpi(LinearIndices((num_ranks,)))

    mesh = UnstructuredMesh(T8codeMesh(), joinpath(@__DIR__, "square_with_hole.geo"), num_ranks, ranks)
    dof = create_dof(mesh)
    U = create_field(dof)
    for step in 1:n_steps
        t = (step - 1) / n_steps
        n_iters = solve!(U, mesh, dof, t)
        for _ in 1:n_adapt
            mesh, dof, U = adapt(mesh, U)
            n_iters += solve!(U, mesh, dof, t)
        end

        n_elems = gather(map(m -> length(m.element_id_map), mesh.mesh))
        u_max = reduction(max, map(maximum, partition(U)); init = -Inf)
        map_main(n_elems, u_max) do n, u
            println("step $step: $(sum(n)) elements, $n per rank, $n_iters CG iterations, max u = $u")
        end
        # write_output(joinpath(@__DIR__, "poisson.e-s$(lpad(step, 3, '0'))"), mesh, U, t)
        write_output(joinpath(@__DIR__, "poisson-s$(lpad(step, 3, '0')).e"), mesh, U, t)
    end
    return nothing
end

main()
