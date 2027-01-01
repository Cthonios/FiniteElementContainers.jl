# The problem of "Getting started" in the documentation on an adaptive mesh:
#   -Δu = 8π² sin(2πx) sin(2πy) on the unit square, u = 0 on the boundary
# with the exact solution u = sin(2πx) sin(2πy). The documentation has π instead of 2π.
#
# Run from this directory with
#   mpiexec -n 4 julia --project=. script_square.jl
# where mpiexec belongs to the MPI used by MPI.jl, e.g. mpiexecjl. Plain julia uses one rank.
#
# Every cycle has its own mesh. Open square-s001.e and the ones after it in ParaView as one series.
using FiniteElementContainers
using Gmsh
using Krylov
using LinearAlgebra
using PartitionedArrays
using T8code

include("../../test/physics/Poisson.jl")

const MPI = PartitionedArrays.MPI

f(x, _) = 8 * π^2 * sin(2π * x[1]) * sin(2π * x[2])
u_exact(x) = sin(2π * x[1]) * sin(2π * x[2])
zero_bc(_, _) = 0.
const dbcs = [
    DirichletBC("u", zero_bc; sideset_name = side)
    for side in ("left", "right", "bottom", "top")
]

function solve(mesh)
    dof = DofManager(ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u"), dbcs)
    asm = SparseMatrixAssembler(dof)
    physics = Poisson(f)
    p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
    U = create_field(asm)
    update_field_dirichlet_bcs!(U, p)

    assemble_stiffness!(asm, stiffness, U, p)
    assemble_vector!(asm, residual, U, p)
    K, R = stiffness(asm), residual(asm)
    workspace = Krylov.CgWorkspace(K, R)
    Krylov.cg!(workspace, K, -R; atol = 1e-12, rtol = 1e-12)
    Uu, stats = Krylov.results(workspace)
    stats.solved || error("CG did not converge")
    update_field_unknowns!(U, dof, Uu)
    return U
end

# norm of the second derivatives of u_exact, change it together with f and u_exact
function hessian_norm(x)
    u_xx = 4 * π^2 * sin(2π * x[1]) * sin(2π * x[2])
    u_xy = 4 * π^2 * cos(2π * x[1]) * cos(2π * x[2])
    return sqrt(2 * (u_xx^2 + u_xy^2))
end

# Ids of the elements of one rank to refine and to coarsen. The error of linear interpolation is
# bounded by the element size squared times the second derivatives. They are known here, other
# problems need an estimate from the numerical solution.
function mark_elements(mesh, tol)
    X = mesh.nodal_coords
    indicators = map(eachcol(mesh.element_conns["domain"])) do nodes
        a, b, c = X[:, nodes[1]], X[:, nodes[2]], X[:, nodes[3]]
        area = det([b - a c - a]) / 2
        area * maximum(hessian_norm, (a, b, c))
    end
    ids = mesh.element_id_maps["domain"]
    # merging elements makes the area 4 times larger
    return ids[indicators .> tol], ids[indicators .< tol / 8]
end

# largest error at the nodes of one rank
max_nodal_error(mesh, u) = maximum(
    n -> abs(u[1, n] - u_exact(mesh.nodal_coords[:, n])), axes(u, 2); init = 0.
)

function write_output(file_name, mesh, U, cycle)
    pp = PostProcessor(file_name, mesh, true; extra_nodal_names = ["u"])
    write_times(pp, 1, Float64(cycle))
    write_field(pp, 1, ["u"], U)
    close(pp)
end

# every cycle has about 4 times more elements, 7 cycles need about 17 GB with 12 ranks
function main(; n_cycles = 8, tol = 2e-2)
    MPI.Init()
    # by default every rank uses all cores for large vectors, which stalls the solver
    BLAS.set_num_threads(1)
    num_ranks = MPI.Comm_size(MPI.COMM_WORLD)
    ranks = distribute_with_mpi(LinearIndices((num_ranks,)))

    # elements of the file cannot be coarsened, so start with finer ones
    mesh = UnstructuredMesh(T8codeMesh(), joinpath(@__DIR__, "square.geo"), num_ranks, ranks)
    mesh = refine(refine(mesh))
    for cycle in 1:n_cycles
        U = solve(mesh)
        n_elems = reduction(+, map(m -> length(m.element_id_map), mesh.mesh); init = 0)
        max_error = reduction(max, map(max_nodal_error, mesh.mesh, partition(U)); init = 0.)
        map_main(n_elems, max_error) do n, e
            println("cycle $cycle: $n elements, max error = $e")
        end
        write_output(joinpath(@__DIR__, "square-s$(lpad(cycle, 3, '0')).e"), mesh, U, cycle)

        cycle == n_cycles && break
        refined, coarsened = tuple_of_arrays(map(m -> mark_elements(m, tol), mesh.mesh))
        mesh = refine(mesh, refined; coarsen_elements = coarsened)
        # as if all elements were refined once
        tol /= 4
    end
    return nothing
end

main()
