# Compares distributed T8code meshes to those of one rank. TestT8codeExt.jl runs this with
#   mpiexec -n 3 julia --project=test test/ext/t8code_mpi.jl
import FiniteElementContainers as FEC
using Exodus
using FiniteElementContainers
using Gmsh
using Krylov
using LinearAlgebra
using PartitionedArrays
using T8code
using Test
using PartitionedArrays: MPI

include("../physics/Poisson.jl")

MPI.Init()
const COMM = MPI.COMM_WORLD
const NUM_RANKS = MPI.Comm_size(COMM)
const RANKS = distribute_with_mpi(LinearIndices((NUM_RANKS,)))
gather(x) = reduce(vcat, [MPI.bcast(x, root, COMM) for root in 0:NUM_RANKS - 1])

all_elements(mesh) = reduce(hcat, FEC.block_conns(mesh))
points(mesh) = [round.(x; digits = 10) .+ 0. for x in eachcol(collect(mesh.nodal_coords))]
elements(mesh, name) = (X = points(mesh); [sort(X[c]) for c in eachcol(mesh.element_conns[name])])
function set_sides(mesh, name)
    n_sides = length(mesh.sideset_elems[name])
    nodes = reshape(mesh.sideset_side_nodes[name], length(mesh.sideset_side_nodes[name]) ÷ max(n_sides, 1), n_sides)
    return [sort(points(mesh)[c]) for c in eachcol(nodes)]
end

function element_ids_near(mesh, x, r)
    X = collect(mesh.nodal_coords)
    return [id for (id, c) in zip(mesh.element_id_map, eachcol(all_elements(mesh))) if norm(sum(X[:, n] for n in c) / length(c) - x) < r]
end

function test_same_mesh(mesh, serial)
    m = PartitionedArrays.getany(mesh.mesh)
    for name in block_names(serial)
        @test sort(gather(elements(m, name))) == sort(elements(serial, name))
    end
    @test gather(m.element_id_map) == eachindex(serial.element_id_map)
    @test m.element_id_map == reduce(vcat, FEC.block_id_maps(m))

    nodes = unique(gather(collect(zip(m.node_id_map, points(m)))))
    @test sort(first.(nodes)) == eachindex(serial.node_id_map)
    @test sort(last.(nodes)) == sort(points(serial))

    for name in values(serial.sideset_names)
        @test sort(gather(set_sides(m, name))) == sort(set_sides(serial, name))
        in_set = Set(points(serial)[serial.nodeset_nodes[name]])
        @test m.nodeset_nodes[name] == m.sideset_nodes[name] == findall(in(in_set), points(m))
        @test m.sideset_elems[name] ⊆ m.element_id_map
    end

    # the elements are distributed evenly, up to families and the closing of the mesh
    n = gather([length(m.element_id_map)])
    n_total = length(serial.element_id_map)
    n_total > 100 && @test maximum(n) < 1.5 * n_total / NUM_RANKS
    return nothing
end

zero_field(x) = [0., 0.]
nodal_field(mesh, u) = H1Field(reduce(hcat, u.(eachcol(collect(mesh.nodal_coords))); init = zeros(2, 0)))
function distributed_field(mesh, u)
    dof = DofManager(VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), ("u", "v")), DirichletBC[])
    U = create_field(dof)
    map((U, m) -> U .= nodal_field(m, u), partition(U), mesh.mesh)
    return U
end

function test_same_field(U, mesh, U_serial, serial)
    values = Dict(zip(points(serial), eachcol(collect(U_serial))))
    map(partition(U), mesh.mesh) do u, m
        @test all(((x, u),) -> isapprox(u, values[x]; atol = 1e-12), zip(points(m), eachcol(collect(u))))
    end
    return nothing
end

function solve(mesh, u_exact)
    dbcs = [DirichletBC("u", (x, _) -> u_exact(x); sideset_name = "boundary")]
    dof = DofManager(ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u"), dbcs)
    asm = SparseMatrixAssembler(dof)
    physics = Poisson((x, t) -> 0.)
    p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
    U = create_field(asm)
    update_bc_values!(p, asm)
    update_field_dirichlet_bcs!(U, p)
    assemble_stiffness!(asm, stiffness, U, p)
    assemble_vector!(asm, residual, U, p)
    workspace = Krylov.CgWorkspace(stiffness(asm), residual(asm))
    Krylov.cg!(workspace, stiffness(asm), -residual(asm); atol = 1e-13, rtol = 1e-13)
    update_field_unknowns!(U, dof, Krylov.solution(workspace))
    return U
end

# refines around a point that moves through the mesh and coarsens the rest
function test_moving_refinement(file_name, path, u_exact)
    mesh = UnstructuredMesh(T8codeMesh(), file_name, NUM_RANKS, RANKS)
    serial = UnstructuredMesh(T8codeMesh(), file_name)
    test_same_mesh(mesh, serial)
    u(x) = [sin(3 * x[1]) + x[2]^2, cos(sum(x))]
    U, U_serial = distributed_field(mesh, u), nodal_field(serial, u)
    first_mesh, first_serial, U_first, U_first_serial = mesh, serial, U, U_serial
    for x in path, r in (0.5, 0.3, 0.2)
        old, old_serial, U_old, U_old_serial = mesh, serial, U, U_serial
        near(m) = element_ids_near(m, x, r)
        far(m) = setdiff(m.element_id_map, element_ids_near(m, x, 1.5 * r))
        mesh = refine(old, map(near, old.mesh); coarsen_elements = map(far, old.mesh))
        serial = refine(old_serial, near(old_serial); coarsen_elements = far(old_serial))
        test_same_mesh(mesh, serial)

        U, U_serial = distributed_field(mesh, zero_field), H1Field(zeros(2, length(serial.node_id_map)))
        transfer_field!(U, mesh, U_old, old)
        transfer_field!(U_serial, serial, U_old_serial, old_serial)
        test_same_field(U, mesh, U_serial, serial)
        GC.gc()
    end

    # several steps at once
    U, U_serial = distributed_field(mesh, zero_field), H1Field(zeros(2, length(serial.node_id_map)))
    transfer_field!(U, mesh, U_first, first_mesh)
    transfer_field!(U_serial, serial, U_first_serial, first_serial)
    test_same_field(U, mesh, U_serial, serial)

    U = solve(mesh, u_exact)
    map((u, m) -> (@test vec(collect(u)) ≈ u_exact.(eachcol(collect(m.nodal_coords)))), partition(U), mesh.mesh)

    n_coarse = length(first_serial.element_id_map)
    for _ in 1:10
        length(serial.element_id_map) == n_coarse && break
        mesh, serial = coarsen(mesh), coarsen(serial)
    end
    @test length(serial.element_id_map) == n_coarse
    test_same_mesh(mesh, serial)
    return nothing
end

function main()
    gmsh_dir = joinpath(@__DIR__, "..", "gmsh")
    dir = MPI.bcast(MPI.Comm_rank(COMM) == 0 ? mktempdir() : "", COMM)
    linear(x) = 1. + 2. * x[1] - x[2]
    quadratic(x) = 1. + x[1] + x[1]^2 - x[2]^2 + x[1] * x[2]
    path_2d, path_3d = [[0.2, 0.3], [1., 0.4], [1.8, 0.8]], [[0.2, 0.1, 0.2], [0.8, 0.5, 0.9]]
    write_quadratic(name) = write(joinpath(dir, name), read(joinpath(gmsh_dir, name), String), "\nMesh.ElementOrder = 2;\n")
    if MPI.Comm_rank(COMM) == 0
        foreach(write_quadratic, ("two_block_tri.geo", "cube_tet.geo"))
        write(joinpath(dir, "two_tris.geo"), """
            Point(1) = {0, 0, 0, 9}; Point(2) = {1, 0, 0, 9}; Point(3) = {1, 1, 0, 9}; Point(4) = {0, 1, 0, 9};
            Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 1};
            Curve Loop(1) = {1, 2, 3, 4}; Plane Surface(1) = {1};
            Transfinite Curve{1:4} = 2; Transfinite Surface{1};
            Physical Curve("boundary") = {1:4}; Physical Surface("domain") = {1};
        """)
    end
    MPI.Barrier(COMM)

    @testset "tri3" test_moving_refinement(joinpath(gmsh_dir, "two_block_tri.geo"), path_2d, linear)
    @testset "tet4" test_moving_refinement(joinpath(gmsh_dir, "cube_tet.geo"), path_3d, linear)
    @testset "tri6" test_moving_refinement(joinpath(dir, "two_block_tri.geo"), path_2d, linear)
    @testset "tet10" test_moving_refinement(joinpath(dir, "cube_tet.geo"), path_3d, quadratic)
    @testset "ranks without elements" begin
        test_moving_refinement(joinpath(dir, "two_tris.geo"), [[0.2, 0.3]], linear)
    end

    @testset "output" begin
        mesh = UnstructuredMesh(T8codeMesh(), joinpath(gmsh_dir, "two_block_tri.geo"), NUM_RANKS, RANKS)
        mesh = refine(mesh)
        U = distributed_field(mesh, x -> [linear(x), x[1]])
        file_name = joinpath(dir, "output.e")
        pp = PostProcessor(file_name, mesh, true; extra_nodal_names = ["u", "v"])
        write_times(pp, 1, 0.)
        write_field(pp, 1, ["u", "v"], U)
        FEC.close(pp)
        exo = ExodusDatabase(file_name, "r")
        X, u = read_coordinates(exo), read_values(exo, NodalVariable, 1, "u")
        @test size(X, 2) == length(unique(gather(PartitionedArrays.getany(mesh.mesh).node_id_map)))
        @test u ≈ linear.(eachcol(X))
        close(exo)
    end

    @testset "many refinements" test_many_refinements()

    @testset "errors" begin
        @test_throws ArgumentError UnstructuredMesh(T8codeMesh(), joinpath(gmsh_dir, "quad9.geo"), NUM_RANKS, RANKS)
        @test_throws ArgumentError UnstructuredMesh(
            T8codeMesh(), joinpath(gmsh_dir, "two_block_tri.geo"), 2, LinearIndices((2,))
        )
    end
    MPI.Barrier(COMM)
    MPI.Comm_rank(COMM) == 0 && rm(dir; recursive = true, force = true)
    return nothing
end

# more forests than MPI windows
function test_many_refinements()
    fine = UnstructuredMesh(T8codeMesh(), joinpath(@__DIR__, "..", "gmsh", "two_block_tri.geo"), NUM_RANKS, RANKS)
    n = MPI.Allreduce(length(PartitionedArrays.getany(fine.mesh).element_id_map), +, COMM)
    for i in 1:800
        fine = isodd(i) ? refine(fine) : coarsen(fine)
    end
    @test MPI.Allreduce(length(PartitionedArrays.getany(fine.mesh).element_id_map), +, COMM) == n
end

@testset "T8code on $NUM_RANKS ranks" main()
