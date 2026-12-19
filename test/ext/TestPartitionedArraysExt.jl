# non-symmetric physics for checking stiffness orientation
struct AdvectionDiffusion{F} <: AbstractPhysics{1, 0, 0}
    func::F
end

const ADVECTION_VELOCITY = SVector{2, Float64}(1.0, 0.5)

@inline function FiniteElementContainers.residual(
    physics::AdvectionDiffusion, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps = map_interpolants(interps, x_el)
    (; X_q, N, ∇N_X, JxW) = interps
    ∇u_q = interpolate_field_gradients(physics, interps, u_el)
    adv = (∇u_q * ADVECTION_VELOCITY)[1]
    R_q = ∇u_q * ∇N_X' + N' * (adv - physics.func(X_q, 0.0))
    return JxW * R_q[:]
end

@inline function FiniteElementContainers.stiffness(
    physics::AdvectionDiffusion, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps = map_interpolants(interps, x_el)
    (; N, ∇N_X, JxW) = interps
    K_q = ∇N_X * ∇N_X' + N * (∇N_X * ADVECTION_VELOCITY)'
    return JxW * K_q
end

@inline function FiniteElementContainers.residual!(
    R_el,
    physics::AdvectionDiffusion, ref_fe, X_el, t, dt, props_el, state,
    u_el, u_el_old
)
    for q in 1:num_cell_quadrature_points(ref_fe)
        interps = map_interpolants(ref_fe, X_el, q)
        (; X_q, N, ∇N_X, JxW) = interps
        ∇u_q = interpolate_field_gradients(physics, interps, u_el)
        adv = (∇u_q * ADVECTION_VELOCITY)[1]
        R_q = ∇u_q * ∇N_X' + N' * (adv - physics.func(X_q, 0.0))
        R_el += JxW * R_q
    end
    return nothing
end

@inline function FiniteElementContainers.stiffness!(
    K_el,
    physics::AdvectionDiffusion, ref_fe, X_el, t, dt, props_el, state,
    u_el, u_el_old
)
    for q in 1:num_cell_quadrature_points(ref_fe)
        interps = map_interpolants(ref_fe, X_el, q)
        (; N, ∇N_X, JxW) = interps
        K_el += JxW * (∇N_X * ∇N_X' + N * (∇N_X * ADVECTION_VELOCITY)')
    end
    return nothing
end

_p_traction(X, _) = SVector{2, Float64}(1. + X[2], -0.5 * X[1])

# nonlinear with a non-symmetric tangent
_p_robin_flux(X, _, u::SVector{2, T}) where T <: Number = SVector{2, T}(
    1. + 2. * u[1] + 3. * u[2] + u[1]^2,
    2. - u[1] + 4. * u[2] + u[1] * u[2]
)

const _PAExt = Base.get_extension(FiniteElementContainers, :PartitionedArraysExt)
_local_assemblers(asm) = [asm]
_local_assemblers(asm::_PAExt.PSparseMatrixAssembler) = asm.local_assemblers

_copy_result(A::AbstractArray) = copy(A)
_copy_result(A) = A

function _assemble_weak_bcs_only!(asm, U, p)
    map(_local_assemblers(asm)) do local_asm
        fill!(local_asm.stiffness_storage, 0.)
        fill!(local_asm.residual_storage, 0.)
    end
    FiniteElementContainers.assemble_matrix_robin_bc!(asm, U, p)
    K = _copy_result(stiffness(asm))
    assemble_vector_neumann_bc!(asm, U, p)
    FiniteElementContainers.assemble_vector_robin_bc!(asm, U, p)
    R = _copy_result(residual(asm))
    return K, R
end

_gather_all(x) = PartitionedArrays.getany(gather(x; destination = :all))

_residual_allocations(asm) = @allocated residual(asm)
_stiffness_allocations(asm) = @allocated stiffness(asm)
_assemble_vector_allocations(asm, f::F, U, p) where F = @allocated assemble_vector!(asm, f, U, p)
_assemble_stiffness_allocations(asm, f::F, U, p) where F = @allocated assemble_stiffness!(asm, f, U, p)

# what the serial assemblers of the ranks allocate on their own, e.g. on 1.10
function _local_allocations(measure::M, asm, f::F, U, p) where {M, F}
    bytes = map(asm.local_assemblers, partition(U), p.local_parameters) do local_asm, local_u, local_p
        measure(local_asm, f, local_u, local_p)
        return measure(local_asm, f, local_u, local_p)
    end
    return sum(PartitionedArrays.getany(gather(bytes; destination = :all)))
end

# decomposed node maps index the serial node arrays, so serial
# field indices are the global field ids
_serial_field_gid(mesh, ND, i) = i

function _setup_partitioned_dir(ranks, mesh_files)
    dir = joinpath(@__DIR__, "partitioned")
    map_main(ranks) do _
        mkpath(dir)
        for f in mesh_files
            cp(f, joinpath(dir, basename(f)); force = true)
        end
    end
    PartitionedArrays.barrier(ranks)
    return dir
end

function _cleanup_partitioned_dir(ranks, dir)
    PartitionedArrays.barrier(ranks)
    map_main(ranks) do _
        rm(dir; recursive = true, force = true)
    end
    return nothing
end

# distributed unknown id for each serial unknown
function _serial_to_distributed_unknowns(dof, mesh_s, dof_s, ND)
    ugids, fgids = tuple_of_arrays(map(dof.own_unknown_to_field, dof.field_partition, dof.solution_partition) do o2f, fi, si
        ltg = local_to_global(fi)
        return collect(own_to_global(si)), [ltg[i] for i in o2f]
    end)
    field_to_dist = Dict(zip(reduce(vcat, _gather_all(fgids)), reduce(vcat, _gather_all(ugids))))
    return [field_to_dist[_serial_field_gid(mesh_s, ND, i)] for i in dof_s.unknown_dofs]
end

# the serial reference always uses the out-of-place kernels, so the in-place
# runs also check them against the out-of-place ones
function test_partitioned_against_serial(
    ranks, dir, mesh_name, physics, make_u, dbcs;
    inplace::Bool = false,
    neumann_bcs = NeumannBC[],
    robin_bcs = RobinBC[]
)
    bc_kwargs = (; dirichlet_bcs = dbcs, neumann_bcs = neumann_bcs, robin_bcs = robin_bcs)
    num_ranks = length(ranks)
    mesh_file = joinpath(dir, mesh_name)
    props = create_properties(physics)
    h(g) = 1.e-3 * sin(0.37 * g)

    mesh = UnstructuredMesh(mesh_file, num_ranks, ranks)
    V = FunctionSpace(mesh, H1Field, Lagrange)
    u = make_u(V)
    ND = num_fields(u)
    dof = DofManager(u, dbcs)
    asm = SparseMatrixAssembler(dof; use_inplace_methods = inplace)
    @test FiniteElementContainers._use_inplace_methods(asm) == inplace
    res_func = inplace ? residual! : residual
    stiff_func = inplace ? stiffness! : stiffness
    p = create_parameters(mesh, asm, physics, props; bc_kwargs...)
    update_bc_values!(p, asm)

    mesh_s = UnstructuredMesh(mesh_file)
    V_s = FunctionSpace(mesh_s, H1Field, Lagrange)
    u_s = make_u(V_s)
    asm_s = SparseMatrixAssembler(u_s)
    p_s = create_parameters(mesh_s, asm_s, physics, props; bc_kwargs...)
    update_bc_values!(p_s, asm_s)

    # same non-zero state on both, defined by global field id
    Uu = create_unknowns(asm)
    map(own_values(Uu), dof.own_unknown_to_field, dof.field_partition) do vals, o2f, indices
        ltg = local_to_global(indices)
        for k in eachindex(o2f)
            vals[k] = h(ltg[o2f[k]])
        end
    end
    U = create_field(asm)
    update_field_dirichlet_bcs!(U, p)
    update_field_unknowns!(U, dof, Uu)

    Uu_s = create_unknowns(asm_s)
    for (k, i) in enumerate(asm_s.dof.unknown_dofs)
        Uu_s[k] = h(_serial_field_gid(mesh_s, ND, i))
    end
    U_s = create_field(asm_s)
    update_field_dirichlet_bcs!(U_s, p_s.dirichlet_bcs)
    update_field_unknowns!(U_s, asm_s.dof, Uu_s)

    # every local entry, ghosts included, matches the serial field
    U_ref = Dict(_serial_field_gid(mesh_s, ND, i) => U_s[i] for i in 1:length(U_s))
    map(partition(U), dof.field_partition) do U_local, indices
        ltg = local_to_global(indices)
        @test all(i -> U_local[i] ≈ U_ref[ltg[i]], eachindex(ltg))
    end

    perm = _serial_to_distributed_unknowns(dof, mesh_s, asm_s.dof, ND)

    # weakly enforced bc contributions alone, they are too small next to
    # the volume terms to be checked through the full K and R
    has_bcs = !(isempty(neumann_bcs) && isempty(robin_bcs))
    if has_bcs
        K_bc_s, R_bc_s = _assemble_weak_bcs_only!(asm_s, Uu_s, p_s)
        @test norm(R_bc_s) > 0
        isempty(robin_bcs) || @test norm(K_bc_s) > 0
    end

    assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
    FiniteElementContainers.assemble_matrix_robin_bc!(asm_s, Uu_s, p_s)
    K_s = stiffness(asm_s)
    assemble_vector!(asm_s, residual, Uu_s, p_s)
    assemble_vector_neumann_bc!(asm_s, Uu_s, p_s)
    FiniteElementContainers.assemble_vector_robin_bc!(asm_s, Uu_s, p_s)
    R_s = residual(asm_s)

    # twice to exercise the cached matrix/vector path
    for _ in 1:2
        if has_bcs
            K_bc, R_bc = _assemble_weak_bcs_only!(asm, U, p)
            @test centralize(K_bc)[perm, perm] ≈ K_bc_s
            @test collect(R_bc)[perm] ≈ R_bc_s
        end

        assemble_stiffness!(asm, stiff_func, U, p)
        FiniteElementContainers.assemble_matrix_robin_bc!(asm, U, p)
        K = stiffness(asm)
        assemble_vector!(asm, res_func, U, p)
        assemble_vector_neumann_bc!(asm, U, p)
        FiniteElementContainers.assemble_vector_robin_bc!(asm, U, p)
        R = residual(asm)

        K_c = centralize(K)
        @test size(K_c) == size(K_s)
        @test K_c[perm, perm] ≈ K_s
        @test collect(R)[perm] ≈ R_s
    end

    _residual_allocations(asm)
    @test _residual_allocations(asm) == 0
    _stiffness_allocations(asm)
    @test _stiffness_allocations(asm) == 0
    # the distributed assembly adds nothing to the local assemblies, whose
    # kernels spawn tasks when multithreaded, which allocates a varying amount
    if Threads.nthreads() == 1
        for measure in (_assemble_vector_allocations, _assemble_stiffness_allocations)
            func = measure === _assemble_vector_allocations ? res_func : stiff_func
            local_bytes = _local_allocations(measure, asm, func, U, p)
            measure(asm, func, U, p)
            @test measure(asm, func, U, p) == local_bytes
        end
    end
    return nothing
end

# global ids of the dofs of both fields, the same for serial and distributed
function _stacked_field_gids(meshes, dofs)
    n_u = num_fields(dofs[1].var) * Int(maximum(meshes[1].node_id_map))
    gids(mesh, ND) = [ND * (g - 1) + d for g in Int.(mesh.node_id_map) for d in 1:ND]
    return gids(meshes[1], num_fields(dofs[1].var)), gids(meshes[2], num_fields(dofs[2].var)) .+ n_u
end

function _write_quad9_mesh(ranks, dir)
    map_main(ranks) do _
        mesh = UnstructuredMesh(joinpath(dirname(@__DIR__), "gmsh", "quad9.geo"))
        FiniteElementContainers.write_to_file(mesh, joinpath(dir, "quad9.g"); force = true)
    end
    PartitionedArrays.barrier(ranks)
    return nothing
end

# displacement and pressure on a quadratic mesh and its linear mesh
function test_partitioned_block_assembler(ranks, dir, inplace)
    num_ranks = length(ranks)
    mesh_file = joinpath(dir, "quad9.g")
    physics = TwoFieldMechanics()
    props = create_properties(physics)
    dbcs = DirichletBC[
        DirichletBC("displ_x", (_, _) -> 0.; nodeset_name = "left"),
        DirichletBC("displ_y", (X, t) -> 0.01 * t * X[2]; nodeset_name = "left"),
        DirichletBC("pressure", (_, _) -> 0.2; nodeset_name = "top")
    ]
    nbcs = NeumannBC[NeumannBC("displ", _p_traction, "right")]
    bcs = (; dirichlet_bcs = dbcs, neumann_bcs = nbcs)
    fields(mesh, mesh_p) = (
        VectorFunction(FunctionSpace(mesh, H1Field, Lagrange; q_degree = 3), "displ"),
        ScalarFunction(FunctionSpace(mesh_p, H1Field, Lagrange; q_degree = 3), "pressure")
    )
    h(g) = 0.01 * sin(0.37 * g)

    mesh_s = UnstructuredMesh(mesh_file)
    meshes_s = (mesh_s, linear_mesh(mesh_s))
    asm_s = BlockSparseMatrixAssembler(fields(meshes_s...))
    p_s = create_parameters(meshes_s, asm_s, physics, props; times = TimeStepper(0., 1., 2), bcs...)
    gids_s = map((g, d) -> g[d.unknown_dofs], _stacked_field_gids(meshes_s, asm_s.dof), asm_s.dof)
    gids_s = vcat(gids_s...)
    Uu_s = h.(gids_s)

    mesh = UnstructuredMesh(mesh_file, num_ranks, ranks)
    meshes = (mesh, linear_mesh(mesh))
    asm = BlockSparseMatrixAssembler(fields(meshes...), dbcs; use_inplace_methods = inplace)
    p = create_parameters(meshes, asm, physics, props; times = TimeStepper(0., 1., 2), bcs...)
    dof = asm.dof
    Uu = create_unknowns(asm)
    gids = map(own_values(Uu), dof.own_unknown_to_field, dof.field_partition) do vals, o2f, indices
        gids = local_to_global(indices)[o2f]
        vals .= h.(gids)
        return gids
    end
    to_dist = Dict(g => i for (i, g) in enumerate(reduce(vcat, _gather_all(gids))))
    perm = [to_dist[g] for g in gids_s]
    @test length(to_dist) == length(gids_s)

    FiniteElementContainers.update_time!(p_s)
    FiniteElementContainers.update_time!(p)
    update_bc_values!(p_s, asm_s)
    update_bc_values!(p, asm)
    U = create_field(asm)
    update_field_dirichlet_bcs!(U, p)
    update_field_unknowns!(U, dof, Uu)

    assemble_vector!(asm_s, residual, Uu_s, p_s)
    assemble_vector_neumann_bc!(asm_s, Uu_s, p_s)
    assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
    R_s, K_s = residual(asm_s), stiffness(asm_s)
    for _ in 1:2
        assemble_vector!(asm, inplace ? residual! : residual, U, p)
        assemble_vector_neumann_bc!(asm, U, p)
        assemble_stiffness!(asm, inplace ? stiffness! : stiffness, U, p)
        @test collect(residual(asm))[perm] ≈ R_s
        @test centralize(stiffness(asm))[perm, perm] ≈ K_s
    end
    @test _residual_allocations(asm) == 0
    @test _stiffness_allocations(asm) == 0
    @test collect(stiffness(asm) \ residual(asm))[perm] ≈ K_s \ R_s
    return nothing
end

function test_partitioned_poisson_solve(ranks, dir)
    num_ranks = length(ranks)
    f(X, _) = 2. * π^2 * sin(2π * X[1]) * sin(2π * X[2])
    bc_func(_, _) = 0.
    mesh_file = joinpath(dir, "square.g")
    output_file = joinpath(dir, "output.e")

    mesh    = UnstructuredMesh(mesh_file, num_ranks, ranks)
    V       = FunctionSpace(mesh, H1Field, Lagrange)
    physics = Poisson(f)
    props   = create_properties(physics)
    u       = ScalarFunction(V, "u")
    dbcs    = DirichletBC[
        DirichletBC("u", bc_func; nodeset_name = "boundary")
    ]
    dof     = DofManager(u, dbcs)
    asm     = SparseMatrixAssembler(dof)
    p       = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)

    Uu = create_unknowns(asm)
    U = create_field(asm)
    update_field_unknowns!(U, dof, Uu)

    assemble_stiffness!(asm, stiffness, U, p)
    K = stiffness(asm)
    assemble_vector!(asm, residual, U, p)
    R = residual(asm)

    cg_workspace = CgWorkspace(K, -R)
    Krylov.cg!(cg_workspace, K, -R; atol = 1.e-12, rtol = 1.e-12)
    x_new, stats = Krylov.results(cg_workspace)
    @test stats.solved

    # serial reference
    mesh_s = UnstructuredMesh(mesh_file)
    V_s = FunctionSpace(mesh_s, H1Field, Lagrange)
    asm_s = SparseMatrixAssembler(ScalarFunction(V_s, "u"))
    p_s = create_parameters(mesh_s, asm_s, physics, props; dirichlet_bcs = dbcs)
    Uu_s = create_unknowns(asm_s)
    assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
    assemble_vector!(asm_s, residual, Uu_s, p_s)
    x_s = -(stiffness(asm_s) \ residual(asm_s))

    perm = _serial_to_distributed_unknowns(dof, mesh_s, asm_s.dof, 1)
    @test collect(x_new)[perm] ≈ x_s rtol = 1.e-8

    U = create_field(dof)
    update_field_unknowns!(U, dof, x_new)

    pp = PostProcessor(output_file, mesh, true; extra_nodal_names = [names(u)...])
    write_times(pp, 1, 0.0)
    write_field(pp, 1, ["u"], U)
    close(pp)

    map_main(ranks) do _
        @test isfile(output_file)
    end
    return nothing
end

function test_partitioned_arrays_ext(distribute)
    Sys.iswindows() && return nothing
    num_ranks = 4
    ranks = distribute(LinearIndices((num_ranks,)))
    test_dir = dirname(@__DIR__)
    dir = _setup_partitioned_dir(ranks, [
        joinpath(test_dir, "ext", "square.g"),
        joinpath(test_dir, "mesh", "mechanics_coarse.g"),
        joinpath(test_dir, "mesh", "multi_block_mesh_quad4_tri3.g")
    ])

    @testset "Poisson solve" begin
        test_partitioned_poisson_solve(ranks, dir)
    end

    @testset "Non-symmetric multi-block, inplace = $inplace" for inplace in (false, true)
        f(X, _) = X[1] * X[2]
        bc(X, _) = 0.1 * X[1] + 0.2 * X[2]
        dbcs = DirichletBC[DirichletBC("u", bc; nodeset_name = "boundary")]
        test_partitioned_against_serial(
            ranks, dir, "multi_block_mesh_quad4_tri3.g",
            AdvectionDiffusion(f), V -> ScalarFunction(V, "u"), dbcs;
            inplace = inplace
        )
    end

    @testset "Vector field with non-zero Dirichlet, inplace = $inplace" for inplace in (false, true)
        fixed(_, _) = 0.
        displace(X, _) = 1.e-3 * (1. + X[1])
        dbcs = DirichletBC[
            DirichletBC("displ_x", fixed; nodeset_name = "nset_3"),
            DirichletBC("displ_y", fixed; nodeset_name = "nset_3"),
            DirichletBC("displ_x", fixed; nodeset_name = "nset_1"),
            DirichletBC("displ_y", displace; nodeset_name = "nset_1"),
        ]
        test_partitioned_against_serial(
            ranks, dir, "mechanics_coarse.g",
            Mechanics(PlaneStrain()), V -> VectorFunction(V, "displ"), dbcs;
            inplace = inplace
        )
    end

    # sidesets 2 and 4 are free of Dirichlet dofs except at shared corners
    @testset "Neumann and Robin BCs, inplace = $inplace" for inplace in (false, true)
        fixed(_, _) = 0.
        dbcs = DirichletBC[
            DirichletBC("displ_x", fixed; nodeset_name = "nset_3"),
            DirichletBC("displ_y", fixed; nodeset_name = "nset_3"),
        ]
        test_partitioned_against_serial(
            ranks, dir, "mechanics_coarse.g",
            Mechanics(PlaneStrain()), V -> VectorFunction(V, "displ"), dbcs;
            inplace = inplace,
            neumann_bcs = NeumannBC[NeumannBC("displ", _p_traction, "sset_2")],
            robin_bcs = RobinBC[RobinBC("displ", _p_robin_flux, "sset_4")]
        )
    end

    _write_quad9_mesh(ranks, dir)
    @testset "Block assembler, inplace = $inplace" for inplace in (false, true)
        test_partitioned_block_assembler(ranks, dir, inplace)
    end

    @testset "PeriodicBCs are rejected" begin
        mesh = UnstructuredMesh(joinpath(dir, "square.g"), num_ranks, ranks)
        u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
        pbcs = [PeriodicBC("u", "x", (_, _) -> 0., "a", "b")]
        @test_throws ArgumentError DofManager(u, DirichletBC[], pbcs)
    end

    _cleanup_partitioned_dir(ranks, dir)
    return nothing
end

@testset "PartitionedArraysExt" begin
    test_partitioned_arrays_ext(identity)

    if "--test-mpi" in ARGS
        test_partitioned_arrays_ext(distribute_with_mpi)
    end
end
