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

# the operators against the serial matrices, and solves with them
function test_partitioned_matrix_free(ranks, dir, mesh_name, physics, make_u, dbcs; inplace, robin_bcs = RobinBC[], kwargs...)
    bc_kwargs = (; dirichlet_bcs = dbcs, robin_bcs = robin_bcs)
    mesh_file = joinpath(dir, mesh_name)
    props = create_properties(physics)

    mesh_s = UnstructuredMesh(mesh_file)
    asm_s = SparseMatrixAssembler(make_u(FunctionSpace(mesh_s, H1Field, Lagrange)))
    p_s = create_parameters(mesh_s, asm_s, physics, props; bc_kwargs...)
    update_bc_values!(p_s, asm_s)
    h(g) = 1.e-3 * sin(0.37 * g)
    Uu_s = h.(asm_s.dof.unknown_dofs)
    assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
    FiniteElementContainers.assemble_matrix_robin_bc!(asm_s, Uu_s, p_s)
    assemble_mass!(asm_s, mass, Uu_s, p_s)
    K_s, M_s = copy(stiffness(asm_s)), copy(mass(asm_s))

    mesh = UnstructuredMesh(mesh_file, length(ranks), ranks)
    dof = DofManager(make_u(FunctionSpace(mesh, H1Field, Lagrange)), dbcs)
    asm = MatrixFreeAssembler(dof; use_inplace_methods = inplace, kwargs...)
    p = create_parameters(mesh, asm, physics, props; bc_kwargs...)
    update_bc_values!(p, asm)
    U, Uu = create_field(asm), create_unknowns(asm)
    map(own_values(Uu), dof.own_unknown_to_field, dof.field_partition) do vals, o2f, indices
        vals .= h.(local_to_global(indices)[o2f])
    end
    update_field_dirichlet_bcs!(U, p)
    update_field_unknowns!(U, dof, Uu)
    perm = _serial_to_distributed_unknowns(dof, mesh_s, asm_s.dof, num_fields(dof.var))

    K, M = @inferred(stiffness(asm, U, p)), @inferred(mass(asm, U, p))
    for (A, A_s) in ((K, K_s), (M, M_s), (K, K_s))
        @test size(A) == size(A_s)
        @test collect(A * Uu)[perm] ≈ A_s * Uu_s
        @test collect(mul!(copy(Uu), A, Uu, 2., -3.))[perm] ≈ 2. .* (A_s * Uu_s) .- 3. .* Uu_s
        @test collect(diag(A))[perm] ≈ diag(A_s)
    end

    b = K * Uu
    for (method, A, P) in (
        (:cg, M, FiniteElementContainers.JacobiPreconditioner(M)),
        (:gmres, K, FiniteElementContainers.JacobiPreconditioner(K)),
        (:bicgstab, K, FiniteElementContainers.JacobiPreconditioner(K))
    )
        rhs = A === K ? b : A * Uu
        x, stats = krylov_solve(Val(method), A, rhs; M = P, ldiv = true, atol = 0., rtol = 1.e-12, itmax = 2000)
        @test stats.solved
        @test collect(x)[perm] ≈ Uu_s rtol = 1.e-6
    end
    return asm, p, U, K, K_s, b, perm, Uu_s
end

function test_partitioned_chebyshev(ranks, dir)
    dbcs = DirichletBC[DirichletBC("u", (_, _) -> 0.; nodeset_name = "boundary")]
    _, _, _, K, K_s, b, perm, Uu_s = test_partitioned_matrix_free(
        ranks, dir, "square.g", Poisson((X, _) -> X[1]), V -> ScalarFunction(V, "u"), dbcs; inplace = false
    )
    P = FiniteElementContainers.ChebyshevPreconditioner(K)
    λ = maximum(real, eigvals(Diagonal(1 ./ diag(K_s)) * Matrix(K_s)))
    @test λ <= P.λ_max <= 1.15 * λ
    jacobi = FiniteElementContainers.JacobiPreconditioner(K)
    x, stats = cg(K, b; M = P, ldiv = true, atol = 0., rtol = 1.e-10)
    _, stats_jacobi = cg(K, b; M = jacobi, ldiv = true, atol = 0., rtol = 1.e-10)
    @test stats.solved && stats.niter < stats_jacobi.niter
    @test collect(x)[perm] ≈ Uu_s rtol = 1.e-6
    return nothing
end

# global ids of the dofs of both fields, the same for serial and distributed
function _stacked_field_gids(meshes, dofs)
    n_u = num_fields(dofs[1].var) * Int(maximum(meshes[1].node_id_map))
    gids(mesh, ND) = [ND * (g - 1) + d for g in Int.(mesh.node_id_map) for d in 1:ND]
    return gids(meshes[1], num_fields(dofs[1].var)), gids(meshes[2], num_fields(dofs[2].var)) .+ n_u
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

function _write_topology_meshes(ranks, dir)
    map_main(ranks) do _
        for (type, counts) in (("hex", (4, 4, 5)), ("tet", (4, 4, 5)), ("tri", (7, 6)))
            ND = length(counts)
            mesh = StructuredMesh(type, ntuple(_ -> 0., ND), ntuple(_ -> 1., ND), counts)
            # all interior facets from one side or the other, so that for any
            # decomposition the owner of some facet does not have its side
            facet_to_elem = FiniteElementContainers.MeshTopology(mesh).facet_to_elem
            interior = filter(x -> length(x) == 2, facet_to_elem)
            for i in 1:2
                name = "interior_$i"
                mesh.sideset_names[length(mesh.sideset_names) + 1] = name
                mesh.sideset_elems[name] = [x[i][2] for x in interior]
                mesh.sideset_sides[name] = [x[i][3] for x in interior]
            end
            # The sides of elements that share no nodes. An element on a node
            # between ranks is then the only one with it in its side set, and for
            # any decomposition some of them are not on the owner of the node.
            if type == "tri"
                coloring = DofColoring(FiniteElementContainers.Connectivity(FiniteElementContainers.block_conns(mesh)))
                for c in 1:FiniteElementContainers.num_colors(coloring)
                    name = "color_$c"
                    elems = FiniteElementContainers.get_elements_by_color(coloring, 1, c)
                    mesh.sideset_names[length(mesh.sideset_names) + 1] = name
                    mesh.sideset_elems[name] = repeat(elems; inner = 3)
                    mesh.sideset_sides[name] = repeat(1:3, length(elems))
                end
            end
            FiniteElementContainers.write_to_file(mesh, joinpath(dir, "topology_$type.g"); force = true)
        end

        # The elements of block_1 share no nodes, so for any decomposition each of its
        # nodes between ranks has an element of block_1 on only one of them.
        mesh = StructuredMesh("tri", (0., 0.), (1., 1.), (7, 6))
        conn = mesh.element_conns["block_1"]
        elems = FiniteElementContainers.get_elements_by_color(DofColoring(FiniteElementContainers.Connectivity(FiniteElementContainers.block_conns(mesh))), 1, 1)
        others = setdiff(axes(conn, 2), elems)
        mesh.element_conns["block_1"], mesh.element_conns["block_2"] = conn[:, elems], conn[:, others]
        mesh.element_id_maps["block_1"] = collect(eachindex(elems))
        mesh.element_id_maps["block_2"] = length(elems) .+ eachindex(others)
        push!(mesh.element_block_names, "block_2")
        mesh.element_block_names_map[2] = "block_2"
        mesh.element_types["block_2"] = mesh.element_types["block_1"]
        # the elements have been renumbered
        foreach(empty!, (mesh.sideset_names, mesh.sideset_elems, mesh.sideset_nodes, mesh.sideset_sides, mesh.sideset_side_nodes))
        FiniteElementContainers.write_to_file(mesh, joinpath(dir, "topology_blocks.g"); force = true)

        # a strip with a block that is not on all ranks
        mesh = StructuredMesh("quad", (0., 0.), (8., 1.), (9, 2))
        conn = mesh.element_conns["block_1"]
        mesh.element_conns["block_1"], mesh.element_conns["block_2"] = conn[:, 1:6], conn[:, 7:8]
        mesh.element_id_maps["block_1"], mesh.element_id_maps["block_2"] = collect(1:6), [7, 8]
        push!(mesh.element_block_names, "block_2")
        mesh.element_block_names_map[2] = "block_2"
        mesh.element_types["block_2"] = "QUAD4"
        FiniteElementContainers.write_to_file(mesh, joinpath(dir, "topology_strip.g"); force = true)
    end
    PartitionedArrays.barrier(ranks)
    return nothing
end

function test_partitioned_topology(ranks, dir, mesh_name)
    FEC = FiniteElementContainers
    mesh_file = joinpath(dir, mesh_name)
    topology_s = FEC.MeshTopology(UnstructuredMesh(mesh_file))
    mesh = UnstructuredMesh(mesh_file, length(ranks), ranks)
    topology = FEC.MeshTopology(mesh)
    gather_parts(x) = reduce(vcat, _gather_all(x))

    # decomposed node maps index the serial nodes
    for (name, partition) in ((:edges, topology.edge_partition), (:facets, topology.facet_partition))
        entities_s = getfield(topology_s, name)
        local_vertices = map(topology.topology, mesh.mesh) do t, m
            [m.node_id_map[v] for v in getfield(t, name).vertices]
        end
        # padded so that they can be gathered over MPI
        flat = gather_parts(map(x -> reduce(vcat, [[v; zeros(Int, 4 - length(v))] for v in x]; init = Int[]), local_vertices))
        keys = [filter(!iszero, flat[i:i + 3]) for i in 1:4:length(flat)]
        gids = gather_parts(map(x -> collect(Int, local_to_global(x)), partition))
        owners = gather_parts(map(x -> collect(Int, local_to_owner(x)), partition))
        holders = gather_parts(map((r, x) -> fill(Int(r), length(x)), ranks, local_vertices))

        # one id for each entity, with the same direction on all ranks
        gid_to_key = Dict(zip(gids, keys))
        @test all(gid_to_key[g] == k for (g, k) in zip(gids, keys))
        @test sort(collect(Base.keys(gid_to_key))) == 1:length(entities_s)
        @test issetequal(sort.(values(gid_to_key)), sort.(entities_s.vertices))
        highest = Dict{Int, Int}()
        for (g, r) in zip(gids, holders)
            highest[g] = max(get(highest, g, 0), r)
        end
        @test all(highest[g] == o for (g, o) in zip(gids, owners))

        # the partition can be used for distributed vectors
        x = pfill(0., partition)
        map(own_values(x), partition) do vals, indices
            vals .= own_to_global(indices)
        end
        consistent!(x) |> wait
        @test gather_parts(map(collect, local_values(x))) == gids
    end

    # signs of the elements on both sides of a facet cancel, also between ranks
    signs = pfill(0., topology.facet_partition)
    map(local_values(signs), topology.topology) do vals, t
        for (ids, orientations) in zip(t.facets.elem_to_entities, t.facets.orientations)
            for i in eachindex(ids)
                vals[ids[i]] += orientations[i]
            end
        end
    end
    assemble!(signs) |> wait
    consistent!(signs) |> wait
    boundary = FEC.boundary_facets(topology)
    consistent_signs = map(local_values(signs), boundary) do vals, facets
        all(i -> abs(vals[i]) == (i in facets), eachindex(vals))
    end
    @test all(_gather_all(consistent_signs))
    @test sum(_gather_all(map(length, boundary))) == length(FEC.boundary_facets(topology_s))
    return nothing
end

function test_partitioned_sideset_dirichlet(ranks, dir)
    mesh_file = joinpath(dir, "topology_tri.g")
    mesh_s = UnstructuredMesh(mesh_file)
    mesh = UnstructuredMesh(mesh_file, length(ranks), ranks)
    for (name, nodes) in mesh_s.sideset_nodes
        agree = map(mesh.mesh) do m
            issetequal(m.node_id_map[m.sideset_nodes[name]], intersect(m.node_id_map, nodes))
        end
        @test all(_gather_all(agree))
    end

    bc(X, _) = 0.1 + X[1] + 0.2 * X[2]
    for name in filter(startswith("color"), sort(collect(keys(mesh_s.sideset_nodes))))
        test_partitioned_against_serial(
            ranks, dir, "topology_tri.g", AdvectionDiffusion((X, _) -> X[1]),
            V -> ScalarFunction(V, "u"), [DirichletBC("u", bc; sideset_name = name)]
        )
    end
    return nothing
end

function test_partitioned_block_dirichlet(ranks, dir)
    mesh_file = joinpath(dir, "topology_blocks.g")
    mesh_s = UnstructuredMesh(mesh_file)
    mesh = UnstructuredMesh(mesh_file, length(ranks), ranks)
    bc(X, _) = 0.1 + X[1] + 0.2 * X[2]
    for name in block_names(mesh_s)
        nodes = unique(mesh_s.element_conns[name])
        agree = map(mesh.mesh) do m
            local_nodes = FiniteElementContainers._block_nodes(m, name)
            issorted(local_nodes) && issetequal(m.node_id_map[local_nodes], intersect(m.node_id_map, nodes))
        end
        @test all(_gather_all(agree))
    end
    test_partitioned_against_serial(
        ranks, dir, "topology_blocks.g", AdvectionDiffusion((X, _) -> X[1]),
        V -> ScalarFunction(V, "u"), [DirichletBC("u", bc; block_name = "block_1")]
    )
    return nothing
end

function test_partitioned_hdiv_dofs(ranks, dir, mesh_name, sset_names)
    FEC = FiniteElementContainers
    mesh_file = joinpath(dir, mesh_name)
    dbcs = [DirichletBC("flux_y", (_, _) -> 0.; sideset_name = name) for name in sset_names]
    syms = ("flux_x", "flux_y")
    gather_parts(x) = reduce(vcat, _gather_all(x))

    mesh_s = UnstructuredMesh(mesh_file)
    dof_s = DofManager(VectorFunction(FunctionSpace(mesh_s, HdivField, Lagrange), syms))
    ddofs_s = dirichlet_dofs(mesh_s, dof_s, dbcs)

    mesh = UnstructuredMesh(mesh_file, length(ranks), ranks)
    dof = DofManager(VectorFunction(FunctionSpace(mesh, HdivField, Lagrange), syms), dbcs)
    topology = FEC.MeshTopology(mesh)

    # the dofs of a facet have its global id and owner
    same_ids = map(dof.field_partition, topology.facet_partition) do field, facets
        gids = local_to_global(facets)
        local_to_global(field) == [2 * (g - 1) + d for g in gids for d in 1:2] &&
            local_to_owner(field) == repeat(local_to_owner(facets); inner = 2)
    end
    @test all(_gather_all(same_ids))
    @test PartitionedArrays.getany(map(global_length, dof.field_partition)) == length(dof_s)

    # constraints match the serial ones on all ranks, also on ghosts
    serial_keys = [sort(v) for v in FEC.MeshTopology(mesh_s).facets.vertices]
    constrained = Set(serial_keys[cld(d, 2)] for d in ddofs_s)
    agree = map(dof.local_dof_managers, topology.topology, mesh.mesh) do dof_l, t, m
        expected = [2 * f for (f, v) in enumerate(t.facets.vertices) if sort(m.node_id_map[v]) in constrained]
        sort(dof_l.dirichlet_dofs) == expected
    end
    @test all(_gather_all(agree))
    Uu = create_unknowns(dof)
    @test length(Uu) == length(dof_s) - length(ddofs_s)

    # values of the unknowns reach all copies of a facet
    map(own_values(Uu), dof.own_unknown_to_field, dof.field_partition) do vals, o2f, indices
        vals .= local_to_global(indices)[o2f]
    end
    U = create_field(dof)
    @test all(_gather_all(map(x -> x isa HdivField, local_values(U))))
    update_field_unknowns!(U, dof, Uu)
    correct = map(local_values(U), dof.field_partition, dof.local_dof_managers) do vals, indices, dof_l
        expected = collect(Float64, local_to_global(indices))
        expected[dof_l.dirichlet_dofs] .= 0.
        vec(vals) == expected
    end
    @test all(_gather_all(correct))
    # there are no Raviart-Thomas elements in this space
    @test_throws ArgumentError SparseMatrixAssembler(dof)
    return nothing
end

function test_partitioned_facet_dof_solve(ranks, dir, mesh_name, field_type, interp_type, Physics; inplace)
    FEC = FiniteElementContainers
    mesh_file = joinpath(dir, mesh_name)
    func(x::SVector{ND}) where ND = SVector{ND, Float64}((sin(3. * x[1] * x[2]), exp(x[2]) - x[1], x[1] * x[ND])[1:ND])
    physics = Physics(func)
    dbcs = DirichletBC[
        DirichletBC("u", (x, _) -> cos(2. * x[2]); sideset_name = "left"),
        DirichletBC("u", (x, _) -> x[1]^2; sideset_name = "bottom")
    ]
    bc_kwargs = (;
        dirichlet_bcs = dbcs,
        neumann_bcs = NeumannBC[NeumannBC("u", (x, _) -> SVector{1, Float64}(1. + x[2]), "right")]
    )
    res_func, stiff_func = inplace ? (residual!, stiffness!) : (residual, stiffness)

    mesh_s = UnstructuredMesh(mesh_file)
    u_s = ScalarFunction(FunctionSpace(mesh_s, field_type, interp_type), "u")
    asm_s = SparseMatrixAssembler(u_s)
    p_s = create_parameters(mesh_s, asm_s, physics, zeros(0); bc_kwargs...)
    update_bc_values!(p_s, asm_s)
    Uu_s = create_unknowns(asm_s)
    assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
    assemble_vector!(asm_s, residual, Uu_s, p_s)
    assemble_vector_neumann_bc!(asm_s, Uu_s, p_s)
    Uu_s .-= stiffness(asm_s) \ residual(asm_s)
    U_s = create_field(asm_s)
    update_field_dirichlet_bcs!(U_s, p_s.dirichlet_bcs)
    update_field_unknowns!(U_s, asm_s.dof, Uu_s)

    mesh = UnstructuredMesh(mesh_file, length(ranks), ranks)
    dof = DofManager(ScalarFunction(FunctionSpace(mesh, field_type, interp_type), "u"), dbcs)
    asm = SparseMatrixAssembler(dof; use_inplace_methods = inplace)
    p = create_parameters(mesh, asm, physics, zeros(0); bc_kwargs...)
    update_bc_values!(p, asm)
    Uu, U = create_unknowns(asm), create_field(asm)
    update_field_dirichlet_bcs!(U, p)
    update_field_unknowns!(U, dof, Uu)
    assemble_stiffness!(asm, stiff_func, U, p)
    assemble_vector!(asm, res_func, U, p)
    assemble_vector_neumann_bc!(asm, U, p)
    K, R = stiffness(asm), residual(asm)
    workspace = CgWorkspace(K, -R)
    Krylov.cg!(workspace, K, -R; atol = 1.e-13, rtol = 1.e-13)
    ΔUu, stats = Krylov.results(workspace)
    @test stats.solved
    copyto!(Uu, ΔUu)
    update_field_unknowns!(U, dof, Uu)

    # the same values on all ranks, ghosts included, also in sign
    values_s = Dict(sort(v) => U_s[f] for (f, v) in enumerate(FEC.MeshTopology(mesh_s).facets.vertices))
    agree = map(partition(U), mesh.mesh) do U_local, m
        facets = FEC.MeshTopology(m).facets.vertices
        length(facets) == length(U_local) &&
            all(f -> isapprox(U_local[f], values_s[sort(m.node_id_map[facets[f]])]; atol = 1.e-10), eachindex(facets))
    end
    @test all(_gather_all(agree))
    return nothing
end

function test_partitioned_mixed_poisson(ranks, dir, mesh_name)
    FEC = FiniteElementContainers
    mesh_file = joinpath(dir, mesh_name)
    physics = MixedPoisson(x -> sin(3. * x[1] * x[2]) + x[1])
    props = SVector{1, Float64}(1.7)
    dbcs = DirichletBC[DirichletBC("sigma", (x, _) -> cos(2. * x[2]); sideset_name = "left")]
    bc_kwargs = (;
        dirichlet_bcs = dbcs,
        neumann_bcs = NeumannBC[NeumannBC("sigma", (x, _) -> SVector{1, Float64}(1. + x[2]), "right")]
    )
    fields(mesh) = (
        ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "sigma"),
        ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0), "u")
    )
    centroid(m, conn) = round.(sum(m.nodal_coords[:, n] for n in conn) / length(conn); digits = 10)

    mesh_s = UnstructuredMesh(mesh_file)
    asm_s = BlockSparseMatrixAssembler(fields(mesh_s))
    p_s = create_parameters(mesh_s, asm_s, physics, props; bc_kwargs...)
    update_bc_values!(p_s, asm_s)
    Uu_s = create_unknowns(asm_s)
    assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
    assemble_vector!(asm_s, residual, Uu_s, p_s)
    assemble_vector_neumann_bc!(asm_s, Uu_s, p_s)
    Uu_s .-= stiffness(asm_s) \ residual(asm_s)
    assemble_vector!(asm_s, residual, Uu_s, p_s)
    U_σ_s, U_u_s = p_s.field
    σ_s = Dict(sort(v) => U_σ_s[f] for (f, v) in enumerate(FEC.MeshTopology(mesh_s).facets.vertices))
    V_s = FEC.function_space(asm_s.dof[2])
    u_s = Dict(
        centroid(mesh_s, conn) => U_u_s[only(dofs)]
        for b in 1:FEC.num_blocks(V_s)
        for (conn, dofs) in zip(eachcol(coordinate_connectivity(V_s, b)), eachcol(connectivity(V_s, b)))
    )

    mesh = UnstructuredMesh(mesh_file, length(ranks), ranks)
    asm = BlockSparseMatrixAssembler(fields(mesh), dbcs)
    p = create_parameters(mesh, asm, physics, props; bc_kwargs...)
    update_bc_values!(p, asm)
    Uu, U = create_unknowns(asm), create_field(asm)
    update_field_dirichlet_bcs!(U, p)
    update_field_unknowns!(U, asm.dof, Uu)
    assemble_stiffness!(asm, stiffness, U, p)
    assemble_vector!(asm, residual, U, p)
    assemble_vector_neumann_bc!(asm, U, p)
    K, R = stiffness(asm), residual(asm)
    # the system is indefinite, so it is solved on one rank
    ΔUu = -(centralize(K) \ collect(R))
    map(own_values(Uu), partition(axes(R, 1))) do vals, indices
        vals .= ΔUu[own_to_global(indices)]
    end
    update_field_unknowns!(U, asm.dof, Uu)

    # the same values on all ranks, ghosts included
    agree = map(partition(U), mesh.mesh, asm.dof.local_dof_managers) do U_local, m, dofs
        facets = FEC.MeshTopology(m).facets.vertices
        V = FEC.function_space(dofs[2])
        n_σ = length(dofs[1])
        σ_ok = n_σ == length(facets) && all(eachindex(facets)) do f
            isapprox(U_local[f], σ_s[sort(m.node_id_map[facets[f]])]; atol = 1.e-9)
        end
        u_ok = length(U_local) == n_σ + length(dofs[2]) && all(1:FEC.num_blocks(V)) do b
            all(zip(eachcol(coordinate_connectivity(V, b)), eachcol(connectivity(V, b)))) do (conn, d)
                isapprox(U_local[n_σ + only(d)], u_s[centroid(m, conn)]; atol = 1.e-9)
            end
        end
        σ_ok && u_ok
    end
    @test all(_gather_all(agree))
    return nothing
end

# facets between two ranks only have a value on one of them
function test_partitioned_facet_dof_interior_bcs(ranks, dir, field_type, interp_type, Physics)
    mesh = UnstructuredMesh(joinpath(dir, "topology_tri.g"), length(ranks), ranks)
    u = ScalarFunction(FunctionSpace(mesh, field_type, interp_type), "u")
    dbcs = DirichletBC[DirichletBC("u", (_, _) -> 1.; sideset_name = "interior_1")]
    asm = SparseMatrixAssembler(DofManager(u, dbcs))
    physics = Physics(x -> x)
    @test_throws ArgumentError create_parameters(mesh, asm, physics, zeros(0); dirichlet_bcs = dbcs)
    return nothing
end

function test_partitioned_empty_block(ranks, dir)
    mesh_file = joinpath(dir, "topology_strip.g")
    mesh = UnstructuredMesh(mesh_file, length(ranks), ranks)
    empty_blocks = map(mesh.mesh) do m
        @test all(==("QUAD4"), uppercase.(values(m.element_types)))
        @test all(conn -> size(conn, 1) == 4, values(m.element_conns))
        return count(isempty, values(m.element_conns))
    end
    @test sum(_gather_all(empty_blocks)) > 0
    for type in (H1Field, HdivField)
        FunctionSpace(mesh, type, Lagrange)
    end
    test_partitioned_against_serial(
        ranks, dir, "topology_strip.g", Poisson((X, _) -> X[1]), V -> ScalarFunction(V, "u"),
        [DirichletBC("u", (_, _) -> 0.; nodeset_name = "left")]
    )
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
        joinpath(test_dir, "mesh", "multi_block_mesh_quad4_tri3.g"),
        joinpath(test_dir, "mesh", "quad9.g")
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

    @testset "Matrix-free assembler, inplace = $inplace, $func" for (inplace, func) in (
        (false, stiffness), (true, stiffness_action!), (false, flux_tangent), (false, symmetric_flux_tangent)
    )
        fixed(_, _) = 0.
        dbcs = DirichletBC[
            DirichletBC("displ_x", fixed; nodeset_name = "nset_3"),
            DirichletBC("displ_y", (X, _) -> 1.e-3 * X[1]; nodeset_name = "nset_3"),
        ]
        test_partitioned_matrix_free(
            ranks, dir, "mechanics_coarse.g",
            Mechanics(PlaneStrain()), V -> VectorFunction(V, "displ"), dbcs;
            inplace = inplace, stiffness_operator = MatrixFreeOperator(func),
            robin_bcs = RobinBC[RobinBC("displ", _p_robin_flux, "sset_4")]
        )
    end
    @testset "Matrix-free Chebyshev" test_partitioned_chebyshev(ranks, dir)

    @testset "Block assembler, inplace = $inplace" for inplace in (false, true)
        test_partitioned_block_assembler(ranks, dir, inplace)
    end

    @testset "Topology" begin
        _write_topology_meshes(ranks, dir)
        for name in ("hex", "tet", "tri", "strip")
            test_partitioned_topology(ranks, dir, "topology_$name.g")
        end
        test_partitioned_topology(ranks, dir, "multi_block_mesh_quad4_tri3.g")
        test_partitioned_empty_block(ranks, dir)
    end

    @testset "Dirichlet BCs on side sets" begin
        test_partitioned_sideset_dirichlet(ranks, dir)
    end

    @testset "Dirichlet BCs on blocks" begin
        test_partitioned_block_dirichlet(ranks, dir)
    end

    @testset "Hdiv dofs" begin
        for name in ("hex", "tet", "tri")
            for sset_names in (["left", "top"], ["left", "interior_1"], ["interior_2"])
                test_partitioned_hdiv_dofs(ranks, dir, "topology_$name.g", sset_names)
            end
        end
        test_partitioned_hdiv_dofs(ranks, dir, "topology_strip.g", ["left", "right", "top"])
    end

    @testset "$(args[1]) solve, inplace = $inplace" for inplace in (false, true),
            args in ((HcurlField, NedelecFirstKind, CurlCurl), (HdivField, RaviartThomas, GradDiv))
        for name in (args[1] == HdivField ? ("tri", "strip", "hex", "tet") : ("tri", "strip"))
            test_partitioned_facet_dof_solve(ranks, dir, "topology_$name.g", args...; inplace = inplace)
        end
        inplace || test_partitioned_facet_dof_interior_bcs(ranks, dir, args...)
    end

    @testset "Mixed Poisson" begin
        for name in ("tri", "strip", "hex", "tet")
            test_partitioned_mixed_poisson(ranks, dir, "topology_$name.g")
        end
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

# ParaView and epu find the files of the ranks by their names
function test_partitioned_output_names()
    mktempdir() do dir
        serial_mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (9, 9))
        for (num_ranks, first_file) in ((1, "output_1.e"), (4, "output_4.e.4.0"), (12, "output_12.e.12.00"))
            mesh_file = joinpath(dir, "mesh_$num_ranks.g")
            FEC.write_to_file(serial_mesh, mesh_file)
            mesh = UnstructuredMesh(mesh_file, num_ranks, LinearIndices((num_ranks,)))
            output_file = joinpath(dir, "output_$num_ranks.e")
            pp = PostProcessor(output_file, mesh, true; extra_nodal_names = ["u"])
            write_times(pp, 1, 0.)
            FEC.close(pp)
            @test isfile(joinpath(dir, first_file))
            @test size(UnstructuredMesh(output_file).nodal_coords, 2) == 81
        end
    end
end

@testset "PartitionedArraysExt" begin
    @testset "Output names" test_partitioned_output_names()
    test_partitioned_arrays_ext(identity)

    if "--test-mpi" in ARGS
        test_partitioned_arrays_ext(distribute_with_mpi)
    end
end
