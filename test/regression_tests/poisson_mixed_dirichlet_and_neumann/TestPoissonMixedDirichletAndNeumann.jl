function _poisson_mixed_helper(mesh_file)
    gold_file = Base.source_dir() * "/poisson.gold"
    f(X, _) = 2. * π^2 * sin(π * X[1]) * sin(π * X[2])
    mesh = UnstructuredMesh(mesh_file)
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Poisson(f)
    props = create_properties(physics)
    u = ScalarFunction(V, "u")
    return gold_file, mesh, physics, props, u
end

function _poisson_mixed_helper_structured_mesh(elem_type)
    gold_file = Base.source_dir() * "/poisson.gold"
    f(_, _) = 0.0
    mesh = StructuredMesh(elem_type, (0., 0.), (1., 1.), (11, 11))
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Poisson(f)
    props = create_properties(physics)
    u = ScalarFunction(V, "u")
    return gold_file, mesh, physics, props, u
end

function test_poisson_mixed_with_gmsh(gold_file, output_file, mesh, physics, props, u)
    bc_func(_, _) = 0.
    bc_func_neumann(_, _) = SVector{1, Float64}(1.)
    lsolver = x -> IterativeLinearSolver(x, :cg)
    nlsolver = NewtonSolver
    use_condenseds = [false, true]

    for dev in backends
        for use_condensed in use_condenseds
            asm = SparseMatrixAssembler(
                u; 
                sparse_matrix_type = :csc,
                use_condensed = use_condensed,
                use_inplace_methods = false
            )
            # setup and update bcs
            dbcs = DirichletBC[
                DirichletBC("u", bc_func; sideset_name = "top"),
                DirichletBC("u", bc_func; sideset_name = "left")
            ]

            nbcs = NeumannBC[
                NeumannBC("u", bc_func_neumann, "bottom"),
                NeumannBC("u", bc_func_neumann, "right")
            ]

            # direct solver test
            # setup the parameters
            p = create_parameters(
                mesh, asm, physics, props; 
                dirichlet_bcs=dbcs,
                neumann_bcs=nbcs
            )

            if dev != cpu
                p = p |> dev
                asm = asm |> dev 
            end

            # setup solver and integrator
            solver = nlsolver(lsolver(asm))
            integrator = QuasiStaticIntegrator(solver)
            evolve!(integrator, p)

            if dev != cpu
                p = p |> cpu
            end

            pp = PostProcessor(mesh, output_file, u)
            write_times(pp, 1, 0.0)
            write_field(pp, 1, ("u",), p.field)
            close(pp)
        end
    end
end

function test_poisson_mixed_with_structured_mesh(gold_file, output_file, mesh, physics, props, u)
    bc_func   = (_, _) -> 0.0
    nbc_minus = (_, _) -> SVector{1, Float64}(-1.)
    lsolver = x -> IterativeLinearSolver(x, :cg)
    nlsolver = NewtonSolver
    use_condenseds = [false, true]
    for dev in backends
        for use_condensed in use_condenseds
        asm = SparseMatrixAssembler(
            u; 
            sparse_matrix_type = :csc,
            use_condensed = use_condensed,
            use_inplace_methods = false
        )

        dbcs = DirichletBC[
            DirichletBC("u", bc_func; sideset_name = "left"),
        ]

        nbcs = NeumannBC[
            NeumannBC("u", nbc_minus, "right"),
        ]

        p = create_parameters(
            mesh, asm, physics, props;
            dirichlet_bcs=dbcs,
            neumann_bcs=nbcs
        )

        if dev != cpu
            p = p |> dev
            asm = asm |> dev
        end

        solver = nlsolver(lsolver(asm))
        integrator = QuasiStaticIntegrator(solver)
        evolve!(integrator, p)

        if dev != cpu
            p = p |> cpu
        end

        # u(x,y) = x  →  max = 1.0  (x=1),  min = 0.0  (x=0, Dirichlet)
        @test maximum(p.field.data) ≈ 1.0 atol=1e-6
        @test minimum(p.field.data) ≈ 0.0 atol=1e-6
        end
    end
end

@testset "Regression test - poisson mixed dirichlet and neumann" begin
    # gmsh tests
    gold_file, mesh, physics, props, u = _poisson_mixed_helper("gmsh/square_meshed_with_tris.msh")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_mixed_with_gmsh(gold_file, output_file, mesh, physics, props, u)
    end

    # structured mesh tests
    gold_file, mesh, physics, props, u = _poisson_mixed_helper_structured_mesh("quad")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_mixed_with_structured_mesh(gold_file, output_file, mesh, physics, props, u)
    end

    gold_file, mesh, physics, props, u = _poisson_mixed_helper_structured_mesh("tri")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_mixed_with_structured_mesh(gold_file, output_file, mesh, physics, props, u)
    end
end
