function _poisson_dirichlet_helper(mesh_file)
    # gold_file = "poisson/poisson.gold"
    gold_file = Base.source_dir() * "/poisson.gold"
    # mesh_file = "poisson/poisson.g"
    f(X, _) = 2. * π^2 * sin(π * X[1]) * sin(π * X[2])
    mesh = UnstructuredMesh(mesh_file)
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Poisson(f)
    props = create_properties(physics)
    u = ScalarFunction(V, "u")
    return gold_file, mesh, physics, props, u
end

function _poisson_dirichlet_helper_structured_mesh(elem_type)
    gold_file = Base.source_dir() * "/poisson.gold"
    # gold_file = "poisson/poisson.gold"
    # mesh_file = "poisson/poisson.g"
    f(X, _) = 2. * π^2 * sin(π * X[1]) * sin(π * X[2])
    mesh = StructuredMesh(elem_type, (0., 0.), (1., 1.), (11, 11))
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Poisson(f)
    props = create_properties(physics)
    u = ScalarFunction(V, "u")
    return gold_file, mesh, physics, props, u
end

function test_poisson_dirichlet_with_nodesets(gold_file, output_file, mesh, physics, props, u)
    bc_func(_, _) = 0.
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
                DirichletBC("u", bc_func; nodeset_name = "nset_1"),
                DirichletBC("u", bc_func; nodeset_name = "nset_2"),
                DirichletBC("u", bc_func; nodeset_name = "nset_3"),
                DirichletBC("u", bc_func; nodeset_name = "nset_4"),
            ]

            # setup the parameters
            p = create_parameters(mesh, asm, physics, props; dirichlet_bcs=dbcs)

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

            U = p.field

            pp = PostProcessor(mesh, output_file, u)
            write_times(pp, 1, 0.0)
            write_field(pp, 1, ("u",), U)
            close(pp)

            if !Sys.iswindows()
                @test exodiff(output_file, gold_file)
            end
        end
    end
end

function test_poisson_dirichlet_with_nodesets_gmsh(gold_file, output_file, mesh, physics, props, u)
    bc_func(_, _) = 0.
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
                DirichletBC("u", bc_func; nodeset_name = "boundary"),
            ]

            # setup the parameters
            p = create_parameters(mesh, asm, physics, props; dirichlet_bcs=dbcs)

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

            U = p.field

            pp = PostProcessor(mesh, output_file, u)
            write_times(pp, 1, 0.0)
            write_field(pp, 1, ("u",), U)
            close(pp)

            if !Sys.iswindows()
                # TODO make a gold file
                # @test exodiff(output_file, gold_file)
            end
        end
    end
end

function test_poisson_dirichlet_with_sidesets(gold_file, output_file, mesh, physics, props, u)
    bc_func(_, _) = 0.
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
                DirichletBC("u", bc_func; sideset_name = "sset_1"),
                DirichletBC("u", bc_func; sideset_name = "sset_2"),
                DirichletBC("u", bc_func; sideset_name = "sset_3"),
                DirichletBC("u", bc_func; sideset_name = "sset_4"),
            ]

            # setup the parameters
            p = create_parameters(mesh, asm, physics, props; dirichlet_bcs=dbcs)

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

            U = p.field

            pp = PostProcessor(mesh, output_file, u)
            write_times(pp, 1, 0.0)
            write_field(pp, 1, ("u",), U)
            close(pp)

            if !Sys.iswindows()
                @test exodiff(output_file, gold_file)
            end
        end
    end
end

function test_poisson_dirichlet_with_structured_mesh(gold_file, output_file, mesh, physics, props, u)
    bc_func(_, _) = 0.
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
                DirichletBC("u", bc_func; sideset_name = "bottom"),
                DirichletBC("u", bc_func; sideset_name = "right"),
                DirichletBC("u", bc_func; sideset_name = "top"),
                DirichletBC("u", bc_func; sideset_name = "left"),
            ]

            # setup the parameters
            p = create_parameters(mesh, asm, physics, props; dirichlet_bcs=dbcs)

            if dev != cpu
                p = p |> dev
                asm = asm |> dev 
            end

            # setup solver and integrator
            solver = nlsolver(lsolver(asm))
            integrator = QuasiStaticIntegrator(solver)
            evolve!(integrator, p)

            # TODO need some actual test here
            # if dev != cpu
            #     p = p |> cpu
            # end

            # U = p.field

            # pp = PostProcessor(mesh, output_file, u)
            # write_times(pp, 1, 0.0)
            # write_field(pp, 1, ("u",), U)
            # close(pp)

            # if !Sys.iswindows()
            #     # @test exodiff(output_file, gold_file)
            # end
        end
    end
end

@testset "Regression test - poisson dirichlet" begin
    gold_file, mesh, physics, props, u = _poisson_dirichlet_helper("poisson/poisson.g")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_dirichlet_with_nodesets(gold_file, output_file, mesh, physics, props, u)
    end

    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_dirichlet_with_sidesets(gold_file, output_file, mesh, physics, props, u)
    end

    # gmesh tests
    gold_file, mesh, physics, props, u = _poisson_dirichlet_helper("gmsh/square_meshed_with_tris.geo")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_dirichlet_with_nodesets_gmsh(gold_file, output_file, mesh, physics, props, u)
    end

    gold_file, mesh, physics, props, u = _poisson_dirichlet_helper("gmsh/square_meshed_with_tris.msh")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_dirichlet_with_nodesets_gmsh(gold_file, output_file, mesh, physics, props, u)
    end

    # multiblock tests
    gold_file, mesh, physics, props, u = _poisson_dirichlet_helper("mesh/multi_block_mesh_quad4_quad4.g")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_dirichlet_with_nodesets_gmsh(gold_file, output_file, mesh, physics, props, u)
    end

    gold_file, mesh, physics, props, u = _poisson_dirichlet_helper("mesh/multi_block_mesh_quad4_tri3.g")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_dirichlet_with_nodesets_gmsh(gold_file, output_file, mesh, physics, props, u)
    end

    # structured mesh tests
    gold_file, mesh, physics, props, u = _poisson_dirichlet_helper_structured_mesh("quad")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_dirichlet_with_structured_mesh(gold_file, output_file, mesh, physics, props, u)
    end

    gold_file, mesh, physics, props, u = _poisson_dirichlet_helper_structured_mesh("tri")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_dirichlet_with_structured_mesh(gold_file, output_file, mesh, physics, props, u)
    end
end
