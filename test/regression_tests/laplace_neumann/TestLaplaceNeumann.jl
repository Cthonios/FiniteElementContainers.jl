function _laplace_neumann_helper(mesh_file)
    gold_file = Base.source_dir() * "/laplace.gold"
    mesh = UnstructuredMesh(mesh_file)
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Laplace()
    props = create_properties(physics)
    u = ScalarFunction(V, "u")
    return gold_file, mesh, physics, props, u
end

function test_laplace_neumann(gold_file, output_file, mesh, physics, props, u)
    bc_func(_, _) = 0.
    bc_func_neumann(_, _) = SVector{1, Float64}(1.)
    f_lapace(X, _) = SVector{1, Float64}(2. * π^2 * sin(π * X[1]) * sin(π * X[2]))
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
                DirichletBC("u", bc_func; sideset_name = "sset_2")
            ]

            nbcs = NeumannBC[
                NeumannBC("u", bc_func_neumann, "sset_3"),
                NeumannBC("u", bc_func_neumann, "sset_4")
            ]

            sources = Source[
                Source("u", f_lapace, "block_1")
            ]

            # direct solver test
            # setup the parameters
            p = create_parameters(
                mesh, asm, physics, props; 
                dirichlet_bcs=dbcs,
                neumann_bcs=nbcs,
                sources=sources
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

            # TODO make a neumann gold file
            # U = p.field

            # pp = PostProcessor(mesh, output_file, u)
            # write_times(pp, 1, 0.0)
            # write_field(pp, 1, ("u",), U)
            # close(pp)

            # if !Sys.iswindows()
            #   @test exodiff(output_file, gold_file)
            # end
            # rm(output_file; force=true)
            #   display(solver.timer)
        end
    end
end

@testset "Regression Test - laplace neumann" begin
    gold_file, mesh, physics, props, u = _laplace_neumann_helper("mesh/square_quad_mesh.g")
    mktempdir() do dir
        output_file = joinpath(dir, "laplace.e")
        test_laplace_neumann(gold_file, output_file, mesh, physics, props, u)
    end
end
