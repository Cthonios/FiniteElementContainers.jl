function _laplace_mixed_helper_structured_mesh(elem_type)
    gold_file = Base.source_dir() * "/laplace.gold"
    ND = elem_type == "tet" ? 3 : 2
    mesh = StructuredMesh(elem_type, ntuple(_ -> 0., ND), ntuple(_ -> 1., ND), ntuple(_ -> 11, ND))
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Laplace()
    props = create_properties(physics)
    u = ScalarFunction(V, "u")
    return gold_file, mesh, physics, props, u
end

function test_laplace_mixed_with_structured_mesh(gold_file, output_file, mesh, physics, props, u)
    bc_func_laplace(_, _) = 0.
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
            # setup and update bcs
            dbcs = DirichletBC[
                DirichletBC("u", bc_func_laplace; sideset_name = "left"),
            ]

            nbcs = NeumannBC[
                NeumannBC("u", nbc_minus, "right"),
            ]

            # setup the parameters
            p = create_parameters(mesh, asm, physics, props; dirichlet_bcs=dbcs, neumann_bcs=nbcs)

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

            # u(x,y) = x  →  max = 1.0  (x=1),  min = 0.0  (x=0, Dirichlet)
            @test maximum(p.field.data) ≈ 1.0 atol=1e-6
            @test minimum(p.field.data) ≈ 0.0 atol=1e-6
        end
    end
end

@testset "Regression Test - laplace mixed" begin
    # structured mesh tests
    for elem_type in ("quad", "tri", "tet")
        gold_file, mesh, physics, props, u = _laplace_mixed_helper_structured_mesh(elem_type)
        mktempdir() do dir
            output_file = joinpath(dir, "laplace.e")
            test_laplace_mixed_with_structured_mesh(gold_file, output_file, mesh, physics, props, u)
        end
    end
end
