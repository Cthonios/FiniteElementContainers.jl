function _poisson_periodic_helper(mesh_file)
    # gold_file = "poisson/poisson.gold"
    gold_file = Base.source_dir() * "/poisson.gold"
    # mesh_file = "poisson/poisson.g"
    f(X, _) = begin
        x, y = X
        (2π)^2 * cos(2π * x) +
        0.5 * (4π)^2 * cos(4π * y) +
        0.25 * ((2π)^2 + (4π)^2) * sin(2π * x) * sin(4π * y)
    end
    mesh = UnstructuredMesh(mesh_file)
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Poisson(f)
    props = create_properties(physics)
    u = ScalarFunction(V, "u")
    return gold_file, mesh, physics, props, u
end

function test_poisson_periodic(gold_file, output_file, mesh, physics, props, u)
    u_analytic(x) = cos(2π*x[1]) + 0.5*cos(4π*x[2]) + 0.25*sin(2π*x[1])*sin(4π*x[2])
    zero_func(_, _) = 0.
    lsolver = x -> IterativeLinearSolver(x, :cg)
    nlsolver = NewtonSolver
    use_condenseds = [false, true]

    for dev in backends
        for use_inplace_methods in [false, true]
            asm = SparseMatrixAssembler(
                u;
                sparse_matrix_type = :csc,
                use_condensed = false,
                use_inplace_methods = use_inplace_methods
            )

            # setup bcs
            pbcs = PeriodicBC[
                PeriodicBC("u", "x", zero_func, "sset_1", "sset_3")
                PeriodicBC("u", "y", zero_func, "sset_4", "sset_2")
            ]
            p = create_parameters(mesh, asm, physics, props; periodic_bcs = pbcs)

            if dev != cpu
                p = p |> dev
                asm = asm |> dev 
            end
            solver = NewtonSolver(IterativeLinearSolver(asm, :cg))
            integrator = QuasiStaticIntegrator(solver)
            evolve!(integrator, p)

            if dev != cpu
                p = p |> cpu
            end
            U = p.field
            U_an = H1Field{Float64, Vector{Float64}, 1}(u_analytic.(eachcol(mesh.nodal_coords)))

            for n in axes(mesh.nodal_coords, 2)
                @test isapprox(U[n], U_an[n], atol=5e-4)
            end
        end
    end
end

@testset "Regression test - poisson periodic" begin
    gold_file, mesh, physics, props, u = _poisson_periodic_helper("mesh/square_quad_mesh.g")
    mktempdir() do dir
        output_file = joinpath(dir, "poisson.e")
        test_poisson_periodic(gold_file, output_file, mesh, physics, props, u)
    end
end
