# TODO adapt test to work on GPU
@testsnippet PoissonPBCHelper begin
    using Krylov
    using SparseArrays
    include("TestPoissonCommon.jl")
    mesh_file = Base.source_dir() * "/poisson.g"

    function test_poisson_pbcs()
        # mesh_file = Base.source_dir() * "/poisson.g"
    
        u_analytic(x) = cos(2π*x[1]) + 0.5*cos(4π*x[2]) + 0.25*sin(2π*x[1])*sin(4π*x[2])
    
        f(X, _) = begin
            x, y = X
            (2π)^2 * cos(2π * x) +
            0.5 * (4π)^2 * cos(4π * y) +
            0.25 * ((2π)^2 + (4π)^2) * sin(2π * x) * sin(4π * y)
        end
        zero_func(_, _) = 0.
    
        mesh = UnstructuredMesh(mesh_file)
        V = FunctionSpace(mesh, H1Field, Lagrange) 
        physics = Poisson(f)
        props = create_properties(physics)
        u = ScalarFunction(V, "u")
        dof = DofManager(u; use_condensed=true)
        asm = SparseMatrixAssembler(dof)
        p = create_parameters(mesh, asm, physics, props)
    
        pbcs = PeriodicBCs(mesh, dof, PeriodicBC[
            PeriodicBC("u", "x", zero_func, "sset_1", "sset_3")
            PeriodicBC("u", "y", zero_func, "sset_2", "sset_4")
        ])
    
        U = create_unknowns(dof)
        λ = FiniteElementContainers._create_constraint_field(dof, pbcs)
        sol = vcat(U, λ)
        assemble_stiffness!(asm, stiffness, U, p)
    
        K = stiffness(asm)
        C = FiniteElementContainers._constraint_matrix(dof, pbcs)
    
        nu = size(K, 1)
        nc = size(C, 1)
    
        A = vcat(
            hcat(K, C'),
            hcat(C, spzeros(nc, nc))
        )
    
        for n in 1:10
            U = sol[1:nu]
            λ = sol[nu+1:end]
            assemble_vector!(asm.residual_storage, asm.vector_pattern, asm.dof, residual, U, p)
            R_u = residual(asm) + C' * λ
            R_c = C * U
            R = vcat(R_u, R_c)
    
            # trying a singel newton step
            solver = MinresWorkspace(A, -R)
            Krylov.krylov_solve!(solver, A, -R)
            Δsol = Krylov.solution(solver)
            sol = sol + Δsol
    
            # @show norm(R) norm(Δsol)
            # @show norm(R_u) norm(R_c)
            # display(λ)
        end
    
        u_an = u_analytic.(eachcol(mesh.nodal_coords))
    
        for n in axes(mesh.nodal_coords, 2)
            @test isapprox(sol[n], u_an[n], atol=5e-2)
        end
    end
end

@testitem "Regression test - test_poisson_pbcs" setup=[PoissonPBCHelper] begin
    test_poisson_pbcs()
end

@testitem "Regression test - test_poisson_periodic" setup=[PoissonRegressionHelper] begin
    output_file = "poisson_periodic_test.e"
    f_pbc(X, _) = begin
        x, y = X
        (2π)^2 * cos(2π * x) +
        0.5 * (4π)^2 * cos(4π * y) +
        0.25 * ((2π)^2 + (4π)^2) * sin(2π * x) * sin(4π * y)
    end
    u_analytic(x) = cos(2π*x[1]) + 0.5*cos(4π*x[2]) + 0.25*sin(2π*x[1])*sin(4π*x[2])
    zero_func(_, _) = 0.0

    physics_pbcs = Poisson(f_pbc)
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
            p = create_parameters(mesh, asm, physics_pbcs, props; periodic_bcs = pbcs)
            solver = NewtonSolver(IterativeLinearSolver(asm, :cg))
            integrator = QuasiStaticIntegrator(solver)
            evolve!(integrator, p)
            U = p.field
            U_an = H1Field{Float64, Vector{Float64}, 1}(u_analytic.(eachcol(mesh.nodal_coords)))

            for n in axes(mesh.nodal_coords, 2)
                @test isapprox(U[n], U_an[n], atol=5e-4)
            end
        end
    end
end
