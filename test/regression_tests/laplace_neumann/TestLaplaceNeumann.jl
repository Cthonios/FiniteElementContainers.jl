function _laplace_neumann_helper(mesh_file)
    mesh = UnstructuredMesh(mesh_file)
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Laplace()
    props = create_properties(physics)
    u = ScalarFunction(V, "u")
    return mesh, physics, props, u
end

# u = sin(πx) sin(πy) satisfies -Δu = 2π² u with u = 0 on the top (sset_1) and
# left (sset_2). NeumannBC prescribes -∇u ⋅ n on the bottom (sset_3) and right (sset_4)
function test_laplace_neumann(mesh, physics, props, u)
    bc_func(_, _) = 0.
    u_exact(X) = sin(π * X[1]) * sin(π * X[2])
    bc_func_bottom(X, _) = SVector{1, Float64}(π * sin(π * X[1]))
    bc_func_right(X, _) = SVector{1, Float64}(π * sin(π * X[2]))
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
                NeumannBC("u", bc_func_bottom, "sset_3"),
                NeumannBC("u", bc_func_right, "sset_4")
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

            X = mesh.nodal_coords
            errors = map(n -> p.field[1, n] - u_exact(view(X, :, n)), axes(X, 2))
            @test maximum(abs, errors) < 2e-4
        end
    end
end

@testset "Regression Test - laplace neumann" begin
    mesh, physics, props, u = _laplace_neumann_helper("mesh/square_quad_mesh.g")
    test_laplace_neumann(mesh, physics, props, u)
end
