# RobinBC enforces -∇u ⋅ n = func(x, t, u), so for a known solution any
# func = h(u) - h(u_exact) - ∇u_exact ⋅ n with h increasing is satisfied by u_exact.

# -Δu = f with ∇u ⋅ n + α u = r, smooth solution which is not in the FE space
#   u(x, y) = exp(x) sin(π y)
#   f(x, y) = (π² - 1) exp(x) sin(π y)
function _poisson_robin_manufactured()
    α = 2.0
    u_exact(x) = exp(x[1]) * sin(π * x[2])
    ∇u_exact(x) = SVector(exp(x[1]) * sin(π * x[2]), π * exp(x[1]) * cos(π * x[2]))
    f(x, _) = (π^2 - 1.0) * exp(x[1]) * sin(π * x[2])
    h(u) = α * u
    return u_exact, ∇u_exact, f, h
end

# linear solution, exact at the nodes, with a nonlinear flux
function _poisson_robin_nonlinear_patch()
    u_exact(x) = 0.2 + 0.3 * x[1] + 0.5 * x[2]
    ∇u_exact(_) = SVector(0.3, 0.5)
    f(_, _) = 0.0
    h(u) = u + u^3
    return u_exact, ∇u_exact, f, h
end

function _poisson_robin_bc(var, sset, n, u_exact, ∇u_exact, h)
    func(x, t, u) = SVector(h(u[1]) - h(u_exact(x)) - dot(∇u_exact(x), n))
    return RobinBC(var, func, sset)
end

function _poisson_robin_error(
    dev, mesh, ssets, problem, lsolver;
    use_condensed = false, use_inplace_methods = false
)
    u_exact, ∇u_exact, f, h = problem
    physics = Poisson(f)
    props = create_properties(physics)
    V = FunctionSpace(mesh, H1Field, Lagrange)
    u = ScalarFunction(V, "u")
    asm = SparseMatrixAssembler(
        u;
        sparse_matrix_type = :csc,
        use_condensed = use_condensed,
        use_inplace_methods = use_inplace_methods
    )
    rbcs = RobinBC[
        _poisson_robin_bc("u", sset, n, u_exact, ∇u_exact, h) for (sset, n) in ssets
    ]
    p = create_parameters(mesh, asm, physics, props; robin_bcs = rbcs)

    if dev != cpu
        p = p |> dev
        asm = asm |> dev
    end

    integrator = QuasiStaticIntegrator(NewtonSolver(lsolver(asm)))
    evolve!(integrator, p)

    if dev != cpu
        p = p |> cpu
    end

    X = mesh.nodal_coords
    errors = map(n -> p.field[1, n] - u_exact(view(X, :, n)), axes(X, 2))
    return (rms = norm(errors) / sqrt(length(errors)), max = norm(errors, Inf))
end

function test_poisson_robin(dev, lsolver; kwargs...)
    normals = (SVector(0., 1.), SVector(-1., 0.), SVector(0., -1.), SVector(1., 0.))
    exo_ssets = zip(("sset_1", "sset_2", "sset_3", "sset_4"), normals)
    ssets = zip(("top", "left", "bottom", "right"), normals)

    exo_mesh = UnstructuredMesh("mesh/square_quad_mesh.g")
    @test _poisson_robin_error(
        dev, exo_mesh, exo_ssets, _poisson_robin_manufactured(), lsolver; kwargs...
    ).max < 5e-4

    for elem_type in ("quad", "tri")
        errors = map((11, 21, 41)) do n
            mesh = StructuredMesh(elem_type, (0., 0.), (1., 1.), (n, n))
            _poisson_robin_error(
                dev, mesh, ssets, _poisson_robin_manufactured(), lsolver; kwargs...
            ).rms
        end
        @test log2(errors[1] / errors[2]) > 1.8
        @test log2(errors[2] / errors[3]) > 1.8

        mesh = StructuredMesh(elem_type, (0., 0.), (1., 1.), (11, 11))
        @test _poisson_robin_error(
            dev, mesh, ssets, _poisson_robin_nonlinear_patch(), lsolver; kwargs...
        ).max < 1e-8
    end
end

@testset "Regression test - poisson robin" begin
    cg = x -> IterativeLinearSolver(x, :cg)
    for dev in backends
        for use_condensed in (false, true), use_inplace_methods in (false, true)
            test_poisson_robin(dev, cg; use_condensed, use_inplace_methods)
            # direct solver is not supported on GPUs
            if dev == cpu
                test_poisson_robin(dev, DirectLinearSolver; use_condensed, use_inplace_methods)
            end
        end
    end
end
