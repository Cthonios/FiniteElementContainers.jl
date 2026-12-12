# RobinBC enforces -∇u ⋅ n = func(x, t, u), so for a known solution any
# func = h(u) - h(u_exact) - ∇u_exact ⋅ n with h increasing is satisfied by u_exact.

# -Δu = f with ∇u ⋅ n + α u = r, smooth solution which is not in the FE space
#   2D: u = exp(x) sin(π y),     f = (π² - 1) u
#   3D: u = exp(x + z) sin(π y), f = (π² - 2) u
function _poisson_robin_manufactured(::Val{ND}) where ND
    α = 2.0
    u_exact(x) = exp(sum(x) - x[2]) * sin(π * x[2])
    function ∇u_exact(x)
        ∂u∂y = π * exp(sum(x) - x[2]) * cos(π * x[2])
        return SVector{ND, Float64}(ntuple(d -> d == 2 ? ∂u∂y : u_exact(x), Val(ND)))
    end
    f(x, _) = (π^2 - (ND - 1)) * u_exact(x)
    h(u) = α * u
    return u_exact, ∇u_exact, f, h
end

# linear solution, exact at the nodes, with a nonlinear flux
function _poisson_robin_nonlinear_patch(::Val{ND}) where ND
    ∇u = SVector{ND, Float64}(ntuple(d -> 0.1 + 0.2 * d, Val(ND)))
    u_exact(x) = 0.2 + dot(∇u, x)
    ∇u_exact(_) = ∇u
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
    ssets_2d = zip(("top", "left", "bottom", "right"), normals)
    ssets_3d = zip(
        ("top", "left", "bottom", "right", "front", "back"),
        (map(n -> SVector(n..., 0.), normals)..., SVector(0., 0., 1.), SVector(0., 0., -1.))
    )

    exo_mesh = UnstructuredMesh("mesh/square_quad_mesh.g")
    @test _poisson_robin_error(
        dev, exo_mesh, exo_ssets, _poisson_robin_manufactured(Val(2)), lsolver; kwargs...
    ).max < 5e-4

    for (elem_type, ND, ssets, counts) in (
        ("quad", 2, ssets_2d, (11, 21, 41)),
        ("tri", 2, ssets_2d, (11, 21, 41)),
        ("tet", 3, ssets_3d, (5, 9, 17))
    )
        unit_mesh(n) = StructuredMesh(
            elem_type, ntuple(_ -> 0., ND), ntuple(_ -> 1., ND), ntuple(_ -> n, ND)
        )
        errors = map(counts) do n
            _poisson_robin_error(
                dev, unit_mesh(n), ssets, _poisson_robin_manufactured(Val(ND)), lsolver; kwargs...
            ).rms
        end
        @test log2(errors[1] / errors[2]) > 1.8
        @test log2(errors[2] / errors[3]) > 1.8

        @test _poisson_robin_error(
            dev, unit_mesh(counts[1]), ssets, _poisson_robin_nonlinear_patch(Val(ND)), lsolver; kwargs...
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
