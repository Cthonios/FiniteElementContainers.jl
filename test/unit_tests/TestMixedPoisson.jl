function _l2_meshes(n_x = 5, n_y = 4)
  return map(type -> StructuredMesh(type, (0., 0.), (2., 1.), (n_x, n_y)), ("quad", "tri"))
end

_num_l2_dofs(type, p) = type == "QUAD4" ? (p + 1)^2 : (p + 1) * (p + 2) ÷ 2

function test_l2_function_space()
  for mesh in _l2_meshes(), p in 0:2
    V = FunctionSpace(mesh, L2Field, Lagrange; p_degree = p)
    conns = mesh.element_conns["block_1"]
    nn = _num_l2_dofs(mesh.element_types["block_1"], p)
    @test connectivity(V, 1) == reshape(1:nn * size(conns, 2), nn, size(conns, 2))
    @test coordinate_connectivity(V, 1) == conns
    @test V.dof_signs === nothing
    dof = DofManager(ScalarFunction(V, "u"))
    @test length(dof) == nn * size(conns, 2)
    @test create_field(dof) isa L2Field
    dof = DofManager(VectorFunction(V, "u"))
    U = create_field(dof)
    @test FiniteElementContainers.block_size(U, 1) == (2, nn, size(conns, 2))
    @test length(U) == 2 * nn * size(conns, 2)
  end

  # the blocks are numbered one after the other
  mesh = UnstructuredMesh("mesh/multi_block_mesh_quad4_tri3.g")
  V = FunctionSpace(mesh, L2Field, Lagrange; p_degree = 1)
  n_1 = length(connectivity(V, 1))
  @test vec(connectivity(V, 2)) == n_1 .+ (1:length(connectivity(V, 2)))
  @test size(connectivity(V, 1), 1) + size(connectivity(V, 2), 1) == 7
  U = create_field(DofManager(ScalarFunction(V, "u")))
  @test FiniteElementContainers.block_offset(U, 2) == n_1 + 1
  @test length(U) == n_1 + length(connectivity(V, 2))

  if "--test-gmsh" in ARGS
    # only the vertices are used for the geometry
    mesh = UnstructuredMesh("gmsh/quad9.geo")
    V = FunctionSpace(mesh, L2Field, Lagrange; p_degree = 2)
    @test coordinate_connectivity(V, 1) == first(values(mesh.element_conns))[1:4, :]
    @test size(connectivity(V, 1), 1) == 9
    V_el = FunctionSpace(mesh, L2Field, Lagrange, (Quad{Lagrange, 2}(), Tri{Lagrange, 2}()); p_degree = 2)
    @test ReferenceFiniteElements.element(only(V_el.ref_fes)) === Quad{Lagrange, 2}()
    @test V_el.ref_fes[1].cell_interps.N == V.ref_fes[1].cell_interps.N
  end
end

# polynomials of degree p are in the space on affine elements
function test_l2_projection(mesh, p)
  b_x = p == 0 ? 0. : 0.7
  func(x) = 0.3 + b_x * x[1] - 1.1 * x[2]^p
  u = ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = p, q_degree = 2 * p + 2), "u")
  asm = SparseMatrixAssembler(u)
  physics = L2Projection(func)
  params = create_parameters(mesh, asm, physics, zeros(0))
  Uu = create_unknowns(asm)
  assemble_stiffness!(asm, stiffness, Uu, params)
  assemble_vector!(asm, residual, Uu, params)
  K = stiffness(asm)
  # no coupling between elements
  nn = _num_l2_dofs(mesh.element_types["block_1"], p)
  @test nnz(K) == nn^2 * size(mesh.element_conns["block_1"], 2)
  Uu .-= K \ residual(asm)
  assemble_scalar!(asm, energy, Uu, params)
  @test sum(asm.scalar_quadrature_storage.data) < 1e-20
end

function _mixed_poisson_solve(mesh, physics, props; kwargs...)
  fields = (
    ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "sigma"),
    ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0), "u")
  )
  asm = BlockSparseMatrixAssembler(fields)
  params = create_parameters(mesh, asm, physics, props; kwargs...)
  update_bc_values!(params, asm)
  Uu = create_unknowns(asm)
  assemble_stiffness!(asm, stiffness, Uu, params)
  assemble_vector!(asm, residual, Uu, params)
  assemble_vector_neumann_bc!(asm, Uu, params)
  K = stiffness(asm)
  @test K ≈ K'
  Uu .-= K \ residual(asm)
  # the problem is linear
  assemble_vector!(asm, residual, Uu, params)
  assemble_vector_neumann_bc!(asm, Uu, params)
  @test norm(residual(asm)) < 1e-11
  return asm, params, Uu
end

# for a linear u the flux is exact and u is its mean on each element
# _hdiv_sides are from TestHdiv.jl
function test_mixed_poisson_exact(mesh, essential; κ = 1.)
  natural = setdiff(_hdiv_side_names(mesh), essential)
  ND = _hdiv_dimension(mesh)
  ∇u = SVector{ND, Float64}((0.5, -0.7, 0.4)[1:ND])
  u_exact(x) = 0.3 + dot(∇u, x)
  σ_exact = -κ * ∇u
  σ_n(name) = _hdiv_sides[Symbol(name)][2] * σ_exact[_hdiv_sides[Symbol(name)][1]]
  asm, params, _ = _mixed_poisson_solve(
    mesh, MixedPoisson(_ -> 0.), SVector{1, Float64}(κ);
    dirichlet_bcs = DirichletBC[
      DirichletBC("sigma", (_, _) -> σ_n(n); sideset_name = n) for n in essential
    ],
    neumann_bcs = NeumannBC[NeumannBC("sigma", (x, _) -> SVector{1, Float64}(u_exact(x)), n) for n in natural]
  )
  U_σ, U_u = params.field
  V_σ = FiniteElementContainers.function_space(asm.dof[1])
  ics = InitialConditions(mesh, asm.dof[1], [InitialCondition("sigma", _ -> σ_exact; block_name = "block_1")])
  update_ic_values!(ics, mesh.nodal_coords)
  U = create_field(asm.dof[1])
  update_field_ics!(U, ics)
  @test U_σ.data ≈ U.data
  X = mesh.nodal_coords
  centroids = [u_exact(sum(X[:, n] for n in conn) / length(conn)) for conn in eachcol(mesh.element_conns["block_1"])]
  @test U_u.data ≈ centroids
  @test U_u isa L2Field
end

function test_mixed_poisson_convergence(type)
  u_exact(x) = sin(pi * x[1]) * sin(pi * x[2])
  σ_exact(x) = -pi * SVector{2, Float64}(cos(pi * x[1]) * sin(pi * x[2]), sin(pi * x[1]) * cos(pi * x[2]))
  errors = map((8, 16, 32)) do n
    mesh = StructuredMesh(type, (0., 0.), (1., 1.), (n, n))
    asm, _, Uu = _mixed_poisson_solve(mesh, MixedPoisson(x -> 2. * pi^2 * u_exact(x)), SVector{1, Float64}(1.))
    map((false, true)) do flux
      params = create_parameters(mesh, asm, MixedPoissonError(u_exact, σ_exact, flux), zeros(0))
      assemble_scalar!(asm, energy, Uu, params)
      sqrt(sum(asm.scalar_quadrature_storage.data))
    end
  end
  for k in 1:2, i in 1:2
    @test log2(errors[i][k] / errors[i + 1][k]) > 0.9
  end
end

function _l2_projection_on_backend(mesh, backend)
  # there are no rules of a higher degree for tets
  q_degree = _hdiv_dimension(mesh) == 3 ? 2 : 4
  u = ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 1, q_degree = q_degree), "u")
  asm = SparseMatrixAssembler(u; sparse_matrix_type = backend == cpu ? :csc : :csr)
  p = create_parameters(mesh, asm, L2Projection(x -> sin(x[1]) * x[2]), zeros(0))
  Uu = create_unknowns(asm)
  Uu .= sin.(eachindex(Uu))
  asm, p, Uu = backend(asm), backend(p), backend(Uu)
  assemble_vector!(asm, residual, Uu, p)
  assemble_stiffness!(asm, stiffness, Uu, p)
  return Array(residual(asm)), Matrix(SparseMatrixCSC(stiffness(asm |> cpu)))
end

# assembly and a solve with the BCs updated on the backend, with Krylov.jl on GPUs
function _mixed_poisson_on_backend(mesh, backend)
  fields = (
    ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "sigma"),
    ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0), "u")
  )
  asm = BlockSparseMatrixAssembler(fields; sparse_matrix_type = backend == cpu ? :csc : :csr)
  p = create_parameters(
    mesh, asm, MixedPoisson(x -> 1. + x[1] * x[2]), SVector{1, Float64}(1.5);
    dirichlet_bcs = DirichletBC[
      DirichletBC("sigma", (x, _) -> x[2]^2; sideset_name = n) for n in ("left", "top")
    ],
    neumann_bcs = NeumannBC[
      NeumannBC("sigma", (x, _) -> SVector{1, Float64}(cos(x[1])), n) for n in ("right", "bottom")
    ]
  )
  Uu = create_unknowns(asm)
  Uu .= sin.(eachindex(Uu))
  asm, p, Uu = backend(asm), backend(p), backend(Uu)
  update_bc_values!(p, asm)
  assemble_vector!(asm, residual, Uu, p)
  assemble_vector_neumann_bc!(asm, Uu, p)
  R = Array(residual(asm))
  assemble_stiffness!(asm, stiffness, Uu, p)
  K = Matrix(SparseMatrixCSC(stiffness(asm |> cpu)))

  linear_solver = backend == cpu ? DirectLinearSolver(asm) : IterativeLinearSolver(asm, :minres)
  integrator = QuasiStaticIntegrator(NewtonSolver(linear_solver))
  evolve!(integrator, p)
  return R, K, Array(integrator.solution), Array(p.field[1].data), Array(p.field[2].data)
end

function test_mixed_poisson_backend(mesh, dev)
  @test all(map((x, y) -> x ≈ y, _l2_projection_on_backend(mesh, dev), _l2_projection_on_backend(mesh, cpu)))
  ref = _mixed_poisson_on_backend(mesh, cpu)
  results = _mixed_poisson_on_backend(mesh, dev)
  @test results[1] ≈ ref[1]
  @test results[2] ≈ ref[2]
  for i in 3:5
    @test results[i] ≈ ref[i] rtol = 1e-6
  end
  @test results[5] isa Vector{Float64}
end

function test_l2_unsupported(mesh)
  dof = DofManager(ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0), "u"))
  zero_func(_, _) = SVector{1, Float64}(0.)
  @test_throws ArgumentError DirichletBCs(mesh, dof, [DirichletBC("u", (_, _) -> 0.; sideset_name = "left")])
  @test_throws ArgumentError InitialConditions(mesh, dof, [InitialCondition("u", _ -> 0.; block_name = "block_1")])
  @test_throws ArgumentError NeumannBCs(mesh, dof, NeumannBC[NeumannBC("u", zero_func, "left")])
  @test_throws ArgumentError PeriodicBCs(mesh, dof, [PeriodicBC("u", "y", (_, _) -> 0., "left", "right")])
  @test_throws ArgumentError RobinBCs(mesh, dof, RobinBC[RobinBC("u", (x, t, u) -> u, "left")])
  @test_throws ArgumentError Sources(mesh, dof, Source[Source("u", zero_func, "block_1")])
  @test_throws ArgumentError PointSourceBCs(mesh, dof, [PointSourceBC("u", (_, _) -> 0.; nodeset_name = "left")])
end

@testset "L2 and mixed Poisson" begin
  test_l2_function_space()
  for mesh in _l2_meshes()
    for p in 0:2
      test_l2_projection(mesh, p)
    end
    test_mixed_poisson_exact(mesh, ())
    test_mixed_poisson_exact(mesh, ("left", "top"); κ = 2.)
    test_l2_unsupported(mesh)
    for dev in backends
      dev == cpu || test_mixed_poisson_backend(mesh, dev)
    end
  end
  for mesh in _hdiv_meshes_3d()
    test_mixed_poisson_exact(mesh, ())
    test_mixed_poisson_exact(mesh, ("left", "top", "back"); κ = 2.)
    for dev in backends
      dev == cpu || test_mixed_poisson_backend(mesh, dev)
    end
  end
  test_mixed_poisson_convergence("quad")
  test_mixed_poisson_convergence("tri")
end
