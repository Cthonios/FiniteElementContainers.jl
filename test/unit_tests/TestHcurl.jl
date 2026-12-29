# fields of the form a + b (-x_2, x_1) are in the lowest order Nedelec space on
# triangles and rectangles, here ∇ × u = 1 and ∇ × (∇ × u) = 0
_hcurl_linear(x) = SVector{2, Float64}(0.3 - 0.5 * x[2], -0.7 + 0.5 * x[1])
# counterclockwise
const _hcurl_tangents = (
  left = SVector{2, Float64}(0., -1.), right = SVector{2, Float64}(0., 1.),
  bottom = SVector{2, Float64}(1., 0.), top = SVector{2, Float64}(-1., 0.)
)

function _hcurl_meshes(n_x = 5, n_y = 4)
  return map(type -> StructuredMesh(type, (0., 0.), (2., 1.), (n_x, n_y)), ("quad", "tri"))
end

# the BC functions capture only isbits values, so they also run on GPUs
function _hcurl_tangential_bcs(func, names)
  tangential_bc(tangent) = (x, _) -> dot(func(x), tangent)
  return DirichletBC[
    DirichletBC("u", tangential_bc(_hcurl_tangents[Symbol(n)]); sideset_name = n) for n in names
  ]
end

_hcurl_function(mesh) = ScalarFunction(FunctionSpace(mesh, HcurlField, NedelecFirstKind), "u")

function _hcurl_interpolate(mesh, dof, func; dev = cpu)
  U = create_field(dof) |> dev
  ics = InitialConditions(
    mesh, dof, [InitialCondition("u", func; block_name = name) for name in block_names(mesh)]
  ) |> dev
  update_ic_values!(ics, mesh.nodal_coords |> dev)
  update_field_ics!(U, ics)
  return U
end

function _hcurl_solve(mesh, physics; inplace = false, kwargs...)
  asm = SparseMatrixAssembler(_hcurl_function(mesh); use_inplace_methods = inplace)
  p = create_parameters(mesh, asm, physics, create_properties(physics); kwargs...)
  update_bc_values!(p, asm)
  Uu = create_unknowns(asm)
  assemble_stiffness!(asm, inplace ? stiffness! : stiffness, Uu, p)
  assemble_vector!(asm, inplace ? residual! : residual, Uu, p)
  assemble_vector_neumann_bc!(asm, Uu, p)
  K = stiffness(asm)
  @test K ≈ K'
  Uu .-= K \ residual(asm)
  # the problem is linear
  assemble_vector!(asm, inplace ? residual! : residual, Uu, p)
  assemble_vector_neumann_bc!(asm, Uu, p)
  @test norm(residual(asm)) < 1e-12
  return asm, p, Uu
end

function test_hcurl_function_space()
  for mesh in _hcurl_meshes()
    edges = FiniteElementContainers.MeshTopology(mesh).edges
    V = FunctionSpace(mesh, HcurlField, NedelecFirstKind)
    @test connectivity(V, 1) == edges.elem_to_entities[1]
    @test connectivity(V.dof_signs, 1) == edges.orientations[1]
    @test coordinate_connectivity(V, 1) == mesh.element_conns["block_1"]
    @test create_field(DofManager(ScalarFunction(V, "u"))) isa HcurlField
    @test_throws ArgumentError FunctionSpace(mesh, HcurlField, Lagrange)
    @test_throws ArgumentError FunctionSpace(mesh, HcurlField, RaviartThomas)
    # Hdiv fields need Raviart-Thomas elements
    u = ScalarFunction(FunctionSpace(mesh, HdivField, NedelecFirstKind), "u")
    @test_throws ArgumentError SparseMatrixAssembler(u)
  end

  if "--test-gmsh" in ARGS
    # only the vertices are used for the geometry
    mesh = UnstructuredMesh("gmsh/quad9.geo")
    V = FunctionSpace(mesh, HcurlField, NedelecFirstKind)
    @test coordinate_connectivity(V, 1) == first(values(mesh.element_conns))[1:4, :]
  end
end

# the dofs of a gradient are the differences between the ends of the edges
function test_hcurl_gradient(mesh)
  dof = DofManager(_hcurl_function(mesh))
  U = _hcurl_interpolate(mesh, dof, x -> SVector{2, Float64}(2. * x[1] * x[2], x[1]^2 + 1.))
  X = mesh.nodal_coords
  ϕ(n) = X[1, n]^2 * X[2, n] + X[2, n]
  vertices = FiniteElementContainers.MeshTopology(mesh).edges.vertices
  @test U.data ≈ [ϕ(b) - ϕ(a) for (a, b) in vertices]
end

function test_hcurl_exact_solution(mesh, dirichlet, natural; inplace)
  minus_curl(_, _) = SVector{1, Float64}(-1.)
  asm, p, Uu = _hcurl_solve(
    mesh, CurlCurl(_hcurl_linear);
    inplace = inplace,
    dirichlet_bcs = _hcurl_tangential_bcs(_hcurl_linear, dirichlet),
    neumann_bcs = NeumannBC[NeumannBC("u", minus_curl, n) for n in natural]
  )
  @test p.field.data ≈ _hcurl_interpolate(mesh, asm.dof, _hcurl_linear).data
  assemble_scalar!(asm, energy, Uu, p)
  @test sum(asm.scalar_quadrature_storage.data) < 1e-24
end

# the only side set is the whole boundary
function test_hcurl_unstructured(mesh)
  minus_curl(_, _) = SVector{1, Float64}(-1.)
  asm, p, _ = _hcurl_solve(
    mesh, CurlCurl(_hcurl_linear); neumann_bcs = NeumannBC[NeumannBC("u", minus_curl, "boundary")]
  )
  @test p.field.data ≈ _hcurl_interpolate(mesh, asm.dof, _hcurl_linear).data

  # discrete Stokes' theorem
  asm, p, _ = _hcurl_solve(
    mesh, CurlCurl(_hcurl_linear);
    dirichlet_bcs = DirichletBC[DirichletBC("u", (_, t) -> 2. + t; sideset_name = "boundary")]
  )
  bc = p.dirichlet_bcs.bc_cache
  perimeter = 4.
  @test dot(bc.signs, bc.vals) ≈ 2. * perimeter
  @test dot(bc.signs, bc.vals_dot) ≈ perimeter
  V = FiniteElementContainers.function_space(asm)
  circulation = sum(1:FiniteElementContainers.num_blocks(V)) do b
    sum(connectivity(V.dof_signs, b) .* p.field.data[connectivity(V, b)])
  end
  @test circulation ≈ 2. * perimeter
end

function test_hcurl_convergence(type)
  exact(x) = SVector{2, Float64}(sin(pi * x[1]) * cos(pi * x[2]), -cos(pi * x[1]) * sin(pi * x[2]))
  rhs(x) = (1. + 2. * pi^2) * exact(x)
  errors = map((9, 17, 33)) do n
    mesh = StructuredMesh(type, (0., 0.), (1., 1.), (n, n))
    bcs = _hcurl_tangential_bcs(exact, ("left", "right", "bottom", "top"))
    asm, _, Uu = _hcurl_solve(mesh, CurlCurl(rhs); dirichlet_bcs = bcs)
    p_exact = create_parameters(mesh, asm, CurlCurl(exact), zeros(0); dirichlet_bcs = bcs)
    update_bc_values!(p_exact, asm)
    assemble_scalar!(asm, energy, Uu, p_exact)
    return sqrt(sum(asm.scalar_quadrature_storage.data))
  end
  @test all(i -> log2(errors[i] / errors[i + 1]) > 0.9, 1:2)
end

function test_hcurl_assembly_paths(mesh)
  dbcs = _hcurl_tangential_bcs(_hcurl_linear, ("left", "top"))
  u = _hcurl_function(mesh)
  asms = (
    SparseMatrixAssembler(u), SparseMatrixAssembler(u; use_inplace_methods = true),
    SparseMatrixAssembler(u; sparse_matrix_type = :csr)
  )
  results = map(asms) do asm
    inplace = FiniteElementContainers._use_inplace_methods(asm)
    p = create_parameters(mesh, asm, CurlCurl(_hcurl_linear), zeros(0); dirichlet_bcs = dbcs)
    update_bc_values!(p, asm)
    Uu, Vu = create_unknowns(asm), create_unknowns(asm)
    Uu .= sin.(eachindex(Uu))
    Vu .= cos.(eachindex(Vu))
    assemble_stiffness!(asm, inplace ? stiffness! : stiffness, Uu, p)
    K = copy(stiffness(asm))
    assemble_vector!(asm, inplace ? residual! : residual, Uu, p)
    R = copy(residual(asm))
    assemble_matrix_action!(asm, inplace ? stiffness_action! : stiffness, Uu, Vu, p)
    @test hvp(asm, Vu) ≈ K * Vu
    if !inplace
      assemble_matrix_free_action!(asm, stiffness_action, Uu, Vu, p)
      @test hvp(asm, Vu) ≈ K * Vu
      assemble_mass!(asm, mass, Uu, p)
      @test isposdef(Symmetric(Matrix(mass(asm))))
    end
    # the residual is consistent with the stiffness
    assemble_vector!(asm, inplace ? residual! : residual, Uu + Vu, p)
    @test residual(asm) - R ≈ K * Vu
    return Matrix(K), R
  end
  @test all(r -> r[1] ≈ results[1][1] && r[2] ≈ results[1][2], results)
end

# residual and stiffness with the BCs and ICs updated on the backend
function _hcurl_on_backend(mesh, backend, inplace)
  asm = SparseMatrixAssembler(
    _hcurl_function(mesh); use_inplace_methods = inplace, sparse_matrix_type = backend == cpu ? :csc : :csr
  )
  U = Array(_hcurl_interpolate(mesh, asm.dof, _hcurl_linear; dev = backend).data)
  p = create_parameters(
    mesh, asm, CurlCurl(_hcurl_linear), zeros(0);
    dirichlet_bcs = _hcurl_tangential_bcs(_hcurl_linear, ("left", "top")),
    neumann_bcs = NeumannBC[NeumannBC("u", (x, _) -> SVector{1, Float64}(x[2] - 1.), "right")]
  )
  Uu = create_unknowns(asm)
  Uu .= sin.(eachindex(Uu))
  asm, p, Uu = backend(asm), backend(p), backend(Uu)
  update_bc_values!(p, asm)
  assemble_vector!(asm, inplace ? residual! : residual, Uu, p)
  assemble_vector_neumann_bc!(asm, Uu, p)
  R = Array(residual(asm))
  assemble_stiffness!(asm, inplace ? stiffness! : stiffness, Uu, p)
  K = Matrix(SparseMatrixCSC(stiffness(asm |> cpu)))
  return U, R, K, Array(p.dirichlet_bcs.bc_cache.vals)
end

function test_hcurl_backend(mesh, dev)
  for inplace in (false, true)
    ref = _hcurl_on_backend(mesh, cpu, inplace)
    results = _hcurl_on_backend(mesh, dev, inplace)
    @test all(map((x, y) -> x ≈ y, results, ref))
  end
end

function test_hcurl_unsupported(mesh)
  dof = DofManager(_hcurl_function(mesh))
  zero_func(_, _) = SVector{1, Float64}(0.)
  @test_throws ArgumentError DirichletBCs(mesh, dof, [DirichletBC("u", (_, _) -> 0.; nodeset_name = "left")])
  @test_throws ArgumentError InitialConditions(mesh, dof, [InitialCondition("u", _hcurl_linear; nodeset_name = "left")])
  @test_throws ArgumentError PeriodicBCs(mesh, dof, PeriodicBC[PeriodicBC("u", "y", zero_func, "left", "right")])
  @test_throws ArgumentError RobinBCs(mesh, dof, RobinBC[RobinBC("u", (x, t, u) -> u, "left")])
  @test_throws ArgumentError Sources(mesh, dof, Source[Source("u", zero_func, "block_1")])
  @test_throws ArgumentError PointSourceBCs(mesh, dof, [PointSourceBC("u", (_, _) -> 0.; nodeset_name = "left")])
end

@testset "Hcurl" begin
  test_hcurl_function_space()
  for mesh in _hcurl_meshes()
    test_hcurl_gradient(mesh)
    for inplace in (false, true)
      test_hcurl_exact_solution(mesh, ("left", "right", "bottom", "top"), (); inplace)
      test_hcurl_exact_solution(mesh, ("left", "top"), ("right", "bottom"); inplace)
      test_hcurl_exact_solution(mesh, (), ("left", "right", "bottom", "top"); inplace)
    end
    test_hcurl_assembly_paths(mesh)
    test_hcurl_unsupported(mesh)
    for dev in backends
      dev == cpu || test_hcurl_backend(mesh, dev)
    end
  end
  if "--test-gmsh" in ARGS
    test_hcurl_unstructured(UnstructuredMesh("gmsh/square_meshed_with_tris.msh"))
  end
  test_hcurl_convergence("quad")
  test_hcurl_convergence("tri")
end
