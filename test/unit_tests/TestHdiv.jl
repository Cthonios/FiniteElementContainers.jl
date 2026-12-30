# fields of the form a + b x are in the lowest order Raviart-Thomas space on
# simplices, rectangles and boxes, here ∇ ⋅ u = ND / 2 and ∇(∇ ⋅ u) = 0
_hdiv_linear(x::SVector{2}) = SVector{2, Float64}(0.3 + 0.5 * x[1], -0.7 + 0.5 * x[2])
_hdiv_linear(x::SVector{3}) = SVector{3, Float64}(0.3 + 0.5 * x[1], -0.7 + 0.5 * x[2], 0.2 + 0.5 * x[3])
_hdiv_dimension(mesh) = size(mesh.nodal_coords, 1)
_hdiv_minus_div(mesh) = SVector{1, Float64}(-0.5 * _hdiv_dimension(mesh))

# outward normals of the side sets of a StructuredMesh
const _hdiv_sides = (left = (1, -1.), right = (1, 1.), bottom = (2, -1.), top = (2, 1.), back = (3, -1.), front = (3, 1.))
_hdiv_side_names(mesh) = string.(keys(_hdiv_sides))[1:2 * _hdiv_dimension(mesh)]

# the BC functions capture only isbits values, so they also run on GPUs
function _hdiv_normal_bcs(func, names)
  normal_bc((d, sign)) = (x, _) -> sign * func(x)[d]
  return DirichletBC[DirichletBC("u", normal_bc(_hdiv_sides[Symbol(n)]); sideset_name = n) for n in names]
end

function _hdiv_meshes(n_x = 5, n_y = 4)
  return map(type -> StructuredMesh(type, (0., 0.), (2., 1.), (n_x, n_y)), ("quad", "tri"))
end

function _hdiv_meshes_3d(counts = (3, 4, 3))
  return map(type -> StructuredMesh(type, (0., 0., 0.), (2., 1., 1.5), counts), ("hex", "tet"))
end

function _hdiv_interpolate(mesh, dof, func)
  U = create_field(dof)
  ics = InitialConditions(
    mesh, dof, [InitialCondition("u", func; block_name = name) for name in block_names(mesh)]
  )
  update_ic_values!(ics, mesh.nodal_coords)
  update_field_ics!(U, ics)
  return U
end

function _hdiv_solve(mesh, physics; inplace = false, kwargs...)
  u = ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "u")
  asm = SparseMatrixAssembler(u; use_inplace_methods = inplace)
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

function test_hdiv_function_space()
  for mesh in _hdiv_meshes()
    facets = FiniteElementContainers.MeshTopology(mesh).facets
    V = FunctionSpace(mesh, HdivField, RaviartThomas)
    @test connectivity(V, 1) == facets.elem_to_entities[1]
    @test connectivity(V.dof_signs, 1) == facets.orientations[1]
    @test coordinate_connectivity(V, 1) == mesh.element_conns["block_1"]
    V = FunctionSpace(mesh, H1Field, Lagrange)
    @test connectivity(V) === coordinate_connectivity(V)
    @test V.dof_signs === nothing
  end

  if "--test-gmsh" in ARGS
    # only the vertices are used for the geometry
    mesh = UnstructuredMesh("gmsh/quad9.geo")
    V = FunctionSpace(mesh, HdivField, RaviartThomas)
    @test coordinate_connectivity(V, 1) == first(values(mesh.element_conns))[1:4, :]

    mesh = UnstructuredMesh("gmsh/cube_tet10.geo")
    V = FunctionSpace(mesh, HdivField, RaviartThomas)
    @test coordinate_connectivity(V, 1) == first(values(mesh.element_conns))[1:4, :]
    V_el = FunctionSpace(mesh, HdivField, RaviartThomas, (Hex{RaviartThomas, 0}(), Tet{RaviartThomas, 0}()))
    @test typeof(V_el.ref_fes) == typeof(V.ref_fes)
    @test_throws ArgumentError FunctionSpace(mesh, HdivField, RaviartThomas, supported_elements(Val(3)))
  end
end

# the fluxes through the sides of each element add up to the integral of the divergence,
# also with the warped faces of distorted hexes
function test_hdiv_element_fluxes(mesh)
  mesh = deepcopy(mesh)
  X = mesh.nodal_coords
  for n in axes(X, 2)
    X[:, n] .+= 0.05 .* sin.((1:size(X, 1)) .+ 3. * n)
  end
  dof = DofManager(ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "u"))
  V = FiniteElementContainers.function_space(dof)
  U = _hdiv_interpolate(mesh, dof, _hdiv_linear)
  ref_fe = FiniteElementContainers.block_reference_element(V, 1)
  outflow = vec(sum(connectivity(V.dof_signs, 1) .* U.data[connectivity(V, 1)]; dims = 1))
  volumes = map(eachcol(coordinate_connectivity(V, 1))) do conn
    X_el = SVector{length(conn) * size(X, 1), Float64}(vec(X[:, conn]))
    sum(q -> map_interpolants(ref_fe, X_el, q).JxW, 1:num_cell_quadrature_points(ref_fe))
  end
  @test all(>(0.), volumes)
  @test outflow ≈ -only(_hdiv_minus_div(mesh)) * volumes
end

function test_hdiv_exact_solution(mesh, dirichlet; inplace)
  natural = setdiff(_hdiv_side_names(mesh), dirichlet)
  minus_div = _hdiv_minus_div(mesh)
  asm, p, Uu = _hdiv_solve(
    mesh, GradDiv(_hdiv_linear);
    inplace = inplace,
    dirichlet_bcs = _hdiv_normal_bcs(_hdiv_linear, dirichlet),
    neumann_bcs = NeumannBC[NeumannBC("u", (_, _) -> minus_div, n) for n in natural]
  )
  U = _hdiv_interpolate(mesh, asm.dof, _hdiv_linear)
  @test p.field.data ≈ U.data
  assemble_scalar!(asm, energy, Uu, p)
  @test sum(asm.scalar_quadrature_storage.data) < 1e-24
end

# the only side set is the whole boundary, so there are no outward normals as functions of x
function test_hdiv_unstructured(mesh, func, boundary_size)
  minus_div(_, _) = _hdiv_minus_div(mesh)
  asm, p, Uu = _hdiv_solve(
    mesh, GradDiv(func); neumann_bcs = NeumannBC[NeumannBC("u", minus_div, "boundary")]
  )
  @test p.field.data ≈ _hdiv_interpolate(mesh, asm.dof, func).data

  # no flux through the boundary and a discrete divergence theorem
  asm, p, Uu = _hdiv_solve(
    mesh, GradDiv(func);
    dirichlet_bcs = DirichletBC[DirichletBC("u", (_, t) -> 2. + t; sideset_name = "boundary")]
  )
  bc = p.dirichlet_bcs.bc_cache
  @test dot(bc.signs, bc.vals) ≈ 2. * boundary_size
  @test dot(bc.signs, bc.vals_dot) ≈ boundary_size
  @test all(iszero, bc.vals_dot_dot)
  V = FiniteElementContainers.function_space(asm)
  outflow = sum(1:FiniteElementContainers.num_blocks(V)) do b
    sum(connectivity(V.dof_signs, b) .* p.field.data[connectivity(V, b)])
  end
  @test outflow ≈ 2. * boundary_size
end

function test_hdiv_convergence(type, ND, counts)
  exact(x::SVector{N}) where N = SVector{N, Float64}(
    ntuple(d -> prod(ntuple(i -> i == d ? sin(pi * x[i]) : cos(pi * x[i]), Val(N))), Val(N))
  )
  rhs(x) = (1. + ND * pi^2) * exact(x)
  errors = map(counts) do n
    mesh = StructuredMesh(type, ntuple(_ -> 0., ND), ntuple(_ -> 1., ND), ntuple(_ -> n, ND))
    asm, p, Uu = _hdiv_solve(
      mesh, GradDiv(rhs); dirichlet_bcs = _hdiv_normal_bcs(exact, _hdiv_side_names(mesh))
    )
    p_exact = create_parameters(
      mesh, asm, GradDiv(exact), zeros(0);
      dirichlet_bcs = _hdiv_normal_bcs(exact, _hdiv_side_names(mesh))
    )
    update_bc_values!(p_exact, asm)
    assemble_scalar!(asm, energy, Uu, p_exact)
    return sqrt(sum(asm.scalar_quadrature_storage.data))
  end
  rates = map(i -> log(errors[i] / errors[i + 1]) / log((counts[i + 1] - 1) / (counts[i] - 1)), 1:length(counts) - 1)
  @test all(>(0.9), rates)
end

function test_hdiv_assembly_paths(mesh)
  physics = GradDiv(_hdiv_linear)
  u = ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "u")
  dbcs = _hdiv_normal_bcs(_hdiv_linear, ("left", "top"))
  condensed = SparseMatrixAssembler(u; use_condensed = true)
  asms = (
    SparseMatrixAssembler(u), SparseMatrixAssembler(u; use_inplace_methods = true),
    SparseMatrixAssembler(u; sparse_matrix_type = :csr)
  )
  results = map(asms) do asm
    inplace = FiniteElementContainers._use_inplace_methods(asm)
    p = create_parameters(mesh, asm, physics, zeros(0); dirichlet_bcs = dbcs)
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
      assemble_diagonal!(asm, stiffness, Uu, p)
      @test diagonal(asm) ≈ diag(Matrix(K))
      assemble_mass!(asm, mass, Uu, p)
      M = mass(asm)
      @test issymmetric(round.(Matrix(M); digits = 12)) && isposdef(Symmetric(Matrix(M)))
    end
    # the residual is consistent with the stiffness
    assemble_vector!(asm, inplace ? residual! : residual, Uu + Vu, p)
    @test residual(asm) - R ≈ K * Vu
    return Matrix(K), R
  end
  @test all(r -> r[1] ≈ results[1][1] && r[2] ≈ results[1][2], results)

  # constrained dofs stay in the condensed system
  p = create_parameters(mesh, condensed, physics, zeros(0); dirichlet_bcs = dbcs)
  Uu = create_unknowns(condensed)
  assemble_stiffness!(condensed, stiffness, Uu, p)
  free = setdiff(eachindex(Uu), dirichlet_dofs(p))
  @test Matrix(stiffness(condensed))[free, free] ≈ results[1][1]
end

function test_hdiv_several_fields(mesh)
  V = FunctionSpace(mesh, HdivField, RaviartThomas)
  dof = DofManager(GeneralFunction(ScalarFunction(V, "u"), ScalarFunction(V, "v")))
  U = create_field(dof)
  ics = InitialConditions(mesh, dof, [InitialCondition("v", _hdiv_linear; block_name = "block_1")])
  update_ic_values!(ics, mesh.nodal_coords)
  update_field_ics!(U, ics)
  U_v = _hdiv_interpolate(mesh, DofManager(ScalarFunction(V, "u")), _hdiv_linear)
  @test all(iszero, U[1, :])
  @test U[2, :] ≈ U_v.data
end

function test_hdiv_periodic(mesh)
  jump(x, t) = SVector{2, Float64}(1. + t, 0.5)
  solution(x) = SVector{2, Float64}(0.2 + 0.5 * x[1], 0.4)
  # u_right = u_left + jump
  pbcs = PeriodicBC[PeriodicBC("u", "y", jump, "left", "right")]
  no_flux = DirichletBC[
    DirichletBC("u", (_, _) -> 0.4 * s; sideset_name = n) for (n, s) in (("bottom", -1.), ("top", 1.))
  ]
  asm, p, Uu = _hdiv_solve(mesh, GradDiv(solution); dirichlet_bcs = no_flux, periodic_bcs = pbcs)
  @test p.field.data ≈ _hdiv_interpolate(mesh, asm.dof, solution).data
  @test length(Uu) == length(asm.dof) - 2 * (5 - 1) - (4 - 1)

  # equal and opposite directions of the dofs on the two sides
  flipped = deepcopy(mesh)
  right = flipped.sideset_nodes["right"]
  flipped.node_id_map[right] .= reverse(flipped.node_id_map[right])
  dof = DofManager(ScalarFunction(FunctionSpace(flipped, HdivField, RaviartThomas), "u"))
  @test_throws ArgumentError PeriodicBCs(flipped, dof, pbcs)
  @test_throws ArgumentError PeriodicBCs(
    mesh, DofManager(ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "u")),
    PeriodicBC[PeriodicBC("u", "y", jump, "left", "top")]
  )
end

# Darcy like coupling of an Hdiv flux with a nodal pressure
struct _FluxPressure <: AbstractPhysics{2, 0, 0}
end

@inline function FiniteElementContainers.stiffness(
  ::_FluxPressure, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  flux, pressure = map(map_interpolants, interps, x_el)
  K_up = -flux.JxW * flux.divN_X * pressure.N'
  K_pp = pressure.JxW * pressure.∇N_X * pressure.∇N_X'
  return ((flux.JxW * flux.N * flux.N', K_up), (K_up', K_pp))
end

function test_hdiv_block_assembler(mesh)
  V_u, V_p = FunctionSpace(mesh, HdivField, RaviartThomas), FunctionSpace(mesh, H1Field, Lagrange)
  u, pressure = ScalarFunction(V_u, "u"), ScalarFunction(V_p, "p")
  asm = BlockSparseMatrixAssembler((u, pressure))
  p = create_parameters((mesh, mesh), asm, _FluxPressure(), zeros(0))
  Uu = create_unknowns(asm)
  assemble_stiffness!(asm, stiffness, Uu, p)
  K = Matrix(stiffness(asm))
  @test K ≈ K'

  asm_u = SparseMatrixAssembler(u)
  p_u = create_parameters(mesh, asm_u, GradDiv(_hdiv_linear), zeros(0))
  Uu_u = create_unknowns(asm_u)
  assemble_mass!(asm_u, mass, Uu_u, p_u)
  n_u = length(Uu_u)
  @test K[1:n_u, 1:n_u] ≈ Matrix(mass(asm_u))

  # -∫ p ∇ ⋅ v for p = 1 is the flux of v into each of the elements
  inflow = zeros(n_u)
  for (facet, sign) in zip(connectivity(V_u, 1), connectivity(V_u.dof_signs, 1))
    inflow[facet] -= sign
  end
  @test vec(sum(K[1:n_u, (n_u + 1):end]; dims = 2)) ≈ inflow atol = 1e-12
end

# residual, stiffness, action and mass with the BCs updated on the backend
function _hdiv_on_backend(mesh, backend, inplace)
  u = ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "u")
  asm = SparseMatrixAssembler(
    u; use_inplace_methods = inplace, sparse_matrix_type = backend == cpu ? :csc : :csr
  )
  p = create_parameters(
    mesh, asm, GradDiv(_hdiv_linear), zeros(0);
    dirichlet_bcs = _hdiv_normal_bcs(_hdiv_linear, ("left", "top")),
    neumann_bcs = NeumannBC[NeumannBC("u", (x, _) -> SVector{1, Float64}(x[2] - 1.), "right")]
  )
  Uu, Vu = create_unknowns(asm), create_unknowns(asm)
  Uu .= sin.(eachindex(Uu))
  Vu .= cos.(eachindex(Vu))
  asm, p, Uu, Vu = backend(asm), backend(p), backend(Uu), backend(Vu)
  update_bc_values!(p, asm)
  assemble_vector!(asm, inplace ? residual! : residual, Uu, p)
  assemble_vector_neumann_bc!(asm, Uu, p)
  R = Array(residual(asm))
  assemble_stiffness!(asm, inplace ? stiffness! : stiffness, Uu, p)
  K = Matrix(SparseMatrixCSC(stiffness(asm |> cpu)))
  assemble_matrix_action!(asm, inplace ? stiffness_action! : stiffness, Uu, Vu, p)
  Kv = Array(hvp(asm, Vu))
  inplace && return R, K, Kv, Array(p.dirichlet_bcs.bc_cache.vals)
  assemble_mass!(asm, mass, Uu, p)
  M = Matrix(SparseMatrixCSC(mass(asm |> cpu)))
  return R, K, Kv, Array(p.dirichlet_bcs.bc_cache.vals), M
end

function test_hdiv_backend(mesh, dev)
  for inplace in (false, true)
    ref = _hdiv_on_backend(mesh, cpu, inplace)
    results = _hdiv_on_backend(mesh, dev, inplace)
    @test all(map((x, y) -> x ≈ y, results, ref))
  end
end

function test_hdiv_unsupported(mesh)
  dof = DofManager(ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "u"))
  zero_func(_, _) = SVector{1, Float64}(0.)
  @test_throws ArgumentError DirichletBCs(mesh, dof, [DirichletBC("u", (_, _) -> 0.; nodeset_name = "left")])
  @test_throws ArgumentError InitialConditions(mesh, dof, [InitialCondition("u", _hdiv_linear; nodeset_name = "left")])
  @test_throws ArgumentError RobinBCs(mesh, dof, RobinBC[RobinBC("u", (x, t, u) -> u, "left")])
  @test_throws ArgumentError Sources(mesh, dof, Source[Source("u", zero_func, "block_1")])
  @test_throws ArgumentError PointSourceBCs(mesh, dof, [PointSourceBC("u", (_, _) -> 0.; nodeset_name = "left")])
  if _hdiv_dimension(mesh) == 3
    @test_throws ArgumentError PeriodicBCs(mesh, dof, [PeriodicBC("u", "y", _hdiv_linear, "left", "right")])
  end
end

@testset "Hdiv" begin
  test_hdiv_function_space()
  for mesh in (_hdiv_meshes()..., _hdiv_meshes_3d()...)
    test_hdiv_element_fluxes(mesh)
    for inplace in (false, true), dirichlet in (_hdiv_side_names(mesh), ("left", "top"), ())
      test_hdiv_exact_solution(mesh, dirichlet; inplace)
    end
    test_hdiv_assembly_paths(mesh)
    test_hdiv_several_fields(mesh)
    _hdiv_dimension(mesh) == 2 && test_hdiv_periodic(mesh)
    test_hdiv_block_assembler(mesh)
    test_hdiv_unsupported(mesh)
    for dev in backends
      dev == cpu || test_hdiv_backend(mesh, dev)
    end
  end
  if "--test-gmsh" in ARGS
    # linear fields are not in the space on quads that are not parallelograms
    test_hdiv_unstructured(UnstructuredMesh("gmsh/square_meshed_with_tris.msh"), _hdiv_linear, 4.)
    test_hdiv_unstructured(UnstructuredMesh("gmsh/cube_tet.geo"), _hdiv_linear, 6.)
    test_hdiv_unstructured(UnstructuredMesh("gmsh/cube_hex.geo"), _hdiv_linear, 6.)
  end
  test_hdiv_convergence("quad", 2, (9, 17, 33))
  test_hdiv_convergence("tri", 2, (9, 17, 33))
  test_hdiv_convergence("hex", 3, (5, 9, 13))
  test_hdiv_convergence("tet", 3, (5, 9))
end
