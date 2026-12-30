struct BadWeakFormBCType
end

dummy_func_1(x, t) = 5. * t
dummy_func_2(x, t) = 5. * SVector{2, Float64}(1., 0.)
dummy_func_3(x, t, u) = 5. * SVector{2, Float64}(1., 0.) + u

function _bc_helper()
  mesh = UnstructuredMesh("mesh/square_quad_mesh.g")
  fspace = FunctionSpace(mesh, H1Field, Lagrange)
  return mesh, fspace
end

# common tests

function test_bc_bookkeeping_error_handling(mesh, fspace)
  u = ScalarFunction(fspace, "u")
  dof = DofManager(u)
  @test_throws E1 BCBookKeeping(mesh, dof, "u")
  @test_throws E2 BCBookKeeping(mesh, dof, "u"; block_name = "some_block", sideset_name = "some_nodeset")
end

function test_bad_weak_form_bc_error(mesh, fspace)
  u = VectorFunction(fspace, "displ")
  dof = DofManager(u)
  bcs = NeumannBC[
    NeumannBC("displ", dummy_func_2, "sset_1")
  ]
  @test_throws FEC.UnsupportedWeakBCError FEC._setup_weakly_enforced_bc_container(mesh, dof, bcs, BadWeakFormBCType)
end

# dirichlet bc tests below

function test_dirichlet_bad_entity_input()
  bc_func(_, _) = 0.0
  @test_throws E1 DirichletBC("u", bc_func)
  @test_throws E2 DirichletBC("u", bc_func; block_name = "some_block", nodeset_name = "some_nodeset")
end

function test_dirichlet_bc_input()
  bc = DirichletBC("my_var", dummy_func_1; block_name = "my_block")
  @test bc.block_name == "my_block"
  @test bc.nset_name === nothing
  @test bc.sset_name === nothing
  @test bc.var_name == "my_var"
  @test typeof(bc.func) == typeof(dummy_func_1)

  bc = DirichletBC("my_var", dummy_func_1; nodeset_name = "my_nset")
  @test bc.block_name === nothing
  @test bc.nset_name == "my_nset"
  @test bc.sset_name === nothing
  @test bc.var_name == "my_var"
  @test typeof(bc.func) == typeof(dummy_func_1)

  bc = DirichletBC("my_var", dummy_func_1; sideset_name = "my_sset")
  @test bc.block_name === nothing
  @test bc.nset_name === nothing
  @test bc.sset_name == "my_sset"
  @test bc.var_name == "my_var"
  @test typeof(bc.func) == typeof(dummy_func_1)
end

function test_dirichlet_bc_container_init(mesh, fspace)
  u = VectorFunction(fspace, "displ")
  dof = DofManager(u)

  # block
  bc_in = DirichletBC("displ_x", dummy_func_1; block_name = "block_1")
  bcs = DirichletBCs(mesh, dof, DirichletBC[bc_in])

  # nodeset
  bc_in = DirichletBC("displ_x", dummy_func_1; nodeset_name = "nset_1")
  bcs = DirichletBCs(mesh, dof, DirichletBC[bc_in])

  # sideset
  bc_in = DirichletBC("displ_x", dummy_func_1; sideset_name = "sset_1")
  bcs = DirichletBCs(mesh, dof, DirichletBC[bc_in])
  @show bcs

  # bad var test
  bc_in = DirichletBC("bad_var_name", dummy_func_1; sideset_name = "sset_1")
  @test_throws E3 DirichletBCs(mesh, dof, DirichletBC[bc_in])
end

function test_dirichlet_update_bc_values(mesh, fspace)
  u = VectorFunction(fspace, "displ")
  dof = DofManager(u)
  bc_func(_, t) = 2 * t^2
  bc_in = DirichletBC("displ_x", bc_func; sideset_name = "sset_1")
  bcs = DirichletBCs(mesh, dof, DirichletBC[bc_in])
  X = mesh.nodal_coords
  t = 3.0
  update_bc_values!(bcs, X, t)
  @test all(bcs.bc_cache.vals .≈ 18.0)
  @test all(bcs.bc_cache.vals_dot .≈ 12.0)
  @test all(bcs.bc_cache.vals_dot_dot .≈ 4.0)

  U = create_field(dof)
  update_field_dirichlet_bcs!(U, bcs)
  @test all(U[dof.dirichlet_dofs] .≈ 18.0)

  U = create_field(dof)
  V = create_field(dof)
  update_field_dirichlet_bcs!(U, V, bcs)
  @test all(U[dof.dirichlet_dofs] .≈ 18.0)
  @test all(V[dof.dirichlet_dofs] .≈ 12.0)

  U = create_field(dof)
  V = create_field(dof)
  A = create_field(dof)
  update_field_dirichlet_bcs!(U, V, A, bcs)
  @test all(U[dof.dirichlet_dofs] .≈ 18.0)
  @test all(V[dof.dirichlet_dofs] .≈ 12.0)
  @test all(A[dof.dirichlet_dofs] .≈ 4.0)
end

function test_juliac_safe_dynamic_dirichlet_bcs(mesh, fspace)
  # Walks the `DirichletBCs{F}` juliac-safe constructor, which now computes
  # the BC's first and second time derivatives symbolically via
  # Expressions.differentiate on the flat tree.  No ForwardDiff, no user-
  # supplied derivatives, no Symbolics — and the resulting BC function is
  # `isbits`, so it passes through KA kernels on any backend.
  u   = VectorFunction(fspace, "displ")
  dof = DofManager(u)

  # g(t) = 2 t^2 → g'(t) = 4 t → g''(t) = 4
  F   = ScalarExpressionFunction{Float64, EXPR_WIDTH}
  bc_func = F("2 * t^2", ["x", "y", "t"])
  bc_in   = DirichletBC("displ_x", bc_func; sideset_name = "sset_1")
  bcs     = DirichletBCs{F}(mesh, dof, DirichletBC[bc_in])

  X = mesh.nodal_coords
  t = 3.0
  update_bc_values!(bcs, X, t)
  @test all(bcs.bc_cache.vals         .≈ 18.0)
  @test all(bcs.bc_cache.vals_dot     .≈ 12.0)
  @test all(bcs.bc_cache.vals_dot_dot .≈  4.0)

  U = create_field(dof); V = create_field(dof); A = create_field(dof)
  update_field_dirichlet_bcs!(U, V, A, bcs)
  @test all(U[dof.dirichlet_dofs] .≈ 18.0)
  @test all(V[dof.dirichlet_dofs] .≈ 12.0)
  @test all(A[dof.dirichlet_dofs] .≈  4.0)
end

function test_juliac_safe_dirichlet_bcs_derivatives(mesh, fspace)
  # The derivatives are flattened to the width of the container's function
  # type, so `DirichletBCFunction{F, F, F}` holds them for any fixed width,
  # not only AppTools.EXPR_WIDTH; an F without a fixed width also works.
  u   = VectorFunction(fspace, "displ")
  dof = DofManager(u)
  X   = mesh.nodal_coords
  for F in (ScalarExpressionFunction{Float64, 32}, ScalarExpressionFunction{Float64})
    bc_func = F("2 * t^2", ["x", "y", "t"])
    bcs = DirichletBCs{F}(
      mesh, dof,
      DirichletBC[DirichletBC("displ_x", bc_func; sideset_name = "sset_1")]
    )
    update_bc_values!(bcs, X, 3.0)
    @test all(bcs.bc_cache.vals         .≈ 18.0)
    @test all(bcs.bc_cache.vals_dot     .≈ 12.0)
    @test all(bcs.bc_cache.vals_dot_dot .≈  4.0)
  end
end

function test_juliac_safe_dirichlet_bc_gaussian_pulse(mesh, fspace)
  # Realistic Gaussian-pulse BC of the form used in the Norma-ported
  # clamped-bar test.  All three of g, g', g'' come from symbolic
  # differentiation on the flat tree alone.
  u   = VectorFunction(fspace, "displ")
  dof = DofManager(u)

  a, tc, τ = 1.0e-3, 2.5e-4, 5.0e-5
  F = ScalarExpressionFunction{Float64}
  bc_func = F(
    "1.0e-3 * exp(-(t - 2.5e-4)^2 / (2 * (5.0e-5)^2))",
    ["x", "y", "t"]
  )
  bc_in   = DirichletBC("displ_x", bc_func; sideset_name = "sset_1")
  bcs     = DirichletBCs{F}(mesh, dof, DirichletBC[bc_in])

  X = mesh.nodal_coords
  for t in (1.5e-4, 2.5e-4, 3.5e-4)
    update_bc_values!(bcs, X, t)
    η   = t - tc
    g_  = a * exp(-η^2 / (2 * τ^2))
    gp_ = -(η / τ^2) * g_
    gpp_= (η^2 / τ^4 - 1 / τ^2) * g_
    @test all(bcs.bc_cache.vals         .≈ g_  )
    @test all(bcs.bc_cache.vals_dot     .≈ gp_ )
    @test all(bcs.bc_cache.vals_dot_dot .≈ gpp_)
  end
end

function test_dirichlet_expression_function_compile_in_gpu(mesh)
  # `_update_bc_values!` dispatches on the device-resident BC container, so a
  # Dirichlet BC function is evaluated inside a KA kernel on every time step.
  # Every other GPU test in this suite supplies a plain closure such as
  # `bc_func(_, _) = 0.`, which compiles without trouble.  A parsed
  # `ScalarExpressionFunction` -- what an input-file driven application actually
  # passes -- did not: its call overload asserted with an interpolated message,
  # and building that string on the failure branch emits IR GPUCompiler rejects.
  # Dirichlet BCs were therefore unusable on GPU for any file-driven problem
  # while this suite stayed green, so pin the expression path specifically.
  backends = _get_backends()
  gpu_backends = filter(!=(cpu), backends)
  isempty(gpu_backends) && return nothing

  mesh = UnstructuredMesh("mesh/square_quad_mesh.g")
  V = FunctionSpace(mesh, H1Field, Lagrange)
  u = ScalarFunction(V, "u")
  physics = Poisson((X, _) -> 0.0)
  props = create_properties(physics)

  # Time is the last variable by convention, and the mesh is 2D, so num_vars
  # must be ND + 1 = 3.  Deliberately depends on x, y and t so a mix-up in the
  # packed SVector cannot cancel out.
  expr = ScalarExpressionFunction{Float64}("2.0 * t * x + 3.0 * y", ["x", "y", "t"])

  function bc_values(dev)
    asm = SparseMatrixAssembler(u; sparse_matrix_type = :csc, use_inplace_methods = false)
    dbcs = DirichletBC[DirichletBC("u", expr; sideset_name = "sset_1")]
    p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)
    if dev != cpu
      p = p |> dev
      asm = asm |> dev
    end
    update_bc_values!(p, asm)
    p = dev == cpu ? p : (p |> cpu)
    return Array(p.dirichlet_bcs.bc_cache.vals)
  end

  reference = bc_values(cpu)
  @test any(!iszero, reference)          # the expression must actually do something

  for dev in gpu_backends
    @test bc_values(dev) ≈ reference
  end

  # Initial conditions go through the same evaluator by a different route:
  # `initialize!` calls `update_ic_values!`, and `_update_ic_values!` dispatches
  # on the IC container's backend, so a device-resident parameter set evaluates
  # the expression in a kernel too. That overload takes coordinates only (no
  # time), so num_vars must equal ND rather than ND + 1.
  ic_expr = ScalarExpressionFunction{Float64}("4.0 * x + 5.0 * y", ["x", "y"])

  function ic_values(dev)
    asm = SparseMatrixAssembler(u; sparse_matrix_type = :csc, use_inplace_methods = false)
    p = create_parameters(mesh, asm, physics, props;
                          ics = InitialCondition[InitialCondition("u", ic_expr; block_name = "block_1")])
    if dev != cpu
      p = p |> dev
      asm = asm |> dev
    end
    FiniteElementContainers.initialize!(p)
    p = dev == cpu ? p : (p |> cpu)
    return Array(p.field.data)
  end

  ic_reference = ic_values(cpu)
  @test any(!iszero, ic_reference)

  for dev in gpu_backends
    @test ic_values(dev) ≈ ic_reference
  end
end

function test_neumann_bc_input()
  bc = NeumannBC("my_var", dummy_func_2, "my_sset")
  @test bc.var_name == "my_var"
  @test bc.sset_name == "my_sset"
  @test typeof(bc.func) == typeof(dummy_func_2)
end

# neumann bc tests below
function test_neumann_bcs_init(mesh, fspace)
  u = VectorFunction(fspace, "displ")
  dof = DofManager(u)
  bc_in = NeumannBC("displ", dummy_func_2, "sset_1")
  bcs = NeumannBCs(mesh, dof, NeumannBC[bc_in])
  @show bcs

  # bad var test
  bc_in = NeumannBC("disp", dummy_func_2, "sset_1")
  @test_throws FEC.VariableNameNotFoundError NeumannBCs(mesh, dof, NeumannBC[bc_in])
end

# periodic bc tests

function test_periodic_bc_input()
  bc = PeriodicBC("my_var", "x", dummy_func_1, "my_sset_1", "my_sset_2")
  @test bc.var_name == "my_var"
  @test bc.direction == "x"
  @test bc.side_a_sset == "my_sset_1"
  @test bc.side_b_sset == "my_sset_2"
  @test typeof(bc.func) == typeof(dummy_func_1)
end

function test_periodic_bcs_empty(mesh, fspace)
  u = ScalarFunction(fspace, "u")
  dof = DofManager(u)
  bcs = PeriodicBCs(mesh, dof, PeriodicBC[])
  @test length(bcs) == 0
  @test isempty(bcs.bc_caches)
  @test bcs.bc_funcs isa Vector{FEC.PeriodicBCFunction}
end

# TODO need a pbc init test

# point source bc tests
# @testitem "PointSourceBCs - init" setup=[BCHelper] begin
function test_point_source_bc_init(mesh, fspace)
  u = VectorFunction(fspace, "displ")
  dof = DofManager(u)
  source_in = PointSourceBC("displ", dummy_func_1, nodeset_name = "nset_1")
  sources = PointSourceBCs(mesh, dof, PointSourceBC[source_in])
  @show sources
end

# expressions are what input files give
function test_point_source_bc_expression(mesh, fspace)
  dof = DofManager(ScalarFunction(fspace, "u"))
  func = FEC.Expressions.ScalarExpressionFunction{Float64}("2.0 * x + t", ["x", "y", "t"])
  source_in = [PointSourceBC("u", func; nodeset_name = "nset_1")]
  sources = PointSourceBCs(mesh, dof, source_in)
  FEC.update_bc_values!(sources, mesh.nodal_coords, 0.5)
  @test sources.bc_cache.vals ≈ 2. .* mesh.nodal_coords[1, sources.bc_cache.nodes] .+ 0.5

  empty_sources = PointSourceBCs(mesh, dof, empty(source_in))
  @test length(empty_sources) == 0
  @test isempty(empty_sources.bc_lengths)
  @test typeof(empty_sources.bc_funcs) === typeof(sources.bc_funcs)
end

function test_robin_bc_input()
  bc = RobinBC("my_var", dummy_func_3, "my_sset")
  @test bc.var_name == "my_var"
  @test bc.sset_name == "my_sset"
  @test typeof(bc.func) == typeof(dummy_func_3)
end

function test_robin_bcs_init(mesh, fspace)
  u = VectorFunction(fspace, "displ")
  dof = DofManager(u)
  bc_in = RobinBC("displ", dummy_func_3, "sset_1")
  bcs = RobinBCs(mesh, dof, RobinBC[bc_in])
  @show bcs

  # bad var test
  bc_in = RobinBC("disp", dummy_func_2, "sset_1")
  @test_throws FEC.VariableNameNotFoundError RobinBCs(mesh, dof, RobinBC[bc_in])
end

function test_source_input()
  source = Source("my_var", dummy_func_1, "my_sset")
  @test source.var_name == "my_var"
  @test source.block_name == "my_sset"
  @test typeof(source.func) == typeof(dummy_func_1)
end

# @testitem "BCs - test_sources_init" setup=[BCHelper] begin
function test_source_init(mesh, fspace)
  u = VectorFunction(fspace, "displ")
  dof = DofManager(u)
  source_in = Source("displ", dummy_func_2, "block_1")
  sources = Sources(mesh, dof, Source[source_in])
  @show sources

  # TODO get this to work eventually
  # bad var test
  # source_in = Source("disp", dummy_func_2, "block_1")
  # @test_throws FEC.VariableNameNotFoundError Sources(mesh, dof, Source[source_in])
end

@testset "Boundary Conditions" begin
  mesh, fspace = _bc_helper()

  test_bc_bookkeeping_error_handling(mesh, fspace)
  test_bad_weak_form_bc_error(mesh, fspace)

  # dirichlet
  test_dirichlet_bad_entity_input()
  test_dirichlet_bc_container_init(mesh, fspace)
  test_dirichlet_update_bc_values(mesh, fspace)
  # re-enable later after doing precompile on expression funcs
  # test_juliac_safe_dynamic_dirichlet_bcs(mesh, fspace)
  # test_juliac_safe_dirichlet_bcs_derivatives(mesh, fspace)
  # test_juliac_safe_dirichlet_bc_gaussian_pulse(mesh, fspace)

  test_dirichlet_expression_function_compile_in_gpu(mesh)

  # neumann
  test_neumann_bc_input()
  test_neumann_bcs_init(mesh, fspace)

  # periodic
  test_periodic_bc_input()
  test_periodic_bcs_empty(mesh, fspace)

  # point source
  test_point_source_bc_init(mesh, fspace)
  test_point_source_bc_expression(mesh, fspace)

  # robin
  test_robin_bc_input()
  test_robin_bcs_init(mesh, fspace)

  # source
  test_source_input()
  test_source_init(mesh, fspace)
end
