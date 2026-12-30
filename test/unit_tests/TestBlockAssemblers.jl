function _mixed_spaces()
  mesh = UnstructuredMesh(joinpath(@__DIR__, "..", "gmsh", "two_block_quadratic.geo"))
  mesh_p = linear_mesh(mesh)
  V_u = FunctionSpace(mesh, H1Field, Lagrange; q_degree = 3)
  V_p = FunctionSpace(mesh_p, H1Field, Lagrange; q_degree = 3)
  return (mesh, mesh_p), V_u, V_p
end

const _mixed_meshes, _V_u, _V_p = _mixed_spaces()
const _mixed_fields = (VectorFunction(_V_u, "displ"), ScalarFunction(_V_p, "pressure"))

function _mixed_problem(; kwargs...)
  physics = TwoFieldMechanics()
  # different in each block so that mixing up blocks is noticed
  props = Dict("quads" => [2., 50., 3.], "tris" => [5., 20., 7.])
  dbcs = DirichletBC[
    DirichletBC("displ_x", (_, _) -> 0.; nodeset_name = "left"),
    DirichletBC("displ_y", (_, _) -> 0.; nodeset_name = "left"),
    DirichletBC("displ_y", (X, _) -> 0.02 * X[2]; nodeset_name = "right"),
    DirichletBC("pressure", (_, _) -> 0.3; nodeset_name = "top")
  ]
  asm = BlockSparseMatrixAssembler(_mixed_fields; kwargs...)
  p = create_parameters(_mixed_meshes, asm, physics, props; dirichlet_bcs = dbcs)
  update_bc_values!(p, asm)
  Uu = create_unknowns(asm)
  Uu .= 0.02 .* sin.(3. .* eachindex(Uu))
  return asm, p, Uu
end

function _central_difference(f, x; h = 1e-5)
  cols = map(eachindex(x)) do i
    x_p, x_m = copy(x), copy(x)
    x_p[i] += h
    x_m[i] -= h
    (f(x_p) - f(x_m)) / (2. * h)
  end
  return reduce(hcat, cols)
end

function _block_residual(asm, Uu, p, func = residual)
  assemble_vector!(asm, func, Uu, p)
  return Array(residual(asm))
end

function _block_stiffness(asm, Uu, p, func = stiffness)
  assemble_stiffness!(asm, func, Uu, p)
  return Matrix(SparseMatrixCSC(stiffness(asm |> cpu)))
end

function test_block_assembler_derivatives()
  asm, p, Uu = _mixed_problem()
  total_energy = x -> begin
    assemble_scalar!(asm, energy, x, p)
    sum(asm.scalar_quadrature_storage)
  end
  R = _block_residual(asm, Uu, p)
  K = _block_stiffness(asm, Uu, p)
  @test size(K) == (length(Uu), length(Uu))
  @test R ≈ vec(_central_difference(total_energy, Uu)) rtol = 1e-7
  @test K ≈ _central_difference(x -> _block_residual(asm, x, p), Uu) rtol = 1e-7
  @test K ≈ K'

  n_u = length(asm.dof[1].unknown_dofs)
  K_blocked = blocked(asm, stiffness(asm))
  @test K_blocked[FiniteElementContainers.BlockArrays.Block(1, 2)] == K[1:n_u, (n_u + 1):end]
  @test blocked(asm, Uu)[FiniteElementContainers.BlockArrays.Block(2)] == Uu[(n_u + 1):end]
  @test occursin("2 x 2", sprint(show, asm))
end

function test_block_assembler_methods(dev, sparse_matrix_type, use_inplace_methods)
  ref, p_ref, Uu_ref = _mixed_problem()
  R_ref = _block_residual(ref, Uu_ref, p_ref)
  K_ref = _block_stiffness(ref, Uu_ref, p_ref)

  asm, p, Uu = _mixed_problem(; sparse_matrix_type, use_inplace_methods)
  if dev != cpu
    asm, p, Uu = asm |> dev, p |> dev, Uu |> dev
  end
  @test _block_residual(asm, Uu, p, use_inplace_methods ? residual! : residual) ≈ R_ref
  @test _block_stiffness(asm, Uu, p, use_inplace_methods ? stiffness! : stiffness) ≈ K_ref

  # blocks assembled out of place from here on
  use_inplace_methods && return nothing
  Vu_ref = cos.(eachindex(Uu_ref))
  Vu = dev == cpu ? Vu_ref : Vu_ref |> dev
  assemble_matrix_action!(asm, stiffness, Uu, Vu, p)
  @test Array(hvp(asm, Vu)) ≈ K_ref * Vu_ref
  assemble_matrix_free_action!(asm, stiffness_action, Uu, Vu, p)
  @test Array(hvp(asm, Vu)) ≈ K_ref * Vu_ref

  assemble_diagonal!(asm, stiffness, Uu, p)
  @test Array(diagonal(asm)) ≈ diag(K_ref)

  assemble_mass!(asm, mass, Uu, p)
  M = Matrix(SparseMatrixCSC(mass(asm |> cpu)))
  n_u = length(ref.dof[1].unknown_dofs)
  @test M ≈ M'
  @test norm(M[(n_u + 1):end, :]) == 0
  @test isposdef(Symmetric(M[1:n_u, 1:n_u]))
  # ρ * area in each direction
  assemble_lumped_mass!(asm, _mixed_lumped_mass, Uu, p)
  @test sum(asm.residual_storage[1].data) ≈ 2. * (2. * 1. + 5. * 1.)
  @test length(lumped_mass(asm)) == length(Uu)

  assemble_scalar!(ref, energy, Uu_ref, p_ref)
  assemble_scalar!(asm, energy, Uu, p)
  @test sum(asm.scalar_quadrature_storage.data) ≈ sum(ref.scalar_quadrature_storage.data)
  return nothing
end

function test_block_assembler_condensed()
  ref, p_ref, Uu_ref = _mixed_problem()
  K_ref = _block_stiffness(ref, Uu_ref, p_ref)
  R_ref = _block_residual(ref, Uu_ref, p_ref)

  asm, p, U = _mixed_problem(; use_condensed = true)
  n_1 = length(asm.dof[1])
  free = vcat(ref.dof[1].unknown_dofs, ref.dof[2].unknown_dofs .+ n_1)
  U[free] .= Uu_ref
  @test length(U) == n_1 + length(asm.dof[2])
  @test _block_residual(asm, U, p)[free] ≈ R_ref
  @test _block_stiffness(asm, U, p)[free, free] ≈ K_ref
end

# every kind of BC against the assemblers of the separate fields
function test_block_assembler_bcs(dev)
  flux(_, _, u::SVector{2, T}) where T = SVector{2, T}(1. + 2. * u[1] + u[2]^2, 2. - u[1] * u[2])
  mechanics, poisson = Mechanics(PlaneStrain()), Poisson((X, _) -> X[1] * X[2])
  props = [1., 2., 3.]
  dbcs = DirichletBC[
    DirichletBC("displ_x", (X, _) -> 0.01 * X[2]; nodeset_name = "left"),
    DirichletBC("pressure", (_, _) -> 0.1; nodeset_name = "right")
  ]
  nbcs = NeumannBC[
    NeumannBC("displ", (X, _) -> SVector{2, Float64}(X[2], 1.), "right"),
    NeumannBC("pressure", (X, _) -> SVector{1, Float64}(X[1]), "top")
  ]
  pbcs = PeriodicBC[PeriodicBC("pressure", "x", (_, _) -> 0.05, "bottom", "top")]
  rbcs = RobinBC[RobinBC("displ", flux, "bottom")]
  psrcs = PointSourceBC[PointSourceBC("displ_y", (_, _) -> 0.7; nodeset_name = "right")]
  sources = Source[
    Source("displ", (X, _) -> SVector{2, Float64}(X[1], 2.), "tris"),
    Source("pressure", (X, _) -> SVector{1, Float64}(X[2]), "quads")
  ]
  is_displ(bc) = startswith(bc.var_name, "displ")
  split(bcs, i) = filter(bc -> is_displ(bc) == (i == 1), bcs)

  function assemble_all!(asm, Uu, p)
    update_bc_values!(p, asm)
    assemble_vector!(asm, residual, Uu, p)
    assemble_vector_source!(asm, Uu, p)
    assemble_vector_neumann_bc!(asm, Uu, p)
    FiniteElementContainers.assemble_vector_robin_bc!(asm, Uu, p)
    FiniteElementContainers.update_field_bcs!(asm.residual_storage, p.point_source_bcs)
    assemble_stiffness!(asm, stiffness, Uu, p)
    FiniteElementContainers.assemble_matrix_robin_bc!(asm, Uu, p)
    return Array(residual(asm)), Matrix(SparseMatrixCSC(stiffness(asm |> cpu)))
  end

  # BCs are given to the fields by the names of their variables
  asm = BlockSparseMatrixAssembler(_mixed_fields)
  p = create_parameters(
    _mixed_meshes, asm, UncoupledPhysics(mechanics, poisson), props;
    dirichlet_bcs = dbcs, neumann_bcs = nbcs, periodic_bcs = pbcs,
    robin_bcs = rbcs, point_source_bcs = psrcs, sources = sources
  )
  Uu = create_unknowns(asm)
  Uu .= 0.02 .* sin.(3. .* eachindex(Uu))
  Uu_host = copy(Uu)
  if dev != cpu
    asm, p, Uu = asm |> dev, p |> dev, Uu |> dev
  end
  R, K = assemble_all!(asm, Uu, p)

  n = 0
  for (i, physics) in enumerate((mechanics, poisson))
    asm_i = SparseMatrixAssembler(_mixed_fields[i])
    p_i = create_parameters(
      _mixed_meshes[i], asm_i, physics, props;
      dirichlet_bcs = split(dbcs, i), neumann_bcs = split(nbcs, i), periodic_bcs = split(pbcs, i),
      robin_bcs = split(rbcs, i), point_source_bcs = split(psrcs, i), sources = split(sources, i)
    )
    ids = n .+ (1:length(create_unknowns(asm_i)))
    R_i, K_i = assemble_all!(asm_i, Uu_host[ids], p_i)
    @test R[ids] ≈ R_i
    @test K[ids, ids] ≈ K_i
    @test norm(K[ids, setdiff(axes(K, 2), ids)]) == 0
    n = last(ids)
  end
  @test n == length(R)
  return nothing
end

function test_block_assembler_time_and_solve(dev)
  asm = BlockSparseMatrixAssembler(_mixed_fields; sparse_matrix_type = dev == cpu ? :csc : :csr)
  times = TimeStepper(0., 1., 2)
  dbcs = DirichletBC[
    DirichletBC("displ_x", (_, _) -> 0.; nodeset_name = "left"),
    DirichletBC("displ_y", (_, _) -> 0.; nodeset_name = "left"),
    DirichletBC("displ_x", (_, t) -> 0.1 * t; nodeset_name = "right")
  ]
  p = create_parameters(
    _mixed_meshes, asm, TwoFieldMechanics(), [1., 50., 3.]; dirichlet_bcs = dbcs, times = times
  )
  linear_solver = DirectLinearSolver
  if dev != cpu
    asm, p = asm |> dev, p |> dev
    linear_solver = x -> IterativeLinearSolver(x, :minres)
  end
  integrator = QuasiStaticIntegrator(NewtonSolver(linear_solver(asm)))
  for n in 1:2
    evolve!(integrator, p)
    # the fields share one time stepper
    @test current_time(p) ≈ 0.5 * n
    assemble_vector!(asm, residual, integrator.solution, p)
    @test norm(residual(asm)) < 1e-5
  end
  @test maximum(p.field[1].data) ≈ 0.1
  @test Array(p.field_old[2].data) == Array(p.field[2].data)
  return Array(integrator.solution)
end

function test_block_assembler_errors()
  Error = FiniteElementContainers.IncompatibleBlockFieldsError
  mesh, mesh_p = _mixed_meshes
  V_q2 = FunctionSpace(mesh_p, H1Field, Lagrange; q_degree = 2)
  @test_throws Error BlockSparseMatrixAssembler((_mixed_fields[1], ScalarFunction(V_q2, "pressure")))

  # same mesh with the elements of a block in a different order
  shuffled = linear_mesh(mesh)
  shuffled.element_conns["quads"] .= reverse(shuffled.element_conns["quads"]; dims = 2)
  V_s = FunctionSpace(shuffled, H1Field, Lagrange; q_degree = 3)
  @test_throws Error BlockSparseMatrixAssembler((_mixed_fields[1], ScalarFunction(V_s, "pressure")))

  asm = BlockSparseMatrixAssembler(_mixed_fields)
  bad_dbcs = DirichletBC[DirichletBC("temperature", (_, _) -> 0.; nodeset_name = "left")]
  @test_throws FiniteElementContainers.VariableNameNotFoundError create_parameters(
    _mixed_meshes, asm, TwoFieldMechanics(), [1., 1., 1.]; dirichlet_bcs = bad_dbcs
  )
end

function test_linear_mesh()
  mesh, mesh_p = _mixed_meshes
  @test size(mesh_p.nodal_coords, 2) == 28
  @test mesh_p.element_types["quads"] == "QUAD4"
  @test mesh_p.element_types["tris"] == "TRI3"
  for name in ("left", "right", "bottom", "top")
    coords = mesh_p.nodal_coords[:, mesh_p.nodeset_nodes[name]]
    @test size(coords, 2) == 4
    @test all(x -> x in eachcol(mesh.nodal_coords[:, mesh.nodeset_nodes[name]]), eachcol(coords))
  end
  mktempdir() do dir
    file = joinpath(dir, "linear.exo")
    FiniteElementContainers.copy_mesh(mesh_p, file)
    @test UnstructuredMesh(file).nodal_coords ≈ mesh_p.nodal_coords
  end
  @test_throws ArgumentError linear_mesh(mesh_p)
end

# GPU compilers reject kernels with types that are not inferred
function test_block_diagonal_inference()
  sizes = (1, 2, 3)
  K = map(m -> map(n -> SMatrix{m, n, Float64, m * n}(1:(m * n)), sizes), sizes)
  type = FiniteElementContainers.AssembledDiagonal()
  d = map(i -> K[i][i][diagind(K[i][i])], sizes)
  @test @inferred(FiniteElementContainers._element_value(type, K)) == d
  @test @inferred(FiniteElementContainers._element_value(type, d)) == d
end

# executables built with --trim need these types to be inferred
function test_block_assembler_inference()
  FEC = FiniteElementContainers
  quads, tris = p -> Quad{Lagrange, p}(), p -> Tri{Lagrange, p}()
  h1(mesh, ::Val{P}) where P = FunctionSpace(mesh, H1Field, Lagrange, (quads(P), tris(P)); q_degree = 3)
  l2(mesh) = FunctionSpace(mesh, L2Field, Lagrange, (quads(0), tris(0)); p_degree = 0, q_degree = 3)
  mesh = first(_mixed_meshes)
  mesh_p = @inferred linear_mesh(mesh)
  vars = (
    VectorFunction(@inferred(h1(mesh, Val(2))), "displ"),
    ScalarFunction(@inferred(h1(mesh_p, Val(1))), "pressure"),
    ScalarFunction(@inferred(l2(mesh)), "theta")
  )
  block_asm(dofs, ::Val{T}, ::Val{I}) where {T, I} = BlockSparseMatrixAssembler{T, I}(dofs)

  func = FEC.Expressions.ScalarExpressionFunction{Float64}("0.1 * x + t", ["x", "y", "t"])
  dbcs = [DirichletBC("displ_x", func; nodeset_name = "left"), DirichletBC("pressure", func; nodeset_name = "top")]
  psrcs = [PointSourceBC("displ_y", func; nodeset_name = "right")]
  physics = Dict("quads" => TwoFieldMechanics(), "tris" => TwoFieldMechanics())
  props = Dict("quads" => [2., 50., 3.], "tris" => [5., 20., 7.])
  S, V = typeof(func), AT.VFunc{1, Float64}
  bcs = (
    ics = InitialCondition{S}[], dirichlet_bcs = dbcs, neumann_bcs = NeumannBC{V}[],
    periodic_bcs = PeriodicBC{S}[], point_source_bcs = psrcs, robin_bcs = RobinBC{V}[],
    sources = Source{V}[], times = TimeStepper(0., 1., 1)
  )
  params(meshes, asm, physics, props, bcs) = create_parameters(meshes, asm, physics, props; bcs...)

  for n in (2, 3), inplace in (Val(false), Val(true))
    dofs = map(DofManager{false}, vars[1:n])
    asm = @inferred block_asm(dofs, Val(FEC.CSCMatrix()), inplace)
    @test typeof(asm) === typeof(BlockSparseMatrixAssembler(dofs; use_inplace_methods = inplace === Val(true)))
    p = @inferred params((mesh, mesh_p, mesh)[1:n], asm, physics, props, bcs)
    @test length(p.field_parameters) == n
    @test length(p.field_parameters[1].point_source_bcs) == 1
    @test length(p.field_parameters[2].point_source_bcs) == 0
  end
end

@testset "Block assemblers" begin
  test_block_assembler_inference()
  test_block_diagonal_inference()
  test_linear_mesh()
  test_block_assembler_derivatives()
  test_block_assembler_condensed()
  test_block_assembler_errors()
  for dev in backends
    for type in (:csc, :csr), inplace in (false, true)
      test_block_assembler_methods(dev, type, inplace)
    end
    test_block_assembler_bcs(dev)
  end
  solutions = map(test_block_assembler_time_and_solve, backends)
  for solution in solutions
    @test solution ≈ first(solutions) rtol = 1e-5
  end
end
