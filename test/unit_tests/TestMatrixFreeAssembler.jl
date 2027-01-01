import LinearOperators

_mf_flux(x, t, u::SVector{1}) = SVector(2. * u[1] + u[1]^2 - x[1])
_mf_flux(x, t, u::SVector{2}) =
  SVector(1.e8 * (2. * u[1] + 3. * u[2] + u[1]^2), 1.e8 * (4. * u[2] + u[1] * u[2] - u[1]))

_mf_unknowns(n) = 0.01 .* sin.(1:n)
_mf_vector(n) = cos.(1:n)

# the operators against the sparse matrices at the same unknowns
function test_matrix_free_operators(mesh, physics, u; robin_bcs = RobinBC[], bcs...)
  props = create_properties(physics)
  setup(asm) = create_parameters(mesh, asm, physics, props; robin_bcs = robin_bcs, bcs...)

  asm_s = SparseMatrixAssembler(u)
  p_s = setup(asm_s)
  update_bc_values!(p_s, asm_s)
  ids = asm_s.dof.unknown_dofs
  n = length(ids)
  Uu = _mf_unknowns(n)
  assemble_stiffness!(asm_s, stiffness, Uu, p_s)
  FEC.assemble_matrix_robin_bc!(asm_s, Uu, p_s)
  assemble_mass!(asm_s, mass, Uu, p_s)
  K_s, M_s = copy(stiffness(asm_s)), copy(mass(asm_s))
  assemble_vector!(asm_s, residual, Uu, p_s)
  R_s = copy(residual(asm_s))

  # Mechanics only has the action of the mass in place
  mass_act = physics isa Mechanics ? mass : mass_action
  for dev in backends, condensed in (false, true), (inplace, stiff_func, mass_func) in (
    (false, stiffness, mass), (false, stiffness_action, mass_act), (true, stiffness_action!, mass_action!),
    (false, flux_tangent, mass_act), (true, flux_tangent, mass_action!),
    (false, symmetric_flux_tangent, mass_act)
  )
    condensed && !isempty(asm_s.dof.periodic_side_b_dofs) && continue
    asm = MatrixFreeAssembler(
      u; use_condensed = condensed, use_inplace_methods = inplace,
      mass_operator = MatrixFreeOperator(mass_func), stiffness_operator = MatrixFreeOperator(stiff_func)
    )
    p = setup(asm)
    update_bc_values!(p, asm)
    asm, p = dev(asm), dev(p)
    expand(x) = condensed ? (y = ones(length(asm.dof)); y[ids] = x; y) : copy(x)
    restrict(y) = condensed ? Array(y)[ids] : Array(y)
    v = _mf_vector(n)
    U, V = dev(expand(Uu)), dev(expand(v))

    assemble_vector!(asm, inplace ? residual! : residual, U, p)
    @test restrict(residual(asm)) ≈ R_s

    # the residual must not be overwritten, solvers use both
    R = residual(asm)
    for (A, A_s) in ((stiffness(asm, U, p), K_s), (mass(asm, U, p), M_s))
      @test size(A) == (length(U), length(U))
      @test eltype(A) == Float64
      @test KA.get_backend(A) == KA.get_backend(U)
      Av = A * V
      @test typeof(Av) == typeof(V)
      @test restrict(Av) ≈ A_s * v
      # no element of these meshes couples both periodic sides
      d = diag(A)
      @test restrict(d) ≈ diag(A_s)
      if condensed
        ddofs = asm_s.dof.dirichlet_dofs
        @test Array(Av)[ddofs] == Array(V)[ddofs]
        @test all(isone, Array(d)[ddofs])
      end
      y = copy(U)
      mul!(y, A, V, 2., -3.)
      @test restrict(y) ≈ 2. .* (A_s * v) .- 3. .* Uu
      mul!(y, A, V, 2., 0.)
      @test restrict(y) ≈ 2. .* (A_s * v)
    end
    @test restrict(R) ≈ R_s

    # a residual at other unknowns also updates the Robin conditions
    K = stiffness(asm, U, p)
    assemble_vector!(asm, inplace ? residual! : residual, U .+ 1., p)
    FEC.assemble_vector_robin_bc!(asm, U .+ 1., p)
    @test restrict(K * V) ≈ K_s * v
  end
  return nothing
end

function _mf_poisson(asm_type, mesh; kwargs...)
  physics = Poisson((X, _) -> 2. * π^2 * sin(π * X[1]) * sin(π * X[2]))
  asm = asm_type(ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u"); kwargs...)
  dbcs = [DirichletBC("u", (X, _) -> 0.1 * X[2]; sideset_name = s) for s in ("left", "right")]
  rbcs = RobinBC[RobinBC("u", _mf_flux, "top")]
  p = create_parameters(
    mesh, asm, physics, create_properties(physics);
    dirichlet_bcs = dbcs, robin_bcs = rbcs, times = TimeStepper(0., 1., 1)
  )
  return asm, p
end

function test_matrix_free_solvers()
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (17, 17))
  asm_s, p_s = _mf_poisson(SparseMatrixAssembler, mesh)
  evolve!(QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm_s))), p_s)

  for dev in backends, condensed in (false, true), inplace in (false, true)
    for (method, precond) in (
      (:cg, I), (:cg, FEC.JacobiPreconditioner), (:cg, FEC.ChebyshevPreconditioner),
      (:gmres, FEC.JacobiPreconditioner)
    )
      asm, p = _mf_poisson(MatrixFreeAssembler, mesh; use_condensed = condensed, use_inplace_methods = inplace)
      asm, p = dev(asm), dev(p)
      solver = NewtonSolver(IterativeLinearSolver(asm, method; preconditioner = precond))
      evolve!(QuasiStaticIntegrator(solver), p)
      @test Array(p.field.data) ≈ p_s.field.data rtol = 1.e-6
    end
  end

  # the sparse assembler takes the same preconditioners
  asm, p = _mf_poisson(SparseMatrixAssembler, mesh)
  solver = NewtonSolver(IterativeLinearSolver(asm, :cg; preconditioner = FEC.JacobiPreconditioner))
  evolve!(QuasiStaticIntegrator(solver), p)
  @test p.field.data ≈ p_s.field.data rtol = 1.e-6
  return nothing
end

function test_matrix_free_preconditioners()
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (33, 33))
  asm_s, p_s = _mf_poisson(SparseMatrixAssembler, mesh)
  Uu_s = create_unknowns(asm_s)
  n = length(Uu_s)
  assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
  FEC.assemble_matrix_robin_bc!(asm_s, Uu_s, p_s)
  K_s = stiffness(asm_s)
  λ = maximum(real, eigvals(Diagonal(1 ./ diag(K_s)) * Matrix(K_s)))
  b_s = _mf_vector(n)
  x_s = K_s \ b_s

  for dev in backends
    asm, p = _mf_poisson(MatrixFreeAssembler, mesh; stiffness_operator = MatrixFreeOperator(stiffness_action))
    asm, p = dev(asm), dev(p)
    K = stiffness(asm, create_unknowns(asm), p)
    b = dev(b_s)
    jacobi = FEC.JacobiPreconditioner(K)
    @test Array(ldiv!(similar(b), jacobi, b)) ≈ b_s ./ diag(K_s)

    P = FEC.ChebyshevPreconditioner(K)
    @test λ <= P.λ_max <= 1.15 * λ
    niter(M) = cg(K, b; M = M, ldiv = true, rtol = 1.e-10, atol = 0.)[2].niter
    @test niter(P) < niter(jacobi) ÷ 2
    @test Array(cg(K, b; M = P, ldiv = true, rtol = 1.e-10, atol = 0.)[1]) ≈ x_s

    # CG needs a symmetric positive definite preconditioner
    if dev == cpu
      P_inv = stack(ldiv!(zeros(n), P, Vector{Float64}(I[1:n, i])) for i in 1:n)
      @test P_inv ≈ P_inv'
      @test minimum(eigvals(Symmetric(P_inv))) > 0.
    end
    @test_throws ArgumentError FEC.ChebyshevPreconditioner(K; degree = 0)
    @test_throws ArgumentError FEC.ChebyshevPreconditioner(K; eig_ratio = 1.)
  end
  return nothing
end

function test_matrix_free_linear_operators()
  for dev in backends
    asm, p = _mf_poisson(MatrixFreeAssembler, StructuredMesh("tri", (0., 0.), (1., 1.), (6, 7)))
    asm, p = dev(asm), dev(p)
    Uu = create_unknowns(asm)
    K, M = stiffness(asm, Uu, p), mass(asm, Uu, p)
    v = dev(_mf_vector(length(Uu)))
    op = LinearOperators.LinearOperator(K; symmetric = true)
    @test issymmetric(op)
    @test Array(op * v) ≈ Array(K * v)
    @test Array(op' * v) ≈ Array(K * v)
    # a combination as in implicit dynamics, both use the storage of the assembler
    @test Array((op + 3. * LinearOperators.LinearOperator(M)) * v) ≈ Array(K * v .+ 3. .* (M * v))
  end
  return nothing
end

# three dimensions, and elements that are not colored and add to the same dofs at once
function test_matrix_free_coloring()
  mesh = StructuredMesh("hex", (0., 0., 0.), (1., 1., 1.), (5, 4, 6))
  physics = Mechanics(ThreeDimensional())
  dbcs = [DirichletBC("displ_$c", (_, _) -> 0.; sideset_name = "left") for c in ("x", "y", "z")]
  setup(asm) = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)

  asm_s = SparseMatrixAssembler(VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "displ"))
  p_s = setup(asm_s)
  Uu_s = 1.e-3 .* _mf_unknowns(length(asm_s.dof.unknown_dofs))
  v_s = _mf_vector(length(Uu_s))
  assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
  K_s = stiffness(asm_s)

  for dev in backends, coloring in (DofColoring, NoColoring), (inplace, func) in (
    (false, stiffness), (true, stiffness_action!), (false, flux_tangent), (false, symmetric_flux_tangent)
  )
    V = FunctionSpace(mesh, H1Field, Lagrange; coloring = coloring)
    asm = MatrixFreeAssembler(
      VectorFunction(V, "displ"); use_inplace_methods = inplace, stiffness_operator = MatrixFreeOperator(func)
    )
    p = setup(asm)
    asm, p = dev(asm), dev(p)
    K = stiffness(asm, dev(Uu_s), p)
    @test Array(K * dev(v_s)) ≈ K_s * v_s
    @test Array(diag(K)) ≈ diag(K_s)
  end
  return nothing
end

# a nonlinear flux whose tangent only has major symmetry for c = 0
struct _MFNonlinear <: AbstractPhysics{2, 0, 0}
  c::Float64
end

@inline function _mf_stress(∇u::Tensor{2, 3, T, 9}, c) where T
  F = ∇u + one(Tensor{2, 3, Float64, 9})
  return F - inv(F)' + 0.3 * c * ∇u[1, 2] * dot(∇u, ∇u) + 0.1 * c * (∇u[1, 1] - 2. * ∇u[2, 1]) * one(Tensor{2, 3, Float64, 9})
end
@inline function _mf_kinematics(physics, interps, x_el, u_el)
  interps = map_interpolants(interps, x_el)
  ∇u = modify_field_gradients(PlaneStrain(), interpolate_field_gradients(physics, interps, u_el))
  return interps, ∇u, discrete_gradient(PlaneStrain(), interps.∇N_X)
end
@inline function FiniteElementContainers.residual(physics::_MFNonlinear, interps, x_el, t, dt, u_el, args...)
  interps, ∇u, G = _mf_kinematics(physics, interps, x_el, u_el)
  return interps.JxW * G * (extract_stress(PlaneStrain(), _mf_stress(∇u, physics.c)) - SVector{4, Float64}(0.05, 0., 0.1, 0.))
end
@inline function FiniteElementContainers.stiffness(physics::_MFNonlinear, interps, x_el, t, dt, u_el, args...)
  interps, ∇u, G = _mf_kinematics(physics, interps, x_el, u_el)
  return interps.JxW * G * extract_stiffness(PlaneStrain(), gradient(z -> _mf_stress(z, physics.c), ∇u)) * G'
end
@inline function FiniteElementContainers.flux_tangent(physics::_MFNonlinear, interps, x_el, t, dt, u_el, args...)
  interps, ∇u, _ = _mf_kinematics(physics, interps, x_el, u_el)
  return interps.JxW * extract_stiffness(PlaneStrain(), gradient(z -> _mf_stress(z, physics.c), ∇u))
end

function test_matrix_free_flux_tangent(func, c)
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (7, 6))
  physics = _MFNonlinear(c)
  dbcs = [DirichletBC("displ_$c", (_, _) -> 0.; sideset_name = "left") for c in ("x", "y")]
  setup(asm) = create_parameters(
    mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs, times = TimeStepper(0., 1., 1)
  )
  u = VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "displ")
  asm_s = SparseMatrixAssembler(u)
  p_s = setup(asm_s)
  n = length(asm_s.dof.unknown_dofs)
  Uu_s, v_s = 5.e-1 .* _mf_unknowns(n), _mf_vector(n)
  assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
  K_s = copy(stiffness(asm_s))
  @test isapprox(K_s, K_s'; rtol = 1.e-4) == iszero(c)
  assemble_stiffness!(asm_s, stiffness, 2. .* Uu_s, p_s)
  K_s2 = copy(stiffness(asm_s))
  @test !isapprox(K_s, K_s2; rtol = 1.e-4)
  # the same linear solver, since its tolerance limits the accuracy
  solver(asm) = NewtonSolver(IterativeLinearSolver(asm, :gmres; preconditioner = FEC.JacobiPreconditioner))
  evolve!(QuasiStaticIntegrator(solver(asm_s)), p_s)

  for dev in backends
    asm = MatrixFreeAssembler(u; stiffness_operator = MatrixFreeOperator(func))
    p = setup(asm)
    asm, p = dev(asm), dev(p)
    U, v = dev(copy(Uu_s)), dev(v_s)
    K = stiffness(asm, U, p)
    @test Array(K * v) ≈ K_s * v_s
    @test Array(diag(K)) ≈ diag(K_s)
    # the tangent is stored, and the next operator stores another one
    U .*= 2.
    @test Array(K * v) ≈ K_s * v_s
    K = stiffness(asm, U, p)
    @test Array(K * v) ≈ K_s2 * v_s
    @test Array(diag(K)) ≈ diag(K_s2)

    asm = MatrixFreeAssembler(u; stiffness_operator = MatrixFreeOperator(func))
    p = setup(asm)
    asm, p = dev(asm), dev(p)
    evolve!(QuasiStaticIntegrator(solver(asm)), p)
    @test Array(p.field.data) ≈ p_s.field.data rtol = 1.e-9
  end
  @test maximum(abs, p_s.field.data) > 1.e-3
  return nothing
end

_mul_allocations(y, A, x) = @allocated mul!(y, A, x)

# asm, p and K have the kernel stiffness
function test_stored_tangent_interface(mesh, func, asm, p, K)
  op = MatrixFreeOperator(func)
  asm_t, p_t = _mf_poisson(MatrixFreeAssembler, mesh; stiffness_operator = op)
  @test all(isconcretetype, fieldtypes(typeof(asm_t)))
  @test sizeof(eltype(asm_t.tangent_storage)) == 8 * (func === flux_tangent ? 4 : 3)
  Uu = K.Uu
  K_t = @inferred stiffness(asm_t, Uu, p_t)
  @test @inferred(K_t * Uu) ≈ K * Uu
  if Threads.nthreads() == 1
    y = copy(Uu)
    _mul_allocations(y, K_t, Uu)
    @test _mul_allocations(y, K_t, Uu) == 0
  end
  # only with its storage
  @test_throws ArgumentError MatrixFreeAction(op, asm, Uu, p)
  other = func === flux_tangent ? symmetric_flux_tangent : flux_tangent
  @test_throws ArgumentError MatrixFreeAction(MatrixFreeOperator(other), asm_t, Uu, p_t)
  return nothing
end

function test_matrix_free_interface()
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (4, 4))
  asm, p = _mf_poisson(MatrixFreeAssembler, mesh)
  Uu = create_unknowns(asm)
  # no abstract types, and all immutable
  @test isconcretetype(typeof(asm)) && !ismutable(asm)
  @test all(isconcretetype, fieldtypes(typeof(asm)))
  K = @inferred stiffness(asm, Uu, p)
  M = @inferred mass(asm, Uu, p)
  @test all(isconcretetype, fieldtypes(typeof(K)))
  @test K.Uu === Uu && K.p === p
  y = @inferred K * Uu
  @inferred diag(K)
  Uu .= 1.
  if Threads.nthreads() == 1
    _mul_allocations(y, M, Uu)
    @test _mul_allocations(y, M, Uu) == 0
  end

  @test isnothing(asm.tangent_storage)
  for func in (flux_tangent, symmetric_flux_tangent)
    test_stored_tangent_interface(mesh, func, asm, p, K)
  end
  # the operators also work with the storage of other assemblers
  asm_s, p_s = _mf_poisson(SparseMatrixAssembler, mesh)
  @test MatrixFreeAction(asm.stiffness_operator, asm_s, Uu, p_s) * Uu ≈ K * Uu
  @test_throws ArgumentError MatrixFreeAction(MatrixFreeOperator(flux_tangent), asm_s, Uu, p_s)

  @test FEC.has_robin_tangent(stiffness_action!)
  @test !any(FEC.has_robin_tangent, (mass, mass!, mass_action, mass_action!))
  @test occursin("MatrixFreeAction of stiffness", sprint(show, K))
  @test sprint(show, MatrixFreeOperator(mass_action)) == "MatrixFreeOperator of mass_action"
  @test occursin("MatrixFreeAssembler", sprint(show, asm))

  @test_throws ErrorException assemble_stiffness!(asm, stiffness, Uu, p)
  @test_throws ErrorException assemble_mass!(asm, mass, Uu, p)
  # only the action refers to the assembler
  @test fieldnames(MatrixFreeOperator) == (:func, :diagonal_func)
  @test isbits(asm.stiffness_operator)
  # can be created without a matrix, e.g. for its vectors
  for a in (asm, SparseMatrixAssembler(asm.dof.var; matrix_free = true))
    @test length(DirectLinearSolver(a).ΔUu) == length(a.residual_unknowns)
  end
  return nothing
end

@testset "Matrix-free assembler" begin
  mesh = UnstructuredMesh("./mesh/multi_block_mesh_quad4_tri3.g")
  V = FunctionSpace(mesh, H1Field, Lagrange)

  @testset "Poisson" begin
    test_matrix_free_operators(
      mesh, Poisson((X, _) -> X[1]), ScalarFunction(V, "u");
      dirichlet_bcs = [DirichletBC("u", (X, _) -> X[1]; sideset_name = "boundary")]
    )
  end

  @testset "Mechanics and Robin BCs" begin
    mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (5, 6))
    test_matrix_free_operators(
      mesh, Mechanics(PlaneStrain()), VectorFunction(FunctionSpace(mesh, H1Field, Lagrange), "displ");
      dirichlet_bcs = [DirichletBC("displ_x", (X, _) -> 0.01 * X[2]; sideset_name = "left")],
      robin_bcs = RobinBC[RobinBC("displ", _mf_flux, s) for s in ("right", "top")]
    )
  end

  @testset "Periodic BCs" begin
    mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (5, 6))
    u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
    # a jump of the field is not one of its variation
    test_matrix_free_operators(
      mesh, Poisson((X, _) -> X[1]), u;
      periodic_bcs = [
        PeriodicBC("u", "y", (_, _) -> 0.3, "left", "right"),
        PeriodicBC("u", "x", (_, _) -> 0., "bottom", "top")
      ]
    )

    asm_s = SparseMatrixAssembler(u)
    physics = Poisson((X, _) -> X[1])
    p_s = create_parameters(
      mesh, asm_s, physics, create_properties(physics);
      periodic_bcs = [PeriodicBC("u", "y", (_, _) -> 0., "left", "right")]
    )
    Uu_s = _mf_unknowns(length(asm_s.dof.unknown_dofs))
    Vu_s = _mf_vector(length(Uu_s))
    assemble_stiffness!(asm_s, stiffness, Uu_s, p_s)
    K = copy(stiffness(asm_s))
    for dev in backends
      asm, p, Uu, Vu = dev(asm_s), dev(p_s), dev(Uu_s), dev(Vu_s)
      assemble_matrix_action!(asm, stiffness, Uu, Vu, p)
      @test Array(hvp(asm, Vu)) ≈ K * Vu_s
      @test Array(hvp(asm, Vu)) ≈ K * Vu_s
      assemble_diagonal!(asm, stiffness, Uu, p)
      @test Array(diagonal(asm)) ≈ diag(K)
      assemble_vector!(asm, residual, Uu, p)
      R = Array(residual(asm))
      @test Array(residual(asm)) == R
    end
  end

  @testset "Solvers" test_matrix_free_solvers()
  @testset "Preconditioners" test_matrix_free_preconditioners()
  @testset "LinearOperators.jl" test_matrix_free_linear_operators()
  @testset "Coloring" test_matrix_free_coloring()
  @testset "Stored tangent, $func, c = $c" for (func, c) in (
    (flux_tangent, 1.), (flux_tangent, 0.), (symmetric_flux_tangent, 0.)
  )
    test_matrix_free_flux_tangent(func, c)
  end
  @testset "Interface" test_matrix_free_interface()
end
