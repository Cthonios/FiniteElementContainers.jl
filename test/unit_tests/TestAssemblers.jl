function _assembler_helper_mechanics()
  mesh_file = "./mesh/multi_block_mesh_quad4_tri3.g"
  mesh = UnstructuredMesh(mesh_file)
  V = FunctionSpace(mesh, H1Field, Lagrange)
  physics = Mechanics(PlaneStrain())
  props = create_properties(physics)
  u = VectorFunction(V, "displ")
  fixed(_, _) = 0.
  times = TimeStepper(0., 1., 1)
  return fixed, mesh, physics, props, times, u
end

function _assembler_helper_poisson()
  mesh_file = "./mesh/multi_block_mesh_quad4_tri3.g"
  mesh = UnstructuredMesh(mesh_file)
  V = FunctionSpace(mesh, H1Field, Lagrange) 
  f(X, _) = 2. * π^2 * sin(π * X[1]) * sin(π * X[2])
  bc_func(_, _) = 0.
  physics = Poisson(f)
  props = zeros(0)
  u = ScalarFunction(V, "u")
  return bc_func, f, mesh, physics, props, u
end

function test_sparse_matrix_gpu_trace()
  A = SparseMatrixCSC(rand(10, 10))
  trA_check = tr(A)

  if _check_functional_backend(:AMDGPU)
    A_gpu = adapt(ROCArray, A)
    trA = FiniteElementContainers._sptrace(A_gpu)
    @test trA ≈ trA_check
  elseif _check_functional_backend(:CUDA)
    A_gpu = adapt(CuArray, A)
    trA = FiniteElementContainers._sptrace(A_gpu)
    @test trA ≈ trA_check
  else
    return nothing
  end

  temp = rand(10, 10)
  A = SparseMatrixCSR(temp)
  trA_check = tr(A)

  if _check_functional_backend(:AMDGPU)
    A_gpu = AMDGPU.rocSPARSE.ROCSparseMatrixCSR(adapt(ROCArray, temp))
    trA = FiniteElementContainers._sptrace(A_gpu)
    @test trA ≈ trA_check
  elseif _check_functional_backend(:CUDA)
    A_gpu = CUDA.CUSPARSE.CuSparseMatrixCSR(adapt(CuArray, temp))
    trA = FiniteElementContainers._sptrace(A_gpu)
    @test trA ≈ trA_check
  else
    return nothing
  end
end

function test_assembler_consistency_poisson(bc_func, mesh, physics, props, u)
  dbcs = DirichletBC[
    DirichletBC("u", bc_func; sideset_name = "boundary")
  ]
  for dev in backends
    for sp_type in [:csc, :csr]
      for use_condensed in [false, true]
        asm_1 = SparseMatrixAssembler(
          u;
          sparse_matrix_type = sp_type,
          use_condensed = use_condensed,
          use_inplace_methods = false
        )
        asm_2 = SparseMatrixAssembler(
          u;
          sparse_matrix_type = sp_type,
          use_condensed = use_condensed,
          use_inplace_methods = true
        )

        p_1 = create_parameters(mesh, asm_1, physics, props; dirichlet_bcs=dbcs)
        p_2 = create_parameters(mesh, asm_2, physics, props; dirichlet_bcs=dbcs)
        FiniteElementContainers.initialize!(p_1)
        FiniteElementContainers.initialize!(p_2)

        if dev != cpu
          asm_1 = asm_1 |> dev
          asm_2 = asm_2 |> dev
          p_1 = p_1 |> dev
          p_2 = p_2 |> dev
        end

        U_1 = create_unknowns(asm_1)
        V_1 = create_unknowns(asm_1)
        U_2 = create_unknowns(asm_2)
        V_2 = create_unknowns(asm_2)
        temp = rand(length(V_2)) |> dev
        V_1 .= temp
        V_2 .= temp

        # test vector consistency
        assemble_vector!(asm_1, residual, U_1, p_1)
        assemble_vector!(asm_2, residual!, U_2, p_2)
        R_1 = residual(asm_1) |> copy
        R_2 = residual(asm_2) |> copy
        if dev != cpu
          R_1 = R_1 |> cpu
          R_2 = R_2 |> cpu
        end
        @test all(R_1 .≈ R_2)

        # test stiffness consistency
        assemble_stiffness!(asm_1, stiffness, U_1, p_1)
        assemble_stiffness!(asm_2, stiffness!, U_2, p_2)
        # @test all(stiffness(asm_1) .≈ stiffness(asm_2))
        K_1 = stiffness(asm_1) |> copy
        K_2 = stiffness(asm_2) |> copy
        if dev != cpu
          K_1 = K_1 |> cpu
          K_2 = K_2 |> cpu
        end
        # @test all(K_1 .≈ K_2)
        @test all(K_1 .≈ K_2)

        # test stiffness action consistency
        assemble_matrix_action!(asm_1, stiffness, U_1, V_1, p_1)
        assemble_matrix_action!(asm_2, stiffness_action!, U_2, V_2, p_2)
        Kv_1 = hvp(asm_1, V_1) |> copy
        Kv_2 = hvp(asm_2, V_2) |> copy
        if dev != cpu
          Kv_1 = Kv_1 |> cpu
          Kv_2 = Kv_2 |> cpu
        end
        @test all(Kv_1 .≈ Kv_2)

        # test mass consistency
        assemble_mass!(asm_1, mass, U_1, p_1)
        assemble_mass!(asm_2, mass!, U_2, p_2)
        M_1 = mass(asm_1) |> copy
        M_2 = mass(asm_2) |> copy
        if dev != cpu
          M_1 = M_1 |> cpu
          M_2 = M_2 |> cpu
        end
        # @test all(M_1 .≈ M_2)
        @test all(M_1 .≈ M_2)
        
        # mass action consistency
        assemble_matrix_action!(asm_1, mass, U_1, V_1, p_1)
        assemble_matrix_action!(asm_2, mass_action!, U_2, V_2, p_2)
        Mv_1 = hvp(asm_1, V_1) |> copy
        Mv_2 = hvp(asm_2, V_2) |> copy
        if dev != cpu
          Mv_1 = Mv_1 |> cpu
          Mv_2 = Mv_2 |> cpu
        end
        @test all(Mv_1 .≈ Mv_2)
      end
    end
  end
end

function test_assembler_consistency_mechanics(bc_func, mesh, physics, props, times, u)
  dbcs = DirichletBC[
    DirichletBC("displ_x", bc_func; sideset_name = "boundary")
    DirichletBC("displ_y", bc_func; sideset_name = "boundary")
  ]
  for dev in backends
    for sp_type in [:csc, :csr]
      for use_condensed in [false, true]
        asm_1 = SparseMatrixAssembler(
          u;
          sparse_matrix_type = sp_type,
          use_condensed = use_condensed,
          use_inplace_methods = false
        )
        asm_2 = SparseMatrixAssembler(
          u;
          sparse_matrix_type = sp_type,
          use_condensed = use_condensed,
          use_inplace_methods = true
        )
    
        p_1 = create_parameters(mesh, asm_1, physics, props; dirichlet_bcs = dbcs, times = times)
        p_2 = create_parameters(mesh, asm_2, physics, props; dirichlet_bcs = dbcs, times = times)
    
        if dev != cpu
          asm_1 = asm_1 |> dev
          asm_2 = asm_2 |> dev
          p_1 = p_1 |> dev
          p_2 = p_2 |> dev
        end
    
        FiniteElementContainers.initialize!(p_1)
        FiniteElementContainers.initialize!(p_2)
        U_1 = create_unknowns(asm_1)
        V_1 = create_unknowns(asm_1)
        U_2 = create_unknowns(asm_2)
        V_2 = create_unknowns(asm_2)
    
        # test vector consistency
        assemble_vector!(asm_1, residual, U_1, p_1)
      
        assemble_vector!(asm_2, residual!, U_2, p_2)
        R_1 = residual(asm_1) |> copy
        R_2 = residual(asm_2) |> copy
        if dev != cpu
          R_1 = R_1 |> cpu
          R_2 = R_2 |> cpu
        end
        @test all(R_1 .≈ R_2)
    
        # test stiffness consistency
        assemble_stiffness!(asm_1, stiffness, U_1, p_1)
        assemble_stiffness!(asm_2, stiffness!, U_2, p_2)
        K_1 = stiffness(asm_1) |> copy
        K_2 = stiffness(asm_2) |> copy
        if dev != cpu
          K_1 = K_1 |> cpu
          K_2 = K_2 |> cpu
        end
        @test all(isapprox.(K_1, K_2, atol = 1e-5, rtol = 1e-5)) # need large tol for this one for some reason maybe AD with symmetric stuff?
    
        # test stiffness action consistency
        assemble_matrix_action!(asm_1, stiffness, U_1, V_1, p_1)
        assemble_matrix_action!(asm_2, stiffness_action!, U_2, V_2, p_2)
        Kv_1 = hvp(asm_1, V_1) |> copy
        Kv_2 = hvp(asm_2, V_2) |> copy
        if dev != cpu
          Kv_1 = Kv_1 |> cpu
          Kv_2 = Kv_2 |> cpu
        end
        @test all(Kv_1 .≈ Kv_2)
    
        # test mass consistency
        assemble_mass!(asm_1, mass, U_1, p_1)
        assemble_mass!(asm_2, mass!, U_2, p_2)
        M_1 = mass(asm_1) |> copy
        M_2 = mass(asm_2) |> copy
        if dev != cpu
          M_1 = M_1 |> cpu
          M_2 = M_2 |> cpu
        end
        @test all(M_1 .≈ M_2)
        
        # mass action consistency
        assemble_matrix_action!(asm_1, mass, U_1, V_1, p_1)
        assemble_matrix_action!(asm_2, mass_action!, U_2, V_2, p_2)
        Mv_1 = hvp(asm_1, V_1) |> copy
        Mv_2 = hvp(asm_2, V_2) |> copy
        if dev != cpu
          Mv_1 = Mv_1 |> cpu
          Mv_2 = Mv_2 |> cpu
        end
        @test all(Mv_1 .≈ Mv_2)
      end
    end
  end
end

function test_matrix_free_action_poisson(bc_func, mesh, physics, props, u)
  dbcs = DirichletBC[
    DirichletBC("u", bc_func; sideset_name = "boundary")
  ]
  for dev in backends
    asm = SparseMatrixAssembler(u)
    p = create_parameters(mesh, asm, physics, props; dirichlet_bcs=dbcs)
    FiniteElementContainers.initialize!(p)
    Uu = create_unknowns(asm)
    Vu = create_unknowns(asm)
    fill!(Vu, 1.0)

    if dev != cpu
      p   = p   |> dev
      asm = asm |> dev
      Uu  = Uu  |> dev
      Vu  = Vu  |> dev
    end

    # stiffness: K·v via matrix path vs matrix-free path must agree
    assemble_matrix_action!(asm, stiffness, Uu, Vu, p)
    Kv_ref = copy(Array(hvp(asm, Vu)))
    assemble_matrix_free_action!(asm, stiffness_action, Uu, Vu, p)
    Kv_mf = Array(hvp(asm, Vu))
    @test Kv_mf ≈ Kv_ref

    # mass: M·v via matrix path vs matrix-free path must agree
    assemble_matrix_action!(asm, mass, Uu, Vu, p)
    Mv_ref = copy(Array(hvp(asm, Vu)))
    assemble_matrix_free_action!(asm, mass_action, Uu, Vu, p)
    Mv_mf = Array(hvp(asm, Vu))
    @test Mv_mf ≈ Mv_ref
  end
end

function test_matrix_free_action_mechanics(bc_func, mesh, physics, props, times, u)
  # Mechanics: vector problem, tests stiffness_action
  dbcs = DirichletBC[
    DirichletBC("displ_x", bc_func; sideset_name = "boundary")
    DirichletBC("displ_y", bc_func; sideset_name = "boundary")
  ]
  for dev in backends
    asm = SparseMatrixAssembler(u)
    p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs, times = times)
    FiniteElementContainers.initialize!(p)
    Uu = create_unknowns(asm)
    Vu = create_unknowns(asm)
    fill!(Vu, 1.0)

    if dev != cpu
      p   = p   |> dev
      asm = asm |> dev
      Uu  = Uu  |> dev
      Vu  = Vu  |> dev
    end

    assemble_matrix_action!(asm, stiffness, Uu, Vu, p)
    Kv_ref = copy(Array(hvp(asm, Vu)))
    assemble_matrix_free_action!(asm, stiffness_action, Uu, Vu, p)
    Kv_mf = Array(hvp(asm, Vu))
    @test Kv_mf ≈ Kv_ref
  end
end

function _hvp_allocations(assemble!::F1, asm, func::F2, Uu, Vu, p) where {F1, F2}
  assemble!(asm, func, Uu, Vu, p)
  hvp(asm, Vu)
  return @allocated begin
    assemble!(asm, func, Uu, Vu, p)
    hvp(asm, Vu)
  end
end

function test_matrix_action_allocations(bc_func, mesh, physics, props, times, u)
  # spawning tasks allocates, so this only holds for serial runs
  Threads.nthreads() == 1 || return nothing
  dbcs = DirichletBC[
    DirichletBC("displ_x", bc_func; sideset_name = "boundary")
    DirichletBC("displ_y", bc_func; sideset_name = "boundary")
  ]
  for use_condensed in [false, true]
    asm = SparseMatrixAssembler(u; use_condensed = use_condensed, use_inplace_methods = true)
    p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs, times = times)
    FiniteElementContainers.initialize!(p)
    Uu = create_unknowns(asm)
    Vu = create_unknowns(asm)
    @test _hvp_allocations(assemble_matrix_action!, asm, stiffness_action!, Uu, Vu, p) == 0
    @test _hvp_allocations(assemble_matrix_free_action!, asm, stiffness_action, Uu, Vu, p) == 0
  end
end

function _assembly_allocations(assemble!::F1, asm, func::F2, Uu, p) where {F1, F2}
  assemble!(asm, func, Uu, p)
  return @allocated assemble!(asm, func, Uu, p)
end

function test_assembly_allocations(bc_func, mesh, physics, props, times, u)
  # spawning tasks allocates, so this only holds for serial runs
  Threads.nthreads() == 1 || return nothing
  dbcs = DirichletBC[
    DirichletBC("displ_x", bc_func; sideset_name = "boundary")
    DirichletBC("displ_y", bc_func; sideset_name = "boundary")
  ]
  for use_condensed in [false, true], use_inplace in [false, true]
    asm = SparseMatrixAssembler(u; use_condensed = use_condensed, use_inplace_methods = use_inplace)
    p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs, times = times)
    FiniteElementContainers.initialize!(p)
    Uu = create_unknowns(asm)
    res_func, stiff_func = use_inplace ? (residual!, stiffness!) : (residual, stiffness)
    @test _assembly_allocations(assemble_vector!, asm, res_func, Uu, p) == 0
    @test _assembly_allocations(assemble_stiffness!, asm, stiff_func, Uu, p) == 0
  end
end

function test_as_matrix_free_mechanics(bc_func, mesh, physics, props, times, u)
  # as_matrix_free(asm) is the transfer-time companion of matrix_free=true:
  # a copy of a full assembler with the sparse pattern and matrix value
  # buffers replaced by empty placeholders, so that solvers running only
  # matrix-free operations on a device don't ship the dominant (and there
  # unused) part of the assembler's memory to it.
  dbcs = DirichletBC[
    DirichletBC("displ_x", bc_func; sideset_name = "boundary")
    DirichletBC("displ_y", bc_func; sideset_name = "boundary")
  ]

  # Assembled gold reference on the full CPU assembler.
  asm_full = SparseMatrixAssembler(u)
  p = create_parameters(mesh, asm_full, physics, props; dirichlet_bcs = dbcs, times = times)
  FiniteElementContainers.initialize!(p)
  Uu = create_unknowns(asm_full)
  assemble_stiffness!(asm_full, stiffness, Uu, p)
  K_ref = copy(stiffness(asm_full))
  d_ref = diag(K_ref)

  asm_mf = as_matrix_free(asm_full)

  # Matrix-side storage is stripped; everything else is shared, not copied.
  @test FiniteElementContainers._is_matrix_free(asm_mf)
  @test isempty(asm_mf.matrix_pattern.Is)
  @test isempty(asm_mf.mass_storage)
  @test isempty(asm_mf.stiffness_storage)
  @test asm_mf.dof === asm_full.dof
  @test asm_mf.vector_pattern === asm_full.vector_pattern
  @test asm_mf.constraint_storage === asm_full.constraint_storage
  @test asm_mf.residual_storage === asm_full.residual_storage
  @test asm_mf.stiffness_action_storage === asm_full.stiffness_action_storage

  # Idempotent on an already matrix-free assembler; original keeps its pattern.
  @test as_matrix_free(asm_mf) === asm_mf
  @test !FiniteElementContainers._is_matrix_free(asm_full)

  # Matrix assembly on the stripped assembler must fail loudly.
  @test_throws ErrorException assemble_stiffness!(asm_mf, stiffness, Uu, p)
  @test_throws ErrorException create_assembler_cache(
    asm_mf, FiniteElementContainers.AssembledMatrix()
  )

  # The matrix-free operations the stripped assembler exists for must still
  # match the assembled reference, on every available backend.
  for dev in backends
    asm_d = asm_mf |> dev
    p_d   = p      |> dev
    Uu_d = create_unknowns(asm_d)
    Vu_d = create_unknowns(asm_d)
    fill!(Vu_d, 1.0)

    assemble_matrix_free_action!(asm_d, stiffness_action, Uu_d, Vu_d, p_d)
    Kv = Array(hvp(asm_d, Vu_d))
    @test Kv ≈ K_ref * ones(length(Kv))

    assemble_diagonal!(asm_d, stiffness, Uu_d, p_d)
    @test Array(diagonal(asm_d)) ≈ d_ref
  end
end

function test_matrix_free_action_full_mechanics(bc_func, mesh, physics, props, times, u)
  # The contract on assemble_matrix_free_action_full!:
  #   (a) Equivalence to the assembled gold reference: on free rows the
  #       result equals (K_full · v_full)[free] for any v_full, including
  #       nonzero BC slots — this is the K_{f,BC}·v_BC cross-term that
  #       the free-DOF entry point silently drops.  (Tested with stiffness
  #       rather than mass only because the test Mechanics physics defines
  #       stiffness_action but not mass_action; the structural argument is
  #       identical for either operator.)
  #   (b) Reduction: when v_full has its BC slots zeroed, the full-DOF
  #       entry point reproduces the free-DOF entry point bit-for-bit.
  #
  # Reference path uses a sibling SparseMatrixAssembler constructed with
  # NO Dirichlet BCs.  In FEC, even the condensed sparsity pattern omits
  # entries that touch a Dirichlet DOF, so an assembled K from a
  # BC-equipped assembler has K_{f,BC} columns zeroed and matches the
  # buggy free-DOF action.  Removing the BCs forces the full element
  # scatter into the sparse matrix, giving the true K_full whose matvec
  # against v_full carries the cross-term we want to validate.  This is
  # the same trick used by test_lumped_mass_mechanics.
  dbcs = DirichletBC[
    DirichletBC("displ_x", bc_func; sideset_name = "boundary")
    DirichletBC("displ_y", bc_func; sideset_name = "boundary")
  ]
  for dev in backends
    # Reference assembler: no BCs → all DOFs are unknowns → full K
    asm_ref = SparseMatrixAssembler(u)
    p_ref = create_parameters(mesh, asm_ref, physics, props;
                              dirichlet_bcs = DirichletBC[], times = times)
    FiniteElementContainers.initialize!(p_ref)
    Uu_ref = create_unknowns(asm_ref)    # length = n_dofs

    # Path under test: BC-equipped non-condensed assembler.
    asm = SparseMatrixAssembler(u)
    p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs, times = times)
    FiniteElementContainers.initialize!(p)
    Uu = create_unknowns(asm)            # length = n_unknown

    if dev != cpu
      p_ref   = p_ref   |> dev
      asm_ref = asm_ref |> dev
      Uu_ref  = Uu_ref  |> dev
      p   = p   |> dev
      asm = asm |> dev
      Uu  = Uu  |> dev
    end

    # Deterministic v_full with NON-ZERO entries everywhere (in
    # particular at BC slots).
    n_dofs = length(p.field.data)
    v_full_h = collect(eltype(p.field.data), (1:n_dofs) ./ n_dofs)
    v_full   = v_full_h |> dev

    # Reference: no-BC assembly of K, then plain matvec against v_full.
    assemble_stiffness!(asm_ref, stiffness, Uu_ref, p_ref)
    K_full = stiffness(asm_ref)
    Kv_full_ref_h = Array(K_full * v_full)
    free_dofs = Array(asm.dof.unknown_dofs)
    Kv_free_ref = Kv_full_ref_h[free_dofs]

    # U_full is the current merged field state (BC slots populated by
    # initialize!).  Callers compute it as part of their integrator state.
    U_full = copy(p.field.data)

    # (a) Cross-term-aware action matches the assembled reference.
    assemble_matrix_free_action_full!(asm, stiffness_action, U_full, v_full, p)
    Kv_free_mf = Array(hvp(asm, Uu))
    # rtol = 1e-6 accommodates floating-point reordering between sparse
    # SpMV (reference) and per-element scatter (matrix-free).
    @test isapprox(Kv_free_mf, Kv_free_ref; rtol = 1e-6)

    # (b) Zeroing v_full's BC slots collapses the full-DOF path onto
    #     the free-DOF path.
    bc_dofs = Array(p.dirichlet_bcs.bc_cache.dofs)
    v_full_zeroBC_h = copy(v_full_h)
    v_full_zeroBC_h[bc_dofs] .= 0
    v_full_zeroBC = v_full_zeroBC_h |> dev
    Vu = v_full_h[free_dofs] |> dev    # same free-DOF entries as v_full

    assemble_matrix_free_action!(asm, stiffness_action, Uu, Vu, p)
    Kv_free_legacy = copy(Array(hvp(asm, Uu)))

    assemble_matrix_free_action_full!(asm, stiffness_action, U_full, v_full_zeroBC, p)
    Kv_free_full_zeroBC = Array(hvp(asm, Uu))
    @test Kv_free_full_zeroBC ≈ Kv_free_legacy

    # The difference between (a) and (b) is K_{f,BC}·v_BC: the
    # cross-term the free-DOF path drops.  Sanity-check it is nonzero
    # (this mesh has a Dirichlet boundary, so K_{f,BC} is supported).
    @test !isapprox(Kv_free_mf, Kv_free_full_zeroBC; atol=0)
  end
end

function test_lumped_mass_mechanics(bc_func, mesh, physics, props, times, u)
  # The contract on assemble_lumped_mass!:
  #   (a) On a fully-free DOF space, it equals the row sums of the
  #       full consistent mass matrix (partition of unity).
  #   (b) On a BC-restricted DOF space, it equals (a) restricted to
  #       the free DOFs — i.e., the per-element scatter is independent
  #       of which DOFs are subsequently extracted.
  #   (c) It differs from the legacy "M_red * 1_free" approach at
  #       free DOFs adjacent to constrained ones, because the latter
  #       drops contributions from the columns corresponding to
  #       constrained DOFs (this is the bug being fixed).
  dbcs = DirichletBC[
    DirichletBC("displ_x", bc_func; sideset_name = "boundary")
    DirichletBC("displ_y", bc_func; sideset_name = "boundary")
  ]
  for dev in backends
    # ---- (a) Partition-of-unity on a fully-free DOF space ----
    asm_full = SparseMatrixAssembler(
      u;
      sparse_matrix_type = :csc,
      use_condensed = false,
      use_inplace_methods = false,
    )
    p_full = create_parameters(mesh, asm_full, physics, props;
                                dirichlet_bcs = DirichletBC[], times = times)
    FiniteElementContainers.initialize!(p_full)
    if dev != cpu
      asm_full = asm_full |> dev
      p_full   = p_full |> dev
    end
    Uu_full = create_unknowns(asm_full)

    assemble_mass!(asm_full, mass, Uu_full, p_full)
    M_full_host = mass(asm_full) |> copy
    if dev != cpu
      M_full_host = M_full_host |> cpu
    end
    m_ref_full = vec(sum(M_full_host; dims = 2))

    assemble_lumped_mass!(asm_full, lumped_mass, Uu_full, p_full)
    m_lumped_full = lumped_mass(asm_full) |> copy
    if dev != cpu
      m_lumped_full = m_lumped_full |> cpu
    end

    @test length(m_lumped_full) == length(m_ref_full)
    @test all(isapprox.(m_lumped_full, m_ref_full, rtol = 1e-12, atol = 1e-14))

    # ---- (b) BC-restricted lumped mass equals (a) at free DOFs ----
    asm_bc = SparseMatrixAssembler(
      u;
      sparse_matrix_type = :csc,
      use_condensed = false,
      use_inplace_methods = false,
    )
    p_bc = create_parameters(mesh, asm_bc, physics, props;
                              dirichlet_bcs = dbcs, times = times)
    FiniteElementContainers.initialize!(p_bc)
    if dev != cpu
      asm_bc = asm_bc |> dev
      p_bc   = p_bc |> dev
    end
    Uu_bc = create_unknowns(asm_bc)

    assemble_lumped_mass!(asm_bc, lumped_mass, Uu_bc, p_bc)
    m_lumped_bc = lumped_mass(asm_bc) |> copy
    if dev != cpu
      m_lumped_bc = m_lumped_bc |> cpu
    end

    unk_host = asm_bc.dof.unknown_dofs |> copy
    if dev != cpu
      unk_host = unk_host |> cpu
    end

    @test length(m_lumped_bc) == length(unk_host)
    @test all(isapprox.(m_lumped_bc, m_ref_full[unk_host], rtol = 1e-12, atol = 1e-14))

    # ---- (c) Regression: differs from M_red * 1_free at the boundary ----
    assemble_mass!(asm_bc, mass, Uu_bc, p_bc)
    M_red_host = mass(asm_bc) |> copy
    if dev != cpu
      M_red_host = M_red_host |> cpu
    end
    m_buggy = vec(sum(M_red_host; dims = 2))
    # They must agree at interior DOFs (not adjacent to any boundary node)
    # and disagree at boundary-adjacent free DOFs.  The strong test is
    # simply that some entries disagree — for the standard test mesh,
    # several entries do.
    @test !all(isapprox.(m_lumped_bc, m_buggy, rtol = 1e-10, atol = 1e-14))
  end
end

function test_enzyme_safe_consistency(bc_func, mesh, physics, props, u)
  dbcs = DirichletBC[
    DirichletBC("u", bc_func; sideset_name = "boundary")
  ]
  asm = SparseMatrixAssembler(u; use_inplace_methods = true)
  p = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)
  FiniteElementContainers.initialize!(p)
  Uu = create_unknowns(asm)
  R1 = create_field(asm)
  R2 = create_field(asm)
  s1 = asm.scalar_quadrature_storage
  s2 = deepcopy(s1)
  FiniteElementContainers.assemble_quadrature_quantity!(s1, asm.vector_pattern, asm.dof, energy, Uu, p)
  assemble_vector!(R1, asm.matrix_pattern, asm.dof, residual!, Uu, p; use_inplace_methods = true)
  FiniteElementContainers.assemble_scalar_enzyme_safe!(s2, nothing, asm.dof, energy, Uu, p)
  FiniteElementContainers.assemble_vector_enzyme_safe!(R2, asm.matrix_pattern, asm.dof, residual!, Uu, p)
  @test all(s1 .≈ s2)
  @test all(R1 .≈ R2)
end

function test_element_storage_wrappers()
  # element local dof NF * (n - 1) + d is dof d of global node conn[n]
  field = H1Field(zeros(2, 5))
  conn = SVector{3, Int}(5, 2, 4)
  R_el = ElementVector(field, conn)
  @test size(R_el) == (6,)
  R_el[3] = 1.0
  @test field[1, 2] ≈ 1.0

  # += and -= accumulate into the global field and return the wrapper itself
  R_q = SVector{6, Float64}(1:6)
  R_old = R_el
  R_el += R_q
  @test R_el === R_old
  R_el -= 0.5 * R_q
  @test field[1, 5] ≈ 0.5
  @test field[2, 5] ≈ 1.0
  @test field[1, 2] ≈ 2.5
  @test field[2, 4] ≈ 3.0
  @test all(field[:, [1, 3]] .== 0.0)
  @test all(R_el .≈ (SVector{6, Float64}(0.0, 0.0, 1.0, 0.0, 0.0, 0.0) + 0.5 * R_q))

  # NF × NNPE static matrices are taken in column major, i.e. dof, order
  R_old = copy(reshape(field.data, 2, 5))
  R_el += SMatrix{2, 3, Float64, 6}(1:6)
  @test reshape(field.data, 2, 5)[:, [5, 2, 4]] ≈ R_old[:, [5, 2, 4]] + reshape(1.0:6.0, 2, 3)
  R_el -= SMatrix{2, 3, Float64, 6}(1:6)
  @test reshape(field.data, 2, 5) ≈ R_old
  @test_throws DimensionMismatch R_el + SMatrix{2, 2, Float64, 4}(1:4)

  # element 2 owns values 10:18, column major
  storage = zeros(3 * 9)
  K_el = ElementMatrix(storage, Val(3), 2)
  @test size(K_el) == (3, 3)
  K_el[2, 3] = 5.0
  @test storage[9 + 2 + 3 * 2] ≈ 5.0

  K_q = SMatrix{3, 3, Float64, 9}(1:9)
  K_old = K_el
  K_el += K_q
  @test K_el === K_old
  K_el -= 2.0 * K_q
  @test all(K_el .≈ -K_q + SMatrix{3, 3, Float64, 9}(0, 0, 0, 0, 0, 0, 0, 5.0, 0))
  @test all(storage[1:9] .== 0.0)
  @test all(storage[19:27] .== 0.0)
end

function test_map_interpolants()
  mesh = UnstructuredMesh("mesh/square_quad_mesh.g")
  V = FunctionSpace(mesh, H1Field, Lagrange)
  ref_fe = first(values(V.ref_fes))
  X_el = SVector{8, Float64}(0.0, 0.0, 2.0, 0.0, 2.0, 1.0, 0.0, 1.0)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    interps_gold = map_interpolants(FEC._cell_interpolants(ref_fe, q), X_el)
    @test interps.JxW ≈ interps_gold.JxW
    @test interps.∇N_X ≈ interps_gold.∇N_X
    @test interps.N ≈ interps_gold.N
  end
end

# compares the lazy contributions to G' * P, G' * K * G and kron(N * N', I)
# built from the static discrete gradient for one element
function _test_element_contributions(form, ::Val{NN}, ::Val{ND}) where {NN, ND}
  NF = ND
  NDOF = NN * NF
  N = SVector{NN, Float64}(rand(NN))
  ∇N_X = SMatrix{NN, ND, Float64, NN * ND}(rand(NN, ND))
  v_el = SVector{NDOF, Float64}(rand(NDOF))
  F = one(Tensor{2, 3, Float64, 9}) + 0.1 * rand(Tensor{2, 3, Float64, 9})
  P = rand(Tensor{2, 3, Float64, 9})
  A = rand(Tensor{4, 3, Float64, 81})
  σ = rand(SymmetricTensor{2, 3, Float64, 6})
  C = rand(SymmetricTensor{4, 3, Float64, 36})
  G = discrete_gradient(form, ∇N_X)
  conn = SVector{NN, Int}(1:NN)

  for (vals, gold) in ((P, G * extract_stress(form, P)),
                       (σ, G * extract_stress(form, convert(Tensor{2, 3, Float64, 9}, σ))))
    field = H1Field(zeros(NF, NN))
    R_el = ElementVector(field, conn)
    R_el += gradients_contribution(form, ∇N_X, 2.0 * vals)
    R_el -= gradients_contribution(form, ∇N_X, vals)
    @test vec(field.data) ≈ gold
  end

  for (vals, K_voigt) in ((A, extract_stiffness(form, A)),
                          (C, extract_stiffness(form, convert(Tensor{4, 3, Float64, 81}, C))))
    gold = G * K_voigt * G'
    storage = zeros(2 * NDOF * NDOF)
    K_el = ElementMatrix(storage, Val(NDOF), 2)
    K_el += gradients_and_gradients_contribution(form, ∇N_X, vals)
    @test K_el ≈ gold
    @test all(storage[1:NDOF * NDOF] .== 0.0)

    field = H1Field(zeros(NF, NN))
    Kv_el = ElementVector(field, conn)
    Kv_el += gradients_and_gradients_contribution(form, ∇N_X, vals) * v_el
    @test vec(field.data) ≈ gold * v_el
  end

  M_gold = kron(N * N', one(SMatrix{NF, NF, Float64, NF * NF}))
  storage = zeros(NDOF * NDOF)
  M_el = ElementMatrix(storage, Val(NDOF), 1)
  M_el += values_and_values_contribution(form, N, 3.0)
  @test M_el ≈ 3.0 * M_gold

  field = H1Field(zeros(NF, NN))
  Mv_el = ElementVector(field, conn)
  Mv_el += values_and_values_contribution(form, N, 3.0) * v_el
  Mv_el -= values_and_values_contribution(form, N, 1.0) * v_el
  @test vec(field.data) ≈ 2.0 * M_gold * v_el
end

# displacement on dofs 1 and 2 coupled to a scalar field on dof 3, against
# dense loops over K_(a,i)(b,k)
function test_coupled_element_contributions()
  NN, ND, NF = 4, 2, 3
  NDOF = NN * NF
  form = PlaneStrain{NF}()
  N = SVector{NN, Float64}(rand(NN))
  ∇N_X = SMatrix{NN, ND, Float64, NN * ND}(rand(NN, ND))
  v_el = SVector{NDOF, Float64}(rand(NDOF))
  P, B, G = rand(Tensor{2, 3, Float64, 9}), rand(Tensor{2, 3, Float64, 9}), rand(Tensor{2, 3, Float64, 9})
  A = rand(Tensor{4, 3, Float64, 81})
  q, h = rand(Vec{3, Float64}), rand(Vec{3, Float64})
  f, c, κ = rand(), rand(), rand()
  dof(a, i) = NF * (a - 1) + i

  R_gold = zeros(NDOF)
  K_gold = zeros(NDOF, NDOF)
  for a in 1:NN
    for i in 1:ND
      R_gold[dof(a, i)] = sum(P[i, J] * ∇N_X[a, J] for J in 1:ND)
    end
    R_gold[dof(a, 3)] = f * N[a] + sum(q[J] * ∇N_X[a, J] for J in 1:ND)
    for b in 1:NN
      for i in 1:ND, k in 1:ND
        K_gold[dof(a, i), dof(b, k)] = sum(∇N_X[a, J] * A[i, J, k, L] * ∇N_X[b, L] for J in 1:ND, L in 1:ND)
      end
      for i in 1:ND
        K_gold[dof(a, i), dof(b, 3)] = sum(B[i, J] * ∇N_X[a, J] for J in 1:ND) * N[b]
        K_gold[dof(a, 3), dof(b, i)] = N[a] * sum(B[i, L] * ∇N_X[b, L] for L in 1:ND)
      end
      K_gold[dof(a, 3), dof(b, 3)] = c * N[a] * N[b] +
        sum(h[J] * (N[a] * ∇N_X[b, J] + ∇N_X[a, J] * N[b]) for J in 1:ND) +
        sum(∇N_X[a, J] * (G[J, L] + κ * (J == L)) * ∇N_X[b, L] for J in 1:ND, L in 1:ND)
    end
  end

  contributions = (
    gradients_and_gradients_contribution(form, ∇N_X, A),
    gradients_and_values_contribution(form, ∇N_X, N, B; col_dof_start = 3),
    values_and_gradients_contribution(form, N, ∇N_X, B; row_dof_start = 3),
    values_and_values_contribution(form, N, c; row_dof_start = 3, col_dof_start = 3),
    gradients_and_values_contribution(form, ∇N_X, N, h; row_dof_start = 3, col_dof_start = 3),
    values_and_gradients_contribution(form, N, ∇N_X, h; row_dof_start = 3, col_dof_start = 3),
    gradients_and_gradients_contribution(form, ∇N_X, G; row_dof_start = 3, col_dof_start = 3),
    gradients_and_gradients_contribution(form, ∇N_X, κ; row_dof_start = 3, col_dof_start = 3)
  )
  K_el = ElementMatrix(zeros(NDOF * NDOF), Val(NDOF), 1)
  field = H1Field(zeros(NF, NN))
  Kv_el = ElementVector(field, SVector{NN, Int}(1:NN))
  for c_q in contributions
    K_el += c_q
    Kv_el += c_q * v_el
  end
  @test K_el ≈ K_gold
  @test vec(field.data) ≈ K_gold * v_el

  field = H1Field(zeros(NF, NN))
  R_el = ElementVector(field, SVector{NN, Int}(1:NN))
  R_el += gradients_contribution(form, ∇N_X, P)
  R_el += values_contribution(form, N, f; dof_start = 3)
  R_el += gradients_contribution(form, ∇N_X, q; dof_start = 3)
  @test vec(field.data) ≈ R_gold

  # vector valued sources on consecutive fields
  field = H1Field(zeros(NF, NN))
  R_el = ElementVector(field, SVector{NN, Int}(1:NN))
  R_el += values_contribution(form, N, SVector{2, Float64}(1.0, 2.0); dof_start = 2)
  R_data = reshape(field.data, NF, NN)
  @test all(R_data[1, :] .== 0.0)
  @test R_data[2, :] ≈ N
  @test R_data[3, :] ≈ 2.0 * N

  # a block that does not fit in the fields
  @test_throws BoundsError gradients_contribution(form, ∇N_X, P; dof_start = 3)
end

function test_element_contributions()
  _test_element_contributions(PlaneStrain(), Val(4), Val(2))
  _test_element_contributions(ThreeDimensional(), Val(8), Val(3))
  test_coupled_element_contributions()
end

# element level sparse vector storage must give the same residual as a
# dense field, on a mesh with blocks of different element types
function test_sparse_vector_consistency(mesh, physics, props, u, dbcs)
  for use_condensed in (false, true), use_inplace in (false, true)
    kwargs = (; use_condensed = use_condensed, use_inplace_methods = use_inplace)
    asm_d = SparseMatrixAssembler(u; kwargs...)
    asm_s = SparseMatrixAssembler(u; use_sparse_vector = true, kwargs...)
    p_d = create_parameters(mesh, asm_d, physics, props; dirichlet_bcs = dbcs)
    p_s = create_parameters(mesh, asm_s, physics, props; dirichlet_bcs = dbcs)
    Uu = create_unknowns(asm_d)
    Uu .= 1.e-3 .* sin.(1:length(Uu))
    func = use_inplace ? residual! : residual

    assemble_vector!(asm_d, func, Uu, p_d)
    R_d = copy(residual(asm_d))
    assemble_vector!(asm_s, func, copy(Uu), p_s)
    R_s = Vector(residual(asm_s))

    if use_condensed
      ids = asm_d.dof.unknown_dofs
      @test R_s[ids] ≈ R_d[ids]
    else
      @test R_s ≈ R_d
    end
  end
end

@testset "Assemblers" begin
  # custom math kernel tests
  test_sparse_matrix_gpu_trace()
  test_element_storage_wrappers()
  test_map_interpolants()
  test_element_contributions()

  # mechanics tests
  bc_func, mesh, physics, props, times, u = _assembler_helper_mechanics()
  test_assembler_consistency_mechanics(bc_func, mesh, physics, props, times, u)
  test_matrix_free_action_mechanics(bc_func, mesh, physics, props, times, u)
  test_matrix_action_allocations(bc_func, mesh, physics, props, times, u)
  test_assembly_allocations(bc_func, mesh, physics, props, times, u)
  test_as_matrix_free_mechanics(bc_func, mesh, physics, props, times, u)
  test_matrix_free_action_full_mechanics(bc_func, mesh, physics, props, times, u)
  test_lumped_mass_mechanics(bc_func, mesh, physics, props, times, u)
  test_sparse_vector_consistency(mesh, physics, props, u, DirichletBC[
    DirichletBC("displ_x", bc_func; sideset_name = "boundary"),
    DirichletBC("displ_y", bc_func; sideset_name = "boundary")
  ])
  # test_enzyme_safe_consistency(bc_func, mesh, physics, props, u)

  # poisson tests
  bc_func, f, mesh, physics, props, u = _assembler_helper_poisson()
  test_assembler_consistency_poisson(bc_func, mesh, physics, props, u)
  test_matrix_free_action_poisson(bc_func, mesh, physics, props, u)
  test_enzyme_safe_consistency(bc_func, mesh, physics, props, u)
  test_sparse_vector_consistency(mesh, physics, props, u, DirichletBC[
    DirichletBC("u", bc_func; sideset_name = "boundary")
  ])
end
