function _sparsity_pattern_problem(elem_type, vector, sparse_matrix_type, use_condensed)
  ND = elem_type == "hex" ? 3 : 2
  mesh = StructuredMesh(
    elem_type, ntuple(_ -> 0., ND), ntuple(_ -> 1., ND), ntuple(i -> 4 + i, ND)
  )
  V = FunctionSpace(mesh, H1Field, Lagrange)
  if vector
    u = VectorFunction(V, "u")
    physics = Mechanics(ND == 3 ? ThreeDimensional() : PlaneStrain())
    names = ("u_x", "u_y")
  else
    u = ScalarFunction(V, "u")
    physics = Poisson((X, _) -> 1.)
    names = ("u",)
  end
  dbcs = DirichletBC[DirichletBC(name, (_, _) -> 0.; nodeset_name = "left") for name in names]
  asm = SparseMatrixAssembler(
    u; sparse_matrix_type = sparse_matrix_type, use_condensed = use_condensed
  )
  p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
  return asm, p, create_unknowns(asm)
end

function test_compressed_matrix_pattern(elem_type, vector, sparse_matrix_type, use_condensed)
  asm, p, Uu = _sparsity_pattern_problem(elem_type, vector, sparse_matrix_type, use_condensed)
  assemble_stiffness!(asm, FEC.stiffness, Uu, p)

  # before any constraint adjustment, which is done in place
  type = FEC._sparse_matrix_type(asm)
  K = copy(FEC._sparse_matrix_stiffness(asm, asm.stiffness_storage))
  pattern = FEC.CompressedMatrixPattern(asm.matrix_pattern, size(K, 1), type)
  K_c = FEC._sparse_matrix(pattern, type, asm.stiffness_storage, pattern.nzval_stiffness)
  @test size(K_c) == size(K)
  @test nnz(K_c) == nnz(K)
  @test nnz(K_c) < length(pattern.sources)
  @test nonzeros(K_c) ≈ nonzeros(K)
  @test K_c * ones(size(K, 2)) ≈ K * ones(size(K, 2))

  # new values refill the same arrays
  asm.stiffness_storage .*= 2.
  K_2 = FEC._sparse_matrix(pattern, type, asm.stiffness_storage, pattern.nzval_stiffness)
  @test nonzeros(K_2) === nonzeros(K_c)
  @test nonzeros(K_2) ≈ 2. * nonzeros(K)
end

function test_mass_storage_is_lazy()
  asm, p, Uu = _sparsity_pattern_problem("quad", false, :csc, false)
  assemble_stiffness!(asm, FEC.stiffness, Uu, p)
  @test isempty(getfield(asm, :mass_storage))
  # usable before any mass matrix has been assembled
  @test iszero(@inferred (a -> a.mass_storage)(asm))
  @test length(asm.mass_storage) == length(asm.stiffness_storage)
  @test size(FEC.mass(asm)) == size(FEC.stiffness(asm))
  @test iszero(nonzeros(FEC.mass(asm)))
  assemble_mass!(asm, FEC.mass, Uu, p)
  @test length(asm.mass_storage) == length(asm.stiffness_storage)
  @test sum(asm.mass_storage) ≈ 1.

  asm_mf = as_matrix_free(asm)
  @test isempty(FEC.mass(asm_mf).nzval)
  @test isempty(asm_mf.mass_storage)
end

function test_matrix_pattern_is_lazy()
  V = FunctionSpace(StructuredMesh("quad", (0., 0.), (1., 1.), (5, 6)), H1Field, Lagrange)
  u = VectorFunction(V, "u")
  asm = SparseMatrixAssembler(u)
  @test !FEC._is_matrix_free(asm)
  @test FEC._is_unbuilt(getfield(asm, :matrix_pattern))

  # without any boundary conditions it is built when read
  expected = FEC.SparseMatrixPattern(asm.dof, asm.dof)
  pattern = @inferred (a -> a.matrix_pattern)(asm)
  for name in (:Is, :Js, :unknown_dofs, :block_start_indices, :max_entries)
    @test getfield(pattern, name) == getfield(expected, name)
  end
  @test size(FEC.stiffness(asm)) == (length(asm.dof), length(asm.dof))

  # with them it is built once, and changing them starts from all of the entries
  asm, _, _ = _sparsity_pattern_problem("quad", true, :csc, false)
  pattern = getfield(asm, :matrix_pattern)
  @test !FEC._is_unbuilt(pattern)
  n_entries = length(pattern.Is)
  ddofs = copy(asm.dof.dirichlet_dofs)

  # every dof fixed is neither matrix free nor unbuilt
  update_dofs!(asm.dof, collect(1:length(asm.dof)), Int[], Int[])
  all_dofs = collect(1:length(asm.dof))
  FEC._update_dofs!(pattern, asm.dof, all_dofs, Int[], asm.dof, all_dofs, Int[])
  @test isempty(asm.matrix_pattern.Is)
  @test !FEC._is_matrix_free(asm)

  update_dofs!(asm.dof, ddofs, Int[], Int[])
  FEC._update_dofs!(pattern, asm.dof, ddofs, Int[], asm.dof, ddofs, Int[])
  @test length(asm.matrix_pattern.Is) == n_entries
end

function test_gpu_matrices_match_cpu(dev, elem_type, vector, sparse_matrix_type, use_condensed)
  asm, p, Uu = _sparsity_pattern_problem(elem_type, vector, sparse_matrix_type, use_condensed)
  asm_dev, p_dev, Uu_dev = asm |> dev, p |> dev, Uu |> dev
  @test asm_dev.matrix_pattern isa FEC.CompressedMatrixPattern

  for (assemble!, kernel, matrix) in (
    (assemble_stiffness!, FEC.stiffness, FEC.stiffness), (assemble_mass!, FEC.mass, FEC.mass)
  )
    # the second pass checks that a refill does not accumulate
    for _ in 1:2
      assemble!(asm, kernel, Uu, p)
      assemble!(asm_dev, kernel, Uu_dev, p_dev)
      A, A_dev = matrix(asm), matrix(asm_dev)
      @test size(A_dev) == size(A)
      @test nnz(A_dev) == nnz(A)
      @test Array(nonzeros(A_dev)) ≈ nonzeros(A)
      @test FEC._sptrace(A_dev) ≈ FEC._sptrace(A)
      v = ones(size(A, 2))
      @test Array(A_dev * (v |> dev)) ≈ A * v
    end
  end
end

function test_gpu_trace_with_duplicates(dev)
  # the (1, 1) entry is stored twice, as 1 and 2
  ptr, inds = Int32[1, 4, 5] |> dev, Int32[1, 1, 2, 2] |> dev
  nzval = [1., 2., 5., 4.] |> dev
  backend = KA.get_backend(nzval)
  for constructor in (FEC._csc_matrix_constructor, FEC._csr_matrix_constructor)
    A = constructor(backend)(ptr, inds, nzval, (2, 2))
    @test nnz(A) == 4
    @test FEC._sptrace(A) ≈ 7.
  end
end

@testset "Sparsity patterns" begin
  cases = Iterators.product(("quad", "tri", "hex"), (false, true), (:csc, :csr), (false, true))
  for case in cases
    test_compressed_matrix_pattern(case...)
  end
  test_mass_storage_is_lazy()
  test_matrix_pattern_is_lazy()
  for dev in filter(!=(cpu), backends)
    test_gpu_trace_with_duplicates(dev)
    for case in cases
      test_gpu_matrices_match_cpu(dev, case...)
    end
  end
end
