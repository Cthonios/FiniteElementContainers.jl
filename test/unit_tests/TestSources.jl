# The total of the assembled sources is -∑ scale * ∫ x dV over the blocks, which
# differs between blocks so that a dropped or mismatched source is visible
function test_source_assembly(mesh, blocks, moments)
  V = FunctionSpace(mesh, H1Field, Lagrange)
  physics = Poisson((_, _) -> 0.)
  asm = SparseMatrixAssembler(ScalarFunction(V, "u"))
  scales = 10. .^ (0:length(blocks) - 1)
  sources = Source[
    Source("u", (x, t) -> SVector(scale * x[1]), block) for (scale, block) in zip(scales, blocks)
  ]
  p = create_parameters(mesh, asm, physics, create_properties(physics); sources = sources)

  inactive = trues(size(mesh.nodal_coords, 2))
  for block in blocks
    inactive[vec(mesh.element_conns[block])] .= false
  end

  for dev in backends
    asm_dev, p_dev = dev == cpu ? (asm, p) : (dev(asm), dev(p))
    FEC.update_bc_values!(p_dev, asm_dev)
    fill!(asm_dev.residual_storage, 0.)
    assemble_vector_source!(asm_dev, create_unknowns(asm_dev), p_dev)
    R = Array(asm_dev.residual_storage.data)
    @test sum(R) ≈ -dot(scales, moments)
    @test all(iszero, R[inactive])
  end
end

@testset "Sources" begin
  # the blocks cover 0 < x < 1, 1 < x < 3 and 3 < x < 6
  mktempdir() do dir
    mesh = UnstructuredMesh(write_three_block_mesh(joinpath(dir, "three_block.g")))
    test_source_assembly(mesh, ("b2",), (4.,))
    test_source_assembly(mesh, ("b3", "b2", "b3"), (13.5, 4., 13.5))
    test_source_assembly(mesh, ("b1", "b2", "b3"), (0.5, 4., 13.5))
  end

  # blocks with different element types
  mesh = UnstructuredMesh("mesh/multi_block_mesh_quad4_tri3.g")
  X = mesh.nodal_coords
  conns = mesh.element_conns["block_2"]
  moment_2 = sum(eachcol(conns)) do conn
    det(X[:, conn[2:3]] .- X[:, conn[1]]) / 2 * sum(X[1, conn]) / 3
  end
  test_source_assembly(mesh, ("block_2", "block_1"), (moment_2, 0.5 - moment_2))
end
