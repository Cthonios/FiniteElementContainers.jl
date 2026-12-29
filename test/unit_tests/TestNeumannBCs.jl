# each side set has its own flux so that a dropped or mismatched BC is visible
function test_neumann_assembly(mesh, ssets, measures)
  V = FunctionSpace(mesh, H1Field, Lagrange)
  physics = Poisson((_, _) -> 0.)
  asm = SparseMatrixAssembler(ScalarFunction(V, "u"))
  fluxes = 10. .^ (0:length(ssets) - 1)
  nbcs = NeumannBC[
    NeumannBC("u", (x, t) -> SVector(flux), sset) for (flux, sset) in zip(fluxes, ssets)
  ]
  p = create_parameters(mesh, asm, physics, create_properties(physics); neumann_bcs = nbcs)

  for dev in backends
    asm_dev, p_dev = dev == cpu ? (asm, p) : (dev(asm), dev(p))
    FEC.update_bc_values!(p_dev, asm_dev)
    fill!(asm_dev.residual_storage, 0.)
    assemble_vector_neumann_bc!(asm_dev, create_unknowns(asm_dev), p_dev)
    @test sum(Array(asm_dev.residual_storage.data)) ≈ dot(fluxes, measures)
  end
end

@testset "Neumann BCs" begin
  for elem_type in ("quad", "tri")
    mesh = StructuredMesh(elem_type, (0., 0.), (2., 3.), (4, 5))
    test_neumann_assembly(mesh, ("left", "right", "bottom", "top"), (3., 3., 2., 2.))
  end

  for elem_type in ("hex", "tet")
    mesh = StructuredMesh(elem_type, (0., 0., 0.), (2., 3., 5.), (3, 4, 5))
    ssets = ("left", "right", "bottom", "top", "back", "front")
    test_neumann_assembly(mesh, ssets, (15., 15., 10., 10., 6., 6.))
  end

  if "--test-gmsh" in ARGS
    # elements with several sides in the side set
    test_neumann_assembly(UnstructuredMesh("gmsh/cube_hex.geo"), ("boundary",), (6.,))
  end

  # no Neumann BC on the first block and two on the third
  mktempdir() do dir
    mesh = UnstructuredMesh(write_three_block_mesh(joinpath(dir, "three_block.g")))
    test_neumann_assembly(mesh, first.(BLOCK_SIDE_SETS), (1., 1., 1.))
  end
end
