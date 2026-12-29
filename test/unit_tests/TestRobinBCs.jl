# nonlinear with a nonsymmetric tangent
_robin_flux(x, t, u::SVector{2}) =
  SVector(1. + 2. * u[1] + 3. * u[2] + u[1]^2, 2. - u[1] + 4. * u[2] + u[1] * u[2])
_robin_flux(x, t, u::SVector{3}) =
  SVector(1. + 2. * u[1] + 3. * u[2], 2. - u[1] + 4. * u[2] * u[3], 3. + u[3]^2)

# only the Robin contributions are assembled
function _robin_residual(asm, Uu, p)
  fill!(asm.residual_storage, 0.)
  FEC.assemble_vector_robin_bc!(asm, Uu, p)
  return copy(FEC.residual(asm))
end

function _robin_stiffness(asm, Uu, p)
  fill!(asm.stiffness_storage, 0.)
  FEC.assemble_matrix_robin_bc!(asm, Uu, p)
  return FEC.stiffness(asm)
end

function test_robin_assembly(mesh, form, ssets, measure)
  V = FunctionSpace(mesh, H1Field, Lagrange)
  physics = Mechanics(form)
  asm = SparseMatrixAssembler(VectorFunction(V, "displ"))
  rbcs = RobinBC[RobinBC("displ", _robin_flux, sset) for sset in ssets]
  p = create_parameters(mesh, asm, physics, create_properties(physics); robin_bcs = rbcs)
  NF = size(mesh.nodal_coords, 1)

  # at u = 0 the total flux is the constant part times the measure of the sides
  Uu = create_unknowns(asm)
  R = reshape(_robin_residual(asm, Uu, p), NF, :)
  @test vec(sum(R; dims = 2)) ≈ measure .* (1:NF)

  # central differences are exact for a quadratic flux
  Uu .= sin.(1:length(Uu))
  Vu = cos.(1:length(Uu))
  K = _robin_stiffness(asm, Uu, p)
  dR = (_robin_residual(asm, Uu .+ Vu, p) .- _robin_residual(asm, Uu .- Vu, p)) ./ 2
  @test K * Vu ≈ dR
  @test !(K ≈ K')

  R = _robin_residual(asm, Uu, p)
  for dev in filter(!=(cpu), backends)
    asm_dev, p_dev, Uu_dev = dev(asm), dev(p), dev(Uu)
    @test Array(_robin_residual(asm_dev, Uu_dev, p_dev)) ≈ R
    _robin_stiffness(asm_dev, Uu_dev, p_dev)
    @test Array(asm_dev.stiffness_storage) ≈ asm.stiffness_storage
  end
end

@testset "Robin BCs" begin
  for elem_type in ("quad", "tri")
    mesh = StructuredMesh(elem_type, (0., 0.), (1., 1.), (4, 5))
    test_robin_assembly(mesh, PlaneStrain(), ("left", "right", "bottom", "top"), 4.)
  end

  for elem_type in ("hex", "tet")
    mesh = StructuredMesh(elem_type, (0., 0., 0.), (1., 1., 1.), (3, 4, 5))
    ssets = ("left", "right", "bottom", "top", "back", "front")
    test_robin_assembly(mesh, ThreeDimensional(), ssets, 6.)
  end

  if "--test-gmsh" in ARGS
    # elements with several sides in the side set
    test_robin_assembly(UnstructuredMesh("gmsh/cube_hex.geo"), ThreeDimensional(), ("boundary",), 6.)
  end

  # no Robin BC on the first block and two on the third
  mktempdir() do dir
    mesh = UnstructuredMesh(write_three_block_mesh(joinpath(dir, "three_block.g")))
    test_robin_assembly(mesh, PlaneStrain(), first.(BLOCK_SIDE_SETS), 3.)
  end
end
