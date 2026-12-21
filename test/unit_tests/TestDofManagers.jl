function _dof_manager_helper()
  mesh = UnstructuredMesh("mesh/square_quad_mesh.g")
  fspace = FunctionSpace(mesh, H1Field, Lagrange)
  return fspace
end

# @testitem "DofManager - test_dof_constructors" setup=[DofHelper] begin
function test_dof_constructors(fspace)
  # TODO this could be made more complicated
  u = ScalarFunction(fspace, "u")
  # v = ScalarFunction(fspace, :v)
  # w = VectorFunction(fspace, :w)
  dof = DofManager(u)
  # dof = DofManager(u, v)
  # dof = DofManager(u, v, w)
  @show dof
end

function test_dof_methods(fspace)
  u = VectorFunction(fspace, "u")
  dof1 = DofManager(u)
  # @test eltype(dof1) == Int64
  # @test FiniteElementContainers.num_dofs_per_node(dof1) == 2
  # @test FiniteElementContainers.num_nodes(dof1) == 16641
  @test size(dof1) == (2, 16641)
  @test length(dof1) == 2 * 16641
  U = create_field(dof1)
  @test size(U) == (2, 16641)
end

# function test_bc_ids(mesh)
#   nsets = nodeset.((mesh,), [1, 2, 3, 4])
#   nsets = map(nset -> convert.(Int64, nset), nsets)
#   dof = DofManager(mesh, 1)
#   bc_dofs = FiniteElementContainers.bc_ids(dof, nsets, [1, 1, 1, 1])
# end

# function test_update_unknown_dofs(mesh)
#   nsets = nodeset.((mesh,), [1, 2, 3, 4])
#   nsets = map(nset -> convert.(Int64, nset), nsets)
#   dof = DofManager(mesh, 1)
#   bc_dofs = FiniteElementContainers.bc_ids(dof, nsets, [1, 1, 1, 1])
#   update_unknown_dofs!(dof)
#   @test size(dof.unknown_dofs) == (16641,)
#   # here bc_nodes are the same as bc dofs
#   update_unknown_dofs!(dof, bc_dofs)
#   @test size(dof.unknown_dofs) == (16641 - length(bc_dofs),)
#   dof = DofManager(mesh, 2)  
#   bc_dofs = FiniteElementContainers.bc_ids(dof, nsets, [1, 1, 2, 2])
#   update_unknown_dofs!(dof)
#   @test size(dof.unknown_dofs) == (2 * 16641,)
#   update_unknown_dofs!(dof, bc_dofs)
#   @test size(dof.unknown_dofs) == (2 * 16641 - length(bc_dofs),)
# end

# function test_dof_correctness()
#   dof = DofManager{Vector{Float64}}(2, 10)
#   update_unknown_dofs!(dof)
#   update_unknown_dofs!(dof, [2, 4, 8, 11, 13])
#   Uu = create_unknowns(dof)
#   @test size(Uu) == (15,)
#   U = create_fields(dof)
#   @test size(U) == (2, 10)
#   Uu .= rand(Float64, size(Uu))
#   update_fields!(U, dof, Uu)
#   @test U[dof.unknown_dofs] ≈ Uu
#   @test FiniteElementContainers.num_unknowns(dof) == 15
#   @test FiniteElementContainers.num_bcs(dof) == 5
# end

# one dof per facet and component
function test_dof_hdiv(mesh, sset_names)
  topology = FEC.MeshTopology(mesh)
  NF = length(topology.facets)
  V = FunctionSpace(mesh, HdivField, Lagrange)
  @test num_entities(V) == NF
  for u in (ScalarFunction(V, "flux"), VectorFunction(V, "flux"))
    ND = num_fields(u)
    dof = DofManager(u)
    @test size(dof) == (ND, NF)
    U = create_field(dof)
    @test U isa HdivField
    @test size(U) == (ND, NF)

    # all sides of the side sets are on the boundary of these meshes
    var_name = last(names(u))
    dbcs = [DirichletBC(var_name, (x, t) -> 0.; sideset_name = name) for name in sset_names]
    ddofs = dirichlet_dofs(mesh, dof, dbcs)
    @test issorted(ddofs) && allunique(ddofs)
    @test length(ddofs) == sum(name -> length(mesh.sideset_sides[name]), sset_names)
    @test all(==(ND), mod1.(ddofs, ND))
    facets = cld.(ddofs, ND)
    @test issubset(facets, FEC.boundary_facets(topology))
    nodes = reduce(union, [mesh.sideset_nodes[name] for name in sset_names])
    @test all(f -> issubset(topology.facets.vertices[f], nodes), facets)

    update_dofs!(dof, ddofs, Int[], Int[])
    @test size(dof) == (ND, NF)
    Uu = create_unknowns(dof)
    @test length(Uu) == ND * NF - length(ddofs)
    Uu .= eachindex(Uu)
    update_field_unknowns!(U, dof, Uu)
    @test U.data[dof.unknown_dofs] == Uu
    @test all(iszero, U.data[ddofs])
  end

  # what would use the nodes instead of the facets
  u = ScalarFunction(V, "flux")
  dof = DofManager(u)
  func(x, t) = 0.
  name = first(sset_names)
  @test_throws ArgumentError dirichlet_dofs(mesh, dof, [DirichletBC("flux", func; nodeset_name = name)])
  @test_throws ArgumentError BCBookKeeping(mesh, dof, "flux"; sideset_name = name)
  # there are no Raviart-Thomas elements in this space
  @test_throws ArgumentError SparseMatrixAssembler(u)
  @test_throws ArgumentError FEC.MatrixFreeAssembler(dof)
end

function test_dof_hdiv()
  for type in ("quad", "tri")
    mesh = StructuredMesh(type, (0., 0.), (1., 1.), (4, 5))
    test_dof_hdiv(mesh, ["left", "top"])
  end
  for type in ("hex", "tet")
    mesh = StructuredMesh(type, (0., 0., 0.), (1., 1., 1.), (4, 5, 3))
    test_dof_hdiv(mesh, ["left", "top", "front"])
  end
  # several blocks with elements numbered across the blocks
  mktempdir() do dir
    mesh = UnstructuredMesh(write_three_block_mesh(joinpath(dir, "three_block.g")))
    test_dof_hdiv(mesh, ["b3_right", "b2_bottom", "b3_top"])
  end

  # nodal fields are unchanged
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (4, 5))
  dof = DofManager(ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u"))
  bcs = [DirichletBC("u", (x, t) -> 0.; nodeset_name = "left")]
  @test dirichlet_dofs(mesh, dof, bcs) == sort(mesh.nodeset_nodes["left"])
end

@testset "DofManager" begin
  fspace = _dof_manager_helper()
  test_dof_constructors(fspace)
  test_dof_methods(fspace)
  test_dof_hdiv()
end
