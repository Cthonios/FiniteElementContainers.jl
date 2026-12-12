# @testitem "Meshes - test_gmsh_mesh" tags=[:gmsh] begin
#   using Gmsh
function test_gmsh_mesh()
  geo_file_tri3 = Base.source_dir() * "/gmsh/square_meshed_with_tris.geo"
  msh_file_tri3 = Base.source_dir() * "/gmsh/square_meshed_with_tris.msh"
  mesh = UnstructuredMesh(geo_file_tri3)
  mesh = UnstructuredMesh(msh_file_tri3)
end

function test_structured_mesh()
  # testing bad input
  @test_throws ArgumentError StructuredMesh("bad element", (0., 0.), (1., 1.), (3, 3))
  @test_throws BoundsError StructuredMesh("tri3", (0., 0.), (0., 1.), (3, 3))

  # Hex8 test
  mesh = StructuredMesh("hex", (0., 0., 0.), (1., 1., 1.), (3, 3, 3))
  coords = mesh.nodal_coords
  @test all(coords[2, mesh.nodeset_nodes["bottom"]] .≈ 0.)
  @test all(coords[1, mesh.nodeset_nodes["right"]] .≈ 1.)
  @test all(coords[3, mesh.nodeset_nodes["front"]] .≈ 1.)
  @test all(coords[2, mesh.nodeset_nodes["top"]] .≈ 1.)
  @test all(coords[1, mesh.nodeset_nodes["left"]] .≈ 0.)
  @test all(coords[3, mesh.nodeset_nodes["back"]] .≈ 0.)

  # Quad4 test
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (3, 3))
  coords = mesh.nodal_coords
  @test coords ≈ H1Field([
    0.0 0.5 1.0 0.0 0.5 1.0 0.0 0.5 1.0;
    0.0 0.0 0.0 0.5 0.5 0.5 1.0 1.0 1.0
  ])
  @test mesh.element_conns["block_1"] ≈ [
    1 4 2 5;
    2 5 3 6;
    5 8 6 9;
    4 7 5 8
  ]
  @test all(coords[2, mesh.nodeset_nodes["bottom"]] .≈ 0.)
  @test all(coords[1, mesh.nodeset_nodes["right"]] .≈ 1.)
  @test all(coords[2, mesh.nodeset_nodes["top"]] .≈ 1.)
  @test all(coords[1, mesh.nodeset_nodes["left"]] .≈ 0.)

  @test all(coords[2, mesh.sideset_nodes["bottom"]] .≈ 0.)
  @test all(coords[1, mesh.sideset_nodes["right"]] .≈ 1.)
  @test all(coords[2, mesh.sideset_nodes["top"]] .≈ 1.)
  @test all(coords[1, mesh.sideset_nodes["left"]] .≈ 0.)
  # tri3 test
  mesh = StructuredMesh("tri", (0., 0.), (1., 1.), (3, 3))
  @test mesh.nodal_coords ≈ H1Field([
    0.0 0.5 1.0 0.0 0.5 1.0 0.0 0.5 1.0;
    0.0 0.0 0.0 0.5 0.5 0.5 1.0 1.0  1.0
  ])
  @test mesh.element_conns["block_1"] ≈ [
    1 1 4 4 2 2 5 5;
    2 5 5 8 3 6 6 9;
    5 4 8 7 6 5 9 8
  ]
  @test all(coords[2, mesh.nodeset_nodes["bottom"]] .≈ 0.)
  @test all(coords[1, mesh.nodeset_nodes["right"]] .≈ 1.)
  @test all(coords[2, mesh.nodeset_nodes["top"]] .≈ 1.)
  @test all(coords[1, mesh.nodeset_nodes["left"]] .≈ 0.)

  @test all(coords[2, mesh.sideset_nodes["bottom"]] .≈ 0.)
  @test all(coords[1, mesh.sideset_nodes["right"]] .≈ 1.)
  @test all(coords[2, mesh.sideset_nodes["top"]] .≈ 1.)
  @test all(coords[1, mesh.sideset_nodes["left"]] .≈ 0.)

  @show mesh
end

# The counts and extents differ in every direction so that mixing up two
# directions is visible
function test_structured_mesh_sets(elem_type, element)
  ND = ReferenceFiniteElements.dimension(element)
  mins, maxs, counts = (-1., 0., 1.)[1:ND], (1., 3., 6.)[1:ND], (3, 4, 5)[1:ND]
  mesh = StructuredMesh(elem_type, mins, maxs, counts)
  X = mesh.nodal_coords
  conns = mesh.element_conns["block_1"]
  side_dofs = ReferenceFiniteElements.boundary_dofs(element)

  @test [extrema(X[d, :]) for d in 1:ND] == collect(zip(mins, maxs))
  @test length(unique(eachcol(Array(X)))) == prod(counts)

  # every element has positive volume
  for conn in eachcol(conns)
    edges = X[:, conn[ND == 3 ? [2, 4, 5] : [2, size(conns, 1)]]] .- X[:, conn[1]]
    @test det(edges) > 0.
  end

  planes = Dict(
    "left" => (1, mins[1]), "right" => (1, maxs[1]),
    "bottom" => (2, mins[2]), "top" => (2, maxs[2])
  )
  if ND == 3
    planes["back"], planes["front"] = (3, mins[3]), (3, maxs[3])
  end
  @test keys(mesh.sideset_elems) == keys(planes)
  @test keys(mesh.nodeset_nodes) == keys(planes)

  for (name, (d, x)) in planes
    nodes = findall(==(x), X[d, :])
    @test sort(mesh.nodeset_nodes[name]) == nodes
    @test sort(mesh.sideset_nodes[name]) == nodes

    elems, sides = mesh.sideset_elems[name], mesh.sideset_sides[name]
    n_quads = prod(counts[n] - 1 for n in 1:ND if n != d)
    @test length(elems) == length(sides) == n_quads
    @test allunique(elems)
    for (n, (e, s)) in enumerate(zip(elems, sides))
      @test mesh.sideset_side_nodes[name][:, n] == conns[side_dofs[:, s], e]
      @test all(==(x), X[d, conns[side_dofs[:, s], e]])
    end
  end
end

function test_write_mesh()
  # show below is to cover Base.show in tests
  mktempdir() do dir
    @show mesh = StructuredMesh("hex", (0., 0., 0.), (1., 1., 1.), (3, 3, 3))
    FiniteElementContainers.write_to_file(mesh, joinpath(dir, "shex.exo"))

    mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (3, 3))
    FiniteElementContainers.write_to_file(mesh, joinpath(dir, "squad.exo"))

    mesh = StructuredMesh("tri", (0., 0.), (1., 1.), (3, 3))
    FiniteElementContainers.write_to_file(mesh, joinpath(dir, "stri.exo"))

    # TODO eventually put an exodiff test below
    dir1 = Base.source_dir()
    mesh = UnstructuredMesh("mesh/square_quad_mesh.g")
    FiniteElementContainers.write_to_file(mesh, joinpath(dir, "umesh.exo"))
  end
end

function test_bad_mesh_file_type()
  file_name = "some_file.badext"
  @test_throws ErrorException UnstructuredMesh(file_name)
end

function test_mesh_topology()
  file_name = "mesh/square_quad_mesh.g"
  mesh = UnstructuredMesh(file_name)
  topology = FEC.MeshTopology(mesh)
  # TODO need actual tests beyond just constructing this.
end

function test_mesh_coloring()
  file_name = "mesh/square_quad_mesh.g"
  mesh = UnstructuredMesh(file_name)
  coloring = FEC.NodalColoring(mesh)
  @test FEC.validate_coloring(mesh, coloring)

  coloring = FEC.NodalColoring(mesh; share_across_blocks = false)
  @test FEC.validate_coloring(mesh, coloring)
end

@testset "Meshes" begin
  if "--test-gmsh" in ARGS
    test_gmsh_mesh()
  end
  test_structured_mesh()
  for (elem_type, element) in (
    ("hex", Hex{Lagrange, 1}()), ("hex8", Hex{Lagrange, 1}()),
    ("quad", Quad{Lagrange, 1}()), ("quad4", Quad{Lagrange, 1}()),
    ("tri", Tri{Lagrange, 1}()), ("tri3", Tri{Lagrange, 1}())
  )
    test_structured_mesh_sets(elem_type, element)
  end
  test_write_mesh()
  test_bad_mesh_file_type()
  test_mesh_topology()
  test_mesh_coloring()
end
