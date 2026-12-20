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

  # Tet4 test, the 6 tets of a single hex
  mesh = StructuredMesh("tet", (0., 0., 0.), (1., 1., 1.), (2, 2, 2))
  @test mesh.element_types["block_1"] == "TET4"
  @test mesh.element_conns["block_1"] == [
    1 1 1 1 1 1;
    2 3 5 6 7 4;
    4 7 6 2 5 3;
    8 8 8 8 8 8
  ]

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

  # every element has the same positive volume and together they fill the box
  is_simplex = size(conns, 1) == ND + 1
  corners = is_simplex ? (2:ND + 1) : (ND == 3 ? [2, 4, 5] : [2, 4])
  volumes = map(eachcol(conns)) do conn
    det(X[:, conn[corners]] .- X[:, conn[1]]) / (is_simplex ? factorial(ND) : 1)
  end
  @test all(volumes .≈ prod(maxs .- mins) / length(volumes))

  # a side belongs to two elements or is in exactly one side set
  side_counts = Dict{Vector{Int}, Int}()
  for conn in eachcol(conns), dofs in eachcol(side_dofs)
    side = sort(conn[dofs])
    side_counts[side] = get(side_counts, side, 0) + 1
  end
  @test all(in((1, 2)), values(side_counts))
  boundary = sort([side for (side, count) in side_counts if count == 1])
  @test boundary == sort(
    [sort(side) for sides in values(mesh.sideset_side_nodes) for side in eachcol(sides)]
  )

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
    n_sides = prod(counts[n] - 1 for n in 1:ND if n != d) * (is_simplex ? ND - 1 : 1)
    @test length(elems) == length(sides) == n_sides
    @test allunique(elems)
    for (n, (e, s)) in enumerate(zip(elems, sides))
      @test mesh.sideset_side_nodes[name][:, n] == conns[side_dofs[:, s], e]
      @test all(==(x), X[d, conns[side_dofs[:, s], e]])
    end
  end
end

# the order of the sides in a side set does not survive a round trip
function _sides(mesh, name)
  side_nodes = reshape(mesh.sideset_side_nodes[name], :, length(mesh.sideset_elems[name]))
  return sort(collect(zip(
    mesh.sideset_elems[name], mesh.sideset_sides[name], eachcol(side_nodes)
  )))
end

function test_write_mesh(mesh)
  mktempdir() do dir
    file_name = joinpath(dir, "mesh.exo")
    # the second time overwrites the file
    for _ in 1:2
      FEC.write_to_file(mesh, file_name)
    end
    new_mesh = UnstructuredMesh(file_name)

    @test new_mesh.nodal_coords == mesh.nodal_coords
    @test new_mesh.node_id_map == mesh.node_id_map
    @test block_names(new_mesh) == block_names(mesh)
    @test new_mesh.element_block_names_map == mesh.element_block_names_map
    @test new_mesh.element_types == Dict(k => uppercase(v) for (k, v) in mesh.element_types)
    @test new_mesh.element_conns == mesh.element_conns
    @test new_mesh.element_id_maps == mesh.element_id_maps
    @test new_mesh.element_id_map == reduce(vcat, FEC.block_id_maps(mesh))

    @test new_mesh.nodeset_names == mesh.nodeset_names
    for (name, nodes) in mesh.nodeset_nodes
      @test new_mesh.nodeset_nodes[name] == sort(nodes)
    end

    @test new_mesh.sideset_names == mesh.sideset_names
    for (name, nodes) in mesh.sideset_nodes
      @test _sides(new_mesh, name) == _sides(mesh, name)
      @test sort(unique(new_mesh.sideset_nodes[name])) == sort(unique(nodes))
    end

    V = FunctionSpace(new_mesh, H1Field, Lagrange)
    @test sum(num_elements(V, b) for b in eachindex(block_names(V))) == length(new_mesh.element_id_map)
  end
end

function test_write_structured_meshes()
  for elem_type in ("quad", "tri")
    test_write_mesh(StructuredMesh(elem_type, (0., 0.), (1., 2.), (3, 4)))
  end
  for elem_type in ("hex", "tet")
    # show below is to cover Base.show in tests
    @show mesh = StructuredMesh(elem_type, (0., 0., 0.), (1., 2., 3.), (3, 4, 5))
    test_write_mesh(mesh)
  end
end

function test_structured_mesh_post_processor()
  for (elem_type, ND) in (("quad", 2), ("tri", 2), ("hex", 3), ("tet", 3))
    mesh = StructuredMesh(elem_type, ntuple(_ -> 0., ND), ntuple(_ -> 1., ND), ntuple(d -> d + 2, ND))
    u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
    U = H1Field(sum(Array(mesh.nodal_coords); dims = 1))
    mktempdir() do dir
      output_file = joinpath(dir, "output.e")
      pp = PostProcessor(mesh, output_file, u)
      write_times(pp, 1, 0.5)
      write_field(pp, 1, ("u",), U)
      close(pp)

      exo = ExodusDatabase(output_file, "r")
      @test Exodus.read_time(exo, 1) == 0.5
      @test read_values(exo, NodalVariable, 1, "u") == U[1, :]
      @test read_coordinates(exo) == mesh.nodal_coords
      close(exo)
    end
  end
end

function test_write_unstructured_meshes()
  for file_name in ("square_quad_mesh", "multi_block_mesh_quad4_tri3")
    file_name = "mesh/$file_name.g"
    mesh = UnstructuredMesh(file_name)
    test_write_mesh(mesh)
    if !Sys.iswindows()
      mktempdir() do dir
        FEC.write_to_file(mesh, joinpath(dir, "mesh.g"))
        @test exodiff(joinpath(dir, "mesh.g"), file_name)
      end
    end
  end

  # the element ids are not the positions of the elements in the file
  mesh = UnstructuredMesh("gmsh/square_meshed_with_tris.msh")
  @test mesh.element_id_map != eachindex(mesh.element_id_map)
  test_write_mesh(mesh)

  # block ids which are not the block indices, then also not ascending, and
  # side sets which are not on the first block
  mktempdir() do dir
    mesh = UnstructuredMesh(write_three_block_mesh(joinpath(dir, "three_block.g")))
    test_write_mesh(mesh)

    for (id, name) in zip((20, 30, 10), BLOCK_NAMES)
      mesh.element_block_names_map[id] = name
    end
    test_write_mesh(mesh)

    # empty sets are kept
    mesh.nodeset_names[1], mesh.nodeset_nodes["empty"] = "empty", Int[]
    mesh.sideset_elems["b2_bottom"] = Int[]
    mesh.sideset_sides["b2_bottom"] = Int[]
    file_name = joinpath(dir, "empty.g")
    FEC.write_to_file(mesh, file_name)
    new_mesh = UnstructuredMesh(file_name)
    @test isempty(new_mesh.nodeset_nodes["empty"])
    @test isempty(new_mesh.sideset_elems["b2_bottom"])
    @test new_mesh.sideset_elems["b3_top"] == mesh.sideset_elems["b3_top"]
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

function test_gmsh_sidesets(file_name, sides, n_sides)
  mesh = UnstructuredMesh(file_name)
  conns = mesh.element_conns["domain"]
  columns = Dict(id => e for (e, id) in enumerate(mesh.element_id_maps["domain"]))
  for (name, n) in n_sides
    elems, side_nums = mesh.sideset_elems[name], mesh.sideset_sides[name]
    @test length(elems) == length(side_nums) == n
    @test issorted(elems)
    # the nodes of each side are those of its boundary element
    side_nodes = reshape(mesh.sideset_side_nodes[name], :, n)
    @test all(1:n) do i
      issetequal(conns[sides[side_nums[i]], columns[elems[i]]], side_nodes[:, i])
    end
    @test mesh.sideset_nodes[name] == sort(unique(side_nodes))
  end
  X = mesh.nodal_coords
  @test all(X[1, mesh.sideset_nodes["left"]] .≈ 0.)
  @test all(X[1, mesh.sideset_nodes["right"]] .≈ 1.)
end

@testset "Meshes" begin
  if "--test-gmsh" in ARGS
    test_gmsh_mesh()
  end
  test_structured_mesh()
  for (elem_type, element) in (
    ("hex", Hex{Lagrange, 1}()), ("hex8", Hex{Lagrange, 1}()),
    ("quad", Quad{Lagrange, 1}()), ("quad4", Quad{Lagrange, 1}()),
    ("tet", Tet{Lagrange, 1}()), ("tet4", Tet{Lagrange, 1}()),
    ("tri", Tri{Lagrange, 1}()), ("tri3", Tri{Lagrange, 1}())
  )
    test_structured_mesh_sets(elem_type, element)
  end
  test_write_structured_meshes()
  test_write_unstructured_meshes()
  test_structured_mesh_post_processor()
  test_bad_mesh_file_type()
  test_gmsh_sidesets(
    "gmsh/square_meshed_with_tris.msh", ([1, 2], [2, 3], [3, 1]),
    ("left" => 10, "right" => 10, "boundary" => 40)
  )
  test_gmsh_sidesets(
    "gmsh/cube_hex.geo",
    ([1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7], [1, 5, 8, 4], [1, 4, 3, 2], [5, 6, 7, 8]),
    ("left" => 9, "right" => 9, "boundary" => 54)
  )
  test_mesh_topology()
  test_mesh_coloring()
end

@testset "Quadratic tetrahedra from gmsh" begin
  mesh = UnstructuredMesh(joinpath(@__DIR__, "..", "gmsh", "cube_tet10.geo"))
  X, conns = mesh.nodal_coords, mesh.element_conns["cube"]
  # each edge node is in the middle of the vertices the shape functions expect
  for (n, (i, j)) in enumerate(((1, 2), (2, 3), (3, 1), (1, 4), (2, 4), (3, 4)))
    @test X[:, conns[4 + n, :]] ≈ (X[:, conns[i, :]] + X[:, conns[j, :]]) / 2
  end

  # the integral of y^2 over a side is 1/3, and 0 over all other sides
  for (name, x) in (("left", 0.), ("right", 1.))
    @test all(X[1, mesh.sideset_nodes[name]] .≈ x)
    u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
    asm = SparseMatrixAssembler(u)
    physics = Poisson((x, t) -> 0.)
    nbcs = [NeumannBC("u", (x, t) -> SVector{1, Float64}(x[2]^2), name)]
    p = create_parameters(mesh, asm, physics, create_properties(physics); neumann_bcs = nbcs)
    update_bc_values!(p, asm)
    fill!(asm.residual_storage.data, 0.)
    assemble_vector_neumann_bc!(asm, create_unknowns(asm), p)
    @test sum(residual(asm)) ≈ 1 / 3
    @test sum(X[1, :] .* asm.residual_storage[1, :]) ≈ x / 3 atol = 1e-12
  end

  mesh_p = linear_mesh(mesh)
  @test mesh_p.nodal_coords[:, mesh_p.element_conns["cube"]] ≈ X[:, conns[1:4, :]]
end
