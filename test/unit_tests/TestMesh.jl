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
      @test allunique(nodes)
      @test sort(new_mesh.sideset_nodes[name]) == sort(nodes)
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

# signed measure of a side along the direction of the entity, the normal of a
# face or an edge in 2D
function _topology_normal(X, v)
  x = [X[:, n] for n in v]
  if length(first(x)) == 2
    t = x[2] - x[1]
    return [t[2], -t[1]]
  end
  return cross(x[2] - x[1], x[end] - x[1])
end

function test_mesh_topology(mesh, num_edges, num_facets, num_boundary)
  topology = FEC.MeshTopology(mesh)
  (; edges, facets) = topology
  X = mesh.nodal_coords
  ND = size(X, 1)
  @test length(edges) == num_edges
  @test length(facets) == num_facets
  @test (edges === facets) == (ND == 2)
  @test length(FEC.boundary_facets(topology)) == num_boundary
  @test all(entities -> allunique(sort.(entities.vertices)), (edges, facets))

  # the direction only depends on the global ids
  ids = mesh.node_id_map
  @test all(v -> ids[v[1]] < ids[v[2]], edges.vertices)
  @test all(v -> argmin(ids[v]) == 1 && (length(v) == 2 || ids[v[2]] < ids[v[end]]), facets.vertices)

  signs = zeros(Int, length(facets))
  correct = true
  for (b, conn) in enumerate(FEC.block_conns(mesh))
    el = FEC._topology_element(mesh.element_types[block_names(mesh)[b]])
    n_vertices = ReferenceFiniteElements.num_vertices_per_cell(el)
    sides = ND == 2 ? edge_vertices(el) : face_vertices(el)
    for e in axes(conn, 2)
      center = sum(X[:, n] for n in conn[1:n_vertices, e]) / n_vertices
      for (k, (i, j)) in enumerate(eachcol(edge_vertices(el)))
        v = edges.vertices[edges.elem_to_entities[b][k, e]]
        s = edges.orientations[b][k, e]
        correct &= conn[[i, j], e] == (s == 1 ? v : reverse(v))
      end
      for k in axes(sides, 2)
        f = facets.elem_to_entities[b][k, e]
        s = facets.orientations[b][k, e]
        v = facets.vertices[f]
        correct &= issetequal(v, conn[sides[:, k], e])
        correct &= (b, e, k) in topology.facet_to_elem[f]
        # outward
        correct &= s * dot(_topology_normal(X, v), sum(X[:, n] for n in v) / length(v) - center) > 0
        signs[f] += s
      end
    end
  end
  @test correct
  # the two elements of an interior facet see it from opposite sides
  @test all(signs[f] == 0 for f in eachindex(signs) if length(topology.facet_to_elem[f]) == 2)
  @test all(abs(signs[f]) == 1 for f in FEC.boundary_facets(topology))

  # the sides of side sets index the facets
  columns = Dict(
    id => (b, e) for (b, m) in enumerate(FEC.block_id_maps(mesh)) for (e, id) in enumerate(m)
  )
  for (name, sides) in mesh.sideset_sides
    side_nodes = reshape(mesh.sideset_side_nodes[name], :, length(sides))
    @test all(eachindex(sides)) do i
      b, e = columns[mesh.sideset_elems[name][i]]
      issubset(facets.vertices[facets.elem_to_entities[b][sides[i], e]], side_nodes[:, i])
    end
  end
end

# Euler characteristic of a box, V - E + F (- C) = 1
function test_mesh_topology_euler(mesh)
  topology = FEC.MeshTopology(mesh)
  vertices = unique(reduce(vcat, topology.edges.vertices))
  n_elems = sum(conn -> size(conn, 2), FEC.block_conns(mesh))
  if size(mesh.nodal_coords, 1) == 2
    @test length(vertices) - length(topology.edges) + n_elems == 1
  else
    @test length(vertices) - length(topology.edges) + length(topology.facets) - n_elems == 1
  end
end

function test_mesh_topology()
  # 2 x 3 (x 4) cells
  quad = StructuredMesh("quad", (0., 0.), (1., 1.), (3, 4))
  tri = StructuredMesh("tri", (0., 0.), (1., 1.), (3, 4))
  hex = StructuredMesh("hex", (0., 0., 0.), (1., 1., 1.), (3, 4, 5))
  tet = StructuredMesh("tet", (0., 0., 0.), (1., 1., 1.), (3, 4, 5))
  test_mesh_topology(quad, 17, 17, 10)
  test_mesh_topology(tri, 23, 23, 10)
  test_mesh_topology(hex, 133, 98, 52)
  test_mesh_topology(tet, 133 + 98 + 24, 2 * 98 + 6 * 24, 104)

  for mesh in (quad, tri, hex, tet)
    test_mesh_topology_euler(mesh)
    # ids that are not ascending, as on the ranks of a decomposed mesh
    n = length(mesh.node_id_map)
    mesh.node_id_map .= [mod(7 * i, 101) for i in 1:n]
    topology = FEC.MeshTopology(mesh)
    test_mesh_topology(
      mesh, length(topology.edges), length(topology.facets), length(FEC.boundary_facets(topology))
    )
  end

  for file_name in (
    "mesh/square_quad_mesh.g", "mesh/multi_block_mesh_quad4_tri3.g",
    "gmsh/square_meshed_with_tris.msh", "gmsh/quad9.geo", "gmsh/cube_tet10.geo"
  )
    mesh = UnstructuredMesh(file_name)
    topology = FEC.MeshTopology(mesh)
    test_mesh_topology(
      mesh, length(topology.edges), length(topology.facets), length(FEC.boundary_facets(topology))
    )
    occursin("multi", file_name) || test_mesh_topology_euler(mesh)
  end

  # blocks are in block order, also in the function space
  mktempdir() do dir
    mesh = UnstructuredMesh(write_three_block_mesh(joinpath(dir, "three_block.g")))
    test_mesh_topology(mesh, 19, 19, 14)
    facets = FEC.MeshTopology(mesh).facets
    @test map(x -> size(x, 2), facets.elem_to_entities) == BLOCK_SIZES
    V = FunctionSpace(mesh, HdivField, Lagrange)
    for (b, name) in enumerate(BLOCK_NAMES)
      @test coordinate_connectivity(V, b) == mesh.element_conns[name]
      @test connectivity(V, b) == facets.elem_to_entities[b]
      @test connectivity(V.dof_signs, b) == facets.orientations[b]
    end

    mesh.element_types["b2"] = "HEX8"
    @test_throws ArgumentError FEC.MeshTopology(mesh)
    mesh.element_types["b2"] = "WEDGE"
    @test_throws ArgumentError FEC.MeshTopology(mesh)
  end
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
