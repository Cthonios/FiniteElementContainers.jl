# Smallest Jacobian at the quadrature points and volume of the elements of a block. This
# does not use the shape functions of ReferenceFiniteElements since these are a Bernstein
# basis for quadratic triangles, which gives curved elements another shape.
function _t8_measure(mesh, name)
  X, conn = collect(mesh.nodal_coords), mesh.element_conns[name]
  ND = size(X, 1)
  el = ND == 2 ? Tri{Lagrange, 1}() : Tet{Lagrange, 1}()
  # exact for curved tetrahedra
  ξs, ws = ReferenceFiniteElements.cell_quadrature_points_and_weights(el, GaussLegendre{3, 3}())
  ∇Ns = [_t8_shape_function_gradients(ξ, edge_vertices(el), size(conn, 1)) for ξ in eachcol(ξs)]
  measures = map(eachcol(conn)) do c
    Js = [det(X[:, c] * ∇N) for ∇N in ∇Ns]
    minimum(Js), dot(ws, Js)
  end
  return first.(measures), last.(measures)
end

function _t8_shape_function_gradients(ξ, edges, n_nodes)
  λ = [1 - sum(ξ); ξ]
  ∇λ = [-ones(1, length(ξ)); Matrix(1. * I, length(ξ), length(ξ))]
  n_nodes == length(λ) && return ∇λ
  return [(4 .* λ .- 1) .* ∇λ; reduce(vcat, 4 * (λ[i] * ∇λ[[j], :] + λ[j] * ∇λ[[i], :]) for (i, j) in eachcol(edges))]
end

# volume of the elements with straight sides between their vertices
_t8_vertex_measure(X, conn) = [
  det(X[:, c[2:end]] .- X[:, c[1]]) / factorial(size(X, 1)) for c in eachcol(conn[1:size(X, 1) + 1, :])
]

function _t8_side_measure(X, nodes)
  t = X[:, nodes[2:end]] .- X[:, nodes[1]]
  return sqrt(det(t' * t)) / factorial(length(nodes) - 1)
end

# A hanging node would make both sides of a facet show up as boundary facets
function test_t8_mesh(mesh, volumes, areas)
  X = collect(mesh.nodal_coords)
  ND = size(X, 1)
  @test allunique(eachcol(round.(X; digits = 10)))
  @test sort(unique(reduce(vcat, vec.(values(mesh.element_conns))))) == axes(X, 2)
  @test mesh.element_id_map == reduce(vcat, FEC.block_id_maps(mesh))
  for (name, volume) in volumes
    min_J, measure = _t8_measure(mesh, name)
    @test all(>(0), min_J)
    @test sum(measure) ≈ volume
  end

  conn = reduce(hcat, FEC.block_conns(mesh))
  p = size(conn, 1) == ND + 1 ? 1 : 2
  sides = boundary_dofs(ND == 2 ? Tri{Lagrange, p}() : Tet{Lagrange, p}())
  for (name, area) in areas
    elems, side_nums = mesh.sideset_elems[name], mesh.sideset_sides[name]
    side_nodes = reshape(mesh.sideset_side_nodes[name], size(sides, 1), :)
    @test issorted(elems)
    @test all(i -> conn[sides[:, side_nums[i]], elems[i]] == side_nodes[:, i], eachindex(elems))
    # a curved side set has no area to compare to
    if area !== nothing
      @test sum(c -> _t8_side_measure(X, c[1:ND]), eachcol(side_nodes)) ≈ area
    end
    @test mesh.nodeset_nodes[name] == mesh.sideset_nodes[name] == sort(unique(side_nodes))
  end

  topology = FEC.MeshTopology(mesh)
  @test maximum(length, topology.facet_to_elem) == 2
  boundary = Set(sort(topology.facets.vertices[f]) for f in FEC.boundary_facets(topology))
  side_nodes = reshape(mesh.sideset_side_nodes["boundary"], size(sides, 1), :)
  @test boundary == Set(sort(c[1:ND]) for c in eachcol(side_nodes))
end

# elements whose center is near x
function _t8_elements_near(mesh, x, r)
  X = mesh.nodal_coords
  conn = reduce(hcat, FEC.block_conns(mesh))
  return [e for (e, c) in enumerate(eachcol(conn)) if norm(sum(X[:, n] for n in c) / length(c) - x) < r]
end

# smallest quality of the elements, with the longest edge as the reference
function _t8_quality(mesh)
  X = collect(mesh.nodal_coords)
  conn = reduce(hcat, FEC.block_conns(mesh))
  h(c) = maximum(norm(X[:, i] - X[:, j]) for i in c, j in c)
  return minimum(_t8_vertex_measure(X, conn) ./ h.(eachcol(conn)).^size(X, 1))
end

function test_t8_refinement(file_name, x, volumes, areas)
  gmsh_mesh = UnstructuredMesh(file_name)
  coarse = UnstructuredMesh(T8codeMesh(), file_name)
  n_elems(mesh) = length(mesh.element_id_map)
  ND = num_dimensions(coarse)
  @test coarse.nodal_coords ≈ gmsh_mesh.nodal_coords
  for name in block_names(gmsh_mesh)
    @test sort.(eachcol(coarse.element_conns[name])) == sort.(eachcol(gmsh_mesh.element_conns[name]))
  end
  for name in keys(areas)
    @test coarse.nodeset_nodes[name] == gmsh_mesh.nodeset_nodes[name]
    @test length(coarse.sideset_elems[name]) == length(gmsh_mesh.sideset_elems[name])
  end
  test_t8_mesh(coarse, volumes, areas)

  uniform = refine(coarse)
  @test n_elems(uniform) == 2^ND * n_elems(coarse)
  test_t8_mesh(uniform, volumes, areas)
  @test n_elems(refine(coarse, Int[])) == n_elems(coarse)

  # every single element, so all ways of closing the mesh next to it
  for e in 1:min(n_elems(coarse), 40)
    test_t8_mesh(refine(coarse, [e]), volumes, areas)
  end

  # scattered elements, which gives leaves next to much finer ones and faces with
  # two hanging edges
  for stride in (5, 11, 23)
    mesh = coarse
    for _ in 1:3
      mesh = refine(mesh, 1:stride:n_elems(mesh))
      test_t8_mesh(mesh, volumes, areas)
    end
  end

  # strongly graded, starting next to elements that only close the mesh
  mesh, qualities = coarse, Float64[]
  for level in 1:(ND == 2 ? 8 : 5)
    mesh = refine(mesh, _t8_elements_near(mesh, x, 0.7 / 2^(level - 1)))
    test_t8_mesh(mesh, volumes, areas)
    push!(qualities, _t8_quality(mesh))
  end
  @test last(qualities) > 0.5 * minimum(qualities[1:3])
  # the first mesh is still valid
  test_t8_mesh(coarse, volumes, areas)
  return mesh
end

# harmonic functions in the finite element space are reproduced exactly on a conforming mesh
function test_t8_patch(mesh, u_exact = (x, _) -> 1. + sum(x) + x[1])
  V = FunctionSpace(mesh, H1Field, Lagrange)
  asm = SparseMatrixAssembler(ScalarFunction(V, "u"))
  physics = Poisson((x, t) -> 0.)
  p = create_parameters(
    mesh, asm, physics, create_properties(physics);
    dirichlet_bcs = [DirichletBC("u", u_exact; sideset_name = "boundary")]
  )
  integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
  evolve!(integrator, p)
  @test vec(collect(p.field)) ≈ [u_exact(x, 0.) for x in eachcol(collect(mesh.nodal_coords))]
end

# u_exact is in the finite element space
function test_t8_coarsening(file_name, volumes, areas, u_exact)
  coarse = UnstructuredMesh(T8codeMesh(), file_name)
  n_elems(mesh) = length(mesh.element_id_map)
  field(mesh) = H1Field(reduce(hcat, [[u_exact(x, 0.), 2. - u_exact(x, 0.)] for x in eachcol(collect(mesh.nodal_coords))]))
  n_children = 2^num_dimensions(coarse)
  @test n_elems(coarsen(coarse)) == n_elems(coarse)

  fine = refine(coarse)
  same = coarsen(fine)
  @test same.element_conns == coarse.element_conns
  @test same.nodal_coords == coarse.nodal_coords
  # parts of a family are not merged
  @test n_elems(coarsen(fine, filter(e -> e % n_children != 0, fine.element_id_map))) == n_elems(fine)
  # neither are elements that are also refined
  @test n_elems(refine(fine; coarsen_elements = fine.element_id_map)) == n_children * n_elems(fine)

  mesh, u = coarse, field(coarse)
  for step in 1:4
    ids = mesh.element_id_map
    new_mesh = refine(mesh, ids[step:23:end]; coarsen_elements = filter(e -> e % 5 < 4, ids))
    test_t8_mesh(new_mesh, volumes, areas)
    u_new = H1Field(zeros(2, size(new_mesh.nodal_coords, 2)))
    @test transfer_field!(u_new, new_mesh, u, mesh) === u_new
    @test u_new ≈ field(new_mesh)
    mesh, u = new_mesh, u_new
  end
  # over several steps
  u_coarse = H1Field(zeros(2, size(coarse.nodal_coords, 2)))
  @test transfer_field!(u_coarse, coarse, u, mesh) ≈ field(coarse)

  # nodes that stay keep their value
  u_random = H1Field(rand(1, size(coarse.nodal_coords, 2)))
  u_fine, u_back = H1Field(zeros(1, size(fine.nodal_coords, 2))), H1Field(zeros(1, size(coarse.nodal_coords, 2)))
  transfer_field!(u_fine, fine, u_random, coarse)
  transfer_field!(u_back, coarse, u_fine, fine)
  @test u_back ≈ u_random

  @test_throws DimensionMismatch transfer_field!(u_fine, coarse, u_random, coarse)
  other = UnstructuredMesh(T8codeMesh(), file_name)
  @test_throws ArgumentError transfer_field!(u_back, other, u_random, coarse)
end

@testset "T8code" begin
  dir = joinpath(@__DIR__, "..", "gmsh")
  u_linear(x, _) = 1. + 2. * x[1] - x[2]
  u_quadratic(x, _) = 1. + x[1] + x[1]^2 - x[2]^2 + x[1] * x[2]
  mesh = test_t8_refinement(
    joinpath(dir, "two_block_tri.geo"), [1., 0.3],
    Dict("left_block" => 1., "right_block" => 1.), Dict("boundary" => 6., "interface" => 1.)
  )
  test_t8_patch(mesh)

  mktempdir() do tmp
    file_name = joinpath(tmp, "mesh.g")
    FEC.copy_mesh(mesh, file_name)
    exo = UnstructuredMesh(file_name)
    @test exo.element_conns == mesh.element_conns
    @test exo.sideset_nodes["interface"] |> sort == mesh.sideset_nodes["interface"]
  end

  test_t8_coarsening(
    joinpath(dir, "two_block_tri.geo"), Dict("left_block" => 1., "right_block" => 1.),
    Dict("boundary" => 6., "interface" => 1.), u_linear
  )
  test_t8_coarsening(joinpath(dir, "cube_tet.geo"), Dict("cube" => 1.), Dict("boundary" => 6.), u_linear)

  mesh = test_t8_refinement(
    joinpath(dir, "cube_tet.geo"), [0., 0.5, 0.5], Dict("cube" => 1.), Dict("boundary" => 6.)
  )
  test_t8_patch(mesh)

  # quadratic elements with straight sides
  mktempdir() do tmp
    # nodal values of quadratic functions are not reproduced by a Bernstein basis
    for (name, u_exact, x, volumes, areas) in (
      ("two_block_tri.geo", u_linear, [1., 0.3], Dict("left_block" => 1., "right_block" => 1.), Dict("boundary" => 6., "interface" => 1.)),
      ("cube_tet.geo", u_quadratic, [0., 0.5, 0.5], Dict("cube" => 1.), Dict("boundary" => 6.))
    )
      file_name = joinpath(tmp, name)
      write(file_name, read(joinpath(dir, name), String), "\nMesh.ElementOrder = 2;\n")
      mesh = test_t8_refinement(file_name, x, volumes, areas)
      test_t8_patch(mesh, u_exact)
      test_t8_coarsening(file_name, volumes, areas, u_quadratic)

      vertices = linear_mesh(mesh)
      for (block, conn) in mesh.element_conns
        n = size(vertices.element_conns[block], 1)
        @test vertices.nodal_coords[:, vertices.element_conns[block]] == mesh.nodal_coords[:, conn[1:n, :]]
      end
      copy_name = joinpath(tmp, first(splitext(name)) * ".g")
      FEC.copy_mesh(mesh, copy_name)
      exo = UnstructuredMesh(copy_name)
      @test exo.element_conns == mesh.element_conns
      @test all(set -> sort(exo.sideset_nodes[set]) == mesh.sideset_nodes[set], keys(areas))
    end
  end

  # curved elements
  for (file_name, block, x, sides) in (
    ("disk_tri6.geo", "disk", [sqrt(0.5), sqrt(0.5)], Dict("boundary" => nothing, "arc" => nothing)),
    ("ball_tet10.geo", "ball", [1., 0., 0.], Dict("boundary" => nothing))
  )
    # refinement does not change the shape
    file_name = joinpath(dir, file_name)
    volume = sum(last(_t8_measure(UnstructuredMesh(file_name), block)))
    test_t8_refinement(file_name, x, Dict(block => volume), sides)
  end

  # a file that is not in the format t8code reads
  mesh = UnstructuredMesh(T8codeMesh(), joinpath(dir, "square_meshed_with_tris.msh"))
  test_t8_mesh(refine(mesh, 1:10), Dict("domain" => 1.), Dict("boundary" => 4., "left" => 1.))

  @test_throws ArgumentError UnstructuredMesh(T8codeMesh(), joinpath(dir, "cube_hex.geo"))
  @test_throws ArgumentError UnstructuredMesh(T8codeMesh(), joinpath(dir, "quad9.geo"))

  mpiexec, project = T8code.MPI.mpiexec(), Base.active_project()
  script = joinpath(@__DIR__, "t8code_mpi.jl")
  cmd = `$mpiexec -n 3 $(Base.julia_cmd()) --project=$project $script`
  # an error on one rank can leave the others waiting
  @test success(run(ignorestatus(addenv(cmd, "MPIEXEC_TIMEOUT" => "900"))))
end
