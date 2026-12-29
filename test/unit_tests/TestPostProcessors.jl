function test_post_processor_add_function()
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (3, 3))
  fspace = FunctionSpace(mesh, H1Field, Lagrange)
  u = VectorFunction(fspace, "displ")
  v = ScalarFunction(fspace, "temp")
  expected = ["displ_x", "displ_y", "temp"]
  mktempdir() do dir
    pp_1 = PostProcessor(mesh, joinpath(dir, "all_at_once.e"), u; extra_nodal_names = ["temp"])
    pp_2 = PostProcessor(mesh, joinpath(dir, "sequential.e"))
    FEC.add_function!(pp_2, u)
    FEC.add_function!(pp_2, v)
    FEC.finalize_setup!(pp_2)
    for pp in (pp_1, pp_2)
      @test pp.nodal_names == expected
      @test isempty(pp.element_names)
      close(pp)
      exo = ExodusDatabase(pp.output_file_name, "r")
      @test read_names(exo, NodalVariable) == expected
      close(exo)
    end
  end
end

# func has to be in the space of u, its values are compared at the quadrature points
function test_post_processor_quadrature(mesh, u, U, func, components)
  V = FEC.function_space(u)
  nqs = first.(FEC.block_quadrature_sizes(V))
  mktempdir() do dir
    file = joinpath(dir, "output.e")
    pp = PostProcessor(mesh, file, u)
    @test isempty(pp.nodal_names)
    @test pp.element_names == ["$(c)_$q" for c in components for q in 1:maximum(nqs)]
    write_times(pp, 1, 0.)
    write_field(pp, 1, u, U)
    @test_throws ArgumentError write_field(pp, 1, names(u), U)
    close(pp)

    exo = ExodusDatabase(file, "r")
    for (b, name) in enumerate(block_names(mesh))
      ref_fe = FEC.block_reference_element(V, b)
      nodes = coordinate_connectivity(V, b)
      for q in 1:nqs[b]
        expected = map(eachcol(nodes)) do conn
          x_el = SVector{length(conn) * size(mesh.nodal_coords, 1), Float64}(mesh.nodal_coords[:, conn])
          func(map_interpolants(ref_fe, x_el, q).X_q)
        end
        for (n, c) in enumerate(components)
          @test read_values(exo, ElementVariable, 1, name, "$(c)_$q") ≈ getindex.(expected, n)
        end
      end
    end
    close(exo)
  end
end

function test_post_processor_l2(mesh)
  func(x) = SVector{2, Float64}(0.3 + 0.7 * x[1] - 1.1 * x[2], x[2])
  # the dofs are the values at the vertices
  V = FunctionSpace(mesh, L2Field, Lagrange; p_degree = 1)
  u = VectorFunction(V, ("a", "b"))
  U = create_field(DofManager(u))
  for b in 1:FEC.num_blocks(V)
    nodes = coordinate_connectivity(V, b)
    for e in axes(nodes, 2), n in axes(nodes, 1)
      FEC.block_view(U, b)[:, n, e] = func(mesh.nodal_coords[:, nodes[n, e]])
    end
  end
  test_post_processor_quadrature(mesh, u, U, func, ("a", "b"))
end

function test_post_processor_hdiv(mesh)
  u = ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "u")
  U = _hdiv_interpolate(mesh, DofManager(u), _hdiv_linear)
  components = ("u_x", "u_y", "u_z")[1:_hdiv_dimension(mesh)]
  test_post_processor_quadrature(mesh, u, U, _hdiv_linear, components)
end

function test_post_processor_hcurl(mesh)
  u = ScalarFunction(FunctionSpace(mesh, HcurlField, NedelecFirstKind), "u")
  U = _hcurl_interpolate(mesh, DofManager(u), _hcurl_linear)
  test_post_processor_quadrature(mesh, u, U, _hcurl_linear, ("u_x", "u_y"))
end

function test_post_processor_several_vector_fields(mesh)
  V = FunctionSpace(mesh, HdivField, RaviartThomas)
  U_1 = _hdiv_interpolate(mesh, DofManager(ScalarFunction(V, "u")), _hdiv_linear)
  u = VectorFunction(V, ("a", "b"))
  U = create_field(DofManager(u))
  U.data .= vec([U_1.data'; -2. * U_1.data'])
  func(x) = vcat(_hdiv_linear(x), -2. * _hdiv_linear(x))
  test_post_processor_quadrature(mesh, u, U, func, ("a_x", "a_y", "b_x", "b_y"))
end

function test_post_processor_mixed()
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (3, 3))
  u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
  p = ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0), "p")
  σ = ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "sigma")
  U, P = create_field(DofManager(u)), create_field(DofManager(p))
  U.data .= 1:length(U)
  P.data .= 1:length(P)
  mktempdir() do dir
    file = joinpath(dir, "output.e")
    pp = PostProcessor(mesh, file, u, p, σ)
    write_times(pp, 1, 0.)
    write_field(pp, 1, u, U)
    write_field(pp, 1, p, P)
    @test_throws ArgumentError write_field(pp, 1, σ, P)
    @test_throws DimensionMismatch write_field(pp, 1, p, L2Field(undef, Float64, 1, [(2, 4)]))
    close(pp)
    exo = ExodusDatabase(file, "r")
    @test read_values(exo, NodalVariable, 1, "u") == U.data
    @test read_values(exo, ElementVariable, 1, "block_1", "p_1") ≈ P.data
    close(exo)
  end
end

# values of a block that are already at the quadrature points
function test_post_processor_block_values()
  mesh = StructuredMesh("quad", (0., 0.), (1., 1.), (3, 3))
  vals = reshape(collect(1.:16.), 2, 2, 4)
  mktempdir() do dir
    file = joinpath(dir, "output.e")
    pp = PostProcessor(mesh, file)
    append!(pp.element_names, ["s_$(n)_$q" for n in 1:2 for q in 1:2])
    FEC.finalize_setup!(pp)
    write_times(pp, 1, 0.)
    write_field(pp, 1, "block_1", "s", vals)
    close(pp)
    exo = ExodusDatabase(file, "r")
    for n in 1:2, q in 1:2
      @test read_values(exo, ElementVariable, 1, "block_1", "s_$(n)_$q") == vals[n, q, :]
    end
    close(exo)
  end
end

@testset "PostProcessors" begin
  test_post_processor_block_values()
  test_post_processor_add_function()
  test_post_processor_mixed()
  for mesh in _hdiv_meshes()
    test_post_processor_l2(mesh)
    test_post_processor_hdiv(mesh)
    test_post_processor_hcurl(mesh)
    test_post_processor_several_vector_fields(mesh)
  end
  foreach(test_post_processor_hdiv, _hdiv_meshes_3d())
  # blocks with different numbers of quadrature points
  test_post_processor_l2(UnstructuredMesh("mesh/multi_block_mesh_quad4_tri3.g"))
end
