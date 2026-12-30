const _coloring_mesh = if "--test-gmsh" in ARGS
  UnstructuredMesh("gmsh/cube_tet.geo")
else
  StructuredMesh("tet", (0., 0., 0.), (1., 1., 1.), (4, 4, 4))
end

# the number of colors needed at least
_max_elements_per_dof(conns) = maximum(n -> count(==(n), conns.data), unique(conns.data))

function test_dof_coloring(V)
  conns = connectivity(V)
  @test FEC.validate_coloring(conns, V.elem_colors)
  @test sum(FEC.color_sizes(V.elem_colors)) == sum(b -> FEC.num_elements(V, b), 1:FEC.num_blocks(V))
  @test FEC.num_colors(V) >= _max_elements_per_dof(conns)
end

function test_coloring_multiple_blocks()
  mesh = UnstructuredMesh("mesh/multi_block_mesh_quad4_tri3.g")
  V = FunctionSpace(mesh, H1Field, Lagrange)
  test_dof_coloring(V)
  coloring = DofColoring(connectivity(V); share_across_blocks = false)
  @test FEC.validate_coloring(connectivity(V), coloring)
  @test !FEC.validate_coloring(connectivity(V), DofColoring(coloring.blocks, coloring.num_colors, true))
end

# a fan of n triangles around node 1
_fan(n) = FEC.Connectivity([permutedims(hcat(ones(Int, n), 2:n + 1, 3:n + 2))])

function test_number_of_colors()
  # more colors than bits in a UInt64
  @test FEC.num_colors(DofColoring(_fan(100))) == 100
  @test_throws "NoColoring" DofColoring(_fan(129))
  @test FEC.num_colors(NoColoring(_fan(129))) == 1
  @test FEC.get_elements_by_color(NoColoring(_fan(129)), 1, 1) == 1:129

  mesh = _coloring_mesh
  # an element has 4 faces, so at most 4 neighbors
  @test FEC.num_colors(FunctionSpace(mesh, HdivField, RaviartThomas)) <= 5
  @test FEC.num_colors(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 1)) == 1
end

function _assembled_with(coloring, dev, mesh, field_type, interp_type, func, physics; inplace)
  V = FunctionSpace(mesh, field_type, interp_type; coloring = coloring)
  asm = SparseMatrixAssembler(func(V, "u"); use_inplace_methods = inplace)
  sources = Source[]
  if field_type == H1Field
    f = ones(SVector{length(names(asm.dof.var)), Float64})
    push!(sources, Source("u", (x, t) -> f, first(block_names(mesh))))
  end
  p = create_parameters(mesh, asm, physics, create_properties(physics); sources = sources)
  asm, p = dev(asm), dev(p)
  @test asm.dof.var.fspace.elem_colors isa coloring
  Uu = create_unknowns(asm)
  copyto!(Uu, 0.01 .* sin.(1:length(Uu)))
  Vu = 2. .* Uu
  FEC.update_bc_values!(p, asm)

  vals = Vector{Float64}[]
  if inplace
    assemble_vector!(asm, residual!, Uu, p)
    push!(vals, Array(residual(asm)))
    assemble_matrix_action!(asm, stiffness_action!, Uu, Vu, p)
    push!(vals, Array(FEC.hvp(asm, Vu)))
  else
    assemble_vector!(asm, residual, Uu, p)
    field_type == H1Field && assemble_vector_source!(asm, Uu, p)
    push!(vals, Array(residual(asm)))
    assemble_matrix_action!(asm, stiffness, Uu, Vu, p)
    push!(vals, Array(FEC.hvp(asm, Vu)))
    assemble_matrix_free_action!(asm, stiffness_action, Uu, Vu, p)
    push!(vals, Array(FEC.hvp(asm, Vu)))
    assemble_diagonal!(asm, stiffness, Uu, p)
    push!(vals, Array(FEC.diagonal(asm)))
    if physics isa Mechanics
      assemble_lumped_mass!(asm, FEC.lumped_mass, Uu, p)
      push!(vals, Array(FEC.lumped_mass(asm)))
    end
  end
  return vals
end

function test_no_coloring(mesh, field_type, interp_type, func, physics)
  for inplace in (false, true)
    ref = _assembled_with(DofColoring, cpu, mesh, field_type, interp_type, func, physics; inplace = inplace)
    @test all(x -> norm(x) > 0., ref)
    for dev in backends, coloring in (DofColoring, NoColoring)
      vals = _assembled_with(coloring, dev, mesh, field_type, interp_type, func, physics; inplace = inplace)
      @test all(map(≈, vals, ref))
    end
  end
end

function _block_assembled_with(colorings, dev, mesh, types)
  fields = map(types, colorings, ("sigma", "u")) do (field_type, interp_type, p_degree), coloring, name
    V = FunctionSpace(mesh, field_type, interp_type; p_degree = p_degree, q_degree = 2, coloring = coloring)
    ScalarFunction(V, name)
  end
  asm = BlockSparseMatrixAssembler(fields)
  spaces = map(f -> f.fspace, fields)
  if first(colorings) == DofColoring
    coloring = FEC.function_space(asm.dof[1]).elem_colors
    @test all(V -> FEC.validate_coloring(connectivity(V), coloring), spaces)
  end
  physics = MixedPoisson(x -> 1.)
  p = create_parameters(mesh, asm, physics, create_properties(physics))
  asm, p = dev(asm), dev(p)
  Uu = create_unknowns(asm)
  copyto!(Uu, sin.(1:length(Uu)))
  assemble_vector!(asm, residual, Uu, p)
  R = Array(residual(asm))
  assemble_matrix_action!(asm, stiffness, Uu, Uu, p)
  return R, Array(FEC.hvp(asm, Uu))
end

# the coloring of the first field does not separate the nodes of the second one
function test_block_coloring(types)
  mesh = _coloring_mesh
  ref = _block_assembled_with((DofColoring, DofColoring), cpu, mesh, types)
  @test all(x -> norm(x) > 0., ref)
  for dev in backends, coloring in (DofColoring, NoColoring)
    vals = _block_assembled_with((coloring, coloring), dev, mesh, types)
    @test all(map(≈, vals, ref))
  end
  @test_throws FEC.IncompatibleBlockFieldsError _block_assembled_with((DofColoring, NoColoring), cpu, mesh, types)
end

function test_atomic_element_vector()
  field = FEC._atomic_field(H1Field(zeros(2, 4)))
  R_el = FEC.ElementVector(field, SVector{3, Int}(1, 2, 4))
  R_el += ones(SVector{6, Float64})
  R_el -= 3. * ones(SVector{6, Float64})
  @test Array(field.data) == [-2., -2., -2., -2., 0., 0., -2., -2.]
  @test_throws ErrorException R_el[1] = 1.
end

# needed for trimmed executables
_no_coloring_elem_colors(mesh) = FunctionSpace(mesh, H1Field, Lagrange, supported_elements(Val(3)); coloring = NoColoring).elem_colors

@testset "Coloring" begin
  @test @inferred(_no_coloring_elem_colors(_coloring_mesh)) isa NoColoring
  for (field_type, interp_type) in ((H1Field, Lagrange), (HdivField, RaviartThomas), (L2Field, Lagrange))
    test_dof_coloring(FunctionSpace(_coloring_mesh, field_type, interp_type))
  end
  test_coloring_multiple_blocks()
  test_number_of_colors()
  test_atomic_element_vector()

  square = StructuredMesh("quad", (0., 0.), (1., 1.), (5, 6))
  test_no_coloring(_coloring_mesh, H1Field, Lagrange, VectorFunction, Mechanics(ThreeDimensional()))
  test_no_coloring(_coloring_mesh, HdivField, RaviartThomas, ScalarFunction, GradDiv(x -> SVector{3, Float64}(1., 2., 3.)))
  test_no_coloring(square, HcurlField, NedelecFirstKind, ScalarFunction, CurlCurl(x -> SVector{2, Float64}(1., 2.)))

  test_block_coloring(((HdivField, RaviartThomas, nothing), (H1Field, Lagrange, nothing)))
  test_block_coloring(((HdivField, RaviartThomas, nothing), (L2Field, Lagrange, 0)))
end
