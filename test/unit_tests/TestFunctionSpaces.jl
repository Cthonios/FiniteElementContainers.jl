struct SomethingNotSupported <: ReferenceFiniteElements.AbstractPolynomialType
end

function _function_space_helper()
  return UnstructuredMesh("mesh/mechanics_coarse.g")
end

# TODO re-enable some of this dead ones
# function test_non_allocated_function_space_volume(
#   coords, elem_id_map, conns, dof, ref_fe, 
#   expected_element_vol, expected_vol
# )
#   q_degrees = [1, 2]
#   for q_degree in q_degrees
#     fspace = NonAllocatedFunctionSpace(dof, elem_id_map, conns, q_degree, ref_fe)
#     @show fspace
#     for e in axes(conns, 2)
#       @test expected_element_vol ≈ FiniteElementContainers.volume(fspace, coords, e)
#     end
#     @test expected_vol ≈ FiniteElementContainers.volume(fspace, coords)
#   end

#   # can't construct at the moment
#   # q_degrees = [1, 2]
#   # for q_degree in q_degrees
#   #   fspace = VectorizedPreAllocatedFunctionSpace(dof, elem_id_map, conns, q_degree, "TRI3", coords)
#   #   fspace = VectorizedPreAllocatedFunctionSpace(dof, elem_id_map, conns, q_degree, ref_fe, coords)
#   #   @show fspace
#   #   for e in axes(conns, 2)
#   #     @test expected_element_vol ≈ FiniteElementContainers.volume(fspace, coords, e)
#   #   end
#   #   @test expected_vol ≈ FiniteElementContainers.volume(fspace, coords)
#   # end
# end

# function test_element_level_field_methods(coords, elem_id_map, conns, dof, ref_fe)

#   q_degrees = [1, 2]
#   U = create_fields(dof)
#   U .= rand(Float64, size(U))
#   for q_degree in q_degrees
#     fspace = VectorizedPreAllocatedFunctionSpace(dof, elem_id_map, conns, q_degree, ref_fe, coords)
#     U_els = element_level_fields(fspace, U)
#     for e in 1:num_elements(fspace)
#       @test U_els[e] ≈ element_level_fields(fspace, U, e)
#     end
#   end
# end

# function test_linear_reproducing(coords, elem_id_map, conns, dof, ref_fe, target_disp_grad)
#   q_degrees = [1]
#   U = similar(coords)
#   for n in axes(coords, 2)
#     # U[:, n] = target_disp_grad' * coords[:, n]
#     U[:, n] = (coords[:, n]' * target_disp_grad)'
#   end

#   for q_degree in q_degrees
#     fspace = NonAllocatedFunctionSpace(dof, elem_id_map, conns, q_degree, ref_fe)
#     for e in 1:num_elements(fspace)
#       # X_el = element_level_coordinates(fspace, coords, e)
#       # U_el = element_level_fields(fspace, U, e)
#       for q in 1:FiniteElementContainers.num_q_points(fspace)
#         U_q = quadrature_level_field_values(fspace, coords, U, q, e)
#         display(U_q)
#       end
#     end
#   end
# end

# @testset "FunctionSpaces" begin
#   coords, conns = FiniteElementContainers.create_structured_mesh_data(7, 7, [0., 1.], [0., 1.])
#   target_disp_grad = [
#     0.1 0.4;
#     -0.2 -0.1
#   ]
#   coords = H1Field(coords)

#   # coords = NodalField{size(coords)}(coords)
#   # elem_id_map = Dict{Int, Int}(zip(1:size(conns, 2), 1:size(conns, 2)))
#   # conns = Connectivity{size(conns)}(conns)
#   # dof = DofManager{Vector{Float64}}(size(coords, 1), size(coords, 2))
#   # ref_fe = ReferenceFiniteElements.Tri3
#   # expected_vol = 1.0
#   # expected_element_vol = 0.5 / (6 * 6)
#   # # test_element_level_field_methods(
#   # #   coords, elem_id_map, conns, dof, ref_fe
#   # # )
#   # test_non_allocated_function_space_volume(
#   #   coords, elem_id_map, conns, dof, ref_fe, 
#   #   expected_element_vol, expected_vol
#   # )
#   # # test_linear_reproducing(
#   # #   coords, elem_id_map, conns, dof, ref_fe, 
#   # #   target_disp_grad
#   # # )
# end


# struct SomethingNotSupported <: ReferenceFiniteElements.AbstractPolynomialType
# end

# @testitem "FunctionSpaces - test_bad_interp_type" setup=[FunctionSpaceHelper] begin
function test_bad_interp_type(mesh)
  @test_throws MethodError FunctionSpace(mesh, H1Field, SomethingNotSupported)
end

function test_fspace_h1_field(mesh)
  @show fspace = FunctionSpace(mesh, H1Field, Lagrange)
end

function test_fspace_hcurl_field(mesh)
  @show fspace = FunctionSpace(mesh, HcurlField, NedelecFirstKind)
  # only 2D meshes
  mesh = StructuredMesh("hex", (0., 0., 0.), (1., 1., 1.), (2, 2, 2))
  @test_throws ArgumentError FunctionSpace(mesh, HcurlField, NedelecFirstKind)
end

function test_fspace_hdiv_field(mesh)
  @show fspace = FunctionSpace(mesh, HdivField, Lagrange)
end

function test_fspace_l2_field(mesh)
  @show fspace = FunctionSpace(mesh, L2Field, Lagrange)
end

function test_centroid(mesh, expected)
  V = FunctionSpace(mesh, H1Field, Lagrange)
  for dev in backends
    @test FEC.centroid(dev(V)) ≈ expected
  end
end

function _check_rigid_body_modes(modes, X, xc)
  ND, NN = size(X)
  # rotations with unit angular velocity ω are ω × (x - xc)
  e = Matrix(1. * I, 3, 3)
  ωs = ND == 2 ? (e[:, 3],) : eachcol(e)
  for n in 1:NN
    dofs = ND * (n - 1) .+ (1:ND)
    dx = [X[:, n] .- xc; zeros(3 - ND)]
    @test modes[1:ND, dofs] == I
    for (i, ω) in enumerate(ωs)
      @test modes[ND + i, dofs] ≈ cross(ω, dx)[1:ND]
    end
  end
end

function test_current_configuration(mesh)
  V = FunctionSpace(mesh, H1Field, Lagrange)
  X = Array(mesh.nodal_coords)
  ND, NN = size(X)

  U = H1Field(zeros(ND, NN))
  @test FEC.centroid(V, U) == FEC.centroid(V)
  @test FEC.rigid_body_modes(V, U) == FEC.rigid_body_modes(V)

  # the quadratic part moves the centroid relative to the body
  A = reshape(0.1 * (1:ND^2), ND, ND)
  U = H1Field(A * X .+ 0.3 * X.^2 .+ (1:ND))
  x = X .+ U
  xc = vec(sum(x; dims = 2)) ./ NN
  for dev in backends
    V_dev, U_dev = dev(V), dev(U)
    @test FEC.centroid(V_dev, U_dev) ≈ xc
    modes = FEC.rigid_body_modes(V_dev, U_dev)
    @test size(modes) == size(FEC.rigid_body_modes(V))
    @test KA.get_backend(modes) == KA.get_backend(U_dev)
    _check_rigid_body_modes(Array(modes), x, xc)
  end
  # the reference coordinates are not modified
  @test V.coords == X

  for bad_U in (H1Field(zeros(ND, NN + 1)), H1Field(zeros(ND + 1, NN)), H1Field(zeros(1, NN)))
    @test_throws DimensionMismatch FEC.centroid(V, bad_U)
    @test_throws DimensionMismatch FEC.rigid_body_modes(V, bad_U)
  end
end

function test_rigid_body_modes(mesh, form)
  V = FunctionSpace(mesh, H1Field, Lagrange)
  modes = FEC.rigid_body_modes(V)
  X = mesh.nodal_coords
  ND, NN = size(X)
  xc = FEC.centroid(V)
  n_modes = ND == 2 ? 3 : 6
  @test size(modes) == (n_modes, ND * NN)

  _check_rigid_body_modes(modes, X, xc)

  # the modes are the null space of the stiffness of an unconstrained body
  physics = Mechanics(form)
  asm = SparseMatrixAssembler(VectorFunction(V, "displ"))
  p = create_parameters(mesh, asm, physics, create_properties(physics))
  assemble_stiffness!(asm, stiffness, create_unknowns(asm), p)
  K = Matrix(stiffness(asm))
  @test norm(K * modes') < 1e-10 * norm(K) * norm(modes)
  @test rank(modes) == n_modes
  @test rank(K; rtol = 1e-10) == ND * NN - n_modes

  for dev in filter(!=(cpu), backends)
    modes_dev = FEC.rigid_body_modes(dev(V))
    @test KA.get_backend(modes_dev) == KA.get_backend(dev(V).coords)
    @test Array(modes_dev) ≈ modes
  end
end

# there are no 1D meshes so only the coordinates are 1D
function test_rigid_body_modes_1d()
  V = FunctionSpace(StructuredMesh("quad", (0., 0.), (1., 1.), (2, 2)), H1Field, Lagrange)
  fields = map(fieldnames(typeof(V))) do name
    name == :coords ? H1Field([0. 1. 2. 5.]) : getfield(V, name)
  end
  V = FunctionSpace{false, H1Field}(fields...)
  @test FEC.centroid(V) ≈ [2.]
  @test FEC.rigid_body_modes(V) == ones(1, 4)
end

function test_juliac_safe_block_reference_element()
  mesh = UnstructuredMesh("mesh/multi_block_mesh_quad4_tri3.g")
  V_safe = FunctionSpace{true}(mesh, H1Field, Lagrange)
  V = FunctionSpace{false}(mesh, H1Field, Lagrange)
  for b in 1:length(block_names(V))
    ref_fe = FEC.block_reference_element(identity, V_safe, b)
    @test ref_fe === V_safe.ref_fes[V_safe.block_to_ref_fe_id[b]]
    @test typeof(ReferenceFiniteElements.element(ref_fe)) ==
          typeof(ReferenceFiniteElements.element(FEC.block_reference_element(V, b)))
    nq = @inferred FEC.block_reference_element(num_cell_quadrature_points, V_safe, b)
    @test nq == num_cell_quadrature_points(FEC.block_reference_element(V, b))
    @test FEC.block_quadrature_size(V_safe, b) == FEC.block_quadrature_size(V, b)
  end
  @test_throws ErrorException FEC.block_reference_element(V_safe, 1)
  inactive = length(block_names(V)) + 1
  @test_throws ErrorException FEC.block_reference_element(identity, V_safe, inactive)

  blocks_safe = Int[]
  blocks = Int[]
  FEC.foreach_block((ref_fe, b) -> push!(blocks_safe, num_cell_quadrature_points(ref_fe)), V_safe)
  FEC.foreach_block((ref_fe, b) -> push!(blocks, num_cell_quadrature_points(ref_fe)), V)
  @test blocks_safe == blocks
  @test length(blocks) == length(block_names(V))

  # per block physics as a Vector (Dict input) and as a NamedTuple
  nblocks = length(block_names(V))
  for physics in (collect(1:nblocks), NamedTuple{Tuple(Symbol.(block_names(V)))}(Tuple(1:nblocks)))
    for space in (V_safe, V)
      seen = Tuple{Int, Int, Int}[]
      FEC._foreach_block(space, physics) do phys, ref_fe, b
        push!(seen, (phys, num_cell_quadrature_points(ref_fe), b))
      end
      @test seen == [(b, blocks[b], b) for b in 1:nblocks]
    end
  end
end

@testset "FunctionSpaces" begin
  test_juliac_safe_block_reference_element()
  mesh = _function_space_helper()
  test_bad_interp_type(mesh)
  test_fspace_h1_field(mesh)
  test_fspace_hcurl_field(mesh)
  test_fspace_hdiv_field(mesh)
  test_fspace_l2_field(mesh)

  X = mesh.nodal_coords
  test_centroid(mesh, vec(sum(Array(X); dims = 2)) ./ size(X, 2))
  for elem_type in ("quad", "tri")
    mesh = StructuredMesh(elem_type, (-1., 0.), (2., 4.), (3, 4))
    test_centroid(mesh, [0.5, 2.])
    test_rigid_body_modes(mesh, PlaneStrain())
    test_current_configuration(mesh)
  end
  for elem_type in ("hex", "tet")
    mesh = StructuredMesh(elem_type, (-1., 0., 1.), (2., 4., 6.), (3, 4, 5))
    test_centroid(mesh, [0.5, 2., 3.5])
    test_rigid_body_modes(mesh, ThreeDimensional())
    test_current_configuration(mesh)
  end
  test_rigid_body_modes_1d()
end