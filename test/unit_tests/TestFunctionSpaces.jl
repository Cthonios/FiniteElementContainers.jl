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
  V = FunctionSpace{H1Field}(fields...)
  @test FEC.centroid(V) ≈ [2.]
  @test FEC.rigid_body_modes(V) == ones(1, 4)
end

_given_elements_space(mesh) = FunctionSpace(mesh, H1Field, Lagrange, supported_elements(Val(2)))
_given_q_degree_space(mesh) =
  FunctionSpace(mesh, H1Field, Lagrange, supported_elements(Val(2)), GaussLegendre; q_degree = 3)

function test_given_elements()
  mesh = UnstructuredMesh("mesh/multi_block_mesh_quad4_tri3.g")
  # the types do not depend on the mesh, which executables built with --trim need
  V_given = @inferred _given_elements_space(mesh)
  V = FunctionSpace(mesh, H1Field, Lagrange)
  @test V_given.elements === supported_elements(Val(2))
  for b in 1:length(block_names(V))
    ref_fe = @inferred FEC.block_reference_element(V_given, b)
    @test ref_fe === V_given.ref_fes[b]
    @test ReferenceFiniteElements.element(ref_fe) ===
          ReferenceFiniteElements.element(FEC.block_reference_element(V, b))
    for space in (V_given, V)
      typed = FEC.block_reference_element(identity, space, b)
      @test typed isa TypedReferenceFE
      @test typed.cell_interps === space.ref_fes[b].cell_interps
    end
    nq = @inferred FEC.block_reference_element(num_cell_quadrature_points, V_given, b)
    @test nq == num_cell_quadrature_points(FEC.block_reference_element(V, b))
    @test FEC.block_quadrature_size(V_given, b) == FEC.block_quadrature_size(V, b)
  end
  # the blocks share the type of their reference elements, and that of the space
  # depends on the different elements but not on the blocks
  @test V.ref_fes isa Vector && isconcretetype(eltype(V.ref_fes))
  @test typeof(V.ref_fes) == typeof(V_given.ref_fes)
  @test Set(V.elements) == Set(map(ReferenceFiniteElements.element, V.ref_fes))
  @test allunique(V.elements)
  V_q = @inferred _given_q_degree_space(mesh)
  V_ref = FunctionSpace(mesh, H1Field, Lagrange, GaussLegendre; q_degree = 3)
  for (a, b, c) in zip(V_q.ref_fes, V_ref.ref_fes, V.ref_fes)
    @test a.cell_interps.w == b.cell_interps.w
    @test length(a.cell_interps.w) != length(c.cell_interps.w)
  end
  @test_throws ArgumentError FunctionSpace(mesh, H1Field, Lagrange, (Quad{Lagrange, 1}(),))
  @test_throws BoundsError FEC.block_reference_element(V_given, length(block_names(V)) + 1)

  blocks_given = Int[]
  blocks = Int[]
  FEC.foreach_block((ref_fe, b) -> push!(blocks_given, num_cell_quadrature_points(ref_fe)), V_given)
  FEC.foreach_block((ref_fe, b) -> push!(blocks, num_cell_quadrature_points(ref_fe)), V)
  @test blocks_given == blocks
  @test length(blocks) == length(block_names(V))

  # per block physics as a Vector (Dict input) and as a NamedTuple
  nblocks = length(block_names(V))
  for physics in (collect(1:nblocks), NamedTuple{Tuple(Symbol.(block_names(V)))}(Tuple(1:nblocks)))
    for space in (V_given, V)
      seen = Tuple{Int, Int, Int}[]
      FEC._foreach_block(space, physics) do phys, ref_fe, b
        push!(seen, (phys, num_cell_quadrature_points(ref_fe), b))
      end
      @test seen == [(b, blocks[b], b) for b in 1:nblocks]
    end
  end
end

# needed for trimmed executables
_given_l2_space(mesh) = FunctionSpace(mesh, L2Field, Lagrange, supported_elements(Val(2)))
_given_l2_space_degree_0(mesh) =
  FunctionSpace(mesh, L2Field, Lagrange, (Quad{Lagrange, 0}(), Tri{Lagrange, 0}()); p_degree = 0)
_given_hdiv_space(mesh) =
  FunctionSpace(mesh, HdivField, RaviartThomas, (Quad{RaviartThomas, 0}(), Tri{RaviartThomas, 0}()))
_given_hdiv_space_3d(mesh) =
  FunctionSpace(mesh, HdivField, RaviartThomas, (Hex{RaviartThomas, 0}(), Tet{RaviartThomas, 0}()))
_given_hcurl_space(mesh) = FunctionSpace(
  mesh, HcurlField, NedelecFirstKind, (Quad{NedelecFirstKind, 0}(), Tri{NedelecFirstKind, 0}())
)

function test_given_elements_other_spaces()
  mesh = UnstructuredMesh("mesh/multi_block_mesh_quad4_tri3.g")
  hex = StructuredMesh("hex", (0., 0., 0.), (1., 1., 1.), (3, 3, 3))
  for (create, m, V) in (
    (_given_l2_space, mesh, FunctionSpace(mesh, L2Field, Lagrange)),
    (_given_l2_space_degree_0, mesh, FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0)),
    (_given_hdiv_space, mesh, FunctionSpace(mesh, HdivField, RaviartThomas)),
    (_given_hdiv_space_3d, hex, FunctionSpace(hex, HdivField, RaviartThomas)),
    (_given_hcurl_space, mesh, FunctionSpace(mesh, HcurlField, NedelecFirstKind))
  )
    V_given = @inferred create(m)
    @test typeof(V_given.ref_fes) == typeof(V.ref_fes)
    @test map(ReferenceFiniteElements.element, V_given.ref_fes) == map(ReferenceFiniteElements.element, V.ref_fes)
    @test V_given.dof_conns.data == V.dof_conns.data
    @test V_given.elem_conns.data == V.elem_conns.data
    @test V.dof_signs === V_given.dof_signs === nothing || V.dof_signs.data == V_given.dof_signs.data
  end
  @test_throws ArgumentError FEC._topology_element(identity, "WEDGE")
end

@testset "FunctionSpaces" begin
  test_given_elements()
  test_given_elements_other_spaces()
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