function test_connectivity()
  ref_fe_1 = ReferenceFE(Quad{Lagrange, 1}(), GaussLobattoLegendre(1))
  ref_fe_2 = ReferenceFE(Tri{Lagrange, 1}(), GaussLobattoLegendre(1))
  conns_in = [
    [
      1 5 9;
      2 6 10;
      3 7 11;
      4 8 12
    ],
    [
      13 16 19 22 25; 
      14 17 20 23 26;
      15 18 21 24 27
    ]
  ]
  els_in = [
    [1, 2, 3],
    [4, 5, 6, 7, 8]
  ]
  conn = Connectivity(conns_in)
  # testing block view
  block_conn = connectivity(conn, 1)
  @test size(block_conn) == (4, 3)
  @test connectivity(ref_fe_1, conn.data, 1, 1) == [1, 2, 3, 4]
  @test connectivity(ref_fe_1, conn.data, 2, 1) == [5, 6, 7, 8]
  @test connectivity(ref_fe_1, conn.data, 3, 1) == [9, 10, 11, 12]
  block_conn = connectivity(conn, 2)
  @test size(block_conn) == (3, 5)
  @test connectivity(ref_fe_2, conn.data, 1, 13) == [13, 14, 15]
  @test connectivity(ref_fe_2, conn.data, 2, 13) == [16, 17, 18]
  @test connectivity(ref_fe_2, conn.data, 3, 13) == [19, 20, 21]
  @test connectivity(ref_fe_2, conn.data, 4, 13) == [22, 23, 24]
  @test connectivity(ref_fe_2, conn.data, 5, 13) == [25, 26, 27]

  # testing v2 connectivity
  conn = FEC.Connectivity_v2(conn)
  # block 1
  @test map(x -> connectivity(conn, x, 1, 1), 1:4) == [1, 2, 3, 4]
  @test map(x -> connectivity(conn, x, 2, 1), 1:4) == [5, 6, 7, 8]
  @test map(x -> connectivity(conn, x, 3, 1), 1:4) == [9, 10, 11, 12]
  # block 2
  @test map(x -> connectivity(conn, x, 1, 2), 1:3) == [13, 14, 15]
  @test map(x -> connectivity(conn, x, 2, 2), 1:3) == [16, 17, 18]
  @test map(x -> connectivity(conn, x, 3, 2), 1:3) == [19, 20, 21]
  @test map(x -> connectivity(conn, x, 4, 2), 1:3) == [22, 23, 24]
  @test map(x -> connectivity(conn, x, 5, 2), 1:3) == [25, 26, 27]
end

function test_h1_field()
  data = rand(2, 20)
  field = H1Field(data)
  
  @test eltype(field) == eltype(data)
  @test ndims(field) == 2
  @test size(field) == size(data)
  @test num_fields(field) == size(data, 1)
  @test num_entities(field) == size(data, 2)
  @test typeof(similar(field)) == typeof(field) 
  @test all(unique(field) .≈ unique(field.data))
  @test KA.get_backend(field) == KA.CPU()

  # test adapt
  for backend in backends
    if backend == cpu
      continue
    end
    to = _backend_to_array_type(backend)
    field_gpu = adapt(to, field)
    field_cpu = adapt(Array, field_gpu)
    @test all(field_cpu .≈ field)
  end

  # test basic axes and basic getindex
  for n in axes(data)
    @test field[n] == data[n]
  end

  # test dual index getindex
  for n in axes(data, 2)
    for d in axes(data, 1)
      @test field[d, n] == data[d, n]
    end
  end

  # test dual number setindex
  data_2 = rand(2, 20)
  for n in axes(data, 2)
    for d in axes(data, 1)
      field[d, n] = data_2[d, n]
      @test field[d, n] == data_2[d, n]
    end
  end

  # test fill!
  fill!(field, 3.9)
  @test all(field .≈ 3.9)

  # similar
  new_field = similar(field)
  new_field .= field
  @test all(field .≈ new_field)
end

function test_hcurl_field()
  data = rand(2, 20)
  field = HcurlField(data)
  
  @test eltype(field) == eltype(data)
  @test size(field) == size(data)
  @test num_fields(field) == size(data, 1)
  @test num_entities(field) == size(data, 2)
  @test typeof(similar(field)) == typeof(field) 

  # test basic axes and basic getindex
  for n in axes(data)
    @test field[n] == data[n]
  end

  # test dual index getindex
  for n in axes(data, 2)
    for d in axes(data, 1)
      @test field[d, n] == data[d, n]
    end
  end

  # test dual number setindex
  data_2 = rand(2, 20)
  for n in axes(data, 2)
    for d in axes(data, 1)
      field[d, n] = data_2[d, n]
      @test field[d, n] == data_2[d, n]
    end
  end
end

function test_hdiv_field()
  data = rand(2, 20)
  field = HdivField(data)
  
  @test eltype(field) == eltype(data)
  @test size(field) == size(data)
  @test num_fields(field) == size(data, 1)
  @test num_entities(field) == size(data, 2)
  @test typeof(similar(field)) == typeof(field) 

  # test basic axes and basic getindex
  for n in axes(data)
    @test field[n] == data[n]
  end

  # test dual index getindex
  for n in axes(data, 2)
    for d in axes(data, 1)
      @test field[d, n] == data[d, n]
    end
  end

  # test dual number setindex
  data_2 = rand(2, 20)
  for n in axes(data, 2)
    for d in axes(data, 1)
      field[d, n] = data_2[d, n]
      @test field[d, n] == data_2[d, n]
    end
  end
end

function test_l2_field()
  a1 = rand(2, 3, 40)
  a2 = rand(2, 4, 10)
  field = L2Field([a1, a2])
  @show field
  @test size(FiniteElementContainers.block_view(field, 1)) == (2, 3, 40)
  @test size(FiniteElementContainers.block_view(field, 2)) == (2, 4, 10)

  bview = FiniteElementContainers.block_view(field, 1)
  for k in axes(bview, 3)
    for j in axes(bview, 2)
      for i in axes(bview, 1)
        @test bview[i, j, k] ≈ a1[i, j, k]
      end
    end
  end

  bview = FiniteElementContainers.block_view(field, 2)
  for k in axes(bview, 3)
    for j in axes(bview, 2)
      for i in axes(bview, 1)
        @test bview[i, j, k] ≈ a2[i, j, k]
      end
    end
  end
end

function test_property_field_all_constant()
  props_1 = rand(2)
  props_2 = rand(3)
  props = FiniteElementContainers.PropertyField([props_1, props_2])
  @test all(FiniteElementContainers.properties(props, 1, 1) .≈ props_1)
  @test all(FiniteElementContainers.properties(props, 100, 1) .≈ props_1)

  @test all(FiniteElementContainers.properties(props, 1, 2) .≈ props_2)
  @test all(FiniteElementContainers.properties(props, 100, 2) .≈ props_2)
end

function test_property_field_mixed_constant_and_element_level()
  props_1 = rand(3)
  props_2 = rand(4, 20)
  props = FiniteElementContainers.PropertyField(VecOrMat{Float64}[props_1, props_2])
  # The plain array literal, element type `Array{Float64}`, is what
  # `_setup_properties` builds from a NamedTuple or a Dict; it takes the
  # converting method and gives the same field.
  props_literal = FiniteElementContainers.PropertyField([props_1, props_2])
  @test props_literal.data == props.data
  @test props_literal.isblockconstant == props.isblockconstant
  @test all(FiniteElementContainers.properties(props, 1, 1) .≈ props_1)
  @test all(FiniteElementContainers.properties(props, 100, 1) .≈ props_1)

  for e in axes(props_2, 2)
    @test all(FiniteElementContainers.properties(props, e, 2) .≈ props_2[:, e])
  end
end

function test_property_field_all_element_level()
  props_1 = rand(3, 10)
  props_2 = rand(4, 20)
  props = FiniteElementContainers.PropertyField([props_1, props_2])
  for e in axes(props_1, 2)
    @test all(FiniteElementContainers.properties(props, e, 1) .≈ props_1[:, e])
  end
  for e in axes(props_2, 2)
    @test all(FiniteElementContainers.properties(props, e, 2) .≈ props_2[:, e])
  end
end

function test_property_field_static_arrays()
  # `create_properties` implementations hand back an SVector, so the
  # constructor has to take one.
  props_1 = SVector{2, Float64}(rand(2))
  props_2 = SVector{3, Float64}(rand(3))
  props = FiniteElementContainers.PropertyField([props_1, props_2])
  @test all(FiniteElementContainers.properties(props, 1, 1) .≈ props_1)
  @test all(FiniteElementContainers.properties(props, 100, 1) .≈ props_1)
  @test all(FiniteElementContainers.properties(props, 1, 2) .≈ props_2)
  @test all(FiniteElementContainers.properties(props, 100, 2) .≈ props_2)

  # ...and mixed with an element-level block, static or not.
  props_3 = SMatrix{2, 4, Float64, 8}(rand(2, 4))
  mixed = FiniteElementContainers.PropertyField([props_1, props_3])
  @test all(FiniteElementContainers.properties(mixed, 7, 1) .≈ props_1)
  for e in axes(props_3, 2)
    @test all(FiniteElementContainers.properties(mixed, e, 2) .≈ props_3[:, e])
  end
end

function test_property_field_promotes_eltypes()
  props = FiniteElementContainers.PropertyField([[1, 2], [3.5, 4.5]])
  @test eltype(props) == Float64
  @test all(FiniteElementContainers.properties(props, 1, 1) .≈ [1.0, 2.0])
  @test all(FiniteElementContainers.properties(props, 1, 2) .≈ [3.5, 4.5])
end

function test_property_field_rejects_bad_inputs()
  # A rank-3 array has no reading as either constant or element-level, and an
  # empty block list has no reading at all.  Both should say so.
  @test_throws ArgumentError FiniteElementContainers.PropertyField([rand(2, 2, 2)])
  @test_throws ArgumentError FiniteElementContainers.PropertyField(["not numbers"])
  @test_throws ArgumentError FiniteElementContainers.PropertyField([])
end

function test_property_field_does_not_alias_input()
  props_1 = rand(3)
  props = FiniteElementContainers.PropertyField([props_1])
  original = copy(props_1)
  props_1 .= 0.0
  @test all(FiniteElementContainers.properties(props, 1, 1) .≈ original)
end

function test_property_field_view_eltype_is_concrete()
  # `PropertyFieldView` must carry the element type as a parameter.  Declaring
  # it as `AbstractVector{eltype(D)}` over a bare `D` silently yields
  # `AbstractVector{Any}`, because `eltype` of an unbound TypeVar is `Any`.
  # Downstream that is not cosmetic: ConstitutiveModels' `module_props` builds
  # `SVector{NP, eltype(props)}`, so an `Any` eltype turns every constitutive
  # evaluation into a boxed, dynamically dispatched call.
  props = FiniteElementContainers.PropertyField([[1.0, 2.0, 3.0]])
  view = FiniteElementContainers.properties(props, 1, 1)
  @test eltype(view) === Float64
  @test view isa AbstractVector{Float64}
  @test eltype(collect(view)) === Float64
  @test isconcretetype(eltype(SVector{2, eltype(view)}(view[1], view[2])))
  @test Base.IndexStyle(typeof(view)) === IndexLinear()
end

function test_property_field_view_is_bounds_checked()
  # Every block's properties live in one flat vector, so an unchecked
  # out-of-range read returns the *next* block's properties instead of
  # failing.  Two blocks with different property counts make that concrete.
  props = FiniteElementContainers.PropertyField([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0]])
  block1 = FiniteElementContainers.properties(props, 1, 1)
  @test length(block1) == 3
  @test block1[3] ≈ 3.0
  # Without a bounds check this returns 10.0 -- block 2's first property.
  @test_throws BoundsError block1[4]
  @test_throws BoundsError block1[0]

  block2 = FiniteElementContainers.properties(props, 1, 2)
  @test length(block2) == 4
  @test block2[4] ≈ 40.0
  @test_throws BoundsError block2[5]
end

function test_state_variable_field_view_indexing()
  # `state_variables(field, q, e, b)` must address the same entry that
  # `block_view(field, b)[:, q, e]` does -- the flat offset arithmetic is the
  # only thing standing between a quadrature point and its neighbour's state.
  a1 = rand(2, 3, 5)   # 2 state vars, 3 quadrature points, 5 elements
  a2 = rand(4, 2, 7)   # a second block with a different shape
  field = StateVariableField([a1, a2])

  for (b, a) in enumerate((a1, a2))
    for e in axes(a, 3), q in axes(a, 2)
      sv = FiniteElementContainers.state_variables(field, q, e, b)
      @test length(sv) == size(a, 1)
      @test all(sv[i] ≈ a[i, q, e] for i in axes(a, 1))
    end
  end

  # Same eltype trap as PropertyFieldView: an unparameterized `eltype(D)` in
  # the supertype silently yields `Any`, which un-isbits anything built from it.
  sv = FiniteElementContainers.state_variables(field, 1, 1, 1)
  @test eltype(sv) === Float64
  @test sv isa AbstractVector{Float64}
  @test eltype(collect(sv)) === Float64
  @test Base.IndexStyle(typeof(sv)) === IndexLinear()
end

function test_state_variable_field_view_is_bounds_checked()
  # All blocks share one flat vector, so an unchecked read runs into the
  # neighbouring quadrature point, element, or block rather than failing.
  field = StateVariableField([rand(2, 3, 5), rand(4, 2, 7)])
  sv = FiniteElementContainers.state_variables(field, 1, 1, 1)
  @test length(sv) == 2
  @test_throws BoundsError sv[3]
  @test_throws BoundsError sv[0]
  @test_throws BoundsError sv[3] = 1.0
end

function test_state_variable_field_view_setindex()
  # `setindex!` is what the constitutive update writes new state through, so
  # it has to land in the flat storage at the same place `getindex` reads.
  a = rand(2, 3, 4)
  field = StateVariableField([copy(a)])
  sv = FiniteElementContainers.state_variables(field, 2, 3, 1)
  sv[1] = -1.0
  sv[2] = -2.0
  @test FiniteElementContainers.block_view(field, 1)[1, 2, 3] ≈ -1.0
  @test FiniteElementContainers.block_view(field, 1)[2, 2, 3] ≈ -2.0
  # Nothing else moved.
  bv = FiniteElementContainers.block_view(field, 1)
  for e in axes(a, 3), q in axes(a, 2), i in axes(a, 1)
    (q, e) == (2, 3) && continue
    @test bv[i, q, e] ≈ a[i, q, e]
  end
end

function test_state_variable_field()
  a1 = rand(2, 3, 40)
  a2 = rand(3, 4, 10)
  field = StateVariableField([a1, a2])
  @show field
  @test size(FiniteElementContainers.block_view(field, 1)) == (2, 3, 40)
  @test size(FiniteElementContainers.block_view(field, 2)) == (3, 4, 10)

  bview = FiniteElementContainers.block_view(field, 1)
  for k in axes(bview, 3)
    for j in axes(bview, 2)
      for i in axes(bview, 1)
        @test bview[i, j, k] ≈ a1[i, j, k]
      end
    end
  end

  bview = FiniteElementContainers.block_view(field, 2)
  for k in axes(bview, 3)
    for j in axes(bview, 2)
      for i in axes(bview, 1)
        @test bview[i, j, k] ≈ a2[i, j, k]
      end
    end
  end
end

@testset "Fields" begin
  test_connectivity()
  test_h1_field()
  test_hcurl_field()
  test_hdiv_field()
  test_l2_field()
  test_property_field_all_constant()
  test_property_field_mixed_constant_and_element_level()
  test_property_field_all_element_level()
  test_property_field_static_arrays()
  test_property_field_promotes_eltypes()
  test_property_field_rejects_bad_inputs()
  test_property_field_does_not_alias_input()
  test_property_field_view_eltype_is_concrete()
  test_property_field_view_is_bounds_checked()
  test_state_variable_field_view_indexing()
  test_state_variable_field_view_is_bounds_checked()
  test_state_variable_field_view_setindex()
  test_state_variable_field()
end
