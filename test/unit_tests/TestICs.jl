dummy_ic_func_1(x) = 3.

# @testsnippet ICHelper begin
function _ic_helper()
    mesh = UnstructuredMesh("mesh/square_quad_mesh.g")
    fspace = FunctionSpace(mesh, H1Field, Lagrange)
    u = VectorFunction(fspace, "displ")
    dof = DofManager(u)
    return mesh, dof
end

# @testitem "ICs - test_ic_input" setup=[ICHelper] begin
function test_ic_input()
    ic = InitialCondition("my_var", dummy_ic_func_1; block_name = "my_block")
    @test ic.block_name == "my_block"
    @test ic.nset_name === nothing
    @test ic.sset_name === nothing
    @test typeof(ic.func) == typeof(dummy_ic_func_1)
    @test ic.var_name == "my_var"
end

function test_ic_container_init_and_update_block(mesh, dof)
    ic_in = InitialCondition("displ_x", dummy_ic_func_1; block_name = "block_1")
    ics = InitialConditions(mesh, dof, [ic_in])
    @show ics
    U = create_field(dof)
    X = mesh.nodal_coords
    FiniteElementContainers.update_ic_values!(ics, X)
    @test all(values(ics.ic_caches)[1].vals .== 3.)
    update_field_ics!(U, ics)
    @test all(U[1, :] .== 3.)
    @test all(U[2, :] .== 0.)
end

function test_ic_container_init_and_update_nodeset(mesh, dof)
    nodes = mesh.nodeset_nodes["nset_1"]
    ic_in = InitialCondition("displ_x", dummy_ic_func_1; nodeset_name = "nset_1")
    ics = InitialConditions(mesh, dof, [ic_in])
    @show ics
    U = create_field(dof)
    X = mesh.nodal_coords
    FiniteElementContainers.update_ic_values!(ics, X)
    @test all(values(ics.ic_caches)[1].vals .== 3.)
    update_field_ics!(U, ics)
    @test all(U[1, nodes] .== 3.)
    @test all(U[2, nodes] .== 0.)
end

function test_ic_container_init_and_update_sideset(mesh, dof)
    nodes = mesh.sideset_nodes["sset_1"]
    ic_in = InitialCondition("displ_x", dummy_ic_func_1; sideset_name = "sset_1")
    ics = InitialConditions(mesh, dof, [ic_in])
    @show ics
    U = create_field(dof)
    X = mesh.nodal_coords
    FiniteElementContainers.update_ic_values!(ics, X)
    @test all(values(ics.ic_caches)[1].vals .== 3.)
    update_field_ics!(U, ics)
    @test all(U[1, nodes] .== 3.)
    @test all(U[2, nodes] .== 0.)
end

function test_ic_container_init_and_update_expression(mesh, dof)
    expr_func = ScalarExpressionFunction{Float64}("3.0", ["x", "y"])
    ic_in = InitialCondition{ScalarExpressionFunction{Float64}}("displ_x", expr_func, "block_1", nothing, nothing)
    ics = InitialConditions(mesh, dof, [ic_in])
    U = create_field(dof)
    X = mesh.nodal_coords
    FiniteElementContainers.update_ic_values!(ics, X)
    @test all(values(ics.ic_caches)[1].vals .== 3.)
    update_field_ics!(U, ics)
    @test all(U[1, :] .== 3.)
    @test all(U[2, :] .== 0.)
end

# TODO add adapt test methods and gpu methods?

@testset "Initial conditions" begin
    mesh, dof = _ic_helper()
    test_ic_input()
    test_ic_container_init_and_update_block(mesh, dof)
    test_ic_container_init_and_update_nodeset(mesh, dof)
    test_ic_container_init_and_update_sideset(mesh, dof)
    test_ic_container_init_and_update_expression(mesh, dof)
end
