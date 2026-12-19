struct PrecompilePhysics{NF} <: AbstractPhysics{NF, 0, 0}
end

# setup in order of normal operations
function _precompile_setup(mesh, physics, u, nset)
  dbcs = DirichletBC[DirichletBC(n, (_, _) -> 0.; nodeset_name = nset) for n in names(u)]
  asm = SparseMatrixAssembler(u)
  p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
  update_bc_values!(p, asm)
  create_unknowns(asm)
  stiffness(asm)
  mass(asm)
  residual(asm)
  return nothing
end

@setup_workload begin
  @compile_workload begin
    mesh = UnstructuredMesh(joinpath(@__DIR__, "..", "test", "mesh", "multi_block_mesh_quad4_tri3.g"))
    V = FunctionSpace(mesh, H1Field, Lagrange)
    for u in (ScalarFunction(V, "u"), VectorFunction(V, "u"))
      SparseMatrixAssembler(u)
    end

    for (type, ND) in (("quad", 2), ("hex", 3))
      mesh = StructuredMesh(type, ntuple(_ -> 0., ND), ntuple(_ -> 1., ND), ntuple(_ -> 3, ND))
      V = FunctionSpace(mesh, H1Field, Lagrange)
      _precompile_setup(mesh, PrecompilePhysics{1}(), ScalarFunction(V, "u"), "left")
      _precompile_setup(mesh, PrecompilePhysics{ND}(), VectorFunction(V, "u"), "left")
    end
  end
end
