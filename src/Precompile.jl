struct PrecompilePhysics{NF} <: AbstractPhysics{NF, 0, 0}
end

# setup in order of normal operations
function _precompile_setup(mesh, u; use_condensed = false, bc_kwargs...)
  dbcs = DirichletBC[DirichletBC(n, (_, _) -> 0.; bc_kwargs...) for n in names(u)]
  asm = SparseMatrixAssembler(u; use_condensed = use_condensed)
  physics = PrecompilePhysics{length(names(u))}()
  p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
  update_bc_values!(p, asm)
  Uu = create_unknowns(asm)
  create_field(asm)
  stiffness(asm)
  mass(asm)
  residual(asm)
  hvp(asm, Uu)
  return nothing
end

function _precompile_block_setup(mesh, fields)
  asm = BlockSparseMatrixAssembler(fields)
  physics = PrecompilePhysics{length(fields)}()
  p = create_parameters(mesh, asm, physics, create_properties(physics))
  update_bc_values!(p, asm)
  create_unknowns(asm)
  stiffness(asm)
  residual(asm)
  return nothing
end

@setup_workload begin
  @compile_workload begin
    mesh = UnstructuredMesh(joinpath(@__DIR__, "..", "test", "mesh", "multi_block_mesh_quad4_tri3.g"))
    V = FunctionSpace(mesh, H1Field, Lagrange)
    for u in (ScalarFunction(V, "u"), VectorFunction(V, "u"))
      _precompile_setup(mesh, u; nodeset_name = "boundary")
    end

    for (type, ND) in (("quad", 2), ("tri", 2), ("hex", 3), ("tet", 3))
      mesh = StructuredMesh(type, ntuple(_ -> 0., ND), ntuple(_ -> 1., ND), ntuple(_ -> 3, ND))
      V = FunctionSpace(mesh, H1Field, Lagrange)
      for u in (ScalarFunction(V, "u"), VectorFunction(V, "u")), use_condensed in (false, true)
        _precompile_setup(mesh, u; use_condensed = use_condensed, nodeset_name = "left")
      end

      sigma = ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "sigma")
      _precompile_setup(mesh, sigma; sideset_name = "left")
      if ND == 2
        A = ScalarFunction(FunctionSpace(mesh, HcurlField, NedelecFirstKind), "A")
        _precompile_setup(mesh, A; sideset_name = "left")
      end

      u = ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0), "u")
      _precompile_block_setup(mesh, (sigma, u))
    end
  end
end
