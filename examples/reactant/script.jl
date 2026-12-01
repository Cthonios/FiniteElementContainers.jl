import FiniteElementContainers as FEC
using CUDA
using FiniteElementContainers
using Reactant
using ReferenceFiniteElements

mesh_file = dirname(dirname(Base.source_dir())) * "/test/mesh/square_quad_mesh.g"
bc_func(_, _) = 0.
f(X, _) = 2. * π^2 * sin(2π * X[1]) * sin(2π * X[2])

include("../../test/physics/Poisson.jl")

mesh = UnstructuredMesh(mesh_file)
mesh = UnstructuredMesh(mesh_file)
# dbcs = DirichletBC[
#     DirichletBC(:u, bc_func; nodeset_name = :boundary)
# ]
dbcs = DirichletBC[
    DirichletBC("u", bc_func; sideset_name = "sset_1"),
    DirichletBC("u", bc_func; sideset_name = "sset_2"),
    DirichletBC("u", bc_func; sideset_name = "sset_3"),
    DirichletBC("u", bc_func; sideset_name = "sset_4"),
]
V = FunctionSpace(mesh, H1Field, Lagrange) 
physics = Poisson(f)
props = create_properties(physics)
u = ScalarFunction(V, "u")
# asm = SparseMatrixAssembler(u; use_condensed = true)
asm = SparseMatrixAssembler(u; use_inplace_methods = true)
U = create_field(asm)

x = Reactant.to_rarray(mesh.nodal_coords)

V = Reactant.to_rarray(V)

asm = Reactant.to_rarray(asm)

Uu = create_unknowns(asm.dof)
U = Reactant.to_rarray(U)

FEC.update_field_unknowns!(U, asm.dof, Uu)
