# Run from this directory with
#   julia --project=../../test script.jl
# or with MPI after switching distribute below
#   mpiexec -n 4 julia --project=../../test script.jl
# then check the result against the exact solution with compare.jl
using Exodus
using FiniteElementContainers
using Krylov
using LinearAlgebra
using PartitionedArrays

include("../../test/physics/Poisson.jl")
f(X, _) = 2. * π^2 * sin(2π * X[1]) * sin(2π * X[2])
bc_func(_, _) = 0.
# mesh_file = joinpath(@__DIR__, "square.g")
mesh_file = joinpath(@__DIR__, "mesh-refined.g")
output_file = joinpath(@__DIR__, "output.e")

num_ranks = 4
# distribute = identity
distribute = distribute_with_mpi
ranks = distribute(LinearIndices((num_ranks,)))

mesh    = UnstructuredMesh(mesh_file, num_ranks, ranks)
V       = FunctionSpace(mesh, H1Field, Lagrange)
physics = Poisson(f)
props   = create_properties(physics)
u       = ScalarFunction(V, "u")
# dbcs    = DirichletBC[
#     DirichletBC("u", bc_func; nodeset_name = "boundary")
# ]
dbcs    = DirichletBC[
    DirichletBC("u", bc_func; nodeset_name = "nset_1")
    DirichletBC("u", bc_func; nodeset_name = "nset_2")
    DirichletBC("u", bc_func; nodeset_name = "nset_3")
    DirichletBC("u", bc_func; nodeset_name = "nset_4")
]
dof     = DofManager(u, dbcs)
asm     = SparseMatrixAssembler(dof)
p       = create_parameters(mesh, asm, physics, props; dirichlet_bcs = dbcs)

U = create_field(asm)
update_field_dirichlet_bcs!(U, p)

assemble_stiffness!(asm, stiffness, U, p)
K = stiffness(asm)

assemble_vector!(asm, residual, U, p)
R = residual(asm)

cg_workspace = CgWorkspace(K, R)
Krylov.cg!(cg_workspace, K, -R; atol = 1.e-12, rtol = 1.e-12)
Uu, stats = Krylov.results(cg_workspace)
update_field_unknowns!(U, dof, Uu)

pp = PostProcessor(output_file, mesh, true; extra_nodal_names = [names(u)...])
write_times(pp, 1, 0.0)
write_field(pp, 1, ["u"], U)
close(pp)
