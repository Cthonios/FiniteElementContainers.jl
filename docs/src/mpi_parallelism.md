```@meta
CurrentModule = FiniteElementContainers
```

# MPI

With [PartitionedArrays.jl](https://github.com/PartitionedArrays/PartitionedArrays.jl) loaded, the same functions
work on a mesh that is distributed over several MPI ranks. Each rank assembles its own part
with the serial code, and only vectors and matrices are exchanged.

## Example

While developing, the ranks can be simulated in a single process, as is done here with two.

```@example mpi
using FiniteElementContainers
using Krylov
using LinearAlgebra
using PartitionedArrays

struct Poisson{F <: Function} <: AbstractPhysics{1, 0, 0}
    f::F
end

@inline function FiniteElementContainers.residual(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; X_q, N, ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    ∇u_q = unpack_field(interpolate_field_gradients(physics, interps, u_el), 1)
    return JxW * (∇N_X * ∇u_q - physics.f(X_q, t) * N)
end

@inline function FiniteElementContainers.stiffness(
    physics::Poisson, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * ∇N_X * ∇N_X'
end

serial_mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (21, 21))
FiniteElementContainers.write_to_file(serial_mesh, "mpi_square.g")

num_ranks = 2
ranks = LinearIndices((num_ranks,))
mesh = UnstructuredMesh("mpi_square.g", num_ranks, ranks)
nothing # hide
```

This splits the file with the Exodus tool `decomp` and reads one part per rank. Gmsh files can be distributed
by [t8code](@ref "Adaptive meshes").
The setup differs from the serial one in one place: the `DofManager` is created first and takes the Dirichlet conditions.

```@example mpi
f(x, t) = 2 * π^2 * sin(π * x[1]) * sin(π * x[2])
physics = Poisson(f)
u = ScalarFunction(FunctionSpace(mesh, H1Field, Lagrange), "u")
dbcs = [
    DirichletBC("u", (x, t) -> 0.0; sideset_name = side)
    for side in ("left", "right", "bottom", "top")
]

dof = DofManager(u, dbcs)
asm = SparseMatrixAssembler(dof)
p = create_parameters(mesh, asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
nothing # hide
```

The solvers and integrators do not support distributed problems yet, so assemble and solve directly:

```@example mpi
U = create_field(asm)
update_bc_values!(p, asm)
update_field_dirichlet_bcs!(U, p)

assemble_stiffness!(asm, stiffness, U, p)
assemble_vector!(asm, residual, U, p)
K, R = stiffness(asm), residual(asm)

workspace = Krylov.CgWorkspace(K, R)
Krylov.cg!(workspace, K, -R; atol = 1e-12, rtol = 1e-12)
Uu, stats = Krylov.results(workspace)
update_field_unknowns!(U, dof, Uu)
@assert isapprox(maximum(map(maximum, partition(U))), 1; atol = 5e-3) # hide
stats.solved
```

The same without a matrix, where the preconditioner does not depend on the decomposition either:

```@example mpi
mf_asm = MatrixFreeAssembler(dof)
mf_p = create_parameters(mesh, mf_asm, physics, create_properties(physics); dirichlet_bcs = dbcs)
update_bc_values!(mf_p, mf_asm)
mf_U = create_field(mf_asm)
update_field_dirichlet_bcs!(mf_U, mf_p)
assemble_vector!(mf_asm, residual, mf_U, mf_p)
K_mf = stiffness(mf_asm, mf_U, mf_p)
P = FiniteElementContainers.ChebyshevPreconditioner(K_mf)
Uu_mf, stats_mf = cg(K_mf, -residual(mf_asm); M = P, ldiv = true, atol = 1e-12, rtol = 1e-12)
@assert norm(Uu_mf - Uu) < 1e-8 * norm(Uu) # hide
stats.niter, stats_mf.niter
```

For [several fields](@ref "Several fields"), pass the functions and all Dirichlet conditions to
`BlockSparseMatrixAssembler((u, p), dbcs)`. See `examples/cooks_membrane/script_mpi.jl` in the repository.

Each rank writes its own file. With `true` as third argument they are joined with `epu` on closing.

```@example mpi
pp = PostProcessor("mpi_output.e", mesh, true; extra_nodal_names = [names(u)...])
write_times(pp, 1, 0.0)
write_field(pp, 1, ["u"], U)
close(pp)
@assert size(UnstructuredMesh("mpi_output.e").nodal_coords, 2) == 441 # hide
isfile("mpi_output.e")
```

## Running with MPI

Replace the definition of `ranks` by

```julia
using MPI
MPI.Init()
num_ranks = MPI.Comm_size(MPI.COMM_WORLD)
ranks = distribute_with_mpi(LinearIndices((num_ranks,)))
```

and start the script with

```bash
mpiexec -n 4 julia --project script.jl
```

Also call `BLAS.set_num_threads(1)` from `LinearAlgebra` in the script. By default every rank starts a BLAS thread for
each core once its vectors have more than about 10 000 entries, and the solver gets slower by orders of magnitude.

`examples/parrays-example` in the repository is a complete script.

## Adaptive meshes

With `using Gmsh, T8code`, a Gmsh file of triangles or tetrahedra is distributed without `decomp`, and can be
[refined and coarsened](@ref "Refining a mesh"). Each rank passes the ids of its own elements:

```julia
mesh = UnstructuredMesh(T8codeMesh(), "square.geo", num_ranks, ranks)
refined, coarsened = tuple_of_arrays(map(mark_elements, mesh.mesh, partition(U)))
new_mesh = refine(mesh, refined; coarsen_elements = coarsened)

dof = DofManager(ScalarFunction(FunctionSpace(new_mesh, H1Field, Lagrange), "u"), dbcs)
U_new = create_field(dof)
transfer_field!(U_new, new_mesh, U, mesh)
```

`mark_elements` stands for a function that returns the ids to refine and to coarsen. The elements are
distributed evenly again after each change, and the result does not depend on the number of ranks.
`examples/adaptive_poisson` in the repository is a complete script.

- All ranks have to call these functions.
- Every rank has the whole mesh of the file, but only its own part of the refined mesh. Start from a
  coarse file and refine it.
- The parts follow the order of the elements in the file, so they are often not connected.
- Ranks cannot be simulated in a single process.

## Limitations

- Every part needs elements of every block of the mesh.
- Periodic boundary conditions raise an `ArgumentError`.
- Of the Krylov.jl methods, only the conjugate gradient method is set up for distributed matrices. The operators of a
  `MatrixFreeAssembler` also work with `bicgstab`, `cr`, `fgmres`, `fom`, `gmres` and `minres`.
- `IterativeLinearSolver`, `NewtonSolver` and `QuasiStaticIntegrator` need a serial assembler.

## How it works

`decomp` partitions the elements, so nodes between two parts exist on several ranks. Each shared node is *owned*
by the highest rank that touches it. The other copies are *ghosts*.

- **Field dofs** are numbered as in the serial code, by the node ids of the original mesh:
  `NF * (node - 1) + component`.
- **Unknowns** are numbered contiguously per rank. Only the owner of a dof decides whether it is constrained.
- **Residual**: each rank assembles its elements, then sends the sums at ghost dofs to their owners.
- **Stiffness**: the sparsity pattern and the communication plan are computed once, when the assembler is created. Later
  assemblies only update values.

`residual(asm)` and `stiffness(asm)` return the same object on every call, updated in place.

## API

```@autodocs
Modules = [Main.parrays_ext]
Order = [:module, :type, :function]
```
