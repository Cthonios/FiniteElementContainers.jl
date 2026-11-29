# common deps
import FiniteElementContainers as FEC
import FiniteElementContainers: BCBookKeeping
import FiniteElementContainers.EntityNameNotProvidedError as E1
import FiniteElementContainers.UnsureEntityTypeError as E2
import FiniteElementContainers.VariableNameNotFoundError as E3
import FiniteElementContainers.AppTools: EXPR_WIDTH
import FiniteElementContainers.Expressions: ScalarExpressionFunction
import FiniteElementContainers.Expressions: VectorExpressionFunction
import KernelAbstractions as KA
import LinearAlgebra: diag
using Adapt
using Exodus
using FiniteElementContainers
using Krylov
using LinearAlgebra
using ReferenceFiniteElements
using SparseArrays
using SparseMatricesCSR
using StaticArrays
using Tensors
using Test

TEST_GPU = false

# different convenience flags for testing all
# extensions with different backends
if "--test-amdgpu-all" in ARGS
    TEST_GPU = true
    push!(ARGS, "--test-amdgpu")
    push!(ARGS, "--test-apps")
    push!(ARGS, "--test-gmsh")
    push!(ARGS, "--test-mpi")
end

if "--test-cpu-all" in ARGS
    push!(ARGS, "--test-apps")
    push!(ARGS, "--test-gmsh")
    push!(ARGS, "--test-mpi")
end

if "--test-cuda-all" in ARGS
    TEST_GPU = true
    push!(ARGS, "--test-apps")
    push!(ARGS, "--test-cuda")
    push!(ARGS, "--test-gmsh")
    push!(ARGS, "--test-mpi")
end

# necessary using statements for different
# backends/extensions
if "--test-amdgpu" in ARGS
    @eval using AMDGPU
    TEST_GPU = true
end
if "--test-apps" in ARGS
    @eval import FiniteElementContainers.AppTools as AT
    @eval using JuliaC 
end
if "--test-cuda" in ARGS
    @eval using CUDA
    TEST_GPU = true
end
if "--test-gmsh" in ARGS @eval using Gmsh end
if "--test-mpi" in ARGS @eval using PartitionedArrays end

include("TestUtils.jl")

backends = _get_backends()

# common physics
include("mechanics/TestMechanicsCommon.jl")
include("poisson/TestPoissonCommon.jl")

# common tests
# include("unit_tests/TestAssemblers.jl")
include("unit_tests/TestBCs.jl")
include("unit_tests/TestBlockOrdering.jl")
include("unit_tests/TestDofManagers.jl")
include("unit_tests/TestElementAssembly.jl")
include("unit_tests/TestExpressions.jl")
include("unit_tests/TestFields.jl")
include("unit_tests/TestFormulations.jl")
include("unit_tests/TestFunctions.jl")
include("unit_tests/TestFunctionSpaces.jl")
include("unit_tests/TestICs.jl")
include("unit_tests/TestIntegrals.jl")
include("unit_tests/TestMesh.jl")
include("unit_tests/TestPhysics.jl")
include("unit_tests/TestPreferences.jl")
include("unit_tests/TestTetra15.jl")

if "--test-apps" in ARGS
    @eval include("unit_tests/TestAppTools.jl")
end

if "--test-mpi" in ARGS
    @eval include("ext/TestPartitionedArraysExt.jl")
end
