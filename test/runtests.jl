# common deps
import FiniteElementContainers as FEC
import FiniteElementContainers: BCBookKeeping
import FiniteElementContainers.EntityNameNotProvidedError as E1
import FiniteElementContainers.UnsureEntityTypeError as E2
import FiniteElementContainers.VariableNameNotFoundError as E3
import FiniteElementContainers.AppTools as AT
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
using YAML

# unit tests on by default
push!(ARGS, "--unit-tests")

# different convenience flags for testing all
# extensions with different backends
if "--test-amdgpu-all" in ARGS
    push!(ARGS, "--regression-tests")
    push!(ARGS, "--test-amdgpu")
    push!(ARGS, "--test-apps")
    push!(ARGS, "--test-gmsh")
    push!(ARGS, "--test-mpi")
    push!(ARGS, "--test-t8code")
end

if "--test-cpu-all" in ARGS
    push!(ARGS, "--regression-tests")
    push!(ARGS, "--test-apps")
    push!(ARGS, "--test-gmsh")
    push!(ARGS, "--test-mpi")
    push!(ARGS, "--test-t8code")
end

if "--test-cuda-all" in ARGS
    push!(ARGS, "--regression-tests")
    push!(ARGS, "--test-apps")
    push!(ARGS, "--test-cuda")
    push!(ARGS, "--test-gmsh")
    push!(ARGS, "--test-mpi")
    push!(ARGS, "--test-t8code")
end

# the MPI tests are run through PartitionedArrays
if "--test-mpi" in ARGS
    push!(ARGS, "--test-parrays")
end

# t8code reads the meshes written by gmsh
if "--test-t8code" in ARGS
    push!(ARGS, "--test-gmsh")
end

if "--ignore-unit-tests" in ARGS
    filter!(x -> x != "--unit-tests", ARGS)
end

# necessary using statements for different
# backends/extensions
if "--test-amdgpu" in ARGS
    @eval using AMDGPU
end

if "--test-apps" in ARGS
    @eval import FiniteElementContainers.AppTools as AT
    @eval using JuliaC 
end

if "--test-cuda" in ARGS
    @eval using CUDA
end

if "--test-gmsh" in ARGS
    @eval using Gmsh
end

if "--test-parrays" in ARGS
    @eval using PartitionedArrays
end

if "--test-t8code" in ARGS
    @eval using T8code
end

include("TestUtils.jl")

backends = _get_backends()

# common physics
include("physics/CurlCurl.jl")
include("physics/GradDiv.jl")
include("physics/Laplace.jl")
include("physics/MixedPoisson.jl")
include("physics/Mechanics.jl")
include("physics/Poisson.jl")
include("physics/TwoFieldMechanics.jl")

# common tests
if "--regression-tests" in ARGS
    @eval include("regression_tests/TestRegressionTests.jl")
end

if "--unit-tests" in ARGS
    @eval include("unit_tests/TestUnitTests.jl")
end

# extensions
include("unit_tests/TestAppTools.jl")
if "--test-parrays" in ARGS
    @eval include("ext/TestPartitionedArraysExt.jl")
end
if "--test-t8code" in ARGS
    @eval include("ext/TestT8codeExt.jl")
end
