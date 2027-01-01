module FiniteElementContainers

# general
export cpu
export cuda
export rocm
export to_backend

# Assemblers
export BlockSparseMatrixAssembler
export MatrixFreeAction
export MatrixFreeAssembler
export MatrixFreeOperator
export SparseMatrixAssembler
export blocked
export ByElement
export ByQuadraturePoint
export ElementMatrix
export ElementState
export ElementVector
export gradients_and_gradients_contribution
export gradients_and_values_contribution
export gradients_contribution
export values_and_gradients_contribution
export values_and_values_contribution
export values_contribution
export assembly_granularity
export as_matrix_free
export create_assembler_cache
export assemble_lumped_mass!
export assemble_mass!
export assemble_matrix!
export assemble_matrix_action!
export assemble_matrix_free_action!
export assemble_matrix_free_action_full!
export assemble_scalar!
export assemble_stiffness!
export assemble_vector!
export assemble_vector_neumann_bc!
export assemble_vector_source!

# BCs
export DirichletBC
export DirichletBCs
export NeumannBC
export NeumannBCs
export PeriodicBC
export PeriodicBCs
export PointSourceBC
export PointSourceBCs
export RobinBC
export RobinBCs
export Source
export Sources
export dirichlet_dofs
export update_bc_values!
export update_field_dirichlet_bcs!

# Connectivities
export Connectivity
export connectivity
export coordinate_connectivity

# DofManager
export DofManager
export create_field
export create_unknowns
export update_dofs!
export update_field_unknowns!

# Fields
export H1Field
export HcurlField
export HdivField
export L2Field
export StateVariableField
export num_entities
export num_fields

# Formulations
export AbstractElementFormulation
export AbstractMechanicsElementFormulation
export GeneralFormulation
export PlaneStrain
export ThreeDimensional
export discrete_gradient
export discrete_symmetric_gradient
export discrete_values
export extract_stress
export extract_stiffness
export modify_field_gradients

# FunctionSpaces
export AbstractColoring
export DofColoring
export FunctionSpace
export supported_elements
export NoColoring

export num_elements
# export num_q_points

# Functions
export GeneralFunction
export ScalarFunction
export SymmetricTensorFunction
export TensorFunction
export VectorFunction

# ICs
export InitialCondition
export InitialConditions
export update_field_ics!
export update_ic_values!

# Integrals
# export MatrixIntegral
# export ScalarIntegral
# export VectorIntegral
# export integrate
# export remove_fixed_dofs!

# Integrators
export AbstractIntegrator
export QuasiStaticIntegrator
export evolve!

# Meshes
export FileMesh
export StructuredMesh
export T8codeMesh
export UnstructuredMesh
export block_names
export coarsen
export element_blocks
export element_ids
export linear_mesh
export nodal_coordinates
export nodesets # rename to boundary_nodes
export num_dimensions
export num_nodes
export refine
export sidesets # rename to boundary_facets or something like that
export transfer_field!

# Parameters
export Parameters
export create_parameters

# Physics
export AbstractPhysics
export create_initial_state
export create_properties
export interpolate_field_curls
export interpolate_field_divergences
export interpolate_field_gradients
export interpolate_field_values
export interpolate_field_values_and_gradients
export map_interpolants
export num_properties
export num_states
export reshape_element_level_field
export unpack_field

export assemble_diagonal!
export diagonal
export energy
export flux_tangent
export symmetric_flux_tangent
export hvp
export lumped_mass
export mass
export mass!
export mass_action
export mass_action!
export residual
export residual!
export stiffness
export stiffness!
export stiffness_action
export stiffness_action!

# PostProcessors
export PostProcessor
export write_field
export write_times

# Solvers
# export AbstractPreconditioner
# export AbstractSolver
export DirectLinearSolver
export IterativeLinearSolver
export NewtonSolver
export solve!

# Times
export TimeStepper
export current_time

# other exports from deps
export Hex
export Lagrange
export MappedH1OrL2Interpolants
export MappedH1OrL2SurfaceInterpolants
export MappedHcurlInterpolants
export MappedHdivInterpolants
export NedelecFirstKind
export Quad
export RaviartThomas
export Tet
export Tri

# dependencies
import KernelAbstractions as KA
import PrecompileTools: @compile_workload, @setup_workload
using Atomix
using BlockArrays
using DocStringExtensions
using Exodus
using ForwardDiff
using Krylov
using LinearAlgebra
using Preferences
using ReactantCore
using ReferenceFiniteElements
using SparseArrays
using SparseMatricesCSR
using StaticArrays
using Tensors
using TimerOutputs

##################
# preferences
##################
const MAX_GPU_BLOCKS = 1024
# TODO need to also check that it is a valid warp/wave
# number for the specific device. This will likely get granular
function _validate_gpu_block_size(name, default_value)
    if !(1 <= default_value <= MAX_GPU_BLOCKS)
        error(
            "Invalid GPU block size for `$name`: $default_value. " *
            "Expected an integer between 1 and $MAX_GPU_BLOCKS."
        )
    end
    value = @load_preference(name, default_value)
    # also correctly handles if it is a string, e.g. "1024" instead of 1024
    if isa(value, String)
        value = parse(Int, value)
    end
    if !(1 <= value <= MAX_GPU_BLOCKS)
        error(
            "Invalid GPU block size for `$name`: $value. " *
            "Expected an integer between 1 and $MAX_GPU_BLOCKS."
        )
    end
    return value
end

const ASSEMBLE_DIAGONAL_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_diagonal_gpu_block_size", 256)
const ASSEMBLE_LUMPED_MASS_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_lumped_mass_gpu_block_size", 256)
const ASSEMBLE_MATRIX_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_matrix_gpu_block_size", 256)
const ASSEMBLE_MATRIX_ACTION_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_matrix_action_gpu_block_size", 256)
const ASSEMBLE_MATRIX_FREE_ACTION_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_matrix_free_action_gpu_block_size", 256)
const ASSEMBLE_MATRIX_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_matrix_weakly_enforced_bc_gpu_block_size", 256)
const ASSEMBLE_QUADRATURE_QUANTITY_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_quadrature_quantity_gpu_block_size", 256)
const ASSEMBLE_VECTOR_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_vector_gpu_block_size", 256)
const ASSEMBLE_VECTOR_SOURCE_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_vector_source_gpu_block_size", 256)
const ASSEMBLE_VECTOR_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE = _validate_gpu_block_size("assemble_vector_weakly_enforced_bc_gpu_block_size", 256)

function summarize_preferences()
    println("GPU Preferences:")
    println("  assemble_diagonal_gpu_block_size                  = ", ASSEMBLE_DIAGONAL_GPU_BLOCK_SIZE)
    println("  assemble_lumped_mass_gpu_block_size               = ", ASSEMBLE_LUMPED_MASS_GPU_BLOCK_SIZE)
    println("  assemble_matrix_gpu_block_size                    = ", ASSEMBLE_MATRIX_GPU_BLOCK_SIZE)
    println("  assemble_matrix_action_gpu_block_size             = ", ASSEMBLE_MATRIX_ACTION_GPU_BLOCK_SIZE)
    println("  assemble_matrix_free_action_gpu_block_size        = ", ASSEMBLE_MATRIX_FREE_ACTION_GPU_BLOCK_SIZE)
    println("  assemble_matrix_weakly_enforced_bc_gpu_block_size = ", ASSEMBLE_MATRIX_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE)
    println("  assemble_quadrature_quantity_gpu_block_size       = ", ASSEMBLE_QUADRATURE_QUANTITY_GPU_BLOCK_SIZE)
    println("  assemble_vector_gpu_block_size                    = ", ASSEMBLE_VECTOR_GPU_BLOCK_SIZE)
    println("  assemble_vector_source_gpu_block_size             = ", ASSEMBLE_VECTOR_SOURCE_GPU_BLOCK_SIZE)
    println("  assemble_vector_weakly_enforced_bc_gpu_block_size = ", ASSEMBLE_VECTOR_WEAKLY_ENFORCED_BC_GPU_BLOCK_SIZE)
end

##################
# exceptions
##################
abstract type AbstractFECError <: Exception end
function Base.showerror(io::IO, e::AbstractFECError)
    println(io, e.msg)
end

# TODO clean this up, make it make sense in an ordered way
# include("parallel/Parallel.jl")
include("Expressions.jl")
include("Fields.jl")
# include("PostProcessors.jl")
# include("fields/Fields.jl")
# include("Utils.jl")
include("meshes/Meshes.jl")
include("FunctionSpaces.jl")
include("Functions.jl")
include("PostProcessors.jl")
include("DofManagers.jl")
# where is best to put this?
# include("Utils.jl")

include("bcs/BoundaryConditions.jl")
include("InitialConditions.jl")

include("Formulations.jl")
include("ElementStorage.jl")
include("Physics.jl")
include("assemblers/Assemblers.jl")
#
include("TimeSteppers.jl")
include("Parameters.jl")
include("integrals/Integrals.jl")
# include("solvers/Solvers.jl")
include("Preconditioners.jl")
include("Solvers.jl")
include("integrators/Integrators.jl")
# TODO figure out how to better integrate this stuff
# maybe through a package extension?
include("Enzyme.jl")
include("Utils.jl")

# extras
include("InputFileParser.jl")

include("AppTools.jl")

include("Precompile.jl")

end # module
