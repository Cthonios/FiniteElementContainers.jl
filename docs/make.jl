using Documenter
using FiniteElementContainers
using Gmsh
using PartitionedArrays
using T8code

DocMeta.setdocmeta!(
    FiniteElementContainers, :DocTestSetup,
    :(using FiniteElementContainers); recursive=true
)
gmsh_ext = Base.get_extension(FiniteElementContainers, :GmshExt)
parrays_ext = Base.get_extension(FiniteElementContainers, :PartitionedArraysExt)
t8code_ext = Base.get_extension(FiniteElementContainers, :T8codeExt)

# The examples run in a scratch directory holding the files they read
workdir = mktempdir()
assets = joinpath(@__DIR__, "src", "assets")
moose = joinpath(@__DIR__, "..", "examples", "moose-tutorials-clone")
for file in (
    joinpath(@__DIR__, "plotting.jl"),
    joinpath(assets, "square.geo"),
    joinpath(assets, "square_quads.geo"),
    joinpath(assets, "cooks_membrane.geo"),
    joinpath(assets, "cooks_membrane_quadratic.geo"),
    joinpath(assets, "cube.geo"),
    joinpath(assets, "channel.geo"),
    joinpath(assets, "cylinder.geo"),
    joinpath(assets, "darcy_channel.geo"),
    joinpath(assets, "two_materials.geo"),
    joinpath(assets, "input.toml"),
    joinpath(moose, "ex01", "mug.e"),
    joinpath(moose, "ex06", "cyl-tet.e")
)
    cp(file, joinpath(workdir, basename(file)))
end

# Code that should fail the build when it breaks goes in `@example` blocks or
# `jldoctest`s. `@repl` blocks print exceptions and carry on.
makedocs(;
    modules=[FiniteElementContainers, gmsh_ext, parrays_ext, t8code_ext],
    authors="Craig M. Hamel <cmhamel32@gmail.com> and contributors",
    repo="https://github.com/Cthonios/FiniteElementContainers.jl/blob/{commit}{path}#{line}",
    sitename="FiniteElementContainers.jl",
    workdir=workdir,
    format=Documenter.HTML(;
        repolink="https://github.com/Cthonios/FiniteElementContainers.jl",
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://cthonios.github.io/FiniteElementContainers.jl",
        edit_link="main",
        assets=String[],
        size_threshold_ignore=["assemblers.md", "boundary_conditions.md"],
    ),
    pages=[
        "Home"            => "index.md",
        "Getting started" => "getting_started.md",
        "Tutorials"       => [
            "1 Poisson equation"             => "tutorials/1_poisson_equation.md",
            "2 Advection-diffusion equation" => "tutorials/2_advection_diffusion_equation.md",
            "3 Coupled problem"              => "tutorials/3_coupled_problem.md",
            "4 Transient problem"            => "tutorials/4_transient_problem.md",
            "5 Solid mechanics"              => "tutorials/5_solid_mechanics.md",
            "6 In-place kernels"             => "tutorials/6_in_place_kernels.md",
            "7 Mixed formulation"            => "tutorials/7_mixed_formulation.md",
            "8 Cahn-Hilliard equation"       => "tutorials/8_cahn_hilliard_equation.md",
            "9 Stokes flow"                  => "tutorials/9_stokes_flow.md",
            "10 Navier-Stokes equations"     => "tutorials/10_navier_stokes_equations.md",
            "11 Mixed Poisson equation"      => "tutorials/11_mixed_poisson_equation.md",
            "12 Darcy flow"                  => "tutorials/12_darcy_flow.md"
        ],
        "Manual"          => [
            "Setting up a problem" => [
                "Meshes"              => "meshes.md",
                "Function spaces"     => "function_spaces.md",
                "Functions"           => "functions.md",
                "Physics"             => "physics.md",
                "Formulations"        => "formulations.md",
                "Boundary conditions" => "boundary_conditions.md",
                "Initial conditions"  => "initial_conditions.md",
                "Parameters"          => "parameters.md",
            ],
            "Solving a problem" => [
                "Assemblers"      => "assemblers.md",
                "Solvers"         => "solvers.md",
                "Post-processing" => "post_processing.md",
            ],
            "Parallelism" => [
                "GPUs" => "gpus.md",
                "MPI"  => "mpi_parallelism.md",
            ],
            "Building applications" => [
                "Expressions" => "expressions.md",
                "AppTools"    => "app_tools.md",
                "Input files" => "parser.md",
            ],
            "Data structures" => [
                "How data is organized" => "data_structures.md",
                "Fields"                => "fields.md",
                "DofManager"            => "dof_manager.md",
                "Sparse matrices"       => "sparse_matrices.md",
                "Utilities"             => "utils.md",
            ],
        ],
        "Performance"     => "performance.md",
        "Troubleshooting" => "troubleshooting.md",
    ],
)

deploydocs(;
    repo="github.com/Cthonios/FiniteElementContainers.jl",
    devbranch="main",
)
