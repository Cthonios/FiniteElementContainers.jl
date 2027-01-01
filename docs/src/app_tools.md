```@meta
CurrentModule = FiniteElementContainers
```

# AppTools

The submodule `AppTools` helps to turn a script into a command line application. It parses command line arguments and an input file,
and creates the mesh, boundary conditions and initial conditions from them. You supply the physics and the solver.

## Example

The application reads this file, [`input.toml`](assets/input.toml):

```@example apptools
print(read("input.toml", String)) # hide
```

First create the mesh it refers to:

```@example apptools
using FiniteElementContainers
import FiniteElementContainers.AppTools as AT

mesh = StructuredMesh("quad", (0.0, 0.0), (1.0, 1.0), (21, 21))
FiniteElementContainers.write_to_file(mesh, "square.g")
nothing # hide
```

`AT.App{D, N}(name)` is an application for `D` dimensions whose vector expressions have `N` components, one per field.
`AT.setup` parses the arguments. An application passes `ARGS`.

```@example apptools
app = AT.App{2, 1}("PoissonApp")
AT.add_cli_arg!(app, "--verbose"; short_name = "-v", default = "false", is_required = false)

sim = AT.setup(app, ["--input-file", "input.toml", "--log-file", "run.log"])
length(sim.dbcs), length(sim.srcs), AT.get_cli_arg(app, "--verbose")
```

The result has all that `create_parameters` needs:

```@example apptools
struct Laplace <: AbstractPhysics{1, 0, 0}
end

function FiniteElementContainers.residual(
    physics::Laplace, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = interps = map_interpolants(interps, x_el)
    return JxW * ∇N_X * unpack_field(interpolate_field_gradients(physics, interps, u_el), 1)
end

function FiniteElementContainers.stiffness(
    physics::Laplace, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    (; ∇N_X, JxW) = map_interpolants(interps, x_el)
    return JxW * ∇N_X * ∇N_X'
end

u = ScalarFunction(FunctionSpace(sim.mesh, H1Field, Lagrange), "u")
asm = SparseMatrixAssembler(u)
p = create_parameters(
    sim.mesh, asm, Laplace(), create_properties(Laplace());
    dirichlet_bcs = sim.dbcs, sources = sim.srcs, ics = sim.ics
)
evolve!(QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm))), p)
close(sim.log_file)
@assert isapprox(maximum(p.field), 1; atol = 5e-3) # hide
maximum(p.field)
```

## Command line arguments

Every application has these arguments:

| Argument | Short | Required |
|:--|:--|:--|
| `--input-file` | `-i` | yes |
| `--log-file` | `-l` | yes |
| `--help` | `-h` | no |

Add others with `AT.add_cli_arg!`, and read them with `AT.get_cli_arg`, which always returns a `String`. The log file records the
arguments and the input file of each run.

## Input file

Many keys contain spaces and have to be quoted in TOML.

| Section | Keys |
|:--|:--|
| `[mesh]` | `dimension`, `"file path"`, `"file type"` (only `"exodus"`) |
| `[functions.name]` | `type`, `variables`, and `expression` or `expressions` |
| `[["boundary conditions".dirichlet]]` | `function`, `variables`, and `"side sets"`, `"node sets"` or `blocks` |
| `[["boundary conditions".source]]` | `function`, `variables`, `blocks` |
| `[["initial conditions"]]` | `function`, `variables`, and `"side sets"` or `blocks` |
| `[time]` | `"start time"`, `"end time"`, and `"number of time steps"` or `"time step"` |
| `[materials.name]` | anything, available as `sim.input_settings.materials.materials` |

- The `type` of a function is `"scalar expression"` with one `expression` or `"vector expression"` with a list of
  `expressions`. See [Expressions](@ref) for the syntax. Sources need a vector expression, the others a scalar one.
- Times have to be written with a decimal point, e.g. `1.0`.
- The time stepper is `sim.input_settings.time.time`, or `nothing` without a `[time]` section.
- Other sections are ignored. Read them from `sim.input_settings.parser.data`.

!!! warning "Not working yet"
    Neumann, Robin, periodic and point source conditions and initial conditions on node sets cannot be read from an input file yet.
    Create them in code.

## Creating and building an application

`AT.generate_app("MyApp")` creates a project with a skeleton and a `build.jl`, which `AT.build_app(; path = "MyApp")` uses to compile an
executable with [JuliaC](https://github.com/JuliaLang/JuliaC.jl). `AT.run_app(args; path = "MyApp")` runs it.

The app is for two dimensions and one field per node. Set others with `dimension` and `num_fields`. The skeleton
only reads the input file and the mesh, so add your physics and solver to `src/MyApp.jl`. It reads TOML files. For YAML files, load YAML.jl as
`examples/app` does.

## Trimmed executables

!!! warning "Work in progress"
    Trimming is experimental in Julia and in this package. It needs Julia 1.12 or later, and not every feature
    can be trimmed.

With `--trim`, Julia removes all code that cannot be reached from `main`. The result is a native executable that starts in a fraction of a second
and can run on machines without Julia. The directory [`examples/app`](https://github.com/Cthonios/FiniteElementContainers.jl/tree/main/examples/app)
has a complete Poisson solver that can be built this way. It reads a mesh, boundary conditions and a source from a TOML file, so the same executable solves
different problems:

```
julia --project=examples/app -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/app examples/app/make.jl
cd examples/app
./build/bin/my_app --input-file input-file.toml --log-file log.log
```

`make.jl` needs `JuliaC` in your global environment. With Julia 1.13 on Linux the executable is 35 MB, and 215 MB with the libraries bundled next to it.

Trimming only works if the compiler can infer every call that is reachable from `main`. In practice:

| Instead of | Use |
|:--|:--|
| `FunctionSpace(mesh, H1Field, Lagrange)` | `FunctionSpace(mesh, H1Field, Lagrange, supported_elements(Val(D)))`, or only the elements that you need, e.g. `(Quad{Lagrange, 1}(),)` |
| `DofManager(u)`, `SparseMatrixAssembler(u)` | `DofManager{false}(u)`, `SparseMatrixAssembler{SPT, false, false}(dof)` with `SPT = FiniteElementContainers.CSCMatrix()` |
| `BlockSparseMatrixAssembler((u, p))` | `BlockSparseMatrixAssembler{SPT, false}((DofManager{false}(u), DofManager{false}(p)))` |
| `foreach` over the fields in an in-place method of a coupled physics | `map` |
| a physics and a `NamedTuple` of properties | `Dict{String, MyPhysics}` and `Dict{String, Vector{Float64}}`, keyed by block |
| Julia functions chosen at run time | [Expressions](@ref), which are parsed at run time but have one concrete type |
| `PostProcessor(mesh, file, u)` | `PostProcessor{ET}(...)` with a concrete Exodus database type |

`examples/app/src/MyApp.jl` shows these for a single field.

!!! tip "Running on another machine"
    The build scripts set `rpath = "@bundle"` and an `output_dir`, which makes the executable use the libraries in `build/` instead of those of the
    Julia installation. Copy the whole `build` directory, not only the executable.

Projects of `AT.generate_app` have the necessary pins of JLL packages. In others, pin `Libiconv_jll` to v1.18.0, `Bzip2_jll` to v1.0.9+0 and `Lz4_jll` to v1.11.1, as `examples/app/Project.toml` does. Their later builds load lazily,
which `--trim` does not support.

## API

```@autodocs
Modules = [FiniteElementContainers.AppTools]
Order = [:module, :type, :function]
```
