function test_app_tools_cliarg()
    # default simple behavior
    arg = AT.CLIArg("--input-file")
    @test arg.has_default == false
    @test arg.has_input == true
    @test arg.has_short_name == false
    @test arg.is_required == true
    @test arg.default == ""
    @test arg.help_message == ""
    @test arg.name == "--input-file"
    @test arg.short_name == ""

    # next simplest with short name
    arg = AT.CLIArg("--input-file"; short_name = "-i")
    @test arg.has_default == false
    @test arg.has_input == true
    @test arg.has_short_name == true
    @test arg.is_required == true
    @test arg.default == ""
    @test arg.help_message == ""
    @test arg.name == "--input-file"
    @test arg.short_name == "-i"

    # next simplest with short name and default, not required
    arg = AT.CLIArg(
        "--input-file";
        default = "input-file.toml",
        help_message = "name of input file <input-file>.toml",
        is_required = false,
        short_name = "-i"
    )
    @test arg.has_default == true
    @test arg.has_input == true
    @test arg.has_short_name == true
    @test arg.is_required == false
    @test arg.default == "input-file.toml"
    @test arg.help_message == "name of input file <input-file>.toml"
    @test arg.name == "--input-file"
    @test arg.short_name == "-i"
end

function test_app_cliarg_parser()
    # default with no other args
    args = [
        "--input-file", "input-file.toml",
        "--log-file", "log.log"
    ]
    parser = AT.CLIArgParser()
    AT.parse!(parser, args)
    println(parser)
    @test AT.get_cli_arg(parser, "--input-file") == "input-file.toml"
    @test AT.get_cli_arg(parser, "--log-file") == "log.log"


    # case where we added extra stuff
    args = [
        "--input-file", "input-file.toml",
        "--log-file", "log.log",
        "--backend", "cpu",
        "--verbose"
    ]
    parser = AT.CLIArgParser()
    AT.add_cli_arg!(parser, "--backend"; short_name = "-b")
    AT.add_cli_arg!(parser, "--verbose"; has_input = false, short_name = "-b")
    AT.parse!(parser, args)
    println(parser)
    @test AT.get_cli_arg(parser, "--input-file") == "input-file.toml"
    @test AT.get_cli_arg(parser, "--log-file") == "log.log"
    @test AT.get_cli_arg(parser, "--backend") == "cpu"
    @test AT.get_cli_arg(parser, "--verbose") == "true"

    # TODO
    # currently the help cli arg exits the app cleanly
    # so there isn't really a good way to test for
    # it in an isolated parse! command
    # we should probably rewrite parse to return
    # a flag for whether or not to exit the program
    #
    # # help message case long name
    # args = [
    #     "--input-file", "input-file.toml",
    #     "--log-file", "log.log",
    #     "--backend", "cpu",
    #     "--verbose",
    #     "--help"
    # ]
    # @test_throws AssertionError AT.parse!(parser, args)

    # # help message case short name
    # args = [
    #     "--input-file", "input-file.toml",
    #     "--log-file", "log.log",
    #     "--backend", "cpu",
    #     "--verbose",
    #     "--h"
    # ]
    # @test_throws AssertionError AT.parse!(parser, args)

    # # test missing option that is required
    # args = [
    #     "--input-file", "input-file.toml",
    #     "--log-file", "log.log",
    #     "--verbose",
    #     "--h"
    # ]
    # @test_throws AssertionError AT.parse!(parser, args)
end

function test_app_toml_input()
    args = [
        "--input-file", "input-file.toml",
        "--log-file", "log.log",
        "--backend", "cpu"
    ]
    app = AT.App{2, 1}("MyApp")
    AT.add_cli_arg!(app, "--backend")
    AT.parse!(app.cli_arg_parser, args)
    arg = AT.get_cli_arg(app, "--backend")
    @test arg == "cpu"

    sim = AT.setup(app, args)
    # sim = AT.setup(app, args)
end

function test_app_yaml_input()
    # currently failing on windows for some reason...
    if !Sys.iswindows()
        args = [
            "--input-file", "input-file.yaml",
            "--log-file", "log.log",
            "--backend", "cpu"
        ]
        app = AT.App{2, 1}("MyApp")
        AT.add_cli_arg!(app, "--backend")
        AT.parse!(app.cli_arg_parser, args)
        arg = AT.get_cli_arg(app, "--backend")
        @test arg == "cpu"

        sim = AT.setup(app, args)
        # sim = AT.setup(app, args)
    end
end

function test_app_generate()
    mktempdir() do dir
        version = pkgversion(FiniteElementContainers)
        for (trim, backends) in ((true, ["cpu"]), (false, ["cpu"]), (true, ["cpu", "cuda", "mpi", "rocm"]))
            name = "MyApp$(length(backends))$trim"
            AT.generate_app(name; backends = backends, dimension = 3, directory = dir, num_fields = 2, trim = trim)
            path = joinpath(dir, name)
            @test occursin("trim_mode      = \"$(trim ? "safe" : "no")\"", read(joinpath(path, "build.jl"), String))
            @test occursin("AT.App{3, 2}(\"$name\")", read(joinpath(path, "src", "$name.jl"), String))

            project = AT.TOML.parsefile(joinpath(path, "Project.toml"))
            @test project["name"] == name
            @test project["compat"]["FiniteElementContainers"] == "$(version.major).$(version.minor)"
            @test issubset(keys(project["compat"]), keys(project["deps"]))
            @test ("CUDA" in keys(project["deps"])) == ("cuda" in backends)
            sources = get(project, "sources", Dict{String, Any}())
            @test issubset(keys(sources), keys(project["deps"]))
            @test isempty(sources) == !trim

            # the example app needs the same pins
            example = AT.TOML.parsefile(joinpath(pkgdir(FiniteElementContainers), "examples", "app", "Project.toml"))
            for (jll, source) in sources
                @test example["sources"][jll] == source
                @test example["deps"][jll] == project["deps"][jll]
            end
        end
    end
end

function test_app_build_run()
    mktempdir() do dir
        AT.generate_app("MyApp"; directory = dir)
        path = joinpath(dir, "MyApp")
        # this version instead of the registered one
        develop = "using Pkg; Pkg.develop(path = $(repr(pkgdir(FiniteElementContainers))))"
        # Pkg.test sets a load path without Pkg
        withenv("JULIA_LOAD_PATH" => nothing, "JULIA_PROJECT" => nothing) do
            run(`julia --project=$path -e $develop`)
            AT.build_app(; path = path)
        end
        example = joinpath(pkgdir(FiniteElementContainers), "examples", "app")
        foreach(f -> cp(joinpath(example, f), joinpath(dir, f)), ("input-file.toml", "poisson.g"))
        cd(dir) do
            AT.run_app(["-i", "input-file.toml", "-l", "log.log"]; path = path)
            @test occursin("Setup complete", read("log.log", String))
        end
    end
end

@testset "AppTools" begin
    test_app_tools_cliarg()
    test_app_cliarg_parser()
    test_app_toml_input()
    # test_app_yaml_input()
    test_app_generate()
    if "--test-apps" in ARGS && VERSION >= v"1.12"
        test_app_build_run()
    end
end
