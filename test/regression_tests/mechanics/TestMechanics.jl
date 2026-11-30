function test_mechanics(gold_file, output_file)
    mesh_file = "mesh/mechanics_coarse.g"
    lsolver = x -> IterativeLinearSolver(x, :cg)
    fixed(_, _) = 0.
    displace(_, t) = 1.e-3 * t

    mesh = UnstructuredMesh(mesh_file)
    V = FunctionSpace(mesh, H1Field, Lagrange) 
    physics = Mechanics(PlaneStrain())
    props = create_properties(physics)
    u = VectorFunction(V, "displ")
    times = TimeStepper(0., 1., 1)
    lsolver = x -> IterativeLinearSolver(x, :cg)
    for dev in backends
        for sp_type in [:csc, :csr]
            for use_condensed in [false, true]
                for use_inplace in [false, true]
                    @info "Mechanics test $dev $sp_type $use_condensed $use_inplace"
                    asm = SparseMatrixAssembler(
                        u; 
                        sparse_matrix_type = sp_type,
                        use_condensed = use_condensed,
                        use_inplace_methods = use_inplace
                    )

                    dbcs = DirichletBC[
                        # DirichletBC("displ_x", fixed; sideset_name = "sset_3"),
                        # DirichletBC("displ_y", fixed; sideset_name = "sset_3"),
                        # DirichletBC("displ_x", fixed; sideset_name = "sset_1"),
                        # DirichletBC("displ_y", displace; sideset_name = "sset_1"),
                        DirichletBC("displ_x", fixed; nodeset_name = "nset_3"),
                        DirichletBC("displ_y", fixed; nodeset_name = "nset_3"),
                        DirichletBC("displ_x", fixed; nodeset_name = "nset_1"),
                        DirichletBC("displ_y", displace; nodeset_name = "nset_1"),
                    ]

                    # pre-setup some scratch arrays
                    p = create_parameters(mesh, asm, physics, props; dirichlet_bcs=dbcs, times=times)

                    if dev != cpu
                        p = p |> dev
                        asm = asm |> dev 
                    end

                    solver = NewtonSolver(lsolver(asm))
                    integrator = QuasiStaticIntegrator(solver)
                    evolve!(integrator, p)

                    if dev != cpu
                        p = p |> cpu
                    end

                    U = p.field

                    pp = PostProcessor(mesh, output_file, u)
                    write_times(pp, 1, 0.0)
                    write_field(pp, 1, ("displ_x", "displ_y"), U)
                    # write_field(pp, 1, U)
                    close(pp)
                end
            end
        end
    end
end

@testset "Regression test - mechanics" begin
    mktempdir() do dir
        gold_file = "" # TODO
        output_file = joinpath(dir, "mechanics.e")
        test_mechanics(gold_file, output_file)
    end
end
