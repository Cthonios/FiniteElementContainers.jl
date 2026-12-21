# Darcy flow from left to right through a channel with a circular inclusion of a
# different permeability, with the flux q in H(div) and the pressure p in L2:
#
#   q = -(k / μ) ∇p  and  ∇ ⋅ q = f
#
# The weak form is (μ / k q, v) - (p, ∇ ⋅ v) + <p_b, v ⋅ n> = 0 and -(∇ ⋅ q - f, w) = 0,
# so a pressure p_b on the boundary is natural and the normal flux q ⋅ n is essential.
# Lowest order Raviart-Thomas fluxes need piecewise constant pressures.
#
# Run from this directory with
#   julia --project=../../test script.jl
using FiniteElementContainers
using Gmsh
using LinearAlgebra
using StaticArrays

const FEC = FiniteElementContainers
const L, H = 2., 1.

struct Darcy{F <: Function} <: AbstractPhysics{2, 2, 0}
    source::F
end

# permeability and viscosity
FEC.create_properties(::Darcy) = SVector{2, Float64}(1., 1.)

@inline function FEC.residual(
    physics::Darcy, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_q, interps_p = map(map_interpolants, interps, x_el)
    q = interps_q.N' * u_el[1]
    div_q = dot(interps_q.divN_X, u_el[1])
    p = dot(interps_p.N, u_el[2])
    JxW = interps_q.JxW
    R_q = JxW * (props_el[2] / props_el[1] * interps_q.N * q - interps_q.divN_X * p)
    R_p = -JxW * (div_q - physics.source(interps_q.X_q)) * interps_p.N
    return R_q, R_p
end

@inline function FEC.stiffness(
    ::Darcy, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_q, interps_p = map(map_interpolants, interps, x_el)
    (; N, divN_X, JxW) = interps_q
    K_qp = -JxW * divN_X * interps_p.N'
    K_qq = JxW * props_el[2] / props_el[1] * N * N'
    return (K_qq, K_qp), (K_qp', zero(interps_p.N * interps_p.N'))
end

function solve(mesh, props; p_in = 1.)
    fields = (
        ScalarFunction(FunctionSpace(mesh, HdivField, RaviartThomas), "flux"),
        ScalarFunction(FunctionSpace(mesh, L2Field, Lagrange; p_degree = 0), "pressure")
    )
    asm = BlockSparseMatrixAssembler(fields)
    # no flow through the walls, p = p_in at the inlet and p = 0 at the outlet
    p = create_parameters(
        mesh, asm, Darcy(_ -> 0.), props;
        dirichlet_bcs = [DirichletBC("flux", (_, _) -> 0.; sideset_name = "walls")],
        neumann_bcs = [NeumannBC("flux", (_, _) -> SVector{1, Float64}(p_in), "inlet")]
    )
    # the system is linear, symmetric and indefinite, so Newton's method with a
    # direct solver converges in one step
    integrator = QuasiStaticIntegrator(NewtonSolver(DirectLinearSolver(asm)))
    evolve!(integrator, p)
    @assert !integrator.failed[]
    return asm, p
end

# The flux dofs are the fluxes through the facets, so the flow out of an element through
# one of its sides is the dof with the sign of the side.
function boundary_flows(asm, p)
    V = FEC.function_space(asm.dof[1])
    q, X = p.field[1], V.coords
    num_sides = zeros(Int, length(q))
    foreach(b -> foreach(f -> num_sides[f] += 1, connectivity(V, b)), 1:FEC.num_blocks(V))
    inflow, outflow = 0., 0.
    for b in 1:FEC.num_blocks(V)
        facets, signs, nodes = connectivity(V, b), connectivity(V.dof_signs, b), coordinate_connectivity(V, b)
        for e in axes(facets, 2), f in axes(facets, 1)
            num_sides[facets[f, e]] == 1 || continue
            # side f goes from vertex f to the next one
            x = 0.5 * (X[1, nodes[f, e]] + X[1, nodes[mod1(f + 1, size(nodes, 1)), e]])
            flow = signs[f, e] * q[facets[f, e]]
            x < 1e-8 && (inflow -= flow)
            x > L - 1e-8 && (outflow += flow)
        end
    end
    return inflow, outflow
end

function main()
    mesh = UnstructuredMesh(joinpath(@__DIR__, "channel.geo"))
    μ, p_in = 1., 1.
    k_eff = Dict{Float64, Float64}()
    for k_inclusion in (1., 1e-2, 1e2)
        asm, p = solve(mesh, Dict("matrix" => [1., μ], "inclusion" => [k_inclusion, μ]); p_in = p_in)
        inflow, outflow = boundary_flows(asm, p)
        k_eff[k_inclusion] = μ * outflow * L / (p_in * H)
        println("Permeability of the inclusion = $k_inclusion")
        println("  flow in = $inflow, flow out = $outflow")
        println("  pressure between $(minimum(p.field[2])) and $(maximum(p.field[2]))")
        println("  effective permeability = $(k_eff[k_inclusion])")
        @assert inflow ≈ outflow
    end
    # the lowest order elements are exact for the constant flux of a uniform medium
    @assert k_eff[1.] ≈ 1.
    @assert k_eff[1e-2] < 1. < k_eff[1e2]
    return k_eff
end

main()
