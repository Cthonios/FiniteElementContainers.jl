const T0 = time_ns()
using FiniteElementContainers, Gmsh, Tensors
const T1 = time_ns()
include("common.jl"); include("materials.jl")
import FiniteElementContainers as FEC
const RFE = FEC.ReferenceFiniteElements
const INPLACE = get(ENV, "FEC_INPLACE", "0") == "1"
struct Solid <: AbstractPhysics{3,0,0}; end
const FORM = ThreeDimensional()
@inline function FEC.residual(ph::Solid, interps, x_el, t, dt, u_el, uo, so, sn, props)
    m = map_interpolants(interps, x_el)
    H = modify_field_gradients(FORM, interpolate_field_gradients(ph, m, u_el))
    return m.JxW * (discrete_gradient(FORM, m.∇N_X) * extract_stress(FORM, stress(H)))
end
@inline function FEC.stiffness(ph::Solid, interps, x_el, t, dt, u_el, uo, so, sn, props)
    m = map_interpolants(interps, x_el)
    H = modify_field_gradients(FORM, interpolate_field_gradients(ph, m, u_el))
    G = discrete_gradient(FORM, m.∇N_X)
    return m.JxW * G * extract_stiffness(FORM, tangent(H)) * G'
end
@inline function FEC.residual!(R_el, ph::Solid, ref_fe, X_el, t, dt, props, state, u_el, uo)
    for q in 1:RFE.num_cell_quadrature_points(ref_fe)
        m = map_interpolants(ref_fe, X_el, q)
        H = modify_field_gradients(FORM, interpolate_field_gradients(ph, m, u_el))
        R_el += gradients_contribution(FORM, m.∇N_X, m.JxW * stress(H))
    end
    return nothing
end
@inline function FEC.stiffness!(K_el, ph::Solid, ref_fe, X_el, t, dt, props, state, u_el, uo)
    for q in 1:RFE.num_cell_quadrature_points(ref_fe)
        m = map_interpolants(ref_fe, X_el, q)
        H = modify_field_gradients(FORM, interpolate_field_gradients(ph, m, u_el))
        K_el += gradients_and_gradients_contribution(FORM, m.∇N_X, m.JxW * tangent(H))
    end
    return nothing
end

zero_(_, _) = 0.0
pull(_, t) = 0.1*t
function build(mesh)
    V = FunctionSpace(mesh, H1Field, Lagrange, RFE.GaussLegendre; q_degree = 2)
    u = VectorFunction(V, "u"); ph = Solid()
    bcs = DirichletBC[DirichletBC("u_$c", zero_; nodeset_name = "x0") for c in "xyz"]
    append!(bcs, [DirichletBC("u_x", pull; nodeset_name = "x1"),
                  DirichletBC("u_y", zero_; nodeset_name = "x1"), DirichletBC("u_z", zero_; nodeset_name = "x1")])
    asm = SparseMatrixAssembler(u; use_inplace_methods = INPLACE)
    p = create_parameters(mesh, asm, ph, create_properties(ph); dirichlet_bcs = bcs, times = TimeStepper(0.0, 1.0, NSTEPS))
    update_bc_values!(p, asm)
    X = mesh.nodal_coords
    x0() = vec(reduce(hcat, [collect(u0(view(X, :, n))) for n in axes(X, 2)]))[asm.dof.unknown_dofs]
    rf, kf = INPLACE ? (residual!, stiffness!) : (residual, stiffness)
    K(x) = (assemble_stiffness!(asm, kf, x, p); stiffness(asm))
    R(x) = (assemble_vector!(asm, rf, x, p); residual(asm))
    full(x) = (FEC._update_for_assembly!(p, asm.dof, x); copy(p.field.data))
    setload!(x, t) = (FEC.update_time!(p); update_bc_values!(p, asm); @assert FEC.current_time(p) ≈ t; x)
    return (; setload!, x0, K, R, full, free = identity)
end
load() = UnstructuredMesh(MESHFILE)
report(INPLACE ? "FEC in-place" : "FEC default", load, build, T0, T1)
