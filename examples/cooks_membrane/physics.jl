# Two field (u, p) formulation of a nearly incompressible neo-Hookean solid in
# plane strain. The solution is a stationary point of
#
#   Π(u, p) = ∫ W(F) + p (J - 1) - p² / (2κ) dV - Π_ext(u),
#   W(F)    = μ / 2 (J^(-2/3) tr(FᵀF) - 3)
#
# so p = κ (J - 1) weakly, and the tangent is symmetric but indefinite. With
# quadratic displacements and linear pressures (Taylor-Hood) it does not lock.
using FiniteElementContainers
using StaticArrays
using Tensors

struct TwoFieldSolidMechanics <: AbstractPhysics{3, 2, 0}
end

struct Displacement <: AbstractPhysics{2, 2, 0}
end

struct Pressure <: AbstractPhysics{1, 2, 0}
end

function strain_energy_iso(∇u, μ)
    F = ∇u + one(∇u)
    J_m_13 = 1. / cbrt(det(F))
    return 0.5 * μ * (J_m_13 * J_m_13 * tr(tdot(F)) - 3.)
end

@inline function interpolate_fields(interps, x_el, u_el)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    ∇u_q = interpolate_field_gradients(Displacement(), interps_u, u_el[1])
    ∇u_q = modify_field_gradients(PlaneStrain(), ∇u_q)
    p_q = interpolate_field_values(Pressure(), interps_p, u_el[2])[1]
    return interps_u, interps_p, ∇u_q, p_q
end

@inline function FiniteElementContainers.energy(
    ::TwoFieldSolidMechanics, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, _, ∇u_q, p_q = interpolate_fields(interps, x_el, u_el)
    κ, μ = props_el[1], props_el[2]
    J = det(∇u_q + one(∇u_q))
    return interps_u.JxW * (strain_energy_iso(∇u_q, μ) + p_q * (J - 1.) - p_q * p_q / (2. * κ))
end

@inline function FiniteElementContainers.residual(
    ::TwoFieldSolidMechanics, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p, ∇u_q, p_q = interpolate_fields(interps, x_el, u_el)
    κ, μ = props_el[1], props_el[2]
    F_q = ∇u_q + one(∇u_q)
    J_q = det(F_q)

    P_q = Tensors.gradient(z -> strain_energy_iso(z, μ), ∇u_q) + p_q * J_q * inv(F_q)'
    G_q = discrete_gradient(PlaneStrain(), interps_u.∇N_X)
    R_u = interps_u.JxW * G_q * extract_stress(PlaneStrain(), P_q)
    R_p = interps_p.JxW * (J_q - 1. - p_q / κ) * interps_p.N
    return R_u, R_p
end

@inline function FiniteElementContainers.stiffness(
    ::TwoFieldSolidMechanics, interps, x_el, t, dt,
    u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p, ∇u_q, p_q = interpolate_fields(interps, x_el, u_el)
    κ, μ = props_el[1], props_el[2]
    F_q = ∇u_q + one(∇u_q)

    A_q = Tensors.hessian(z -> strain_energy_iso(z, μ) + p_q * det(z + one(z)), ∇u_q)
    dPdp_q = det(F_q) * inv(F_q)'
    G_q = discrete_gradient(PlaneStrain(), interps_u.∇N_X)
    N_p, JxW = interps_p.N, interps_u.JxW
    K_uu = JxW * G_q * extract_stiffness(PlaneStrain(), A_q) * G_q'
    K_up = JxW * G_q * extract_stress(PlaneStrain(), dPdp_q) * N_p'
    K_pp = -JxW / κ * N_p * N_p'
    return (K_uu, K_up), (K_up', K_pp)
end

# properties and boundary conditions shared by the serial and MPI scripts
const props = SVector{2, Float64}(400889.806, 80.194) # κ, μ

fixed(_, _) = 0.
# upward resultant dead load of 100 on the right side, whose length is 16. The
# sign is negative since a NeumannBC is added to the residual
traction(_, t) = SVector{2, Float64}(0., -t * 100. / 16.)

const dirichlet_bcs = DirichletBC[
    DirichletBC("displ_x", fixed; nodeset_name = "Left"),
    DirichletBC("displ_y", fixed; nodeset_name = "Left")
]
const neumann_bcs = NeumannBC[
    NeumannBC("displ", traction, "Right")
]

# The mesh of the pressure has the same elements as that of the displacement
function create_fields(mesh_u, mesh_p)
    V_u = FunctionSpace(mesh_u, H1Field, Lagrange; q_degree = 3)
    V_p = FunctionSpace(mesh_p, H1Field, Lagrange; q_degree = 3)
    return VectorFunction(V_u, "displ"), ScalarFunction(V_p, "pressure")
end
