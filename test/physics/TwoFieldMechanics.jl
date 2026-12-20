# Displacement and pressure formulation of a nearly incompressible neo-Hookean
# solid in plane strain, with energy W_iso(F) + p * (J - 1) - p^2 / (2 * κ)
struct TwoFieldMechanics <: AbstractPhysics{3, 3, 0}
end

struct DisplacementField <: AbstractPhysics{2, 0, 0}
end

struct PressureField <: AbstractPhysics{1, 0, 0}
end

function FiniteElementContainers.create_properties(::TwoFieldMechanics)
    return SVector{3, Float64}(2., 50., 3.) # ρ, κ, μ
end

function _isochoric_energy(∇u, μ)
    F = ∇u + one(∇u)
    return 0.5 * μ * (tr(tdot(F)) / cbrt(det(F))^2 - 3.)
end

function _mixed_kinematics(interps, x_el, u_el)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    ∇u_q = interpolate_field_gradients(DisplacementField(), interps_u, u_el[1])
    ∇u_q = modify_field_gradients(PlaneStrain(), ∇u_q)
    p_q = interpolate_field_values(PressureField(), interps_p, u_el[2])[1]
    return interps_u, interps_p, ∇u_q, p_q
end

@inline function FiniteElementContainers.energy(
    ::TwoFieldMechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, _, ∇u_q, p_q = _mixed_kinematics(interps, x_el, u_el)
    κ, μ = props_el[2], props_el[3]
    J = det(∇u_q + one(∇u_q))
    return interps_u.JxW * (_isochoric_energy(∇u_q, μ) + p_q * (J - 1.) - p_q^2 / (2. * κ))
end

@inline function FiniteElementContainers.residual(
    ::TwoFieldMechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p, ∇u_q, p_q = _mixed_kinematics(interps, x_el, u_el)
    κ, μ = props_el[2], props_el[3]
    F = ∇u_q + one(∇u_q)
    J = det(F)
    P = Tensors.gradient(z -> _isochoric_energy(z, μ), ∇u_q) + p_q * J * inv(F)'
    G = discrete_gradient(PlaneStrain(), interps_u.∇N_X)
    R_u = interps_u.JxW * G * extract_stress(PlaneStrain(), P)
    R_p = interps_p.JxW * (J - 1. - p_q / κ) * interps_p.N
    return R_u, R_p
end

@inline function FiniteElementContainers.stiffness(
    ::TwoFieldMechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p, ∇u_q, p_q = _mixed_kinematics(interps, x_el, u_el)
    κ, μ = props_el[2], props_el[3]
    F = ∇u_q + one(∇u_q)
    A = Tensors.hessian(z -> _isochoric_energy(z, μ) + p_q * det(z + one(z)), ∇u_q)
    G = discrete_gradient(PlaneStrain(), interps_u.∇N_X)
    N_p, JxW = interps_p.N, interps_u.JxW
    K_uu = JxW * G * extract_stiffness(PlaneStrain(), A) * G'
    K_up = JxW * G * extract_stress(PlaneStrain(), det(F) * inv(F)') * N_p'
    K_pp = -JxW / κ * N_p * N_p'
    return (K_uu, K_up), (K_up', K_pp)
end

@inline function _vector_values(N::SVector{NN, T}) where {NN, T}
    H = ntuple(i -> i <= 2 * NN ? isodd(i) * N[(i + 1) ÷ 2] : iseven(i) * N[(i + 1) ÷ 2 - NN], Val(4 * NN))
    return SMatrix{2 * NN, 2, T, 4 * NN}(H)
end

@inline function FiniteElementContainers.mass(
    ::TwoFieldMechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    # rows are the dofs of the element and columns the displacement components
    H = _vector_values(interps_u.N)
    M_uu = props_el[1] * interps_u.JxW * H * H'
    M_up = zero(H[:, 1]) * zero(interps_p.N)'
    M_pp = zero(interps_p.N * interps_p.N')
    return (M_uu, M_up), (M_up', M_pp)
end

@inline function FiniteElementContainers.stiffness_action(
    physics::TwoFieldMechanics, interps, x_el, t, dt, u_el, u_el_old, v_el,
    state_old_q, state_new_q, props_el
)
    K_u, K_p = stiffness(physics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el)
    return K_u[1] * v_el[1] + K_u[2] * v_el[2], K_p[1] * v_el[1] + K_p[2] * v_el[2]
end

@inline function _mixed_lumped_mass(
    ::TwoFieldMechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    interps_u, interps_p = map(map_interpolants, interps, x_el)
    m = props_el[1] * interps_u.JxW * interps_u.N
    return vec(SVector{2, Float64}(1., 1.) * m'), zero(interps_p.N)
end

@inline function FiniteElementContainers.residual!(
    R_el, physics::TwoFieldMechanics, ref_fes, x_el, t, dt, props_el, states, u_el, u_el_old
)
    R_u, R_p = R_el
    for q in 1:num_cell_quadrature_points(ref_fes[1])
        interps = map(r -> FiniteElementContainers._cell_interpolants(r, q), ref_fes)
        R_u_q, R_p_q = residual(physics, interps, x_el, t, dt, u_el, u_el_old, nothing, nothing, props_el)
        R_u += R_u_q
        R_p += R_p_q
    end
    return nothing
end

@inline function FiniteElementContainers.stiffness!(
    K_el, physics::TwoFieldMechanics, ref_fes, x_el, t, dt, props_el, states, u_el, u_el_old
)
    (K_uu, K_up), (K_pu, K_pp) = K_el
    for q in 1:num_cell_quadrature_points(ref_fes[1])
        interps = map(r -> FiniteElementContainers._cell_interpolants(r, q), ref_fes)
        K_u_q, K_p_q = stiffness(physics, interps, x_el, t, dt, u_el, u_el_old, nothing, nothing, props_el)
        K_uu += K_u_q[1]
        K_up += K_u_q[2]
        K_pu += K_p_q[1]
        K_pp += K_p_q[2]
    end
    return nothing
end

# two physics that do not interact
struct UncoupledPhysics{P1, P2} <: AbstractPhysics{3, 0, 0}
    physics_1::P1
    physics_2::P2
end

@inline function FiniteElementContainers.residual(
    physics::UncoupledPhysics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    return map((physics.physics_1, physics.physics_2), interps, x_el, u_el, u_el_old) do ph, i, x, u, u_old
        residual(ph, i, x, t, dt, u, u_old, state_old_q, state_new_q, props_el)
    end
end

@inline function FiniteElementContainers.stiffness(
    physics::UncoupledPhysics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
    K_1, K_2 = map((physics.physics_1, physics.physics_2), interps, x_el, u_el, u_el_old) do ph, i, x, u, u_old
        stiffness(ph, i, x, t, dt, u, u_old, state_old_q, state_new_q, props_el)
    end
    K_12 = zero(K_1[:, 1]) * zero(K_2[:, 1])'
    return (K_1, K_12), (K_12', K_2)
end
