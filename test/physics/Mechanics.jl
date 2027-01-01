# using Enzyme

struct Mechanics{D, Form} <: AbstractPhysics{D, 3, 0}
  formulation::Form

  function Mechanics(form)
    if isa(form, PlaneStrain)
      D = 2
    elseif isa(form, ThreeDimensional)
      D = 3
    else
      @assert false "Currently unsupported"
    end
    new{D, typeof(form)}(form)
  end
end

function FiniteElementContainers.create_properties(::Mechanics)
  ρ = 1e3
  # K = 10.e9
  # G = 1.e9
  # K = 666700000.0
  # G = 400000000.0
  K = 6.66e8
  G = 4e8
  return [ρ, K, G]
end

@inline function strain_energy(
  ∇u, state_old, props, dt
)
  K, G = props[2], props[3]
  ε = symmetric(∇u)
  ψ = 0.5 * K * tr(ε)^2 + G * dcontract(dev(ε), dev(ε))
end

@inline function pk1_stress(
  ∇u, state_old, props, dt
)
  K, G = props[2], props[3]
  ε = symmetric(∇u)
  # ε_dev = dev(ε)
  I = one(Tensor{2, 3, Float64, 9})
  F = ∇u + I
  J = det(F)
  # @show I
  # @show dev(ε)
  σ = K * tr(ε) * I #+ 2. * G + dev(ε)
  P = J * dot(σ, inv(F)')
  return P
end

@inline function FiniteElementContainers.energy(
  physics::Mechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; X_q, N, ∇N_X, JxW) = interps
  ∇u_q = interpolate_field_gradients(physics, interps, u_el)

  # kinematics
  ∇u_q = modify_field_gradients(physics.formulation, ∇u_q)
  # constitutive
  ψ_q = strain_energy(∇u_q, state_old_q, props_el, dt)
  return JxW * ψ_q
end

@inline function FiniteElementContainers.mass(
  physics::Mechanics,
  interps, x_el,
  t, dt,
  u_el, u_el_old,
  state_old_q, state_new_q,
  props_el,
)
  cell = map_interpolants(interps, x_el)
  (; N, JxW) = cell

  # Build element mass matrix in interleaved DOF ordering:
  #   M_el[3*(n-1)+d, 3*(m-1)+d'] = δ(d,d') * N[n] * N[m]
  # i.e. kron(N*N', I_3).  The FEC assembly infrastructure expects
  # rows/cols in the same interleaved order as discrete_gradient, so
  # "N_vec * N_vec'" with a block-ordered N_vec would be wrong.
  N_nodes = size(N, 1)
  NDIM = num_fields(physics.formulation)
  NDOF = NDIM * N_nodes
  tup = zeros(SVector{NDOF * NDOF, eltype(N)})
  for n in 1:N_nodes
    for m in 1:N_nodes
      Nnm = N[n] * N[m]
      for d in 1:NDIM
        r = NDIM * (n - 1) + d
        c = NDIM * (m - 1) + d
        linear_idx = r + NDOF * (c - 1)   # column-major flat index
        tup = setindex(tup, Nnm, linear_idx)
      end
    end
  end
  M_el = SMatrix{NDOF, NDOF, eltype(N), NDOF * NDOF}(tup.data)
  return JxW * props_el[1] * M_el
end

@inline function FiniteElementContainers.mass!(
  M_el,
  physics::Mechanics, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    (; N, JxW) = interps
    M_el += values_and_values_contribution(physics.formulation, N, JxW * props_el[1])
  end
  return nothing
end

@inline function FiniteElementContainers.lumped_mass(
  physics::Mechanics,
  interps, x_el,
  t, dt,
  u_el, u_el_old,
  state_old_q, state_new_q,
  props_el,
)
  cell = map_interpolants(interps, x_el)
  (; N, JxW) = cell

  # Row sum of the element consistent mass at node a, direction d:
  #   m_el[NDIM*(a-1)+d] = ρ * JxW * Σ_b N[a] * N[b]
  #                     = ρ * JxW * N[a]      (partition of unity: Σ_b N[b] = 1)
  # Identical in every spatial direction.  Interleaved DOF ordering to match
  # the rest of the assembly pipeline.
  N_nodes = size(N, 1)
  NDIM    = num_fields(physics.formulation)
  NDOF    = NDIM * N_nodes
  ρJxW    = JxW * props_el[1]
  tup = zeros(SVector{NDOF, eltype(N)})
  for a in 1:N_nodes
    m_a = ρJxW * N[a]
    for d in 1:NDIM
      tup = setindex(tup, m_a, NDIM * (a - 1) + d)
    end
  end
  return tup
end

@inline function FiniteElementContainers.mass_action!(
  Mv_el,
  physics::Mechanics, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old, v_el
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    (; N, JxW) = interps
    Mv_el += values_and_values_contribution(physics.formulation, N, JxW * props_el[1]) * v_el
  end
  return nothing
end

# note for CUDA things crash without inline
@inline function FiniteElementContainers.residual(
  physics::Mechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; X_q, N, ∇N_X, JxW) = interps
  ∇u_q = interpolate_field_gradients(physics, interps, u_el)

  # kinematics
  ∇u_q = modify_field_gradients(physics.formulation, ∇u_q)
  # constitutive
  P_q = gradient(z -> strain_energy(z, state_old_q, props_el, dt), ∇u_q)
  # turn into voigt notation
  P_q = extract_stress(physics.formulation, P_q)
  G_q = discrete_gradient(physics.formulation, ∇N_X)
  f_q = G_q * P_q
  return JxW * f_q[:]
end

@inline function FiniteElementContainers.residual!(
  R_el,
  physics::Mechanics, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    state_old_q, state_new_q = FiniteElementContainers.state_variables(state, q)
    (; ∇N_X, JxW) = interps
    ∇u_q = interpolate_field_gradients(physics, interps, u_el)

    # kinematics
    ∇u_q = modify_field_gradients(physics.formulation, ∇u_q)
    # constitutive
    P_q = gradient(z -> strain_energy(z, state_old_q, props_el, dt), ∇u_q)
    R_el += gradients_contribution(physics.formulation, ∇N_X, JxW * P_q)
  end
  return nothing
end

@inline function FiniteElementContainers.stiffness(
  physics::Mechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; X_q, N, ∇N_X, JxW) = interps
  ∇u_q = interpolate_field_gradients(physics, interps, u_el)

  # kinematics
  ∇u_q = modify_field_gradients(physics.formulation, ∇u_q)
  # constitutive
  K_q = hessian(z -> strain_energy(z, state_old_q, props_el, dt), ∇u_q)
  # turn into voigt notation
  K_q = extract_stiffness(physics.formulation, K_q)
  G_q = discrete_gradient(physics.formulation, ∇N_X)
  return JxW * G_q * K_q * G_q'
end

@inline function FiniteElementContainers.flux_tangent(
  physics::Mechanics, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  ∇u_q = interpolate_field_gradients(physics, interps, u_el)
  ∇u_q = modify_field_gradients(physics.formulation, ∇u_q)
  A_q = hessian(z -> strain_energy(z, state_old_q, props_el, dt), ∇u_q)
  return interps.JxW * extract_stiffness(physics.formulation, A_q)
end

@inline function FiniteElementContainers.stiffness!(
  K_el,
  physics::Mechanics, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    state_old_q, state_new_q = FiniteElementContainers.state_variables(state, q)
    (; ∇N_X, JxW) = interps
    ∇u_q = interpolate_field_gradients(physics, interps, u_el)

    # kinematics
    ∇u_q = modify_field_gradients(physics.formulation, ∇u_q)
    # constitutive
    A_q = hessian(z -> strain_energy(z, state_old_q, props_el, dt), ∇u_q)
    K_el += gradients_and_gradients_contribution(physics.formulation, ∇N_X, JxW * A_q)
  end
  return nothing
end

@inline function FiniteElementContainers.stiffness_action(
  physics::Mechanics, interps, x_el, t, dt, u_el, u_el_old, v_el, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; ∇N_X, JxW) = interps
  ∇u_q = interpolate_field_gradients(physics, interps, u_el)
  ∇u_q = modify_field_gradients(physics.formulation, ∇u_q)
  K_q = hessian(z -> strain_energy(z, state_old_q, props_el, dt), ∇u_q)
  K_q = extract_stiffness(physics.formulation, K_q)
  G_q = discrete_gradient(physics.formulation, ∇N_X)
  return JxW * G_q * (K_q * (G_q' * v_el))
end

@inline function FiniteElementContainers.stiffness_action!(
  Kv_el,
  physics::Mechanics, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old, v_el
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    state_old_q, state_new_q = FiniteElementContainers.state_variables(state, q)
    (; ∇N_X, JxW) = interps
    ∇u_q = interpolate_field_gradients(physics, interps, u_el)
    ∇u_q = modify_field_gradients(physics.formulation, ∇u_q)
    A_q = hessian(z -> strain_energy(z, state_old_q, props_el, dt), ∇u_q)
    Kv_el += gradients_and_gradients_contribution(physics.formulation, ∇N_X, JxW * A_q) * v_el
  end
  return nothing
end
