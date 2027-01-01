# since this type of physics has no state
# just return the old state which will be empty

using ReferenceFiniteElements

struct Poisson{F <: Function} <: AbstractPhysics{1, 0, 0}
  func::F
end

@inline function FiniteElementContainers.energy(
  physics::Poisson, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; X_q, N, ∇N_X, JxW) = interps
  u_q, ∇u_q = interpolate_field_values_and_gradients(physics, interps, u_el)
  e_q = 0.5 * dot(∇u_q, ∇u_q) - dot(u_q, physics.func(X_q, 0.0))
  return JxW * e_q
end

@inline function FiniteElementContainers.mass(
  physics::Poisson, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  cell = map_interpolants(interps, x_el)
  (; N, JxW) = cell

  N_nodes = size(N, 1)
  NDIM = 1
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
  return JxW * M_el
end

@inline function FiniteElementContainers.mass!(
  M_el,
  physics::Poisson, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    (; N, JxW) = interps
    M_el += JxW * N * N'
  end
  return nothing
end

@inline function FiniteElementContainers.mass_action!(
  Mv_el,
  physics::Poisson, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old, v_el
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    (; N, JxW) = interps
    Mv_el += JxW * dot(N, v_el) * N
  end
  return nothing
end

@inline function FiniteElementContainers.mass_action(
  physics::Poisson, interps, x_el, t, dt, u_el, u_el_old, v_el, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; N, JxW) = interps
  return JxW * dot(N, v_el) * N
end

@inline function FiniteElementContainers.residual(
  physics::Poisson, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; X_q, N, ∇N_X, JxW) = interps
  ∇u_q = interpolate_field_gradients(physics, interps, u_el)
  R_q = ∇u_q * ∇N_X' - N' * physics.func(X_q, 0.0)
  return JxW * R_q[:]
end

@inline function FiniteElementContainers.residual!(
  R_el,
  physics::Poisson, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    (; X_q, N, ∇N_X, JxW) = interps
    ∇u_q = interpolate_field_gradients(physics, interps, u_el)
    R_q = ∇u_q * ∇N_X' - N' * physics.func(X_q, 0.0)
    R_el += JxW * R_q
  end
  return nothing
end

@inline function FiniteElementContainers.stiffness(
  physics::Poisson, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; X_q, N, ∇N_X, JxW) = interps
  K_q = ∇N_X * ∇N_X'
  return JxW * K_q
end

@inline function FiniteElementContainers.flux_tangent(
  physics::Poisson, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  (; ∇N_X, JxW) = map_interpolants(interps, x_el)
  ND = size(∇N_X, 2)
  return JxW * one(SMatrix{ND, ND, Float64, ND * ND})
end

@inline function FiniteElementContainers.stiffness!(
  K_el,
  physics::Poisson, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    (; ∇N_X, JxW) = interps
    K_el += JxW * ∇N_X * ∇N_X'
  end
  return nothing
end

@inline function FiniteElementContainers.stiffness_action(
  physics::Poisson, interps, x_el, t, dt, u_el, u_el_old, v_el, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  (; ∇N_X, JxW) = interps
  return JxW * ∇N_X * (∇N_X' * v_el)
end

@inline function FiniteElementContainers.stiffness_action!(
  Kv_el,
  physics::Poisson, ref_fe, X_el, t, dt, props_el, state,
  u_el, u_el_old, v_el
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    interps = map_interpolants(ref_fe, X_el, q)
    (; ∇N_X, JxW) = interps
    Kv_el += JxW * ∇N_X * (∇N_X' * v_el)
  end
  return nothing
end
