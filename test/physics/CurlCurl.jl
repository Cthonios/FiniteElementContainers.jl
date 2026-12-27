# (u, v) + (∇ × u, ∇ × v) = (f, v) for u in H(curl), i.e. u + ∇ × (∇ × u) = f
struct CurlCurl{F <: Function} <: AbstractPhysics{1, 0, 0}
  func::F
end

@inline function _curl_curl_residual(physics, interps, u_el)
  (; X_q, N, curlN_X, JxW) = interps
  u_q = vec(interpolate_field_values(physics, interps, u_el))
  curl_u_q = interpolate_field_curls(physics, interps, u_el)[1]
  return JxW * (N * (u_q - physics.func(X_q)) + curlN_X * curl_u_q)
end

@inline function _curl_curl_stiffness(interps)
  (; N, curlN_X, JxW) = interps
  return JxW * (N * N' + curlN_X * curlN_X')
end

@inline function FiniteElementContainers.residual(
  physics::CurlCurl, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  return _curl_curl_residual(physics, map_interpolants(interps, x_el), u_el)
end

@inline function FiniteElementContainers.stiffness(
  physics::CurlCurl, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  return _curl_curl_stiffness(map_interpolants(interps, x_el))
end

@inline function FiniteElementContainers.mass(
  physics::CurlCurl, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  (; N, JxW) = map_interpolants(interps, x_el)
  return JxW * N * N'
end

@inline function FiniteElementContainers.stiffness_action(
  physics::CurlCurl, interps, x_el, t, dt, u_el, u_el_old, v_el, state_old_q, state_new_q, props_el
)
  return _curl_curl_stiffness(map_interpolants(interps, x_el)) * v_el
end

# squared L2 norms of the errors, func is the exact solution
@inline function FiniteElementContainers.energy(
  physics::CurlCurl, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps = map_interpolants(interps, x_el)
  e_q = vec(interpolate_field_values(physics, interps, u_el)) - physics.func(interps.X_q)
  return interps.JxW * dot(e_q, e_q)
end

@inline function FiniteElementContainers.residual!(
  R_el, physics::CurlCurl, ref_fe, X_el, t, dt, props_el, state, u_el, u_el_old
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    R_el += _curl_curl_residual(physics, map_interpolants(ref_fe, X_el, q), u_el)
  end
  return nothing
end

@inline function FiniteElementContainers.stiffness!(
  K_el, ::CurlCurl, ref_fe, X_el, t, dt, props_el, state, u_el, u_el_old
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    K_el += _curl_curl_stiffness(map_interpolants(ref_fe, X_el, q))
  end
  return nothing
end

@inline function FiniteElementContainers.stiffness_action!(
  Kv_el, ::CurlCurl, ref_fe, X_el, t, dt, props_el, state, u_el, u_el_old, v_el
)
  for q in 1:num_cell_quadrature_points(ref_fe)
    Kv_el += _curl_curl_stiffness(map_interpolants(ref_fe, X_el, q)) * v_el
  end
  return nothing
end
