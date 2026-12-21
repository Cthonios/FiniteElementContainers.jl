# Mixed form of -∇ ⋅ (κ ∇u) = f with the flux σ = -κ ∇u in H(div) and u in L2:
# (κ⁻¹ σ, τ) - (u, ∇ ⋅ τ) + <g, τ ⋅ n> = 0 and -(∇ ⋅ σ - f, v) = 0, where u = g on the
# boundary is natural and σ ⋅ n is essential.
struct MixedPoisson{F <: Function} <: AbstractPhysics{2, 1, 0}
  func::F
end

FiniteElementContainers.create_properties(::MixedPoisson) = SVector{1, Float64}(1.)

@inline function _mixed_poisson_values(interps, x_el, u_el)
  interps_σ, interps_u = map(map_interpolants, interps, x_el)
  σ_q = interps_σ.N' * u_el[1]
  div_σ_q = dot(interps_σ.divN_X, u_el[1])
  u_q = dot(interps_u.N, u_el[2])
  return interps_σ, interps_u, σ_q, div_σ_q, u_q
end

@inline function FiniteElementContainers.residual(
  physics::MixedPoisson, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps_σ, interps_u, σ_q, div_σ_q, u_q = _mixed_poisson_values(interps, x_el, u_el)
  JxW = interps_σ.JxW
  R_σ = JxW * (interps_σ.N * σ_q / props_el[1] - interps_σ.divN_X * u_q)
  R_u = -JxW * (div_σ_q - physics.func(interps_σ.X_q)) * interps_u.N
  return R_σ, R_u
end

@inline function FiniteElementContainers.stiffness(
  ::MixedPoisson, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps_σ, interps_u = map(map_interpolants, interps, x_el)
  (; N, divN_X, JxW) = interps_σ
  K_σu = -JxW * divN_X * interps_u.N'
  return (JxW / props_el[1] * N * N', K_σu), (K_σu', zero(interps_u.N * interps_u.N'))
end

# squared L2 norm of the error of σ or u
struct MixedPoissonError{U <: Function, S <: Function} <: AbstractPhysics{2, 0, 0}
  u::U
  σ::S
  flux::Bool
end

@inline function FiniteElementContainers.energy(
  physics::MixedPoissonError, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  interps_σ, _, σ_q, _, u_q = _mixed_poisson_values(interps, x_el, u_el)
  X_q = interps_σ.X_q
  e = physics.flux ? norm(σ_q - physics.σ(X_q))^2 : (u_q - physics.u(X_q))^2
  return interps_σ.JxW * e
end

# (u, v) = (func, v) for u in L2
struct L2Projection{F <: Function} <: AbstractPhysics{1, 0, 0}
  func::F
end

@inline function FiniteElementContainers.residual(
  physics::L2Projection, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  (; X_q, N, JxW) = map_interpolants(interps, x_el)
  return JxW * (dot(N, u_el) - physics.func(X_q)) * N
end

@inline function FiniteElementContainers.stiffness(
  ::L2Projection, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  (; N, JxW) = map_interpolants(interps, x_el)
  return JxW * N * N'
end

# squared L2 norms of the errors of the values and the gradients
@inline function FiniteElementContainers.energy(
  physics::L2Projection, interps, x_el, t, dt, u_el, u_el_old, state_old_q, state_new_q, props_el
)
  (; X_q, N, ∇N_X, JxW) = map_interpolants(interps, x_el)
  ∇u = Tensors.gradient(physics.func, Vec{2, Float64}((X_q[1], X_q[2])))
  return JxW * ((dot(N, u_el) - physics.func(X_q))^2 + norm(∇N_X' * u_el - SVector{2, Float64}(∇u[1], ∇u[2]))^2)
end
