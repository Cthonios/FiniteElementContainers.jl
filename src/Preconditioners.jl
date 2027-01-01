"""
$(TYPEDEF)
Supertype of preconditioners. `ldiv!(y, P, x)` applies the approximate inverse, so
pass `ldiv = true` to the methods of Krylov.jl.
"""
abstract type AbstractPreconditioner end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Divides by the absolute value of the diagonal.
"""
struct JacobiPreconditioner{V <: AbstractVector} <: AbstractPreconditioner
  inv_diag::V
end

"""
$(TYPEDSIGNATURES)
`K` is a [`MatrixFreeAction`](@ref) or a matrix.
"""
function JacobiPreconditioner(K)
  d = diag(K)
  d .= _inv_abs.(d)
  return JacobiPreconditioner{typeof(d)}(d)
end

_inv_abs(d) = iszero(d) ? one(d) : inv(abs(d))

function LinearAlgebra.ldiv!(y::AbstractVector, P::JacobiPreconditioner, x::AbstractVector)
  y .= P.inv_diag .* x
  return y
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Chebyshev polynomial in the Jacobi preconditioned matrix. It only needs products with the
matrix, so unlike incomplete factorizations it is the same for any number of MPI ranks.
"""
struct ChebyshevPreconditioner{M, J <: JacobiPreconditioner, V <: AbstractVector, T <: Number} <: AbstractPreconditioner
  matrix::M
  jacobi::J
  degree::Int
  λ_min::T
  λ_max::T
  r::V
  d::V
  Kd::V
end

"""
$(TYPEDSIGNATURES)
`K` has to be symmetric positive definite. Each application needs `degree - 1` products with `K`.

The polynomial approximates the inverse for eigenvalues between `λ_max / eig_ratio` and `λ_max`, which
is estimated with `num_iters` Lanczos iterations.
"""
function ChebyshevPreconditioner(K; degree::Int = 4, eig_ratio::Real = 30., num_iters::Int = 15)
  degree >= 1 || throw(ArgumentError("The degree has to be positive"))
  eig_ratio > 1 || throw(ArgumentError("eig_ratio has to be larger than one"))
  jacobi = JacobiPreconditioner(K)
  r, d, Kd = similar(jacobi.inv_diag), similar(jacobi.inv_diag), similar(jacobi.inv_diag)
  # the estimate is a lower bound, and the polynomial is only positive up to λ_max
  λ_max = 1.1 * _max_eigenvalue!(r, d, Kd, K, jacobi, num_iters)
  return ChebyshevPreconditioner(K, jacobi, degree, λ_max / eig_ratio, λ_max, r, d, Kd)
end

# Largest eigenvalue of inv(D) * K from the Lanczos matrix of preconditioned conjugate gradients
function _max_eigenvalue!(r, d, Kd, K, jacobi, num_iters)
  T = eltype(r)
  diagonal, off_diagonal = T[], T[]
  _fill_start_vector!(r)
  ldiv!(d, jacobi, r)
  ρ = ρ_0 = dot(r, d)
  α, β = one(T), zero(T)
  for _ in 1:num_iters
    mul!(Kd, K, d)
    dKd = dot(d, Kd)
    dKd > 0 || throw(ArgumentError("The matrix of a ChebyshevPreconditioner has to be positive definite"))
    α_old, α = α, ρ / dKd
    push!(diagonal, inv(α) + β / α_old)
    r .-= α .* Kd
    ldiv!(Kd, jacobi, r)
    ρ_old, ρ = ρ, dot(r, Kd)
    ρ > eps(T) * ρ_0 || break
    β = ρ / ρ_old
    push!(off_diagonal, sqrt(β) / α)
    d .= Kd .+ β .* d
  end
  return eigmax(SymTridiagonal(diagonal, off_diagonal[1:length(diagonal) - 1]))
end

# deterministic, and not close to the rigid modes as a constant would be
_start_value(i) = sin(1.7 * i) + 0.1 * cos(0.9 * i)
_fill_start_vector!(v) = copyto!(v, _start_value.(1:length(v)))

function LinearAlgebra.ldiv!(y::AbstractVector, P::ChebyshevPreconditioner, x::AbstractVector)
  (; matrix, jacobi, r, d, Kd) = P
  θ, δ = (P.λ_max + P.λ_min) / 2, (P.λ_max - P.λ_min) / 2
  σ = θ / δ
  ρ = inv(σ)
  copyto!(r, x)
  d .= jacobi.inv_diag .* r ./ θ
  copyto!(y, d)
  for _ in 2:P.degree
    mul!(Kd, matrix, d)
    r .-= Kd
    ρ_new = inv(2 * σ - ρ)
    a, b = ρ_new * ρ, 2 * ρ_new / δ
    d .= a .* d .+ b .* jacobi.inv_diag .* r
    y .+= d
    ρ = ρ_new
  end
  return y
end
