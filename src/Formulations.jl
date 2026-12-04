"""
$(TYPEDEF)
"""
abstract type AbstractElementFormulation{ND, NF} end

"""
$(TYPEDSIGNATURES)
"""
num_fields(::AbstractElementFormulation{ND, NF}) where {ND, NF} = NF
"""
$(TYPEDSIGNATURES)
"""
num_dimensions(::AbstractElementFormulation{ND, NF}) where {ND, NF} = ND

function discrete_gradient end # eventually to be deprecated
function discrete_symmetric_gradient end # eventually to be deprecated
function discrete_values end # eventually to be deprecated
function modify_field_gradients(::AbstractElementFormulation, ∇u)
  return ∇u
end

# doesn't implement extract stress/stiffness

##########################################################################
# General non-mechanics default
##########################################################################
struct GeneralFormulation{ND, NF} <: AbstractElementFormulation{ND, NF}
end

##########################################################################
# Mechanics base
##########################################################################
abstract type AbstractMechanicsElementFormulation{ND, NF} <: AbstractElementFormulation{ND, NF} end
function extract_stiffness end
function extract_stress end

##########################################################################
# Axisymmetric strain kinematics
##########################################################################
# TODO

##########################################################################
# Plane strain kinematics
##########################################################################
"""
$(TYPEDEF)
$(TYPEDFIELDS)
"""
struct PlaneStrain{NF} <: AbstractMechanicsElementFormulation{2, NF}
  """
  Constructor for plane strain uncoupled solid mechanics problems
  """
  function PlaneStrain()
    new{2}()
  end

  """
  Constructor for plane strain coupled solid mechanics problems
  """
  function PlaneStrain{NF}() where NF
    @assert NF >= 2 "Plane strain problems need at least two fields."
    new{NF}()
  end
end

"""
$(TYPEDSIGNATURES)
"""
function discrete_gradient(::PlaneStrain, ∇N_X)
  N   = size(∇N_X, 1)
  tup = zeros(SVector{4 * 2 * N, eltype(∇N_X)})

  for n in 1:N
    k = 2 * (n - 1) 
    tup = setindex(tup, ∇N_X[n, 1], k + 1)

    k = 2 * (n - 1) + 2 * N
    tup = setindex(tup, ∇N_X[n, 1], k + 2)
    
    k = 2 * (n - 1)  + 2 * 2 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 1)

    k = 2 * (n - 1) + 3 * 2 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 2)
  end
  return SMatrix{2 * N, 4, eltype(∇N_X), 2 * N * 4}(tup.data)
end

"""
$(TYPEDSIGNATURES)
"""
function discrete_symmetric_gradient(::PlaneStrain, ∇N_X)
  N   = size(∇N_X, 1)
  tup = zeros(SVector{3 * 2 * N, eltype(∇N_X)})

  for n in 1:N
    k = 2 * (n - 1) 
    tup = setindex(tup, ∇N_X[n, 1], k + 1)

    k = 2 * (n - 1) + 2 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 2)

    k = 2 * (n - 1) + 2 * 2 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 1)
    tup = setindex(tup, ∇N_X[n, 1], k + 2)
  end

  return SMatrix{2 * N, 3, eltype(∇N_X), 2 * N * 3}(tup.data)
end

"""
$(TYPEDSIGNATURES)
"""
function discrete_values(::PlaneStrain, N)
  N_nodes = size(N, 1)
  tup = zeros(SVector{2 * N_nodes, eltype(N)})

  for n in 1:N_nodes
    tup = setindex(tup, N[n], n)
  end

  for n in 1:N_nodes
    tup = setindex(tup, N[n], n + N_nodes)
  end

  return tup
end

function extract_stress(::PlaneStrain, S::SymmetricTensor{2, 3, T, 6}) where T <: Number
  return SVector{3, T}((S[1, 1], S[2, 2], S[1, 2]))
end

"""
$(TYPEDSIGNATURES)
"""
function extract_stress(::PlaneStrain, P::Tensor{2, 3, T, 9}) where T <: Number
  return SVector{4, T}((
    P[1, 1], P[2, 1],
    P[1, 2], P[2, 2]
  ))
end

function extract_stress(::Type{<:SMatrix}, ::PlaneStrain, P::Tensor{2, 3, T, 9}) where T <: Number
  return SMatrix{2, 2, T, 4}((
    P[1, 1], P[2, 1],
    P[1, 2], P[2, 2]
  ))
end

"""
$(TYPEDSIGNATURES)
"""
function extract_stiffness(::PlaneStrain, A::Tensor{4, 3, T, 81}) where T <: Number
  A_mat = tovoigt(SMatrix, A)
  return SMatrix{4, 4, T, 16}((
    A_mat[1, 1], A_mat[9, 1], A_mat[6, 1], A_mat[2, 1],
    A_mat[1, 9], A_mat[9, 9], A_mat[6, 9], A_mat[2, 9],
    A_mat[1, 6], A_mat[9, 6], A_mat[6, 6], A_mat[2, 6],
    A_mat[1, 2], A_mat[9, 2], A_mat[6, 2], A_mat[2, 2],
  ))
end

"""
$(TYPEDSIGNATURES)
"""
function modify_field_gradients(::PlaneStrain, ∇u_q::SMatrix{2, 2, T, 4}) where T <: Number
  return Tensor{2, 3, T, 9}((
    ∇u_q[1, 1], ∇u_q[2, 1], 0.0,
    ∇u_q[1, 2], ∇u_q[2, 2], 0.0,
    0.0,        0.0,        0.0
  ))
end


##########################################################################
# 3D kinematics
##########################################################################
"""
$(TYPEDEF)
$(TYPEDFIELDS)
"""
struct ThreeDimensional{NF} <: AbstractMechanicsElementFormulation{3, NF}
  """
  Constructor for three dimensional uncoupled solid mechanics problems
  """
  function ThreeDimensional()
    new{3}()
  end

  """
  Constructor for three dimensional uncoupled solid mechanics problems
  """
  function ThreeDimensional{NF}() where NF
    @assert NF >= 3 "Three dimensional problems need at least three fields."
    new{NF}()
  end
end

"""
$(TYPEDSIGNATURES)
"""
function discrete_gradient(::ThreeDimensional, ∇N_X)
  N   = size(∇N_X, 1)
  tup = zeros(SVector{9 * 3 * N, eltype(∇N_X)})

  for n in 1:N
    k = 3 * (n - 1) 
    tup = setindex(tup, ∇N_X[n, 1], k + 1)

    k = 3 * (n - 1) + 3 * N
    tup = setindex(tup, ∇N_X[n, 1], k + 2)

    k = 3 * (n - 1) + 2 * 3 * N
    tup = setindex(tup, ∇N_X[n, 1], k + 3)

    k = 3 * (n - 1) + 3 * 3 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 1)

    k = 3 * (n - 1) + 4 * 3 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 2)

    k = 3 * (n - 1) + 5 * 3 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 3)

    k = 3 * (n - 1) + 6 * 3 * N
    tup = setindex(tup, ∇N_X[n, 3], k + 1)

    k = 3 * (n - 1) + 7 * 3 * N
    tup = setindex(tup, ∇N_X[n, 3], k + 2)

    k = 3 * (n - 1) + 8 * 3 * N
    tup = setindex(tup, ∇N_X[n, 3], k + 3)
  end

  return SMatrix{3 * N, 9, eltype(∇N_X), 3 * N * 9}(tup.data)
end

"""
$(TYPEDSIGNATURES)
"""
function discrete_symmetric_gradient(::ThreeDimensional, ∇N_X)
  N   = size(∇N_X, 1)
  tup = zeros(SVector{6 * 3 * N, eltype(∇N_X)})

  for n in 1:N
    k = 3 * (n - 1)
    tup = setindex(tup, ∇N_X[n, 1], k + 1)

    k = 3 * (n - 1) + 3 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 2)

    k = 3 * (n - 1) + 2 * 3 * N
    tup = setindex(tup, ∇N_X[n, 3], k + 3)

    k = 3 * (n - 1) + 3 * 3 * N
    tup = setindex(tup, ∇N_X[n, 2], k + 1)
    tup = setindex(tup, ∇N_X[n, 1], k + 2)

    k = 3 * (n - 1) + 4 * 3 * N
    tup = setindex(tup, ∇N_X[n, 3], k + 2)
    tup = setindex(tup, ∇N_X[n, 2], k + 3)

    k = 3 * (n - 1) + 5 * 3 * N
    tup = setindex(tup, ∇N_X[n, 3], k + 1)
    tup = setindex(tup, ∇N_X[n, 1], k + 3)

  end
  return SMatrix{3 * N, 6, eltype(∇N_X), 3 * N * 6}(tup.data)
end

"""
$(TYPEDSIGNATURES)
"""
function discrete_values(::ThreeDimensional, N)
  N_nodes = size(N, 1)
  tup = zeros(SVector{3 * N_nodes, eltype(N)})

  for n in 1:N_nodes
    tup = setindex(tup, N[n], n)
  end

  for n in 1:N_nodes
    tup = setindex(tup, N[n], n + N_nodes)
  end

  for n in 1:N_nodes
    tup = setindex(tup, N[n], n + 2 * N_nodes)
  end

  return tup
end

function extract_stress(::ThreeDimensional, S::SymmetricTensor{2, 3, T, 6}) where T <: Number
  return SVector{6, T}(
    S[1, 1], S[2, 2], S[3, 3],
    S[1, 2], S[2, 3], S[3, 1]
  )
end

"""
$(TYPEDSIGNATURES)
"""
function extract_stress(::ThreeDimensional, P::Tensor{2, 3, T, 9}) where T <: Number
  return SVector{9, T}(P.data)
end

function extract_stress(::Type{<:SMatrix}, ::ThreeDimensional, P::Tensor{2, 3, T, 9}) where T <: Number
  return SMatrix{3, 3, T, 9}(P.data)
end

"""
$(TYPEDSIGNATURES)
"""
function extract_stiffness(::ThreeDimensional, A_in::Tensor{4, 3, T, 81}) where T <: Number
  return SMatrix{9, 9, T, 81}(A_in.data)
end

"""
$(TYPEDSIGNATURES)
"""
function modify_field_gradients(::ThreeDimensional, ∇u_q::SMatrix{3, 3, T, 9}) where T <: Number
  return Tensor{2, 3, T, 9}(∇u_q.data)
end
