# vector solution case (gradient is a matrix or tensor)
"""
$(TYPEDSIGNATURES)
Method to in place take a set of ```vals``` and calculate
f_i = G * vals where is the discrete_gradient

The optional input ``dof_id_start`` can be used for 
convenience in coupled problems. For instance
if ``dof_id_start = 2`` the vals input will accumulate
starting at dof id 2.
"""
function scatter_with_gradients!(
  storage::AbstractField, form::AbstractElementFormulation{ND, NF},
  e, conns, ∇N_X, vals; dof_id_start = 1
) where {ND, NF}
  @boundscheck 1 <= dof_id_start <= NF || throw(BoundsError("Bad dof id in scatter_with_gradients", dof_id_start))

  N = size(∇N_X, 1)

  # potentially more conversion types here
  if isa(vals, Tensor)
    vals = extract_stress(SMatrix, form, vals)
  end

  for n in 1:N
    global_base = NF * (conns[n] - 1)

    for d in axes(vals, 1)
      contrib = zero(eltype(storage))
      for j in axes(vals, 2)
        contrib += ∇N_X[n, j] * vals[d, j]
      end
      storage[global_base + dof_id_start + d - 1] += contrib
    end
  end
end

# scalar case
"""
$(TYPEDSIGNATURES)
scalar case to calculate in place things like
K_el = k∇N_X ⋅ ∇N_X'
"""
function scatter_with_gradients_and_gradients!(
  storage::AbstractVector,
  ::AbstractElementFormulation{ND, NF},
  e,
  conns,
  ∇N_X,
  k::T;
  row_dof_start = 1,
  col_dof_start = 1
) where {ND, NF, T <: Number}

  @assert ND == size(∇N_X, 2)
  @boundscheck 1 <= row_dof_start <= NF || throw(BoundsError("Bad row dof id", row_dof_start))
  @boundscheck 1 <= col_dof_start <= NF || throw(BoundsError("Bad col dof id", col_dof_start))

  N        = size(∇N_X, 1)
  NDPE     = N * NF
  start_id = (e - 1) * NDPE^2 + 1

  for n1 in 1:N
    for n2 in 1:N

      contrib = zero(T)

      for j in 1:ND
        contrib += ∇N_X[n1, j] * k * ∇N_X[n2, j]
      end

      row = (n1 - 1) * NF + row_dof_start
      col = (n2 - 1) * NF + col_dof_start

      idx = start_id + (row - 1) * NDPE + col - 1

      storage[idx] += contrib
    end
  end

  return nothing
end

# case useful for geometric stiffness like quantities
function scatter_with_gradients_and_gradients!(
  storage::AbstractVector,
  form::AbstractElementFormulation{ND, NF},
  e,
  conns,
  ∇N_X,
  val::Union{SymmetricTensor{2, 3, T, 6}, Tensor{2, 3, T, 9}},
  row_dof_start = 1,
  col_dof_start = 1
) where {ND, NF, T <: Number}

  @assert ND == size(∇N_X, 2)
  @boundscheck row_dof_start + ND - 1 <= NF || throw(BoundsError("Bad row dof id", row_dof_start))
  @boundscheck col_dof_start + ND - 1 <= NF || throw(BoundsError("Bad col dof id", col_dof_start))

  N        = size(∇N_X, 1)
  NDPE     = N * NF
  start_id = (e - 1) * NDPE^2 + 1

  for b in 1:N
    # t[J] = σ[J, L] * ∇N_b[L]
    t = Vec{ND, T}(J -> sum(ntuple(L -> val[J, L] * ∇N_X[b, L], Val(ND))))

    for a in 1:N
      k_ab = zero(T)
      for J in 1:ND
        k_ab += ∇N_X[a, J] * t[J]
      end

      # same value on each displacement component, no coupling between them
      for i in 1:ND
        row = (a - 1) * NF + row_dof_start + i - 1
        col = (b - 1) * NF + col_dof_start + i - 1
        idx = start_id + (row - 1) * NDPE + col - 1
        storage[idx] += k_ab
      end
    end
  end

  return nothing
end

"""
Case for total lagrange formulations
of solid mechanics or other physics
that need fourth order full 81 component tensors in 3d
"""
function scatter_with_gradients_and_gradients!(
  storage::AbstractVector,
  form::AbstractElementFormulation{ND, NF},
  e,
  conns,
  ∇N_X,
  A::Tensor{4, 3, T, 81};
  row_dof_start = 1,
  col_dof_start = 1
) where {ND, NF, T <: Number}
  _scatter_stiffness!(Tensor{2, ND, T, 9}, storage, form, e, ∇N_X, A,
                      row_dof_start, col_dof_start)
end

function scatter_with_gradients_and_gradients!(
  storage::AbstractVector,
  form::AbstractElementFormulation{ND, NF},
  e,
  conns,
  ∇N_X,
  A::SymmetricTensor{4, 3, T, 36};
  row_dof_start = 1,
  col_dof_start = 1
) where {ND, NF, T <: Number}
  _scatter_stiffness!(SymmetricTensor{2, ND, T, 6}, storage, form, e, ∇N_X, A,
                      row_dof_start, col_dof_start)
end

@inline function _scatter_stiffness!(
  ::Type{S2},
  storage,
  ::AbstractElementFormulation{ND, NF},
  e,
  ∇N_X,
  A,
  row_dof_start,
  col_dof_start
) where {S2, ND, NF}

  @assert ND == size(∇N_X, 2)
  @boundscheck row_dof_start + ND - 1 <= NF || throw(BoundsError("Bad row dof id", row_dof_start))
  @boundscheck col_dof_start + ND - 1 <= NF || throw(BoundsError("Bad col dof id", col_dof_start))

  T        = eltype(A)
  N        = size(∇N_X, 1)
  NDPE     = N * NF
  start_id = (e - 1) * NDPE^2 + 1

  for n2 in 1:N
    g2 = Vec{ND, T}(L -> ∇N_X[n2, L])

    for d2 in 1:ND
      col = (n2 - 1) * NF + col_dof_start + d2 - 1

      # S[i, J] = A[i, J, d2, L] * g2[L]
      S = S2((i, J) -> sum(ntuple(L -> A[i, J, d2, L] * g2[L], Val(ND))))

      for n1 in 1:N
        for d1 in 1:ND
          row = (n1 - 1) * NF + row_dof_start + d1 - 1

          contrib = zero(T)
          for J in 1:ND
            contrib += S[d1, J] * ∇N_X[n1, J]
          end

          idx = start_id + (row - 1) * NDPE + col - 1
          storage[idx] += contrib
        end
      end
    end
  end

  return nothing
end

# old implementation
# function scatter_with_gradients_and_gradients!(
#   storage::AbstractVector,
#   form::AbstractElementFormulation{ND, NF},
#   e,
#   conns,
#   ∇N_X,
#   A::Tensor{4, 3, T, 81};
#   row_dof_start = 1,
#   col_dof_start = 1
# ) where {ND, NF, T <: Number}

#   @assert ND == size(∇N_X, 2)
#   @boundscheck row_dof_start + ND - 1 <= NF || throw(BoundsError("Bad row dof id", row_dof_start))
#   @boundscheck col_dof_start + ND - 1 <= NF || throw(BoundsError("Bad col dof id", col_dof_start))

#   K_voigt = extract_stiffness(form, A)

#   N        = size(∇N_X, 1)
#   NDPE     = N * NF
#   start_id = (e - 1) * NDPE^2 + 1

#   for n2 in 1:N
#     for d2 in 1:ND
#       for n1 in 1:N
#         for d1 in 1:ND

#           contrib = zero(T)

#           for j1 in 1:ND
#             a = (j1 - 1) * ND + d1

#             for j2 in 1:ND
#               b = (j2 - 1) * ND + d2

#               contrib += ∇N_X[n1, j1] * K_voigt[a, b] * ∇N_X[n2, j2]
#             end
#           end

#           row = (n1 - 1) * NF + row_dof_start + d1 - 1
#           col = (n2 - 1) * NF + col_dof_start + d2 - 1

#           idx = start_id + (row - 1) * NDPE + col - 1

#           storage[idx] += contrib
#         end
#       end
#     end
#   end

#   return nothing
# end

function scatter_with_gradients_and_gradients!(
  storage::AbstractField,
  ::AbstractElementFormulation{ND, NF},
  e,
  conns,
  ∇N_X,
  k::T,
  v_el::SVector{NDPE, T};
  row_dof_start = 1,
  col_dof_start = 1
) where {ND, NF, T <: Number, NDPE}

  @assert ND == size(∇N_X, 2)
  @assert NDPE == length(conns) * NF
  @boundscheck 1 <= row_dof_start <= NF || throw(BoundsError("Bad row dof id", row_dof_start))
  @boundscheck 1 <= col_dof_start <= NF || throw(BoundsError("Bad col dof id", col_dof_start))

  N = size(∇N_X, 1)

  for n1 in 1:N
    global_id = NF * (conns[n1] - 1) + row_dof_start
    contrib   = zero(T)

    for n2 in 1:N
      local_id = NF * (n2 - 1) + col_dof_start
      for j in 1:ND
        contrib += ∇N_X[n1, j] * k * ∇N_X[n2, j] * v_el[local_id]
      end
    end

    storage[global_id] += contrib
  end

  return nothing
end

function scatter_with_gradients_and_gradients!(
  storage::AbstractField,
  form::AbstractElementFormulation{ND, NF},
  e,
  conns,
  ∇N_X,
  A::SymmetricTensor{4, 3, T, 36},
  v_el::SVector{NDPE, T};
  row_dof_start = 1,
  col_dof_start = 1
) where {ND, NF, T <: Number, NDPE}

  @assert ND == size(∇N_X, 2)
  @assert NDPE == length(conns) * NF
  @boundscheck row_dof_start + ND - 1 <= NF || throw(BoundsError("Bad row dof id", row_dof_start))
  @boundscheck col_dof_start + ND - 1 <= NF || throw(BoundsError("Bad col dof id", col_dof_start))

  N = size(∇N_X, 1)

  # H[k, l] = Σ_n v[n, k] * ∇N_X[n, l], padded with zeros to 3D
  H = zero(Tensor{2, 3, T})
  for n in 1:N
    offset = NF * (n - 1) + col_dof_start - 1
    v_n = Vec{3, T}(k -> k <= ND ? v_el[offset + k] : zero(T))
    g_n = Vec{3, T}(l -> l <= ND ? T(∇N_X[n, l]) : zero(T))
    H += v_n ⊗ g_n
  end

  # σ = A : ε
  σ = A ⊡ symmetric(H)

  # r[n, i] = Σ_j σ[i, j] * ∇N_X[n, j]
  for n in 1:N
    offset = NF * (conns[n] - 1) + row_dof_start - 1
    for i in 1:ND
      contrib = zero(T)
      for j in 1:ND
        contrib += σ[i, j] * ∇N_X[n, j]
      end
      storage[offset + i] += contrib
    end
  end

  return nothing
end

function scatter_with_gradients_and_gradients!(
  storage::AbstractField,
  form::AbstractElementFormulation{ND, NF},
  e,
  conns,
  ∇N_X,
  A::Tensor{4, 3, T, ND4},
  v_el::SVector{NDPE, T};
  row_dof_start = 1,
  col_dof_start = 1
) where {ND, NF, T <: Number, ND4, NDPE}

  @assert ND == size(∇N_X, 2)
  @assert NDPE == length(conns) * NF
  @boundscheck row_dof_start + ND - 1 <= NF || throw(BoundsError("Bad row dof id", row_dof_start))
  @boundscheck col_dof_start + ND - 1 <= NF || throw(BoundsError("Bad col dof id", col_dof_start))

  K_voigt = extract_stiffness(form, A)
  N       = size(∇N_X, 1)

  for n1 in 1:N
    for d1 in 1:ND
      global_id = NF * (conns[n1] - 1) + row_dof_start + d1 - 1
      contrib   = zero(T)
      for n2 in 1:N
        for d2 in 1:ND
          local_id = NF * (n2 - 1) + col_dof_start + d2 - 1
          for j1 in 1:ND
            a = (j1 - 1) * ND + d1
            for j2 in 1:ND
              b = (j2 - 1) * ND + d2
              contrib += ∇N_X[n1, j1] * K_voigt[a, b] * ∇N_X[n2, j2] * v_el[local_id]
            end
          end
        end
      end

      storage[global_id] += contrib
    end
  end

  return nothing
end

# are the below two methods needed anymore?

# """
# General stiffness like matrix scatter method
# """
# function scatter_with_gradients_and_gradients!(
#   storage::AbstractVector,
#   form::AbstractElementFormulation{ND, NF},
#   e,
#   conns,
#   ∇N_X,
#   K::AbstractMatrix{T},
# ) where {ND, NF, T <: Number}

#   @assert size(K, 1) == NF^2
#   @assert size(K, 2) == NF^2
#   @assert ND == size(∇N_X, 2)

#   N    = size(∇N_X, 1)
#   NDPE = N * NF

#   start_id = (e - 1) * NDPE^2 + 1
#   ids      = start_id:(start_id + NDPE^2 - 1)

#   inc = 1

#   for n2 in 1:N
#     for d2 in 1:NF
#       for n1 in 1:N
#         for d1 in 1:NF
#           contrib = zero(T)

#           for J in 1:ND
#             a = (J - 1) * ND + d1

#             for L in 1:ND
#               b = (L - 1) * ND + d2
#               contrib += ∇N_X[n1, J] * K[a, b] * ∇N_X[n2, L]
#             end
#           end

#           storage[ids[inc]] += contrib
#           inc += 1
#         end
#       end
#     end
#   end

#   return nothing
# end

# function scatter_with_gradient_gradient!(
#   storage::AbstractField,
#   form::AbstractElementFormulation{ND, NF},
#   e,
#   conns,
#   ∇N_X,
#   A::AbstractMatrix{T},
#   v_el::AbstractVector{T},
# ) where {ND, NF, T <: Number}

#   @assert ND == size(∇N_X, 2)
#   @assert size(A) == (ND * NF, ND * NF)

#   N = size(∇N_X, 1)
#   NDPE = N * NF

#   @assert length(v_el) == NDPE

#   for n1 in 1:N
#     for d1 in 1:NF
#       global_id = NF * (conns[n1] - 1) + d1
#       contrib = zero(T)

#       for n2 in 1:N
#         for d2 in 1:NF
#           local_id = NF * (n2 - 1) + d2
#           for j1 in 1:ND
#             a = (j1 - 1) * NF + d1

#             for j2 in 1:ND
#                 b = (j2 - 1) * NF + d2
#                 contrib += ∇N_X[n1, j1] * A[a, b] * ∇N_X[n2, j2] * v_el[local_id]
#             end
#           end
#         end
#       end

#       fec_atomic_add!(storage, global_id, contrib)
#     end
#   end

#   return nothing
# end

function scatter_with_symmetric_gradients!(storage::AbstractField, form::PlaneStrain, e, conns, ∇N_X, S::SymmetricTensor{2, 3, T, 6}) where T <: Number
  N      = size(∇N_X, 1)
  n_dofs = size(storage, 1)
  S_vec = extract_stress(form, S)
  for n in 1:N
    contrib_odd  = ∇N_X[n, 1] * S_vec[1] + ∇N_X[n, 2] * S_vec[3]  # row 2n-1
    contrib_even = ∇N_X[n, 2] * S_vec[2] + ∇N_X[n, 1] * S_vec[3]  # row 2n

    global_id_odd  = n_dofs * (conns[n] - 1) + 1
    global_id_even = n_dofs * (conns[n] - 1) + 2

    storage[global_id_odd] += contrib_odd
    storage[global_id_even] += contrib_even
  end

  return nothing
end

function scatter_with_symmetric_gradients!(
  storage::AbstractField, 
  form::ThreeDimensional, 
  e, 
  conns, 
  ∇N_X,
  S::SymmetricTensor{2, 3, T, 6}
) where T <: Number
  N       = size(∇N_X, 1)
  n_dofs  = size(storage, 1)
  S_vec   = extract_stress(form, S)
  for n in 1:N
    contrib_1 = ∇N_X[n, 1] * S_vec[1] + ∇N_X[n, 2] * S_vec[4] + ∇N_X[n, 3] * S_vec[6]
    contrib_2 = ∇N_X[n, 2] * S_vec[2] + ∇N_X[n, 1] * S_vec[4] + ∇N_X[n, 3] * S_vec[5]
    contrib_3 = ∇N_X[n, 3] * S_vec[3] + ∇N_X[n, 2] * S_vec[5] + ∇N_X[n, 1] * S_vec[6]

    global_base = n_dofs * (conns[n] - 1)
    storage.data[global_base + 1] += contrib_1
    storage.data[global_base + 2] += contrib_2
    storage.data[global_base + 3] += contrib_3
  end

  return nothing
end

# implement for those that have it
"""
Scalar equation specialization
f_el = N * vals
"""
function scatter_with_values!(
  storage::AbstractField,
  ::AbstractElementFormulation{ND, NF},
  e,
  conns,
  N,
  vals::T;
  row_dof_start = 1
) where {ND, NF, T <: Number}

  @assert size(storage, 1) == NF
  @boundscheck 1 <= row_dof_start <= NF || throw(BoundsError("Bad dof id", row_dof_start))

  for n in eachindex(N)
    contrib   = N[n] * vals
    global_id = NF * (conns[n] - 1) + row_dof_start
    # storage[global_id] += contrib
    fec_atomic_add!(storage, global_id, contrib)
  end

  return nothing
end

"""
General vector specialization
f_el = N * vals
"""
function scatter_with_values!(
  storage::AbstractField,
  ::AbstractElementFormulation{ND, NF},
  e,
  conns,
  N,
  vals::SVector{NROW, T};
  row_dof_start = 1
) where {ND, NF, NROW, T <: Number}

  @assert size(storage, 1) == NF
  @boundscheck row_dof_start + NROW - 1 <= NF || throw(BoundsError("Bad dof id", row_dof_start))

  for n in eachindex(N)
    global_base = NF * (conns[n] - 1)
    for d in 1:NROW
      contrib = N[n] * vals[d]
      global_id = global_base + row_dof_start + d - 1
      fec_atomic_add!(storage, global_id, contrib)
    end
  end

  return nothing
end

"""
scalar implementation
"""
function scatter_with_values_and_values!(
  storage::AbstractVector,
  ::AbstractElementFormulation{ND, NF},
  e,
  conns,
  N,
  ρ::T;
  row_dof_start = 1,
  col_dof_start = 1,
  ncomponents = min(NF - row_dof_start + 1, NF - col_dof_start + 1)
) where {ND, NF, T <: Number}

  @boundscheck 1 <= row_dof_start <= NF || throw(BoundsError("Bad dof id", row_dof_start))
  @boundscheck 1 <= col_dof_start <= NF || throw(BoundsError("Bad col id", col_dof_start))
  @boundscheck ncomponents >= 1 || throw(BoundsError("Bad # of components", ncomponents))
  @boundscheck row_dof_start + ncomponents - 1 <= NF || throw(BoundsError("Bad scatter", row_dof_start + ncomponents - 1))
  @boundscheck col_dof_start + ncomponents - 1 <= NF || throw(BoundsError("Bad scatter", col_dof_start + ncomponents - 1))

  Nn       = length(N)
  NDPE     = Nn * NF
  start_id = (e - 1) * NDPE^2 + 1

  for n2 in 1:Nn
    for d in 1:ncomponents
      col = NF * (n2 - 1) + col_dof_start + d - 1
      for n1 in 1:Nn
        row = NF * (n1 - 1) + row_dof_start + d - 1
        idx = start_id + (row - 1) + NDPE * (col - 1)
        contrib = N[n1] * ρ * N[n2]
        storage[idx] += contrib
      end
    end
  end

  return nothing
end

function scatter_with_values_and_values!(
  storage::AbstractField,
  ::AbstractElementFormulation{ND, NF},
  e,
  conns,
  N,
  ρ::T,
  v_el::SVector{NDPE, T};
  row_dof_start = 1,
  col_dof_start = 1,
  ncomponents = min(NF - row_dof_start + 1, NF - col_dof_start + 1)
) where {ND, NF, T <: Number, NDPE}

  @assert NDPE == length(conns) * NF
  @boundscheck row_dof_start + ncomponents - 1 <= NF || throw(BoundsError("Bad scatter", row_dof_start + ncomponents - 1)) 
  @boundscheck col_dof_start + ncomponents - 1 <= NF || throw(BoundsError("Bad scatter", col_dof_start + ncomponents - 1))

  Nn = length(N)
  for n1 in 1:Nn
    global_base = NF * (conns[n1] - 1)
    for d in 1:ncomponents
      global_id = global_base + row_dof_start + d - 1
      contrib   = zero(T)
      for n2 in 1:Nn
        local_id = NF * (n2 - 1) + col_dof_start + d - 1
        contrib += N[n1] * ρ * N[n2] * v_el[local_id]
      end
      storage[global_id] += contrib
    end
  end

  return nothing
end
