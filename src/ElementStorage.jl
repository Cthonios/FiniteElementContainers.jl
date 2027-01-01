"""
$(TYPEDEF)
$(TYPEDFIELDS)
Element level vector over a global vector, such as a residual or a matrix
action, handed to the in-place kernels. ```R_el[i]``` is the global entry of
element local dof ```i = NF * (n - 1) + d```, i.e. field ```d``` of node ```n```,
so no element vector is stored. Entries can be read, but only ```+=``` and ```-=```
of whole contributions, as below, work for spaces with [`NoColoring`](@ref).

A quadrature point contribution ```R_q``` is added into the global vector
with ```R_el += R_q``` (or ```R_el -= R_q```), either an ```SVector``` in the
element local dof ordering or an ```NF × NNPE``` static matrix, e.g.
```∇u_q * ∇N_X'```, whose column major order is that same ordering.

With the ```signs``` of the dofs of the element, ```R_el[i]``` is ```signs[i]``` times
the global entry, so the kernels work with the dofs of the reference element.
"""
struct ElementVector{T, S <: AbstractVector{T}, NDOF, G} <: AbstractVector{T}
  storage::S
  dofs::SVector{NDOF, Int}
  signs::G

  function ElementVector{T, S, NDOF, G}(storage, dofs, signs) where {T, S <: AbstractVector{T}, NDOF, G}
    return new{T, S, NDOF, G}(storage, dofs, signs)
  end
end

@inline function ElementVector(storage::AbstractVector{T}, dofs::SVector{NDOF, Int}, signs = nothing) where {T, NDOF}
  entry_signs = _entry_signs(signs, Val(NDOF))
  return ElementVector{T, typeof(storage), NDOF, typeof(entry_signs)}(storage, dofs, entry_signs)
end

"""
$(TYPEDSIGNATURES)
Element level vector over ```field``` for the element with nodes ```conn```.
"""
@inline ElementVector(field::AbstractField, conn::SVector{NNPE, Int}, signs = nothing) where NNPE =
  _field_element_vector(field, conn, signs)
# a field with one dimension is also a vector of values
@inline ElementVector(field::AbstractField{T, 1}, conn::SVector{NNPE, Int}, signs = nothing) where {T, NNPE} =
  _field_element_vector(field, conn, signs)

@inline _data_offset(::AbstractField) = 0
@inline _data_offset(field::L2FieldView) = field.offset

@inline function _field_element_vector(field::AbstractField, conn::SVector{NNPE, Int}, signs) where NNPE
  NF = num_fields(field)
  NDOF = NNPE * NF
  dofs = ntuple(i -> NF * (conn[(i - 1) ÷ NF + 1] - 1) + (i - 1) % NF + 1, Val(NDOF))
  return ElementVector(get_data(field), SVector{NDOF, Int}(dofs) .- _data_offset(field), signs)
end

# the sign of each entry, from the signs of the dofs of an element
@inline _entry_signs(::Nothing, ::Val{L}) where L = nothing
@inline _entry_signs(signs::SVector, ::Val{L}) where L = _signed(ones(SVector{L, Int}), signs)

@inline _sign_entry(::Nothing, i::Int, v) = v
@inline _sign_entry(signs::SVector, i::Int, v) = signs[i] * v

Base.IndexStyle(::Type{<:ElementVector}) = IndexLinear()
Base.size(::ElementVector{T, S, NDOF}) where {T, S, NDOF} = (NDOF,)

# a sign is its own inverse
@inline function Base.getindex(R_el::ElementVector, i::Int)
  @boundscheck checkbounds(R_el, i)
  return _sign_entry(R_el.signs, i, R_el.storage[R_el.dofs[i]])
end

@inline function Base.setindex!(R_el::ElementVector, v, i::Int)
  @boundscheck checkbounds(R_el, i)
  R_el.storage[R_el.dofs[i]] = _sign_entry(R_el.signs, i, v)
  return R_el
end

@inline function _add_entry!(R_el::ElementVector, i::Int, v)
  @boundscheck checkbounds(R_el, i)
  return _add_entry!(R_el.storage, R_el.dofs[i], _sign_entry(R_el.signs, i, v))
end

# R_el += R_q and R_el -= R_q accumulate into the global vector and return
# R_el itself, so the rebinding of R_el is a no-op.
@inline function Base.:+(
  R_el::ElementVector{T1, S, NDOF}, R_q::SVector{NDOF, T2}
) where {T1, S, NDOF, T2}
  for i in 1:NDOF
    @inbounds _add_entry!(R_el, i, R_q[i])
  end
  return R_el
end

@inline function Base.:-(
  R_el::ElementVector{T1, S, NDOF}, R_q::SVector{NDOF, T2}
) where {T1, S, NDOF, T2}
  for i in 1:NDOF
    @inbounds _add_entry!(R_el, i, -R_q[i])
  end
  return R_el
end

@inline function Base.:+(
  R_el::ElementVector{T1, S, NDOF}, R_q::StaticMatrix{M, N, T2}
) where {T1, S, NDOF, M, N, T2}
  M * N == NDOF || throw(DimensionMismatch())
  for i in 1:NDOF
    @inbounds _add_entry!(R_el, i, R_q[i])
  end
  return R_el
end

@inline function Base.:-(
  R_el::ElementVector{T1, S, NDOF}, R_q::StaticMatrix{M, N, T2}
) where {T1, S, NDOF, M, N, T2}
  M * N == NDOF || throw(DimensionMismatch())
  for i in 1:NDOF
    @inbounds _add_entry!(R_el, i, -R_q[i])
  end
  return R_el
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Element level matrix over the values of a sparse matrix, such as a stiffness
or mass matrix, handed to the in-place kernels. Each element owns a column
major block of ```NROW * NCOL``` values starting after ```offset```, so
```K_el[i, j]``` is that element's entry for element local dofs ```i``` and
```j``` and no element matrix is stored. It is square unless it couples two
fields of a block assembler.

A quadrature point contribution ```K_q::SMatrix``` is added into the sparse
matrix values with ```K_el += K_q``` (or ```K_el -= K_q```).

With the signs of the dofs of its rows and columns, ```K_el[i, j]``` is
```row_signs[i] * col_signs[j]``` times the stored value.
"""
struct ElementMatrix{T, S <: AbstractVector{T}, NROW, NCOL, GR, GC} <: AbstractMatrix{T}
  storage::S
  offset::Int
  row_signs::GR
  col_signs::GC
end

"""
$(TYPEDSIGNATURES)
Element level matrix over the values ```storage``` of a block for the
element ```e``` of that block.
"""
@inline function ElementMatrix(storage::AbstractVector, ::Val{NDOF}, e::Int) where NDOF
  return ElementMatrix(storage, Val(NDOF), Val(NDOF), e)
end

@inline function ElementMatrix(
  storage::S, ::Val{NROW}, ::Val{NCOL}, e::Int, row_signs = nothing, col_signs = nothing
) where {T, S <: AbstractVector{T}, NROW, NCOL}
  r, c = _entry_signs(row_signs, Val(NROW)), _entry_signs(col_signs, Val(NCOL))
  return ElementMatrix{T, S, NROW, NCOL, typeof(r), typeof(c)}(storage, (e - 1) * NROW * NCOL, r, c)
end

@inline function _sign_entry(K_el::ElementMatrix{T, S, NROW}, i::Int, v) where {T, S, NROW}
  return _sign_entry(K_el, (i - 1) % NROW + 1, (i - 1) ÷ NROW + 1, v)
end
@inline _sign_entry(K_el::ElementMatrix, i::Int, j::Int, v) = _sign_entry(K_el.col_signs, j, _sign_entry(K_el.row_signs, i, v))

Base.IndexStyle(::Type{<:ElementMatrix}) = IndexLinear()
Base.size(::ElementMatrix{T, S, NROW, NCOL}) where {T, S, NROW, NCOL} = (NROW, NCOL)

@inline function Base.getindex(K_el::ElementMatrix, i::Int)
  @boundscheck checkbounds(K_el, i)
  return _sign_entry(K_el, i, K_el.storage[K_el.offset + i])
end

@inline function Base.getindex(K_el::ElementMatrix{T, S, NROW}, i::Int, j::Int) where {T, S, NROW}
  @boundscheck checkbounds(K_el, i, j)
  return _sign_entry(K_el, i, j, K_el.storage[K_el.offset + i + NROW * (j - 1)])
end

@inline function Base.setindex!(K_el::ElementMatrix, v, i::Int)
  @boundscheck checkbounds(K_el, i)
  K_el.storage[K_el.offset + i] = _sign_entry(K_el, i, v)
  return K_el
end

@inline function Base.setindex!(K_el::ElementMatrix{T, S, NROW}, v, i::Int, j::Int) where {T, S, NROW}
  @boundscheck checkbounds(K_el, i, j)
  K_el.storage[K_el.offset + i + NROW * (j - 1)] = _sign_entry(K_el, i, j, v)
  return K_el
end

# K_el += K_q and K_el -= K_q accumulate into the sparse matrix values and
# return K_el itself, so the rebinding of K_el is a no-op. Both are column major.
@inline function Base.:+(
  K_el::ElementMatrix{T1, S, NROW, NCOL}, K_q::SMatrix{NROW, NCOL, T2, L}
) where {T1, S, NROW, NCOL, T2, L}
  for i in 1:L
    @inbounds K_el[i] += K_q[i]
  end
  return K_el
end

@inline function Base.:-(
  K_el::ElementMatrix{T1, S, NROW, NCOL}, K_q::SMatrix{NROW, NCOL, T2, L}
) where {T1, S, NROW, NCOL, T2, L}
  for i in 1:L
    @inbounds K_el[i] -= K_q[i]
  end
  return K_el
end

"""
$(TYPEDEF)
Quadrature point contribution of a linear or bilinear form that is
accumulated directly into an ```ElementVector``` or ```ElementMatrix```
with ```+=``` or ```-=```. Only the shape functions and the material
quantity at the quadrature point are stored, so no element level static
vector or matrix is ever formed.

Element local dof ```(a, i)``` is field ```i``` of node ```a```. A second
order tensor flux (or fourth order tangent) acts on the ```ND``` fields of a
vector field starting at the dof start, a first order flux (or second order
tangent, or number) on the single field of a scalar field.
"""
abstract type AbstractElementContribution end

"""
$(TYPEDEF)
Bilinear form contribution. ```K_el += c``` adds it to an element matrix and
```Kv_el += c * v_el``` adds its action on the element vector ```v_el```.
"""
abstract type AbstractElementMatrixContribution <: AbstractElementContribution end

@inline function Base.:+(
  X_el::Union{ElementVector, ElementMatrix}, c::AbstractElementContribution
)
  _accumulate!(X_el, c, +)
  return X_el
end

@inline function Base.:-(
  X_el::Union{ElementVector, ElementMatrix}, c::AbstractElementContribution
)
  _accumulate!(X_el, c, -)
  return X_el
end

# components of a flux, P_iJ for a vector field, q_J for a scalar field
@inline _num_flux_components(::Val{ND}, ::Tensors.AbstractTensor{2}) where ND = ND
@inline _num_flux_components(::Val{ND}, ::Tensors.AbstractTensor{1}) where ND = 1
@inline _flux(P::Tensors.AbstractTensor{2}, i, J) = @inbounds P[i, J]
@inline _flux(q::Tensors.AbstractTensor{1}, i, J) = @inbounds q[J]

# components of a tangent, A_iJkL between vector fields, G_JL or k δ_JL
# between scalar fields
@inline _num_tangent_components(::Val{ND}, ::Tensors.AbstractTensor{4}) where ND = ND
@inline _num_tangent_components(::Val{ND}, ::Union{Number, Tensors.AbstractTensor{2}}) where ND = 1
@inline _tangent(A::Tensors.AbstractTensor{4}, i, J, k, L) = @inbounds A[i, J, k, L]
@inline _tangent(G::Tensors.AbstractTensor{2}, i, J, k, L) = @inbounds G[J, L]
@inline _tangent(κ::Number, i, J, k, L) = J == L ? κ : zero(κ)

# R_(a, s + i) ⊕= Σ_J σ_iJ ∂N_a/∂X_J
@inline function _accumulate_gradients!(
  R_el::ElementVector{T1, S, NDOF}, ::Val{NF}, s::Int, nc::Int,
  ∇N_X::SMatrix{NN, ND, T2, L}, σ, op
) where {T1, S, NDOF, NF, NN, ND, T2, L}
  @boundscheck NDOF == NN * NF || throw(DimensionMismatch())
  for a in 1:NN
    for i in 1:nc
      val = zero(promote_type(T2, eltype(σ)))
      for J in 1:ND
        val += _flux(σ, i, J) * @inbounds ∇N_X[a, J]
      end
      k = NF * (a - 1) + s + i
      @inbounds _add_entry!(R_el, k, op(val))
    end
  end
  return nothing
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Weak form of the divergence of a flux, e.g. a first Piola-Kirchhoff stress
```P``` on a vector field or a heat flux ```q``` on a scalar field,

R_(a, i) = Σ_J P_iJ ∂N_a/∂X_J  or  R_(a, 1) = Σ_J q_J ∂N_a/∂X_J
"""
struct GradientsContribution{ND, NF, NN, L, T, V} <: AbstractElementContribution
  ∇N_X::SMatrix{NN, ND, T, L}
  P::V
  dof_offset::Int
end

"""
$(TYPEDSIGNATURES)
```R_el += gradients_contribution(form, ∇N_X, JxW * P)``` adds
```G' * P``` without forming the discrete gradient ```G```. ```P``` is a
second order tensor for a vector field or a first order one for a scalar
field, whose first dof is ```dof_start```.
"""
@inline function gradients_contribution(
  ::AbstractElementFormulation{ND, NF}, ∇N_X::SMatrix{NN, ND, T, L}, P::V;
  dof_start::Int = 1
) where {ND, NF, NN, T, L, V <: Union{Tensors.AbstractTensor{1, 3}, Tensors.AbstractTensor{2, 3}}}
  @boundscheck dof_start + _num_flux_components(Val(ND), P) - 1 <= NF || throw(BoundsError())
  return GradientsContribution{ND, NF, NN, L, T, V}(∇N_X, P, dof_start - 1)
end

@inline function _accumulate!(
  R_el::ElementVector, c::GradientsContribution{ND, NF}, op
) where {ND, NF}
  nc = _num_flux_components(Val(ND), c.P)
  _accumulate_gradients!(R_el, Val(NF), c.dof_offset, nc, c.∇N_X, c.P, op)
  return nothing
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Weak form of a source ```f```, a number for one field or a vector for
consecutive fields,

R_(a, i) = N_a f_i
"""
struct ValuesContribution{NF, NN, T, V} <: AbstractElementContribution
  N::SVector{NN, T}
  f::V
  dof_offset::Int
end

"""
$(TYPEDSIGNATURES)
```R_el += values_contribution(form, N, JxW * f)``` adds ```N_a f_i``` on
the fields starting at ```dof_start```.
"""
@inline function values_contribution(
  ::AbstractElementFormulation{ND, NF}, N::SVector{NN, T}, f::V;
  dof_start::Int = 1
) where {ND, NF, NN, T, V <: Union{Number, StaticVector, Tensors.AbstractTensor{1}}}
  @boundscheck dof_start + length(f) - 1 <= NF || throw(BoundsError())
  return ValuesContribution{NF, NN, T, V}(N, f, dof_start - 1)
end

@inline function _accumulate!(
  R_el::ElementVector{T1, S, NDOF}, c::ValuesContribution{NF, NN}, op
) where {T1, S, NDOF, NF, NN}
  @boundscheck NDOF == NN * NF || throw(DimensionMismatch())
  (; N, f, dof_offset) = c
  for a in 1:NN
    for i in 1:length(f)
      k = NF * (a - 1) + dof_offset + i
      @inbounds _add_entry!(R_el, k, op(N[a] * f[i]))
    end
  end
  return nothing
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Bilinear form of a tangent, e.g. ∂P/∂F between vector fields or a
conductivity between scalar fields,

K_(a, i)(b, k) = Σ_J Σ_L ∂N_a/∂X_J A_iJkL ∂N_b/∂X_L
"""
struct GradientsAndGradientsContribution{ND, NF, NN, L, T, V} <: AbstractElementMatrixContribution
  ∇N_X::SMatrix{NN, ND, T, L}
  A::V
  row_offset::Int
  col_offset::Int
end

"""
$(TYPEDSIGNATURES)
```K_el += gradients_and_gradients_contribution(form, ∇N_X, JxW * A)``` adds
```G' * A * G``` without forming the discrete gradient ```G```. ```A``` is a
fourth order tensor between vector fields, or a second order tensor or a
number between scalar fields.
"""
@inline function gradients_and_gradients_contribution(
  ::AbstractElementFormulation{ND, NF}, ∇N_X::SMatrix{NN, ND, T, L}, A::V;
  row_dof_start::Int = 1, col_dof_start::Int = 1
) where {ND, NF, NN, T, L, V <: Union{Number, Tensors.AbstractTensor{2, 3}, Tensors.AbstractTensor{4, 3}}}
  nc = _num_tangent_components(Val(ND), A)
  @boundscheck max(row_dof_start, col_dof_start) + nc - 1 <= NF || throw(BoundsError())
  return GradientsAndGradientsContribution{ND, NF, NN, L, T, V}(
    ∇N_X, A, row_dof_start - 1, col_dof_start - 1
  )
end

@inline _num_rows(c::GradientsAndGradientsContribution{ND}) where ND = _num_tangent_components(Val(ND), c.A)
@inline _num_cols(c::GradientsAndGradientsContribution{ND}) where ND = _num_tangent_components(Val(ND), c.A)
@inline function _entry(c::GradientsAndGradientsContribution{ND}, a, i, b, k) where ND
  (; ∇N_X, A) = c
  val = zero(promote_type(eltype(∇N_X), eltype(A)))
  for J in 1:ND
    for L in 1:ND
      val += @inbounds ∇N_X[a, J] * _tangent(A, i, J, k, L) * ∇N_X[b, L]
    end
  end
  return val
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Bilinear form between the gradients of the test functions and the values of
the trial functions, e.g. ∂P/∂d of a vector field ```u``` coupled to a
scalar field ```d```,

K_(a, i)(b, 1) = Σ_J B_iJ ∂N_a/∂X_J N_b  or  K_(a, 1)(b, 1) = Σ_J h_J ∂N_a/∂X_J N_b
"""
struct GradientsAndValuesContribution{ND, NF, NN, L, T, V} <: AbstractElementMatrixContribution
  ∇N_X::SMatrix{NN, ND, T, L}
  N::SVector{NN, T}
  B::V
  row_offset::Int
  col_offset::Int
end

"""
$(TYPEDSIGNATURES)
```K_el += gradients_and_values_contribution(form, ∇N_X, N, JxW * B)```,
the trial field is a scalar field at ```col_dof_start```.
"""
@inline function gradients_and_values_contribution(
  ::AbstractElementFormulation{ND, NF}, ∇N_X::SMatrix{NN, ND, T, L}, N::SVector{NN, T}, B::V;
  row_dof_start::Int = 1, col_dof_start::Int = 1
) where {ND, NF, NN, T, L, V <: Union{Tensors.AbstractTensor{1, 3}, Tensors.AbstractTensor{2, 3}}}
  @boundscheck row_dof_start + _num_flux_components(Val(ND), B) - 1 <= NF || throw(BoundsError())
  @boundscheck col_dof_start <= NF || throw(BoundsError())
  return GradientsAndValuesContribution{ND, NF, NN, L, T, V}(
    ∇N_X, N, B, row_dof_start - 1, col_dof_start - 1
  )
end

@inline _num_rows(c::GradientsAndValuesContribution{ND}) where ND = _num_flux_components(Val(ND), c.B)
@inline _num_cols(::GradientsAndValuesContribution) = 1
@inline function _entry(c::GradientsAndValuesContribution{ND}, a, i, b, k) where ND
  (; ∇N_X, N, B) = c
  val = zero(promote_type(eltype(∇N_X), eltype(B)))
  for J in 1:ND
    val += _flux(B, i, J) * @inbounds ∇N_X[a, J]
  end
  return val * @inbounds N[b]
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Bilinear form between the values of the test functions and the gradients of
the trial functions, the transpose of a ```GradientsAndValuesContribution```,

K_(a, 1)(b, k) = Σ_L N_a B_kL ∂N_b/∂X_L  or  K_(a, 1)(b, 1) = Σ_L N_a h_L ∂N_b/∂X_L
"""
struct ValuesAndGradientsContribution{ND, NF, NN, L, T, V} <: AbstractElementMatrixContribution
  N::SVector{NN, T}
  ∇N_X::SMatrix{NN, ND, T, L}
  B::V
  row_offset::Int
  col_offset::Int
end

"""
$(TYPEDSIGNATURES)
```K_el += values_and_gradients_contribution(form, N, ∇N_X, JxW * B)```,
the test field is a scalar field at ```row_dof_start```.
"""
@inline function values_and_gradients_contribution(
  ::AbstractElementFormulation{ND, NF}, N::SVector{NN, T}, ∇N_X::SMatrix{NN, ND, T, L}, B::V;
  row_dof_start::Int = 1, col_dof_start::Int = 1
) where {ND, NF, NN, T, L, V <: Union{Tensors.AbstractTensor{1, 3}, Tensors.AbstractTensor{2, 3}}}
  @boundscheck row_dof_start <= NF || throw(BoundsError())
  @boundscheck col_dof_start + _num_flux_components(Val(ND), B) - 1 <= NF || throw(BoundsError())
  return ValuesAndGradientsContribution{ND, NF, NN, L, T, V}(
    N, ∇N_X, B, row_dof_start - 1, col_dof_start - 1
  )
end

@inline _num_rows(::ValuesAndGradientsContribution) = 1
@inline _num_cols(c::ValuesAndGradientsContribution{ND}) where ND = _num_flux_components(Val(ND), c.B)
@inline function _entry(c::ValuesAndGradientsContribution{ND}, a, i, b, k) where ND
  (; N, ∇N_X, B) = c
  val = zero(promote_type(eltype(∇N_X), eltype(B)))
  for L in 1:ND
    val += _flux(B, k, L) * @inbounds ∇N_X[b, L]
  end
  return @inbounds N[a] * val
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Bilinear form of a scalar coefficient ```ρ```, e.g. a density, on
```ncomponents``` consecutive fields,

M_(a, i)(b, k) = δ_ik N_a ρ N_b
"""
struct ValuesAndValuesContribution{NF, NN, T, R} <: AbstractElementMatrixContribution
  N::SVector{NN, T}
  ρ::R
  row_offset::Int
  col_offset::Int
  ncomponents::Int
end

"""
$(TYPEDSIGNATURES)
```M_el += values_and_values_contribution(form, N, JxW * ρ)``` adds a
consistent mass like matrix without forming it, by default on every field.
"""
@inline function values_and_values_contribution(
  ::AbstractElementFormulation{ND, NF}, N::SVector{NN, T}, ρ::R;
  row_dof_start::Int = 1, col_dof_start::Int = 1,
  ncomponents::Int = NF - max(row_dof_start, col_dof_start) + 1
) where {ND, NF, NN, T, R <: Number}
  @boundscheck ncomponents >= 1 || throw(BoundsError())
  @boundscheck max(row_dof_start, col_dof_start) + ncomponents - 1 <= NF || throw(BoundsError())
  return ValuesAndValuesContribution{NF, NN, T, R}(
    N, ρ, row_dof_start - 1, col_dof_start - 1, ncomponents
  )
end

_num_fields(::GradientsAndGradientsContribution{ND, NF}) where {ND, NF} = NF
_num_fields(::GradientsAndValuesContribution{ND, NF}) where {ND, NF} = NF
_num_fields(::ValuesAndGradientsContribution{ND, NF}) where {ND, NF} = NF
_num_nodes(c::Union{GradientsAndGradientsContribution, GradientsAndValuesContribution, ValuesAndGradientsContribution}) = size(c.∇N_X, 1)

# K_(a, r + i)(b, c + k) ⊕= _entry(c, a, i, b, k)
@inline function _accumulate!(
  K_el::ElementMatrix{T1, S, NDOF, NDOF}, c::AbstractElementMatrixContribution, op
) where {T1, S, NDOF}
  NF, NN = _num_fields(c), _num_nodes(c)
  @boundscheck NDOF == NN * NF || throw(DimensionMismatch())
  for b in 1:NN
    for k in 1:_num_cols(c)
      col = NF * (b - 1) + c.col_offset + k
      for a in 1:NN
        for i in 1:_num_rows(c)
          row = NF * (a - 1) + c.row_offset + i
          @inbounds K_el[row, col] = op(K_el[row, col], _entry(c, a, i, b, k))
        end
      end
    end
  end
  return nothing
end

# fourth order tangents through S_iJ = Σ_L A_iJkL ∂N_b/∂X_L for each (b, k)
# NOTE a type held in a local, e.g. TS, must not be captured by a closure. It is
# stored as a DataType, which is a dynamic dispatch on older versions of julia.
@inline function _accumulate!(
  K_el::ElementMatrix{T1, S, NDOF, NDOF}, c::GradientsAndGradientsContribution{ND, NF, NN, L, T, V}, op
) where {T1, S, NDOF, ND, NF, NN, L, T, V <: Tensors.AbstractTensor{4}}
  @boundscheck NDOF == NN * NF || throw(DimensionMismatch())
  (; ∇N_X, A, row_offset, col_offset) = c
  TS = promote_type(T, eltype(A))
  for b in 1:NN
    for k in 1:ND
      S_bk = SMatrix{ND, ND, TS, ND * ND}(ntuple(Val(ND * ND)) do m
        i, J = (m - 1) % ND + 1, (m - 1) ÷ ND + 1
        val = zero(promote_type(T, eltype(A)))
        for Lc in 1:ND
          val += @inbounds A[i, J, k, Lc] * ∇N_X[b, Lc]
        end
        val
      end)
      col = NF * (b - 1) + col_offset + k
      # all nodes of a component at once, so the product vectorizes over nodes
      for i in 1:ND
        vals = ∇N_X * @inbounds(S_bk[i, :])
        for a in 1:NN
          row = NF * (a - 1) + row_offset + i
          @inbounds K_el[row, col] = op(K_el[row, col], vals[a])
        end
      end
    end
  end
  return nothing
end

# mass like matrices are diagonal in the fields
@inline function _accumulate!(
  M_el::ElementMatrix{T1, S, NDOF, NDOF}, c::ValuesAndValuesContribution{NF, NN}, op
) where {T1, S, NDOF, NF, NN}
  @boundscheck NDOF == NN * NF || throw(DimensionMismatch())
  (; N, ρ, row_offset, col_offset, ncomponents) = c
  for b in 1:NN
    for a in 1:NN
      val = @inbounds N[a] * ρ * N[b]
      for i in 1:ncomponents
        row, col = NF * (a - 1) + row_offset + i, NF * (b - 1) + col_offset + i
        @inbounds M_el[row, col] = op(M_el[row, col], val)
      end
    end
  end
  return nothing
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Action of a bilinear form contribution on an element level vector ```v```,
built with ```c * v_el``` and added with ```Kv_el += c * v_el```.
"""
struct MatrixActionContribution{C <: AbstractElementMatrixContribution, NDOF, T} <: AbstractElementContribution
  contribution::C
  v::SVector{NDOF, T}
end

@inline function Base.:*(
  c::C, v::SVector{NDOF, T}
) where {C <: AbstractElementMatrixContribution, NDOF, T}
  return MatrixActionContribution{C, NDOF, T}(c, v)
end

# (K v)_(a, r + i) ⊕= Σ_b Σ_k _entry(c, a, i, b, k) v_(b, c + k)
@inline function _accumulate!(
  R_el::ElementVector{T1, S, NDOF}, cv::MatrixActionContribution{C, NDOF, T2}, op
) where {T1, S, NDOF, C, T2}
  (; contribution, v) = cv
  c = contribution
  NF, NN = _num_fields(c), _num_nodes(c)
  @boundscheck NDOF == NN * NF || throw(DimensionMismatch())
  for a in 1:NN
    for i in 1:_num_rows(c)
      val = zero(promote_type(T1, T2))
      for b in 1:NN
        for k in 1:_num_cols(c)
          val += _entry(c, a, i, b, k) * @inbounds v[NF * (b - 1) + c.col_offset + k]
        end
      end
      row = NF * (a - 1) + c.row_offset + i
      @inbounds _add_entry!(R_el, row, op(val))
    end
  end
  return nothing
end

# fourth order tangents act through σ_iJ = Σ_k Σ_L A_iJkL Σ_b v_(b, k) ∂N_b/∂X_L
@inline function _accumulate!(
  R_el::ElementVector{T1, S, NDOF},
  cv::MatrixActionContribution{GradientsAndGradientsContribution{ND, NF, NN, L, T, V}, NDOF, T2}, op
) where {T1, S, NDOF, ND, NF, NN, L, T, V <: Tensors.AbstractTensor{4}, T2}
  (; ∇N_X, A, row_offset, col_offset) = cv.contribution
  v = cv.v
  TS = promote_type(T, eltype(A), T2)
  H = SMatrix{ND, ND, TS, ND * ND}(ntuple(Val(ND * ND)) do m
    k, Lc = (m - 1) % ND + 1, (m - 1) ÷ ND + 1
    val = zero(promote_type(T, T2))
    for b in 1:NN
      val += @inbounds v[NF * (b - 1) + col_offset + k] * ∇N_X[b, Lc]
    end
    val
  end)
  σ = Tensor{2, 3, TS, 9}((i, J) -> begin
    val = zero(promote_type(eltype(A), eltype(H)))
    if i <= ND && J <= ND
      for Lc in 1:ND
        for k in 1:ND
          val += @inbounds A[i, J, k, Lc] * H[k, Lc]
        end
      end
    end
    val
  end)
  _accumulate_gradients!(R_el, Val(NF), row_offset, ND, ∇N_X, σ, op)
  return nothing
end

# mass like actions through v_q,i = Σ_b N_b v_(b, i)
@inline function _accumulate!(
  R_el::ElementVector{T1, S, NDOF},
  cv::MatrixActionContribution{ValuesAndValuesContribution{NF, NN, T, R}, NDOF, T2}, op
) where {T1, S, NDOF, NF, NN, T, R, T2}
  (; N, ρ, row_offset, col_offset, ncomponents) = cv.contribution
  v = cv.v
  for i in 1:ncomponents
    v_q = zero(promote_type(T, T2))
    for b in 1:NN
      v_q += @inbounds N[b] * v[NF * (b - 1) + col_offset + i]
    end
    for a in 1:NN
      k = NF * (a - 1) + row_offset + i
      @inbounds _add_entry!(R_el, k, op(N[a] * ρ * v_q))
    end
  end
  return nothing
end

"""
$(TYPEDEF)
Element level diagonal of a matrix over the entries of an [`ElementVector`](@ref). In-place matrix
kernels add to it like to an [`ElementMatrix`](@ref), but only the diagonal of a contribution is used.
"""
struct ElementDiagonal{V <: ElementVector}
  values::V
end

const ElementDiagonalContribution = Union{SVector, SMatrix, AbstractElementMatrixContribution}

@inline _element_diagonal(values) = values
@inline _element_diagonal(values::ElementVector) = ElementDiagonal(values)

@inline Base.:+(D_el::ElementDiagonal, K_q::ElementDiagonalContribution) = _accumulate_diagonal!(D_el, K_q, +)
@inline Base.:-(D_el::ElementDiagonal, K_q::ElementDiagonalContribution) = _accumulate_diagonal!(D_el, K_q, -)

@inline function _accumulate_diagonal!(D_el::ElementDiagonal, d_q::SVector{NDOF, T}, op) where {NDOF, T}
  op(D_el.values, d_q)
  return D_el
end

@inline function _accumulate_diagonal!(D_el::ElementDiagonal, K_q::SMatrix{NDOF, NDOF, T, L}, op) where {NDOF, T, L}
  op(D_el.values, SVector{NDOF, T}(ntuple(i -> K_q[i, i], Val(NDOF))))
  return D_el
end

@inline function _accumulate_diagonal!(D_el::ElementDiagonal, c::AbstractElementMatrixContribution, op)
  NF = _num_fields(c)
  for a in 1:_num_nodes(c)
    for i in 1:_num_rows(c)
      k = c.row_offset + i - c.col_offset
      if 1 <= k <= _num_cols(c)
        _add_entry!(D_el.values, NF * (a - 1) + c.row_offset + i, op(_entry(c, a, i, a, k)))
      end
    end
  end
  return D_el
end

@inline function _accumulate_diagonal!(D_el::ElementDiagonal, c::ValuesAndValuesContribution{NF, NN}, op) where {NF, NN}
  (; N, ρ, row_offset, col_offset, ncomponents) = c
  row_offset == col_offset || return D_el
  for a in 1:NN
    for i in 1:ncomponents
      _add_entry!(D_el.values, NF * (a - 1) + row_offset + i, op(N[a] * ρ * N[a]))
    end
  end
  return D_el
end
