# below is for dense/sparse vectors
function _setup_block_sizes(dof::DofManager)
  ND = size(dof, 1)
  fspace = function_space(dof)
  n_blocks = num_blocks(fspace)
  block_start_indices = Vector{Int64}(undef, n_blocks)

  start_carry = 1
  for b in 1:n_blocks
    NEPE, NE = block_entity_size(fspace, b)
    n_dofs_per_el = ND * NEPE
    block_start_indices[b] = start_carry
    start_carry = start_carry + n_dofs_per_el * NE
  end
  n_entries = start_carry - 1
  return block_start_indices, n_entries
end

# below method only makes sense for sparse matrix patterns
function _setup_block_sizes(dof_1::DofManager, dof_2::DofManager)
  ND1, ND2 = size(dof_1, 1), size(dof_2, 1)
  fspace_1, fspace_2 = function_space(dof_1), function_space(dof_2)
  @assert num_blocks(fspace_1) == num_blocks(fspace_2) "Got different number of blocks in the two function spaces."
  n_blocks = num_blocks(fspace_1)
  block_start_indices = Vector{Int64}(undef, n_blocks)
  start_carry = 1
  for b in 1:n_blocks
    NEPE1, NE1 = block_entity_size(fspace_1, b)
    NEPE2, NE2 = block_entity_size(fspace_2, b)
    @assert NE1 == NE2 "Got different numbers of elements in the two function spaces."
    n_dofs_per_el = (ND1 * NEPE1) * (ND2 * NEPE2)
    block_start_indices[b] = start_carry
    start_carry = start_carry + n_dofs_per_el * NE1
  end
  n_entries = start_carry - 1
  return block_start_indices, n_entries
end

abstract type AbstractMatrixPattern end

# """
# $(TYPEDEF)
# $(TYPEDFIELDS)
# Book-keeping struct for sparse matrices in FEM settings.
# This has all the information to construct a sparse matrix for either
# case where you want to eliminate fixed-dofs or not.
# """
struct SparseMatrixPattern{
  I <: AbstractArray{Int, 1},
  R <: AbstractArray{Float64, 1}
} <: AbstractMatrixPattern
  Is::I
  Js::I
  unknown_dofs::I
  block_start_indices::Vector{Int}
  max_entries::Vector{Int}
  # cache arrays
  klasttouch::I
  csrrowptr::I
  csrcolval::I
  csrnzval::R
  # additional cache arrays
  csccolptr::I
  cscrowval::I
  cscnzval_mass::R
  cscnzval_stiffness::R
end

function SparseMatrixPattern(dof_1::DofManager, dof_2::DofManager)
  pattern = _unbuilt_matrix_pattern(dof_1, dof_2)
  _build_matrix_pattern!(pattern, dof_1, dof_2)
  return pattern
end

# Only has the block sizes. The entries come from _build_matrix_pattern! or _update_dofs!
function _unbuilt_matrix_pattern(dof_1::DofManager, dof_2::DofManager)
  block_start_indices, n_entries = _setup_block_sizes(dof_1, dof_2)
  return SparseMatrixPattern(
    Int[], Int[], Int[],
    block_start_indices, [n_entries],
    # cache arrays
    Int[], Int[], Int[], Float64[],
    # additional cache arrays
    Int[], Int[], Float64[], Float64[]
  )
end

# csrrowptr always has at least one entry once the pattern is built
_is_unbuilt(p::SparseMatrixPattern) = !_is_empty_pattern(p) && isempty(p.csrrowptr)

function _build_matrix_pattern!(pattern::SparseMatrixPattern, dof_1::DofManager, dof_2::DofManager)
  ND1, NN1 = size(dof_1)
  ND2, NN2 = size(dof_2)
  n_total_dofs_1 = NN1 * ND1
  n_total_dofs_2 = NN2 * ND2
  fspace_1, fspace_2 = function_space(dof_1), function_space(dof_2)

  # TODO not sure what to do for klasttouch and csrrowptr
  # so making it the maximum size so we don't hit index out of bounds
  # errors
  # Is this right though?
  _resize_pattern!(pattern, pattern.max_entries[1], max(n_total_dofs_1, n_total_dofs_2))

  (; Is, Js, unknown_dofs) = pattern
  ids_1 = reshape(1:n_total_dofs_1, ND1, NN1)
  ids_2 = reshape(1:n_total_dofs_2, ND2, NN2)
  n = 1
  for b in 1:num_blocks(fspace_1)
    for e in 1:num_elements(fspace_1, b)
      conn_1 = connectivity(fspace_1, e, b)
      conn_2 = connectivity(fspace_2, e, b)
      dof_conn_1 = @views reshape(ids_1[:, conn_1], ND1 * num_entities_per_element(fspace_1, b))
      dof_conn_2 = @views reshape(ids_2[:, conn_2], ND2 * num_entities_per_element(fspace_2, b))
      for j in axes(dof_conn_2, 1)
        for i in axes(dof_conn_1, 1)
          Is[n] = dof_conn_1[i]
          Js[n] = dof_conn_2[j]
          unknown_dofs[n] = n
          n += 1
        end
      end
    end
  end
  return nothing
end

function _resize_pattern!(pattern::SparseMatrixPattern, n_entries, n_dofs)
  resize!(pattern.Is, n_entries)
  resize!(pattern.Js, n_entries)
  resize!(pattern.unknown_dofs, n_entries)
  resize!(pattern.klasttouch, n_dofs)
  resize!(pattern.csrrowptr, n_dofs + 1)
  # TODO Not sure about below 2 sizes
  resize!(pattern.csrcolval, n_entries)
  resize!(pattern.csrnzval, n_entries)
  return nothing
end

function KA.get_backend(pattern::SparseMatrixPattern)
  return KA.get_backend(pattern.Is)
end

function block_view(storage::AbstractVector, pattern::AbstractMatrixPattern, b::Int)
  return _block_view(storage, pattern.block_start_indices, b)
end

# element level storage of block b, which runs up to the start of block b + 1
@inline function _block_view(storage::AbstractVector, block_start_indices, b::Int)
  @boundscheck 1 <= b <= length(block_start_indices) || _field_access_exception()
  start_index = block_start_indices[b]
  if b == length(block_start_indices)
    end_index = length(storage)
  else
    end_index = block_start_indices[b + 1] - 1
  end
  return view(storage, start_index:end_index)
end

num_entries(s::SparseMatrixPattern) = length(s.Is)
# a matrix free placeholder has no blocks
_is_empty_pattern(s::SparseMatrixPattern) = isempty(s.block_start_indices)

# NOTE this methods assumes that dof is up to date
# NOTE this method also only resizes unknown_dofs
# NOTE assumes that dirichlet_dofs comes in sorted and uniqued
# in the pattern object, that means that things
# like Is, Js, etc. need to be viewed into or sliced
function _update_dofs!(
  pattern::SparseMatrixPattern,
  dof_1, dirichlet_dofs_1, periodic_side_b_dofs_1,
  dof_2, dirichlet_dofs_2, periodic_side_b_dofs_2
)
  n_total_dofs_1 = length(dof_1) - length(dirichlet_dofs_1) - length(periodic_side_b_dofs_1)
  n_total_dofs_2 = length(dof_2) - length(dirichlet_dofs_2) - length(periodic_side_b_dofs_2)
  fspace_1, fspace_2 = function_space(dof_1), function_space(dof_2)
  @assert num_blocks(fspace_1) == num_blocks(fspace_2)

  # figure out total number of entries
  ND1, NN1 = size(dof_1)
  ND2, NN2 = size(dof_2)

  ids_1 = reshape(1:length(dof_1), ND1, NN1)
  ids_2 = reshape(1:length(dof_2), ND2, NN2)
  
  n_entries = 0
  for b in 1:num_blocks(fspace_1)
    # @assert num_elements(fspace_1) == num_elements(fspace_2)
    @assert block_entity_size(fspace_1, b)[2] == block_entity_size(fspace_2, b)[2]
    for e in 1:num_elements(fspace_1, b)
      conns_1 = connectivity(fspace_1, e, b)
      conns_2 = connectivity(fspace_2, e, b)
      dof_conns_1 = @views reshape(ids_1[:, conns_1], ND1 * num_entities_per_element(fspace_1, b))
      dof_conns_2 = @views reshape(ids_2[:, conns_2], ND2 * num_entities_per_element(fspace_2, b))
      for j in axes(dof_conns_2, 1)
        rj = dof_to_unknown_index(dof_2, dof_conns_2[j])
        for i in axes(dof_conns_1, 1)
          ri = dof_to_unknown_index(dof_1, dof_conns_1[i])
          if ri > 0 && rj > 0
            n_entries += 1
          end
        end
      end
    end
  end

  # TODO check this sizing
  _resize_pattern!(pattern, n_entries, max(n_total_dofs_1, n_total_dofs_2))

  # as a safety measure to check later
  fill!(pattern.Is, 0)
  fill!(pattern.Js, 0)
  fill!(pattern.unknown_dofs, 0)

  dof_num = 1
  n = 1
  for b in 1:num_blocks(fspace_1)
    for e in 1:num_elements(fspace_1, b)
      conns_1 = connectivity(fspace_1, e, b)
      conns_2 = connectivity(fspace_2, e, b)
      dof_conns_1 = @views reshape(ids_1[:, conns_1], ND1 * num_entities_per_element(fspace_1, b))
      dof_conns_2 = @views reshape(ids_2[:, conns_2], ND2 * num_entities_per_element(fspace_2, b))
      for j in axes(dof_conns_2, 1)
        rj = dof_to_unknown_index(dof_2, dof_conns_2[j])
        for i in axes(dof_conns_1, 1)
          ri = dof_to_unknown_index(dof_1, dof_conns_1[i])
          if ri > 0 && rj > 0
            pattern.Is[n] = ri
            pattern.Js[n] = rj
            pattern.unknown_dofs[n] = dof_num
            n += 1
          end
          dof_num += 1
        end
      end
    end
  end

  return nothing
end

# some helpers for different sparse types
abstract type AbstractSparseMatrixType end
struct COOMatrix <: AbstractSparseMatrixType
end
struct CSCMatrix <: AbstractSparseMatrixType
end
struct CSRMatrix <: AbstractSparseMatrixType
end

struct UnsupportedSparseMatrixType <: Exception
end

function _sym_to_sparse_matrix_type(sym::Symbol)
  if sym  == :coo
    return COOMatrix()
  elseif sym == :csc
    return CSCMatrix()
  elseif sym == :csr
    return CSRMatrix()
  else
    throw(UnsupportedSparseMatrixType("Unsupported sparse matrix type $sym. Only :coo, :csc, and :csr are supported."))
  end
end

# some low level sparse matrix type helpers
function _csc_matrix(pattern::SparseMatrixPattern, coo_storage, csc_storage)
  return @views SparseArrays.sparse!(
    pattern.Is, pattern.Js, coo_storage[pattern.unknown_dofs],
    length(pattern.klasttouch), length(pattern.klasttouch), +, pattern.klasttouch,
    pattern.csrrowptr, pattern.csrcolval, pattern.csrnzval,
    pattern.csccolptr, pattern.cscrowval, csc_storage
  )
end

# TODO eventually write kernels to do this without going to csc first
function _csr_matrix(pattern::SparseMatrixPattern, coo_storage, csc_storage)
  return SparseMatrixCSR(_csc_matrix(pattern, coo_storage, csc_storage))
end

# TODO could add SparseMatricsCOO.jl as a package to support this
function _sparse_matrix(::SparseMatrixPattern, ::COOMatrix, coo_storage, nzval)
  @assert false "Currently unsupported"
end

function _sparse_matrix(pattern::SparseMatrixPattern, ::CSCMatrix, coo_storage, nzval)
  return _csc_matrix(pattern, coo_storage, nzval)
end

function _sparse_matrix(pattern::SparseMatrixPattern, ::CSRMatrix, coo_storage, nzval)
  return _csr_matrix(pattern, coo_storage, nzval)
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Fixed CSC or CSR sparsity pattern with duplicate entries merged. This is what a
```SparseMatrixPattern``` becomes on a GPU. Nonzero ```i``` is the sum of the
element level entries ```sources[offsets[i]:offsets[i + 1] - 1]```, so new
values only require refilling ```nzval_mass``` or ```nzval_stiffness```.

Indices are ```Int32``` since that is what the GPU sparse libraries use.
"""
struct CompressedMatrixPattern{
  I <: AbstractArray{Int32, 1},
  R <: AbstractArray{Float64, 1}
} <: AbstractMatrixPattern
  ptr::I
  inds::I
  offsets::I
  sources::I
  block_start_indices::Vector{Int}
  max_entries::Vector{Int}
  # allocated on first use
  nzval_mass::R
  nzval_stiffness::R
end

"""
$(TYPEDSIGNATURES)
Merge the duplicate entries of ```pattern``` for a square matrix with
```n_dofs``` rows, by column for ```CSCMatrix``` and by row otherwise.
"""
function CompressedMatrixPattern(
  pattern::SparseMatrixPattern, n_dofs::Int, type::AbstractSparseMatrixType
)
  outer, inner = type isa CSCMatrix ? (pattern.Js, pattern.Is) : (pattern.Is, pattern.Js)

  # stable, so this orders by the outer index and then the inner one
  perm = _counting_sortperm(outer, _counting_sortperm(inner, eachindex(inner), n_dofs), n_dofs)

  n_entries = length(perm)
  ptr = zeros(Int32, n_dofs + 1)
  inds = Vector{Int32}(undef, n_entries)
  offsets = Vector{Int32}(undef, n_entries + 1)
  sources = Vector{Int32}(undef, n_entries)
  nz, last_outer, last_inner = 0, 0, 0
  for (k, p) in enumerate(perm)
    o, i = outer[p], inner[p]
    if o != last_outer || i != last_inner
      nz += 1
      inds[nz] = i
      offsets[nz] = k
      ptr[o + 1] += 1
      last_outer, last_inner = o, i
    end
    sources[k] = pattern.unknown_dofs[p]
  end
  resize!(inds, nz)
  resize!(offsets, nz + 1)
  offsets[end] = n_entries + 1
  ptr[1] = 1
  cumsum!(ptr, ptr)

  return CompressedMatrixPattern(
    ptr, inds, offsets, sources,
    pattern.block_start_indices, pattern.max_entries,
    zeros(0), zeros(0)
  )
end

# stably reorder perm by keys, which are in 1:n_keys
function _counting_sortperm(keys, perm, n_keys)
  next = zeros(Int, n_keys + 1)
  for key in keys
    next[key + 1] += 1
  end
  next[1] = 1
  cumsum!(next, next)
  sorted = Vector{Int32}(undef, length(perm))
  for p in perm
    key = keys[p]
    sorted[next[key]] = p
    next[key] += 1
  end
  return sorted
end

KA.get_backend(pattern::CompressedMatrixPattern) = KA.get_backend(pattern.ptr)
_is_empty_pattern(::CompressedMatrixPattern) = false
num_entries(pattern::CompressedMatrixPattern) = length(pattern.sources)

_mass_values(pattern::SparseMatrixPattern) = pattern.cscnzval_mass
_mass_values(pattern::CompressedMatrixPattern) = pattern.nzval_mass
_stiffness_values(pattern::SparseMatrixPattern) = pattern.cscnzval_stiffness
_stiffness_values(pattern::CompressedMatrixPattern) = pattern.nzval_stiffness

function _update_dofs!(::CompressedMatrixPattern, args...)
  error("Boundary conditions must be set before moving the assembler to a GPU.")
end

function _refill_values!(nzval, pattern::CompressedMatrixPattern, coo_storage)
  (; inds, offsets, sources) = pattern
  if length(nzval) != length(inds)
    resize!(nzval, length(inds))
  end
  fec_foreach(nzval) do i
    @inbounds begin
      val = zero(eltype(nzval))
      for k in offsets[i]:offsets[i + 1] - one(Int32)
        val += coo_storage[sources[k]]
      end
      nzval[i] = val
    end
  end
  return nothing
end

function _sparse_matrix(
  pattern::CompressedMatrixPattern, type::AbstractSparseMatrixType, coo_storage, nzval
)
  _refill_values!(nzval, pattern, coo_storage)
  return _compressed_matrix(KA.get_backend(pattern), type, pattern, nzval)
end

function _compressed_matrix(backend::KA.Backend, ::CSCMatrix, pattern, nzval)
  n = length(pattern.ptr) - 1
  return _csc_matrix_constructor(backend)(pattern.ptr, pattern.inds, nzval, (n, n))
end

function _compressed_matrix(backend::KA.Backend, ::CSRMatrix, pattern, nzval)
  n = length(pattern.ptr) - 1
  return _csr_matrix_constructor(backend)(pattern.ptr, pattern.inds, nzval, (n, n))
end

function _compressed_matrix(backend::KA.Backend, ::COOMatrix, pattern, nzval)
  csr = _compressed_matrix(backend, CSRMatrix(), pattern, nzval)
  return _coo_matrix_constructor(backend)(csr)
end

function _coo_matrix_constructor(backend::KA.Backend)
  @assert false "Need to implement for $backend"
end

function _csc_matrix_constructor(backend::KA.Backend)
  @assert false "Need to implement for $backend"
end

function _csr_matrix_constructor(backend::KA.Backend)
  @assert false "Need to implement for $backend"
end

# for an assembler brought back from a GPU
_csc_matrix_constructor(::KA.CPU) =
  (ptr, inds, nzval, dims) -> SparseMatrixCSC(dims..., ptr, inds, nzval)
_csr_matrix_constructor(::KA.CPU) =
  (ptr, inds, nzval, dims) -> SparseMatrixCSR{1}(dims..., ptr, inds, nzval)

struct SparseVectorPattern{
  I <: AbstractArray{Int, 1}
}
  Is::I
  permutation::I
  unknown_dofs::I
  block_start_indices::Vector{Int}
  max_entries::Vector{Int}
end

function SparseVectorPattern(dof::DofManager)
  _check_assembly_supported(function_space(dof))
  ND, NN = size(dof)
  n_total_dofs = NN * ND
  ids = reshape(1:n_total_dofs, ND, NN)

  fspace = function_space(dof)
  block_start_indices, n_entries = _setup_block_sizes(dof)

  # setup pre-allocated arrays based on number of entries
  Is = Vector{Int64}(undef, n_entries)
  unknown_dofs = Vector{Int64}(undef, n_entries)

  n = 1
  for b in 1:num_blocks(fspace)
    conn = connectivity(fspace, b)
    block_conn = reshape(ids[:, conn], ND * size(conn, 1), size(conn, 2))

    for e in axes(block_conn, 2)
      conn = @views block_conn[:, e]
      for temp in conn
        Is[n] = temp
        unknown_dofs[n] = n
        n += 1
      end
    end
  end

  permutation = sortperm(Is)

  return SparseVectorPattern(
    Is, permutation, unknown_dofs,
    block_start_indices, [n_entries]
  )
end

function SparseArrays.sparsevec(pattern::SparseVectorPattern, storage)
  return @views sparsevec(pattern.Is, storage[pattern.unknown_dofs])
end

num_entries(pattern::SparseVectorPattern) = length(pattern.Is)

function block_view(storage::AbstractVector, pattern::SparseVectorPattern, b::Int)
  return _block_view(storage, pattern.block_start_indices, b)
end

function _update_dofs!(pattern::SparseVectorPattern, dof, dirichlet_dofs, periodic_side_b_dofs)
  n_total_dofs = length(dof) - length(dirichlet_dofs) - length(periodic_side_b_dofs)
  fspace = function_space(dof)

  # figure out total number of entries
  ND, NN = size(dof)
  ids = reshape(1:length(dof), ND, NN)
  n_entries = 0
  for b in 1:num_blocks(fspace)
    for e in 1:num_elements(fspace, b)
      conns = connectivity(fspace, e, b)
      dof_conns = @views reshape(ids[:, conns], ND * num_entities_per_element(fspace, b))
      for i in axes(dof_conns, 1)
        ri = dof_to_unknown_index(dof, dof_conns[i])
        if ri > 0
          n_entries += 1
        end
      end
    end
  end

  # finish me
  resize!(pattern.Is, n_entries)
  resize!(pattern.unknown_dofs, n_entries)

  fill!(pattern.Is, 0)
  fill!(pattern.unknown_dofs, 0)

  dof_num = 1
  n = 1
  for b in 1:num_blocks(fspace)
    for e in 1:num_elements(fspace, b)
      conns = connectivity(fspace, e, b)
      conn = @views reshape(ids[:, conns], ND * num_entities_per_element(fspace, b))
      for temp in conn
        ri = dof_to_unknown_index(dof, temp)
        if ri > 0
          pattern.Is[n] = ri
          pattern.unknown_dofs[n] = dof_num
          n += 1
        end
        dof_num += 1
      end
    end
  end

  permutation = sortperm(pattern.Is)
  resize!(pattern.permutation, length(permutation))
  pattern.permutation .= permutation
  return nothing
end
