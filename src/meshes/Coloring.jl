"""
$(TYPEDEF)
How the assemblers keep elements that share a dof from adding to it at the same time.
They run one kernel per block for each `c in 1:num_colors(coloring)`, on the elements
`get_elements_by_color(coloring, block, c)`.
"""
abstract type AbstractColoring end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
All elements have the same color and add to shared dofs atomically. The order of the
additions varies, so results can differ by round-off from run to run.
"""
struct NoColoring <: AbstractColoring
  num_elements::Vector{Int}
end

NoColoring(conns::Connectivity) = NoColoring([num_elements(conns, b) for b in 1:num_blocks(conns)])

get_elements_by_color(coloring::NoColoring, block::Integer, ::Integer) = 1:coloring.num_elements[block]
num_colors(::NoColoring) = 1

struct BlockColoring{IT <: Integer, IV <: AbstractVector{IT}}
  colors::IV
  color_offsets::Vector{IT}
  color_elems::IV
end

num_colors(bc::BlockColoring) = length(bc.color_offsets) - 1

# currently not GPU safe
function get_elements_by_color(bc::BlockColoring, c::Integer)
  @boundscheck 1 <= c <= num_colors(bc) || throw(BoundsError(bc, c))
  return @view bc.color_elems[bc.color_offsets[c]:bc.color_offsets[c + 1] - 1]
end

# Turn a per-element color vector into the CSR layout (counting sort, stable so
# elements stay in increasing id order within a color, which helps memory
# locality).
function _build_block_coloring(colors::Vector{IT}, ncolors::Int) where IT
  counts = zeros(IT, ncolors)
  for c in colors
    counts[c] += one(IT)
  end

  offsets = Vector{IT}(undef, ncolors + 1)
  offsets[1] = one(IT)
  for c in 1:ncolors
    offsets[c + 1] = offsets[c] + counts[c]
  end

  elems = Vector{IT}(undef, length(colors))
  next = copy(offsets)
  for e in eachindex(colors)
    c = colors[e]
    elems[next[c]] = IT(e)
    next[c] += one(IT)
  end

  return BlockColoring{IT, Vector{IT}}(colors, offsets, elems)
end

function _color_block!(dof_masks::Vector{M}, conn::AbstractMatrix{IT}) where {M <: Unsigned, IT}
  dofs_per_elem, n_elems = size(conn)
  colors = Vector{IT}(undef, n_elems)
  max_color = 0

  for e in 1:n_elems
    used = zero(M)
    @inbounds for i in 1:dofs_per_elem
      used |= dof_masks[conn[i, e]]
    end

    # lowest unset bit; ~used has a 1 where a color is free
    free = ~used
    if free == 0
      error("Coloring needs more than $(8 * sizeof(M)) colors, i.e. too many elements " *
            "share a dof. Use `coloring = NoColoring` for the function space.")
    end
    c = trailing_zeros(free) + 1
    bit = one(M) << (c - 1)

    @inbounds for i in 1:dofs_per_elem
      dof_masks[conn[i, e]] |= bit
    end

    colors[e] = c
    max_color = max(max_color, c)
  end

  return colors, max_color
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
Greedy coloring in which elements of the same color share no dofs. The number of colors
is at least the largest number of elements that share a dof, so spaces with dofs on
facets need far fewer than those with dofs on nodes.
"""
struct DofColoring{IT <: Integer, IV <: AbstractVector{IT}} <: AbstractColoring
  blocks::Vector{BlockColoring{IT, IV}}
  num_colors::Int
  shared::Bool
end

"""
$(TYPEDSIGNATURES)
`conns` are the dofs of each element. Without `share_across_blocks` elements of
different blocks can have the same color and share dofs.
"""
function DofColoring(conns::Connectivity{IT}; share_across_blocks::Bool = true) where IT
  dof_masks = zeros(UInt128, maximum(conns.data; init = zero(IT)))

  blocks = BlockColoring{IT, Vector{IT}}[]
  total_colors = 0

  for b in 1:num_blocks(conns)
    if !share_across_blocks
      fill!(dof_masks, zero(UInt128))
    end
    colors, nc = _color_block!(dof_masks, connectivity(conns, b))
    push!(blocks, _build_block_coloring(colors, nc))
    total_colors = max(total_colors, nc)
  end

  # Pad offsets so every block has the same number of colors; this lets
  # callers loop `for c in 1:num_colors(mc)` over every block without checks.
  for n in eachindex(blocks)
    bc = blocks[n]
    nc = num_colors(bc)
    if nc < total_colors
      offsets = vcat(
        bc.color_offsets,
        fill(bc.color_offsets[end], total_colors - nc)
      )
      blocks[n] = BlockColoring{IT, Vector{IT}}(bc.colors, offsets, bc.color_elems)
    end
  end

  return DofColoring{IT, Vector{IT}}(
    blocks, total_colors, share_across_blocks
  )
end

# currently not GPU safe
function color_sizes(mc::DofColoring)
  sizes = zeros(Int, mc.num_colors)
  for bc in values(mc.blocks)
    for c in 1:num_colors(bc)
      sizes[c] += bc.color_offsets[c + 1] - bc.color_offsets[c]
    end
  end
  return sizes
end

function get_element_block_colors(coloring::DofColoring, block::Integer)
    return coloring.blocks[block].colors
end

function get_elements_by_color(coloring::DofColoring, block::Integer, c::Integer)
    return get_elements_by_color(coloring.blocks[block], c)
end

function num_colors(coloring::DofColoring)
  return coloring.num_colors
end

function validate_coloring(conns::Connectivity, mc::DofColoring; verbose::Bool = false)
  # last color, and block unless colors are shared, that used each dof
  last_used = fill((0, 0), maximum(conns.data; init = 0))
  for c in 1:num_colors(mc), b in 1:num_blocks(conns)
    conn = connectivity(conns, b)
    id = (c, mc.shared ? 0 : b)
    for e in get_elements_by_color(mc, b, c), i in axes(conn, 1)
      n = conn[i, e]
      if last_used[n] == id
        verbose && @warn "Coloring conflict" color=c block=b element=e dof=n
        return false
      end
      last_used[n] = id
    end
  end
  return true
end
