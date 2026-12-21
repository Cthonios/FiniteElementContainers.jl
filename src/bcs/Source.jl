# Body forces: volumetric force density b(x,t) integrated over element blocks.
#
# Contributes -∫ Nᵢ · b dΩ to the residual (external force, same sign
# convention as Neumann BCs).
#
# User-facing: Source{F} — specifies block, component, and function.
# Internal:    SourceContainer — pre-evaluated vals at volume QPs.
# Collection:  Sources — holds named containers + original funcs.

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
User-facing API to define a body force on an element block.
"""
struct Source{F} <: AbstractBC{F}
  func::F
  block_name::String
  var_name::String

  function Source(var_name::String, func, block_name::String)
    new{typeof(func)}(func, block_name, var_name)
  end
end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
Internal container for body forces — stores pre-evaluated values at
volume quadrature points for one block.
  TODO remove element_conns and ref_fes
  and have assemblers just ping the correct block
"""
struct SourceContainer{RM <: AbstractMatrix{<:SVector}}
  vals::RM                    # size (NQ_cell, nelem) of SVector{ND}
  is_constant::Bool           # skip re-evaluation after first call
  initialized::Base.RefValue{Bool}

  function SourceContainer(vals::RM, is_constant, initialized) where RM
    new{RM}(vals, is_constant, initialized)
  end
end

_vals_type(::Vector{SourceContainer{RM}}) where RM = RM

function _update_source_values!(vals, func, ref_fe, conns, coffset, X, t)
  fec_foraxes(vals, 2) do e
    conn = connectivity(ref_fe, conns, e, coffset)
    X_el = _element_level_fields_flat(X, ref_fe, conn)

    for q in 1:num_cell_quadrature_points(ref_fe)
      interps = _cell_interpolants(ref_fe, q)
      interps = map_interpolants(interps, X_el)
      vals[q, e] = func(interps.X_q, t)
    end
  end
end

struct SourceFunction{F} <: AbstractBCFunction{F}
  func::F
end

function (f::SourceFunction)(x, t)
  return f.func(x, t)
end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
Collection of body force containers, one per specified body force entry.
"""
struct Sources{
  SourceFuncs,
  RM           <: AbstractMatrix{<:SVector},
} <: AbstractBCs{SourceFuncs}
  source_block_ids::Vector{Int} # note this is the id order in FEC not the id in exodus
  source_block_names::Vector{String}
  source_caches::Vector{SourceContainer{RM}}
  source_funcs::SourceFuncs

  function Sources{SourceFuncs, RM}(
    source_block_ids, source_block_names, source_caches, source_funcs
  ) where {SourceFuncs, RM}
    new{SourceFuncs, RM}(source_block_ids, source_block_names, source_caches, source_funcs)
  end

  function Sources(mesh, dof::DofManager, sources::Vector{Source}, ::Type{RT} = Float64) where RT <: Number
    temp = Sources{Function}(mesh, dof, sources)
    # need to do below for typesafe funcs on GPU
    funcs = map(x -> SourceFunction(x.func), sources)
    return Sources{typeof(funcs), _vals_type(temp.source_caches)}(
      temp.source_block_ids,
      temp.source_block_names,
      temp.source_caches,
      funcs
    )
  end

  function Sources{F}(mesh, dof::DofManager, sources) where F
    ND = size(dof, 1)
    RM = Matrix{SVector{ND, Float64}}
    caches = SourceContainer{RM}[]
    funcs = SourceFunction{F}[]
    if length(sources) == 0
      return Sources{typeof(funcs), RM}(Int[], String[], SourceContainer{RM}[], funcs)
    end

    fspace = function_space(dof)
    _check_nodal_dofs(fspace, "Sources are")
    ND = length(dof.var)
    source_block_ids = Int[]
    source_block_names = String[]
    for source in sources
      block_name = source.block_name
      block_id = findfirst(x -> x == block_name, block_names(mesh))
      push!(source_block_ids, block_id)
      push!(source_block_names, block_name)
      NQ, NE = block_quadrature_size(fspace, block_id)
      # conns = Connectivity([conns_full])
      # if ND == 1
      #   vals = zeros(Float64, NQ, nelem)
      # else
      vals  = zeros(SVector{ND, Float64}, NQ, NE)
      # end

      # Detect constant: the is_constant flag is set by the caller (Carina)
      # via the Source struct. For now, default to false (re-evaluate every step).
      is_constant = false

      push!(caches, SourceContainer(vals, is_constant, Ref(false)))
      push!(funcs, SourceFunction{F}(source.func))
    end

    # return Sources(source_block_ids, source_block_names, caches, funcs)
    return Sources{typeof(funcs), RM}(
      source_block_ids, source_block_names, caches, funcs
    )
  end

  # juliac-safe path for expression functions
  function Sources(mesh, dof::DofManager, sources::Vector{Source{F}}) where F <: Expressions.VectorExpressionFunction
    return Sources{F}(mesh, dof, sources)
  end
end

function Base.show(io::IO, sources::Sources)
  type = typeof(sources).name.name
  for (n, (cache, func)) in enumerate(zip(sources.source_caches, sources.source_funcs))
    show(io, "$(type)_$n")
    # show(io, cache)
    show(io, func)
    show(io, "\n")
  end
end

function _foreach_source(f, sources::Sources, fspace)
  return _foreach_block_entry(
    f, fspace, sources.source_block_ids, sources.source_caches, sources.source_funcs
  )
end

function update_source_values!(sources::Sources, assembler, X, t)
  fspace = function_space(assembler)
  conns = fspace.elem_conns
  _foreach_source(sources, fspace) do ref_fe, b, cache, func
    if !(cache.is_constant && cache.initialized[])
      _update_source_values!(cache.vals, func, ref_fe, conns.data, block_offset(conns, b), X, t)
      cache.initialized[] = true
    end
  end
  return nothing
end
