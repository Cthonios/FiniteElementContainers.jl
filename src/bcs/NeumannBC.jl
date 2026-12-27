"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
User facing API to define a ```NeumannBC````.

```∫ v ⋅ func(x, t) dA``` is added to the residual. For an `HdivField` this is
```∫ (v ⋅ n) func(x, t) dA``` with the outward normal `n`, e.g. the pressure on the
boundary in Darcy flow. For an `HcurlField` it is ```∫ (v ⋅ t) func(x, t) dA``` with the
counterclockwise tangent `t` of the element. `func` returns an `SVector` with one entry per field.
"""
struct NeumannBC{F} <: AbstractBC{F}
  func::F
  sset_name::String
  var_name::String

  """
  $(TYPEDEF)
  $(TYPEDSIGNATURES)
  $(TYPEDFIELDS)
  """
  function NeumannBC(var_name::String, func, sset_name::String)
    new{typeof(func)}(func, sset_name, var_name)
  end
end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
Internal implementation of Neumann BCs
"""
struct NeumannBCContainer{
  IT <: Integer,
  IV <: AbstractVector{IT},
  RM <: AbstractMatrix{<:SVector}
} <: AbstractWeaklyEnforcedBCContainer{IT, IV, RM}
  element_conns::Connectivity{IT, IV}
  elements::IV
  sides::IV
  vals::RM

  function NeumannBCContainer(element_conns::Connectivity{IT, IV}, elements::IV, sides::IV, vals::RM) where {IT, IV, RM}
    new{IT, IV, RM}(element_conns, elements, sides, vals)
  end

  function NeumannBCContainer{IT, IV, RM}() where {IT, IV, RM}
    new{IT, IV, RM}(Connectivity{IT, IV}(), IV(undef, 0), IV(undef, 0), RM(undef, 0, 0))
  end
end

_eltype(::Vector{NeumannBCContainer{IT, IV, RM}}) where {IT, IV, RM} = IT
_indices_type(::Vector{NeumannBCContainer{IT, IV, RM}}) where {IT, IV, RM} = IV
_vals_type(::Vector{NeumannBCContainer{IT, IV, RM}}) where {IT, IV, RM} = RM

function _update_bc_values!(vals, func, ref_fe, conns, sides, X, t)
  fec_foraxes(vals, 2) do e
    conn = connectivity(ref_fe, conns, e, 1)
    X_el = _element_level_fields(X, ref_fe, conn)
  
    for q in 1:num_surface_quadrature_points(ref_fe)
      side = sides[e]
      interps = MappedH1OrL2SurfaceInterpolants(ref_fe, X_el, q, side)
      vals[q, e] = func(interps.X_q, t)
    end
  end
end

function _update_bc_values!(::FunctionSpace, b, cache::NeumannBCContainer, func, ref_fe, X, t)
  return _update_bc_values!(cache.vals, func, ref_fe, cache.element_conns.data, cache.sides, X, t)
end

function _update_bc_values!(fspace::FunctionSpace{B, FT}, b, cache::NeumannBCContainer, func, ref_fe, X, t) where {B, FT <: HcurlOrHdivField}
  _, nodes, _ = _element_connectivities(fspace, b)
  (; elements, sides, vals) = cache
  fec_foraxes(vals, 2) do e
    X_el = _element_coordinates_matrix(X, _element_nodes(ref_fe, nodes, nothing, elements[e]))
    for q in 1:num_surface_quadrature_points(ref_fe)
      interps = _side_interpolants(ref_fe, X_el, q, sides[e])
      vals[q, e] = func(interps.X_q, t)
    end
  end
end

struct NeumannBCFunction{F} <: AbstractBCFunction{F}
  func::F
end

function (f::NeumannBCFunction)(x, t)
  return f.func(x, t)
end

struct NeumannBCs{
  BCFuncs,
  IT      <: Integer,
  IV      <: AbstractVector{IT},
  RM      <: AbstractMatrix{<:SVector},
} <: AbstractBCs{BCFuncs}
  bc_caches::Vector{NeumannBCContainer{IT, IV, RM}}
  bc_funcs::BCFuncs
  block_ids::Vector{IT}
  block_names::Vector{String}

  function NeumannBCs(mesh, dof::DofManager, neumann_bcs)
    temp = NeumannBCs{Function}(mesh, dof, neumann_bcs)
    funcs = map(x -> NeumannBCFunction(x.func), neumann_bcs)
    return NeumannBCs(
      temp.bc_caches,
      funcs,
      temp.block_ids,
      temp.block_names
    )
  end

  function NeumannBCs{F}(mesh, dof::DofManager, neumann_bcs) where F
    ND = size(dof, 1)
    bc_caches = NeumannBCContainer{Int, Vector{Int}, Matrix{SVector{ND, Float64}}}[]
    if length(neumann_bcs) == 0
      return NeumannBCs(bc_caches, NeumannBCFunction{F}[], Int[], String[])
    end
    _field_type(function_space(dof)) == L2Field && _check_nodal_dofs(function_space(dof), "Neumann BCs are")

    bc_funcs = map(bc -> NeumannBCFunction{F}(bc.func), neumann_bcs)
    block_ids = Int[]
    block_names = String[]
    for bc in neumann_bcs
      block_id, block_name, conns, elements, sides, vals = _setup_sideset(mesh, dof, bc)
      push!(bc_caches, NeumannBCContainer(conns, elements, sides, vals))
      push!(block_ids, block_id)
      push!(block_names, block_name)
    end
    return NeumannBCs(bc_caches, bc_funcs, block_ids, block_names)
  end

  function NeumannBCs(bc_caches, bc_funcs, block_ids, block_names)
    new{typeof(bc_funcs), eltype(block_ids), _indices_type(bc_caches), _vals_type(bc_caches)}(
      bc_caches, bc_funcs, block_ids, block_names
    )
  end

  # juliac-safe path for expression functions
  function NeumannBCs(mesh, dof::DofManager, bcs::Vector{NeumannBC{F}}) where F <: Expressions.VectorExpressionFunction
    return NeumannBCs{F}(mesh, dof, bcs)
  end
end

function update_bc_values!(bcs::NeumannBCs, assembler, X, t)
  fspace = function_space(assembler.dof)
  _foreach_weakly_enforced_bc(bcs, fspace) do ref_fe, b, cache, func
    _update_bc_values!(fspace, b, cache, func, ref_fe, X, t)
  end
  return nothing
end
