"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
User facing API to define a ```RobinBC```.

```func(x, t, u)``` returns an ```SVector``` with one entry per field
and follows the same sign convention as ```NeumannBC```, i.e. the term
```∫ v ⋅ func(x, t, u) dA``` is added to the residual. For a Poisson problem
this enforces ```-∇u ⋅ n = func(x, t, u)```, so the classical condition
```∇u ⋅ n + α u = g``` is ```func(x, t, u) = α * u - g(x, t)```.

```func``` is differentiated with respect to ```u``` with ForwardDiff, so its
return type must not be hard coded to e.g. ```SVector{1, Float64}```.
"""
struct RobinBC{F} <: AbstractBC{F}
  func::F
  sset_name::String
  var_name::String

  """
  $(TYPEDEF)
  $(TYPEDSIGNATURES)
  $(TYPEDFIELDS)
  """
  function RobinBC(var_name::String, func, sset_name::String)
    new{typeof(func)}(func, sset_name, var_name)
  end
end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
Internal implementation of Robin BCs
"""
struct RobinBCContainer{
  IT  <: Integer,
  IV  <: AbstractVector{IT},
  RM  <: AbstractMatrix{<:SVector},
  dRM <: AbstractMatrix{<:SMatrix}
} <: AbstractWeaklyEnforcedBCContainer{IT, IV, RM}
  element_conns::Connectivity{IT, IV}
  elements::IV
  sides::IV
  vals::RM
  dvalsdu::dRM

  function RobinBCContainer(conns::Connectivity{IT, IV}, elems::IV, sides::IV, vals::RM, dvalsdu::dRM) where {IT, IV, RM, dRM}
    new{IT, IV, RM, dRM}(conns, elems, sides, vals, dvalsdu)
  end

  function RobinBCContainer{IT, IV, RM, dRM}() where {IT, IV, RM, dRM}
    new{IT, IV, RM, dRM}(Connectivity{IT, IV}(), IV(undef, 0), IV(undef, 0), RM(undef, 0, 0), dRM(undef, 0, 0))
  end
end

_dvals_type(::Vector{RobinBCContainer{IT, IV, RM, dRM}}) where {IT, IV, RM, dRM} = dRM
_vals_type(::Vector{RobinBCContainer{IT, IV, RM, dRM}}) where {IT, IV, RM, dRM} = RM

struct RobinBCFunction{F1, F2} <: AbstractBCFunction{F1}
  func::F1
  dfuncdu::F2
end

function RobinBCFunction(func)
  dfuncdu = (x, t, u) -> ForwardDiff.jacobian(z -> func(x, t, z), u)
  return RobinBCFunction(func, dfuncdu)
end

function _update_bc_values!(vals, dvalsdu, func, ref_fe, conns, sides, X, t, U)
  fec_foraxes(vals, 2) do e
    conn = connectivity(ref_fe, conns, e, 1)
    X_el = _element_level_fields(X, ref_fe, conn)
    u_el = _element_level_fields(U, ref_fe, conn)
  
    for q in 1:num_surface_quadrature_points(ref_fe)
      side = sides[e]
      interps = MappedH1OrL2SurfaceInterpolants(ref_fe, X_el, q, side)
      u_q = u_el * interps.N
      vals[q, e] = func.func(interps.X_q, t, u_q)
      dvalsdu[q, e] = func.dfuncdu(interps.X_q, t, u_q)
    end
  end
end

struct RobinBCs{
  BCFuncs,
  IT       <: Integer,
  IV       <: AbstractVector{IT},
  RM       <: AbstractMatrix{<:SVector},
  dRM      <: AbstractMatrix{<:SMatrix}  
} <: AbstractBCs{BCFuncs}
  bc_caches::Vector{RobinBCContainer{IT, IV, RM, dRM}}
  bc_funcs::BCFuncs
  block_ids::Vector{Int}
  block_names::Vector{String}
end

function RobinBCs(mesh, dof::DofManager, robin_bcs::Vector{RobinBC})
  isempty(robin_bcs) || _check_nodal_dofs(function_space(dof), "Robin BCs are")
  if length(robin_bcs) == 0
    ND = size(dof, 1)
    bc_caches = RobinBCContainer{Int, Vector{Int}, Matrix{SVector{ND, Float64}}, Matrix{SMatrix{ND, ND, Float64, ND * ND}}}[]
    return RobinBCs(bc_caches, RobinBCFunction[], Int[], String[])
  end

  new_bcs, new_funcs, block_ids, block_names = _setup_weakly_enforced_bc_container(mesh, dof, robin_bcs, RobinBCContainer)
  # TODO fix this up eventually
  new_bcs = convert(Vector{typeof(new_bcs[1])}, new_bcs)
  new_funcs = RobinBCFunction.(new_funcs)
  return RobinBCs(new_bcs, new_funcs, block_ids, block_names)
end

# juliac-safe path for expression functions. Robin BCs rely on ForwardDiff
# for dfunc/du so only an empty set is supported here.
function RobinBCs(mesh, dof::DofManager, robin_bcs::Vector{RobinBC{F}}) where F <: Expressions.VectorExpressionFunction
  if length(robin_bcs) > 0
    throw(ArgumentError("Robin BCs are not supported with expression functions"))
  end
  ND = size(dof, 1)
  bc_caches = RobinBCContainer{Int, Vector{Int}, Matrix{SVector{ND, Float64}}, Matrix{SMatrix{ND, ND, Float64, ND * ND}}}[]
  return RobinBCs(bc_caches, RobinBCFunction{F, F}[], Int[], String[])
end

update_bc_values!(::RobinBCs{Vector{RobinBCFunction{F, F}}}, assembler, X, t, U) where F <: Expressions.VectorExpressionFunction = nothing

function update_bc_values!(bcs::RobinBCs, assembler, X, t, U)
  _foreach_weakly_enforced_bc(bcs, function_space(assembler.dof)) do ref_fe, _, cache, func
    _update_bc_values!(cache.vals, cache.dvalsdu, func, ref_fe, cache.element_conns.data, cache.sides, X, t, U)
  end
  return nothing
end
