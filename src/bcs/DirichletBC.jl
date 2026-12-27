abstract type AbstractDirichletBC{F} <: AbstractBC{F} end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
User facing API to define a ```DirichletBC```.

`func(x, t)` is the value of the field. For an `HdivField` it is the component of
the field along the outward normal of the sides in `sideset_name`, and for an
`HcurlField` the component along their counterclockwise tangent, seen from the element.
"""
struct DirichletBC{F} <: AbstractDirichletBC{F}
  func::F
  block_name::EntityName
  nset_name::EntityName
  sset_name::EntityName
  var_name::String

  """
  $(TYPEDEF)
  $(TYPEDSIGNATURES)
  $(TYPEDFIELDS)
  """
  function DirichletBC(
    var_name::String, func::Function;
    block_name::EntityName = nothing,
    nodeset_name::EntityName = nothing,
    sideset_name::EntityName = nothing
  )
    if block_name === nothing && nodeset_name === nothing && sideset_name === nothing
      _entity_not_provided_error(
        "block_name, nodeset_name, or sideset_name required" *
        " as input arguments in DirichletBC"
      )
    end
    count = (block_name !== nothing) +
            (nodeset_name !== nothing) +
            (sideset_name !== nothing)
    if count != 1
      _unsure_entity_type_error("More than one entity type specificed in DirichletBC")
    end
    new{typeof(func)}(func, block_name, nodeset_name, sideset_name, var_name)
  end
end

"""
$(TYPEDEF)
$(TYPEDSIGNATURES)
$(TYPEDFIELDS)
Internal implementation of dirichlet BCs

On Hcurl and Hdiv fields there are two `nodes` for each dof in 2D, the ends of its edge, and
four in 3D, the corners of its face, where triangles repeat the last one. `signs` is `1` where the positive direction of the dof is counterclockwise around or out
of the element. Otherwise
there is one node for each dof and `signs` is empty.
"""
struct DirichletBCContainer{
  IV <: AbstractArray{<:Integer, 1},
  RV <: AbstractArray{<:Number, 1}
} <: AbstractBCContainer{IV, RV}
  dofs::IV
  nodes::IV
  signs::IV
  vals::RV
  vals_dot::RV
  vals_dot_dot::RV

  """
  $(TYPEDEF)
  $(TYPEDSIGNATURES)
  $(TYPEDFIELDS)
  """
  function DirichletBCContainer(mesh, dof::DofManager, dbc::DirichletBC)
    if _field_type(function_space(dof)) == H1Field || _field_type(function_space(dof)) == L2Field
      _check_nodal_dofs(function_space(dof), "Dirichlet BCs are")
      dof_index = _dof_index_from_var_name(dof, dbc.var_name)
      all_dofs = reshape(1:length(dof), size(dof))

      if dbc.block_name !== nothing
        nodes = _block_nodes(mesh, dbc.block_name)
      elseif dbc.nset_name !== nothing
        nodes = mesh.nodeset_nodes[dbc.nset_name]
      elseif dbc.sset_name !== nothing
        nodes = mesh.sideset_nodes[dbc.sset_name]
      end

      # gather dofs associated with nodes
      dofs = all_dofs[dof_index, nodes]

      # sort nodes and dofs for dirichlet bc
      dof_perm = _unique_sort_perm(dofs)
      dofs = dofs[dof_perm]
      nodes = nodes[dof_perm]

      vals = zeros(length(nodes))
      vals_dot = zeros(length(nodes))
      vals_dot_dot = zeros(length(nodes))
      return DirichletBCContainer(dofs, nodes, similar(dofs, 0), vals, vals_dot, vals_dot_dot)
    elseif _field_type(function_space(dof)) <: HcurlOrHdivField
      return _facet_dirichlet_container(mesh, dof, dbc)
    else
      @assert false "Unsupported space type."
    end
  end

  function DirichletBCContainer(dofs, nodes, signs, vals, vals_dot, vals_dot_dot)
    new{typeof(dofs), typeof(vals)}(dofs, nodes, signs, vals, vals_dot, vals_dot_dot)
  end

  function DirichletBCContainer{IV, RV}() where {IV, RV}
    new{IV, RV}(Int[], Int[], Int[], Float64[], Float64[], Float64[])
  end
end

function Base.show(io::IO, bc::DirichletBCContainer)
  println(io, "$(typeof(bc).name.name):")
  println(io, "  Number of active dofs     = $(length(bc.dofs))")
  println(io, "  Number of active nodes    = $(length(bc.nodes))")
end

# separate function, since closures box captured variables that are reassigned anywhere in a function, which breaks --trim
function _facet_dirichlet_container(mesh, dof, dbc)
  fspace = function_space(dof)
  dbc.sset_name === nothing && throw(ArgumentError("Dirichlet BCs on Hcurl and Hdiv fields require a sideset_name"))
  dof_index = _dof_index_from_var_name(dof, dbc.var_name)
  all_dofs = LinearIndices(size(dof))
  dofs, nodes, signs = Int[], Int[], Int[]
  _foreach_side(mesh, dbc.sset_name) do b, e, side
    facet, sign, side_nodes = _element_facet(fspace, b, e, side)
    push!(dofs, all_dofs[dof_index, facet])
    append!(nodes, side_nodes)
    push!(signs, sign)
  end
  sorted_dofs, sorted_nodes, sorted_signs = _sort_unique_dofs(dofs, nodes, signs)
  vals = zeros(length(sorted_dofs))
  return DirichletBCContainer(sorted_dofs, sorted_nodes, sorted_signs, vals, copy(vals), copy(vals))
end

function _sort_unique_dofs(dofs, nodes, signs)
  perm = _unique_sort_perm(dofs)
  # nodes per dof
  N = isempty(dofs) ? 1 : length(nodes) ÷ length(dofs)
  nodes = vec(reshape(nodes, N, :)[:, perm])
  return dofs[perm], nodes, isempty(signs) ? signs : signs[perm]
end

# this will break whatever is in vals and zero things out
function fuse_bcs(sort_and_unique::Bool, bc1::DirichletBCContainer, args...)
  dofs = bc1.dofs
  nodes = bc1.nodes
  signs = bc1.signs
  for bc2 in args
    append!(dofs, bc2.dofs)
    append!(nodes, bc2.nodes)
    append!(signs, bc2.signs)
  end

  if sort_and_unique
    dofs, nodes, signs = _sort_unique_dofs(dofs, nodes, signs)
  end

  vals = zeros(eltype(bc1.vals), length(dofs))
  vals_dot = zeros(eltype(bc1.vals_dot), length(dofs))
  vals_dot_dot = zeros(eltype(bc1.vals_dot_dot), length(dofs))
  return DirichletBCContainer(dofs, nodes, signs, vals, vals_dot, vals_dot_dot)
end

function _fuse_bcs(sort_and_unique::Bool, bc1::DirichletBCContainer, bc2::DirichletBCContainer)
  dofs = bc1.dofs
  nodes = bc1.nodes
  signs = bc1.signs
  append!(dofs, bc2.dofs)
  append!(nodes, bc2.nodes)
  append!(signs, bc2.signs)

  if sort_and_unique
    dofs, nodes, signs = _sort_unique_dofs(dofs, nodes, signs)
  end

  vals = zeros(eltype(bc1.vals), length(dofs))
  vals_dot = zeros(eltype(bc1.vals_dot), length(dofs))
  vals_dot_dot = zeros(eltype(bc1.vals_dot_dot), length(dofs))
  return DirichletBCContainer(dofs, nodes, signs, vals, vals_dot, vals_dot_dot)
end

struct DirichletBCFunction{F1, F2, F3} <: AbstractBCFunction{F1}
  func::F1
  func_dot::F2
  func_dot_dot::F3

  function DirichletBCFunction(func::F) where F <: Function
    func_dot = (x, t) -> ForwardDiff.derivative(z -> func(x, z), t)
    func_dot_dot = (x, t) -> ForwardDiff.derivative(z -> func_dot(x, z), t)
    new{F, typeof(func_dot), typeof(func_dot_dot)}(func, func_dot, func_dot_dot)
  end

  # Specialization for the flat, juliac-safe scalar expression: take time
  # derivatives symbolically via [`Expressions.differentiate`](@ref) instead
  # of ForwardDiff, so the resulting `DirichletBCFunction` is wholly isbits
  # (no captured closures) and stays `juliac --trim` compatible.  Convention
  # is that the last variable is time, so the derivative index is
  # `func.num_vars`.  This is what `DirichletBCs(mesh, dof, bcs)` (the
  # untyped, non-juliac container constructor) ends up calling when bcs
  # carry `ScalarExpressionFunction` funcs, giving callers symbolic
  # derivatives "for free" without needing to thread an `F` type parameter.
  function DirichletBCFunction(func::F) where F <: Expressions.ScalarExpressionFunction
    t_idx        = Int(func.num_vars)
    func_dot     = Expressions.differentiate(func, t_idx)
    func_dot_dot = Expressions.differentiate(func_dot, t_idx)
    # Derivative trees grow, so each component may land on a different
    # `FEC_EXPR_WIDTHS` rung; the three type parameters exist precisely so
    # they need not agree.  Padding them to a common width would make every
    # BC pay the second derivative's footprint on every evaluation.
    new{F, typeof(func_dot), typeof(func_dot_dot)}(func, func_dot, func_dot_dot)
  end

  function DirichletBCFunction{F1, F2, F3}(
    f::F1, f_dot::F2, f_dot_dot::F3
  ) where {
    F1 <: Function, 
    F2 <: Function, 
    F3 <: Function
  }
    new{F1, F2, F3}(f, f_dot, f_dot_dot)
  end
end

"""
$(TYPEDSIGNATURES)
"""
function _update_bc_values!(bc::DirichletBCContainer, func::DirichletBCFunction, X, t, bc_length::Int, offset::Int)
  backend = KA.get_backend(bc)

  # specialization for Hcurl and Hdiv spaces
  if !isempty(bc.signs)
    # _update_flux_bc_values!(bc, func, X, t, bc_length, offset)
    fec_foreach(1:bc_length, KA.get_backend(bc)) do n
      i = n + offset
      nodes, sign = bc.nodes, bc.signs[i]
      bc.vals[i] = sign * _integrate_facet((x, _) -> func.func(x, t), X, nodes, i)
      bc.vals_dot[i] = sign * _integrate_facet((x, _) -> func.func_dot(x, t), X, nodes, i)
      bc.vals_dot_dot[i] = sign * _integrate_facet((x, _) -> func.func_dot_dot(x, t), X, nodes, i)
    end
    return nothing
  end

  # H1 spaces
  fec_foreach(1:bc_length, backend) do n
    ND = num_fields(X)
    index = n + offset
    node = bc.nodes[index]
  
    # hacky for now, but it works
    # can't do X[:, node] on the GPU, this results in a dynamic
    # function call
    if ND == 1
      X_temp = SVector{ND, eltype(X)}(X[1, node])
    elseif ND == 2
      X_temp = SVector{ND, eltype(X)}(X[1, node], X[2, node])
    elseif ND == 3
      X_temp = SVector{ND, eltype(X)}(X[1, node], X[2, node], X[3, node])
    end

    bc.vals[index] = func.func(X_temp, t)
    bc.vals_dot[index] = func.func_dot(X_temp, t)
    bc.vals_dot_dot[index] = func.func_dot_dot(X_temp, t)
  end
end

# Derivatives of a Dirichlet condition in the function type `F` of the
# container, so that `DirichletBCFunction{F, F, F}` holds them: for
# `F = ScalarExpressionFunction{T, W}` the derivatives are flattened to the same
# width `W` (the trim-safe path); for an `F` without a fixed width, such as
# `ScalarExpressionFunction{T}`, the width is chosen for each derivative.
_differentiate_as(::Type{Expressions.ScalarExpressionFunction{T, W}}, f, var_idx) where {T, W} = Expressions.differentiate(f, var_idx, Val(W))
_differentiate_as(::Type, f, var_idx) = Expressions.differentiate(f, var_idx)

struct DirichletBCs{
  BCFuncs,
  IV      <: AbstractArray{<:Integer, 1},
  RV      <: AbstractArray{<:Number, 1},
} <: AbstractBCs{BCFuncs}
  bc_cache::DirichletBCContainer{IV, RV}
  bc_funcs::BCFuncs
  bc_lengths::Vector{Int}

  function DirichletBCs(mesh::AbstractMesh, dof, bcs_input)
    # base case return empty stuff
    if length(bcs_input) == 0
      bc_cache = DirichletBCContainer{Vector{Int}, Vector{Float64}}()
      bc_funcs = DirichletBCFunction[]
      return new{Vector{DirichletBCFunction}, Vector{Int}, Vector{Float64}}(
        bc_cache, bc_funcs, Int[]
      )
    end

    # wrap funcs in our DirichletBCFunction
    funcs = map(x -> DirichletBCFunction(x.func), bcs_input)

    # TODO can we make it cleaner so we don't need to fuse
    # and just query mesh for length info?
    caches = DirichletBCContainer.((mesh,), (dof,), bcs_input)

    # fusing bcs with a common function
    func_to_ids = Dict{DirichletBCFunction, Vector{Int}}()
    for (n, func) in enumerate(funcs)
      if haskey(func_to_ids, func)
        push!(func_to_ids[func], n)
      else
        func_to_ids[func] = [n]
      end
    end

    bc_cache = typeof(caches[1])[]
    bc_funcs = DirichletBCFunction[]
    for (func, ids) in pairs(func_to_ids)
      push!(bc_funcs, func)
      push!(bc_cache, fuse_bcs(true, caches[ids]...))
    end

    # get all lengths for indexing purposes later
    bc_lengths = map(x -> length(x.dofs), bc_cache)

    # now we'll fuse bcs one more time so we only have a single
    # container for all dirichlet bcs. We just use the indexes
    # for dispatching to individual kernels for the different functions
    # TODO the setup could be made more efficient
    # make sure not to sort and unique
    bc_cache = fuse_bcs(false, bc_cache...)

    # finally update dofs in dof based on bcs
    # temp_dofs = unique(sort(bc_cache.dofs))
    # update_dofs!(dof, temp_dofs)

    # return DirichletBCs(bc_cache, bc_funcs, bc_lengths)
    new{typeof(bc_funcs), typeof(bc_lengths), typeof(bc_cache.vals)}(
      bc_cache, bc_funcs, bc_lengths
    )
  end

  # juliac-safe path: derives `func_dot` and `func_dot_dot` symbolically via
  # [`Expressions.differentiate`](@ref) on the user's expression tree, so
  # dynamic Dirichlet BCs work under `juliac --trim` without requiring
  # ForwardDiff, Zygote, Symbolics, or user-supplied derivatives.
  #
  # F is expected to be `Expressions.ScalarExpressionFunction{T}`.  The
  # convention is that the last variable in the user's expression is time,
  # so the time-derivative index is `bc.func.num_vars` (e.g. 4 for the
  # standard `["x", "y", "z", "t"]` namespace).
  function DirichletBCs{F}(mesh::AbstractMesh, dof, bcs_input) where {F <: Function}
    bc_funcs = DirichletBCFunction{F, F, F}[]
    if length(bcs_input) == 0
      IV = Vector{Int}
      RV = Vector{Float64}
      bc_cache = DirichletBCContainer{IV, RV}()
      return new{typeof(bc_funcs), IV, RV}(bc_cache, bc_funcs)
    end

    for bc in bcs_input
      t_idx        = Int(bc.func.num_vars)        # convention: t is last
      func_dot     = _differentiate_as(F, bc.func, t_idx)
      func_dot_dot = _differentiate_as(F, func_dot, t_idx)
      push!(bc_funcs, DirichletBCFunction{F, F, F}(bc.func, func_dot, func_dot_dot))
    end

    bc_caches = DirichletBCContainer.((mesh,), (dof,), bcs_input)

    # fusing bcs with a common function
    func_to_ids = Dict{DirichletBCFunction, Vector{Int}}()
    for (n, func) in enumerate(bc_funcs)
      if haskey(func_to_ids, func)
        push!(func_to_ids[func], n)
      else
        func_to_ids[func] = [n]
      end
    end

    bc_cache = typeof(bc_caches[1])[]
    bc_funcs = DirichletBCFunction{F, F, F}[]
    for (func, ids) in pairs(func_to_ids)
      ids_typed = ids::Vector{Int}
      temp_cache = bc_caches[ids_typed[1]]
      for n in 2:length(ids_typed)
        temp_cache = _fuse_bcs(true, temp_cache, bc_caches[ids_typed[n]])
      end
      push!(bc_cache, temp_cache)
      push!(bc_funcs, func)
    end

    # get all lengths for indexing purposes later
    bc_lengths = map(x -> length(x.dofs), bc_cache)

    # now we'll fuse bcs one more time so we only have a single
    # container for all dirichlet bcs. We just use the indexes
    # for dispatching to individual kernels for the different functions
    # TODO the setup could be made more efficient
    # make sure not to sort and unique
    # bc_cache = _fuse_bcs_final(false, bc_cache)
    bc_cache_new = bc_cache[1]
    for n in 2:length(bc_cache)
      bc_cache_new = _fuse_bcs(false, bc_cache_new, bc_cache[n])
    end

    # finally update dofs in dof based on bcs
    # temp_dofs = unique(sort(bc_cache_new.dofs))
    # update_dofs!(dof, temp_dofs)

    new{typeof(bc_funcs), typeof(bc_lengths), typeof(bc_cache_new.vals)}(
      bc_cache_new, bc_funcs, bc_lengths
    )
  end

  function DirichletBCs{BCF, IV, RV}(bc_cache, bc_funcs, bc_lengths) where {BCF <: Vector, IV <: AbstractVector, RV <: AbstractVector}
    new{BCF, IV, RV}(bc_cache, bc_funcs, bc_lengths)
  end

  # juliac-safe path for expression functions
  function DirichletBCs(mesh::AbstractMesh, dof, bcs::Vector{DirichletBC{F}}) where F <: Expressions.ScalarExpressionFunction
    return DirichletBCs{F}(mesh, dof, bcs)
  end
end

Base.length(bcs::DirichletBCs) = length(bcs.bc_funcs)

# TODO improve this guy
function Base.show(io::IO, bcs::DirichletBCs)
  # for (n, (cache, func)) in enumerate(zip(bcs.bc_cache, bcs.bc_funcs))
  show(io, "DirichletBC:")
  show(io, bcs.bc_cache)
  show(io, bcs.bc_lengths)
  # show(io, func)
  show(io, "\n")
  # end
end

function dirichlet_dofs(bcs::DirichletBCs)
  return unique(sort(bcs.bc_cache.dofs))
end

"""
$(TYPEDSIGNATURES)
Sorted dofs of `dof` constrained by `dbcs`. For Hcurl and Hdiv fields these are the dofs of
the facets in the side sets of `dbcs`, other sets are not supported.
"""
function dirichlet_dofs(mesh::AbstractMesh, dof::DofManager, dbcs::AbstractVector{<:DirichletBC})
  if !(_field_type(function_space(dof)) <: HcurlOrHdivField)
    return dirichlet_dofs(DirichletBCs(mesh, dof, dbcs))
  end

  all_dofs = LinearIndices(size(dof))
  dofs = Int[]
  for dbc in dbcs
    dbc.sset_name === nothing && throw(ArgumentError(
      "Dirichlet BCs on Hcurl and Hdiv fields require a sideset_name"
    ))
    dof_index = _dof_index_from_var_name(dof, dbc.var_name)
    append!(dofs, all_dofs[dof_index, _sideset_facets(mesh, function_space(dof), dbc.sset_name)])
  end
  return sort!(unique!(dofs))
end

function update_bc_values!(bcs::DirichletBCs, X, t)
  offset = 0
  for n in axes(bcs.bc_funcs, 1)
    func = bcs.bc_funcs[n]
    bc_length = bcs.bc_lengths[n]
    _update_bc_values!(bcs.bc_cache, func, X, t, bc_length, offset)
    offset += bc_length
  end
  return nothing
end

function update_field_dirichlet_bcs!(U, bcs::DirichletBCs)
  U_k = _kernel_field(U)
  cache = bcs.bc_cache
  fec_foreach(cache.dofs) do I
    dof = cache.dofs[I]
    U_k[dof] = cache.vals[I]
  end
  return nothing
end

function update_field_dirichlet_bcs!(U, V, bcs::DirichletBCs)
  U_k, V_k = _kernel_field(U), _kernel_field(V)
  cache = bcs.bc_cache
  fec_foreach(cache.dofs) do I
    dof = cache.dofs[I]
    U_k[dof] = cache.vals[I]
    V_k[dof] = cache.vals_dot[I]
  end
  return nothing
end

function update_field_dirichlet_bcs!(U, V, A, bcs::DirichletBCs)
  U_k, V_k, A_k = _kernel_field(U), _kernel_field(V), _kernel_field(A)
  cache = bcs.bc_cache
  fec_foreach(cache.dofs) do I
    dof = cache.dofs[I]
    U_k[dof] = cache.vals[I]
    V_k[dof] = cache.vals_dot[I]
    A_k[dof] = cache.vals_dot_dot[I]
  end
  return nothing
end
