"""
$(TYPEDEF)
$(TYPEDFIELDS)
User facing API to define a `PeriodicBC`.

    PeriodicBC(var_name, direction, func, side_a_sset, side_b_sset)

Enforces `u_b = u_a + func(x, t)`. `direction` is the coordinate (`"x"`, `"y"` or `"z"`)
used to match the nodes of the two sides, i.e. it runs along the sides: use `"x"` to tie
a bottom side to a top side.

`func` returns an `SVector` for an `HdivField`.
"""
struct PeriodicBC{F} <: AbstractBC{F}
    direction::String
    func::F
    side_a_sset::String
    side_b_sset::String
    var_name::String

    function PeriodicBC(
        var_name::String, direction::String, 
        func,
        side_a_sset::String, side_b_sset::String,
    )
        return new{typeof(func)}(direction, func, side_a_sset, side_b_sset, var_name)
    end
end

struct PeriodicBCContainer{
    IV <: AbstractVector{<:Integer},
    RV <: AbstractVector{<:Number}
} <: AbstractBCContainer{IV, RV}
    side_a_dofs::IV
    side_a_nodes::IV
    side_b_dofs::IV
    side_b_nodes::IV
    vals::RV

    # TODO add sanity check that tolerance isn't stupid based
    # on mesh sizes
    # TODO also move SVector stuff into barrier func
    function PeriodicBCContainer(
        mesh, dof::DofManager, pbc::PeriodicBC;
        tolerance=1.e-6
    )
        # get direction
        if pbc.direction == "x"
            dir_id = 1
        elseif pbc.direction == "y"
            dir_id = 2
        elseif pbc.direction == "z"
            @assert size(mesh.nodal_coords, 1) == 3
            dir_id = 3
        end

        if _field_type(function_space(dof)) == H1Field || _field_type(function_space(dof)) == L2Field

            _check_nodal_dofs(function_space(dof), "Periodic BCs are")

            # set up some book keeping
            side_a_bk = BCBookKeeping(mesh, dof, pbc.var_name, sideset_name = pbc.side_a_sset)
            side_b_bk = BCBookKeeping(mesh, dof, pbc.var_name, sideset_name = pbc.side_b_sset)

            # sort the side a sets
            dof_perm = _unique_sort_perm(side_a_bk.dofs)
            side_a_dofs = side_a_bk.dofs[dof_perm]
            side_a_nodes = side_a_bk.nodes[dof_perm]
            resize!(side_a_bk.dofs, length(side_a_dofs))
            resize!(side_a_bk.nodes, length(side_a_nodes))
            copyto!(side_a_bk.dofs, side_a_dofs)
            copyto!(side_a_bk.nodes, side_a_nodes)

            # now find the nodes in side b associated to those in side a
            coords = mesh.nodal_coords
            coords_to_side_a = Dict{Int, Int}()
            coords_to_side_b = Dict{Int, Int}()
            
            for node in side_a_nodes
                temp = round(Int, coords[dir_id, node] / tolerance)
                # temp = _transverse_key(coords, node, dir_id, tolerance)
                coords_to_side_a[temp] = node
            end

            for node in side_b_bk.nodes
                temp = round(Int, coords[dir_id, node] / tolerance)
                # temp = _transverse_key(coords, node, dir_id, tolerance)
                coords_to_side_b[temp] = node
            end

            @assert length(coords_to_side_a) == length(coords_to_side_b) "Side a and side b have different numbers of nodes"

            side_b_nodes = Int[]
            for node in side_a_nodes
                temp_coord = round(Int, coords[dir_id, node] / tolerance)
                side_b_node = coords_to_side_b[temp_coord]
                push!(side_b_nodes, side_b_node)
            end

            dofs_all = reshape(1:length(dof), size(dof))
            dof_id = _dof_index_from_var_name(dof, pbc.var_name)
            side_b_dofs = Int[]
            for node in side_b_nodes
                push!(side_b_dofs, dofs_all[dof_id, node])
            end
            
            vals = zeros(length(side_a_dofs))

            return PeriodicBCContainer(
                side_a_dofs, side_a_nodes,
                side_b_dofs, side_b_nodes,
                vals
            )
        elseif _field_type(function_space(dof)) == HdivField
            return _hdiv_periodic_container(mesh, dof, pbc, dir_id, tolerance)
        elseif _field_type(function_space(dof)) == HcurlField
            throw(ArgumentError("Periodic BCs are not yet supported for Hcurl fields"))
        else
            @assert false "Unsupported space type."
        end
    end

    function PeriodicBCContainer{IV, RV}() where {IV, RV}
        new{IV, RV}(Int[], Int[], Int[], Int[], Float64[])
    end

    function PeriodicBCContainer(
        side_a_dofs::IV, side_a_nodes::IV,
        side_b_dofs::IV, side_b_nodes::IV, vals::RV
    ) where {IV, RV}
        new{IV, RV}(side_a_dofs, side_a_nodes, side_b_dofs, side_b_nodes, vals)
    end
end

# two nodes for each dof, the ends of its edge
# separate function, since closures box captured variables that are reassigned anywhere in a function, which breaks --trim
function _hdiv_periodic_container(mesh, dof, pbc, dir_id, tolerance)
    fspace = function_space(dof)
    coords = mesh.nodal_coords
    # one coordinate does not identify a face
    size(coords, 1) == 2 || throw(ArgumentError("Periodic BCs on Hdiv fields are only supported in 2D"))
    facets_a, nodes_a = _facets_and_nodes(mesh, fspace; sset_name = pbc.side_a_sset)
    facets_b, nodes_b = _facets_and_nodes(mesh, fspace; sset_name = pbc.side_b_sset)
    key(nodes, i) = round(Int, (coords[dir_id, nodes[2 * i - 1]] + coords[dir_id, nodes[2 * i]]) / 2 / tolerance)
    b_ids = Dict(key(nodes_b, i) => i for i in eachindex(facets_b))
    if length(facets_a) != length(b_ids) || any(i -> !haskey(b_ids, key(nodes_a, i)), eachindex(facets_a))
        throw(ArgumentError("The sides of $(pbc.side_a_sset) and $(pbc.side_b_sset) do not match"))
    end
    perm = [b_ids[key(nodes_a, i)] for i in eachindex(facets_a)]
    matched_facets_b, matched_nodes_b = facets_b[perm], vec(reshape(nodes_b, 2, :)[:, perm])

    # the dofs are set equal, so they need the same positive direction
    tangent(nodes, i) = _node_coordinates(coords, nodes[2 * i]) - _node_coordinates(coords, nodes[2 * i - 1])
    if any(i -> dot(tangent(nodes_a, i), tangent(matched_nodes_b, i)) < 0, eachindex(facets_a))
        throw(ArgumentError(
            "Periodic BCs on Hdiv fields require that the node ids increase in the same " *
            "direction along $(pbc.side_a_sset) and $(pbc.side_b_sset) on each pair of sides"
        ))
    end

    all_dofs = LinearIndices(size(dof))
    dof_id = _dof_index_from_var_name(dof, pbc.var_name)
    return PeriodicBCContainer(
        all_dofs[dof_id, facets_a], nodes_a, all_dofs[dof_id, matched_facets_b], matched_nodes_b,
        zeros(length(facets_a))
    )
end

function _update_bc_values!(bc::PeriodicBCContainer, func, X, t)
    if length(bc.side_b_nodes) != length(bc.side_b_dofs)
        return _update_facet_values!(bc.vals, bc.side_b_nodes, x -> func(x, t), X)
    end
    fec_foreach(bc.vals) do n
        node = bc.side_b_nodes[n]
        ND = num_fields(X)
        if ND == 1
            X_temp = SVector{ND, eltype(X)}(X[1, node])
        elseif ND == 2
            X_temp = SVector{ND, eltype(X)}(X[1, node], X[2, node])
        elseif ND == 3
            X_temp = SVector{ND, eltype(X)}(X[1, node], X[2, node], X[3, node])
        end
        bc.vals[n] = func(X_temp, t)
    end
    return nothing
end

struct PeriodicBCFunction{F} <: AbstractBCFunction{F}
    func::F

    function PeriodicBCFunction(func::F) where F <: Function
        new{F}(func)
    end

    function PeriodicBCFunction{F}(func::F) where F <: Function
        new{F}(func)
    end
end

function (func::PeriodicBCFunction)(X, t)
    return func.func(X, t)
end

struct PeriodicBCs{
    BCFuncs,
    IV      <: AbstractVector{<:Integer},
    RV      <: AbstractVector{<:Number}
} <: AbstractBCs{BCFuncs}
    bc_caches::Vector{PeriodicBCContainer{IV, RV}}
    bc_funcs::BCFuncs

    function PeriodicBCs(mesh, dof, periodic_bcs)
        if length(periodic_bcs) == 0
            bc_cache = PeriodicBCContainer{Vector{Int}, Vector{Float64}}[]
            bc_funcs = PeriodicBCFunction[]
            return new{typeof(bc_funcs), Vector{Int}, Vector{Float64}}(
                bc_cache, bc_funcs
            )
        end

        periodic_bc_funcs = map(x -> PeriodicBCFunction(x.func), periodic_bcs)
        periodic_bcs = PeriodicBCContainer.((mesh,), (dof,), periodic_bcs)
        return PeriodicBCs(periodic_bcs, periodic_bc_funcs)
    end

    function PeriodicBCs{F}(mesh, dof, periodic_bcs) where F <: Function
        IV = Vector{Int}
        RV = Vector{Float64}
        if length(periodic_bcs) == 0
            bc_cache = PeriodicBCContainer{IV, RV}[]
            bc_funcs = PeriodicBCFunction{F}[]
            return new{typeof(bc_funcs), IV, RV}(
                bc_cache, bc_funcs
            )
        end

        bc_funcs = map(x -> PeriodicBCFunction(x.func), periodic_bcs)
        bc_caches = PeriodicBCContainer.((mesh,), (dof,), periodic_bcs)
        new{typeof(bc_funcs), IV, RV}(
            bc_caches, bc_funcs
        )
    end

    function PeriodicBCs(bc_caches::Vector{PeriodicBCContainer{IV, RV}}, bc_funcs::Funcs) where {IV, RV, Funcs}
        new{Funcs, IV, RV}(bc_caches, bc_funcs)
    end

    # juliac-safe path for expression functions
    function PeriodicBCs(mesh, dof, periodic_bcs::Vector{PeriodicBC{F}}) where F <: Expressions.ScalarExpressionFunction
        return PeriodicBCs{F}(mesh, dof, periodic_bcs)
    end
end

Base.length(bcs::PeriodicBCs) = length(bcs.bc_funcs)

function Base.show(io::IO, bcs::PeriodicBCs)
    show(io, "PeriodicBC:")
    show(io, bcs.bc_caches)
    show(io, "\n")
end

function periodic_dofs(bcs::PeriodicBCs)
    if length(bcs) > 0
        side_a_dofs = mapreduce(x -> x.side_a_dofs, vcat, bcs.bc_caches)
        side_b_dofs = mapreduce(x -> x.side_b_dofs, vcat, bcs.bc_caches)
        perm = _unique_sort_perm(side_b_dofs) # sort by side b, side a will seem unsorted
        side_a_dofs = side_a_dofs[perm]
        side_b_dofs = side_b_dofs[perm]
    else
        return Vector{Int}(undef, 0), Vector{Int}(undef, 0)
    end
    return side_a_dofs, side_b_dofs
end

function update_bc_values!(bcs::PeriodicBCs, X, t)
    for n in axes(bcs.bc_caches, 1)
        _update_bc_values!(bcs.bc_caches[n], bcs.bc_funcs[n], X, t)
    end
    return nothing
end

function update_field_periodic_bcs!(U, bcs::PeriodicBCs)
    U_k = _kernel_field(U)
    for n in axes(bcs.bc_caches, 1)
        cache = bcs.bc_caches[n]
        fec_foreach(cache.side_b_dofs) do I
            side_a_dof = cache.side_a_dofs[I]
            side_b_dof = cache.side_b_dofs[I]
            U_k[side_b_dof] = U_k[side_a_dof] + cache.vals[I]
        end
    end
end
