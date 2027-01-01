module PartitionedArraysExt

import FiniteElementContainers as FEC
using DocStringExtensions
using Exodus
using FiniteElementContainers
using Krylov
using LinearAlgebra
using PartitionedArrays
using SparseArrays: nonzeros

#######################################################################
# Mesh stuff
#######################################################################
"""
$(TYPEDSIGNATURES)
Runs ```decomp``` on the main rank and waits for all ranks.
"""
function distribute_mesh(file_name::String, n_ranks::Int, ranks)
	map_main(ranks) do rank
		# TODO add a check to see if we need to actually decomp
		@info "Running decomp on $file_name with $n_ranks processors"
		decomp(file_name, n_ranks)
	end
	PartitionedArrays.barrier(ranks)
	return nothing
end

function _local_mesh_file(file_name::String, num_ranks::Integer, rank::Integer)
	pad = Exodus.exodus_pad(Int32(num_ranks))
	return file_name * ".$num_ranks" * ".$(lpad(rank - 1, pad, '0'))"
end

struct PUnstructuredMesh{M, R}
	mesh::M
	mesh_file::String
	num_ranks::Int
	ranks::R
end

function FEC.UnstructuredMesh(file_name::String, num_ranks, rank::I) where I <: Integer
	mesh = UnstructuredMesh(_local_mesh_file(file_name, num_ranks, rank))
	_set_empty_block_types!(mesh, file_name)
	return mesh
end

# decomp drops the element type of the blocks without elements on a rank
function _set_empty_block_types!(mesh, file_name)
	any(isempty, values(mesh.element_conns)) || return nothing
	exo = ExodusDatabase(file_name, "r")
	try
		for (id, name) in mesh.element_block_names_map
			conn = mesh.element_conns[name]
			isempty(conn) || continue
			type, _, num_nodes, _... = Exodus.read_block_parameters(exo, id)
			mesh.element_types[name] = type
			mesh.element_conns[name] = similar(conn, Int(num_nodes), 0)
		end
	finally
		close(exo)
	end
	return nothing
end

function FEC.UnstructuredMesh(mesh_file::String, num_ranks::Int, ranks::AbstractArray{<:Integer, 1})
	distribute_mesh(mesh_file, num_ranks, ranks)
	mesh = map(ranks) do rank
		UnstructuredMesh(mesh_file, num_ranks, rank)
	end
	mesh = PUnstructuredMesh(mesh, mesh_file, num_ranks, ranks)
	_complete_set_nodes!(mesh)
	return mesh
end

# Add the local nodes that are only on sides or elements of other ranks, so that all
# ranks with a node agree on whether it is in a side set or block, as for node sets.
function _complete_set_nodes!(mesh::PUnstructuredMesh)
	# decomp writes all side sets and blocks on all ranks
	ids = map(m -> sort!(collect(keys(m.sideset_names))), mesh.mesh) |> PartitionedArrays.getany
	block_ids = map(m -> sort!(collect(keys(m.element_block_names_map))), mesh.mesh) |> PartitionedArrays.getany
	# all nodes are in the only block
	length(block_ids) == 1 && empty!(block_ids)
	isempty(ids) && isempty(block_ids) && return nothing

	node_gids, node_owners, n_nodes = _entity_ids(H1Field, mesh)
	node_partition = map(mesh.ranks, node_gids, node_owners) do rank, gids, owners
		LocalIndices(n_nodes, rank, gids, owners)
	end
	for id in ids
		nodes = map(m -> m.sideset_nodes[m.sideset_names[id]], mesh.mesh)
		map(nodes, _share_local_ids(node_partition, nodes)) do local_nodes, all_nodes
			append!(local_nodes, setdiff(all_nodes, local_nodes))
		end
	end
	for id in block_ids
		nodes = map(m -> unique(m.element_conns[m.element_block_names_map[id]]), mesh.mesh)
		map(mesh.mesh, nodes, _share_local_ids(node_partition, nodes)) do m, local_nodes, all_nodes
			m.ghost_block_nodes[m.element_block_names_map[id]] = setdiff(all_nodes, local_nodes)
		end
	end
	return nothing
end

function FEC.linear_mesh(mesh::PUnstructuredMesh)
	return PUnstructuredMesh(map(linear_mesh, mesh.mesh), mesh.mesh_file, mesh.num_ranks, mesh.ranks)
end

#######################################################################
# Meshes of the T8code extension
#######################################################################
"""
$(TYPEDSIGNATURES)
Distributed mesh read by Gmsh, which `refine` and `coarsen` keep distributed. t8code only
works with one rank per process.
"""
function FEC.UnstructuredMesh(
	type::T8codeMesh, file_name::String, num_ranks::Int, ranks::AbstractArray{<:Integer, 1};
	kwargs...
)
	comm = _mpi_comm(ranks)
	local_mesh = map(_ -> UnstructuredMesh(type, file_name; comm = comm, kwargs...), ranks)
	mesh = PUnstructuredMesh(local_mesh, file_name, num_ranks, ranks)
	_complete_set_nodes!(mesh)
	return mesh
end

_mpi_comm(ranks::MPIArray) = ranks.comm
function _mpi_comm(ranks)
	length(ranks) == 1 && return PartitionedArrays.MPI.COMM_SELF
	throw(ArgumentError("T8codeMesh cannot have several ranks in one process. Use distribute_with_mpi"))
end

"""
$(TYPEDSIGNATURES)
`elements` and `coarsen_elements` have the ids of the elements of each rank.
"""
function FEC.refine(
	mesh::PUnstructuredMesh, elements = map(m -> m.element_id_map, mesh.mesh);
	coarsen_elements = map(_ -> Int[], mesh.mesh)
)
	local_mesh = map(mesh.mesh, elements, coarsen_elements) do m, refined, coarsened
		refine(m, refined; coarsen_elements = coarsened)
	end
	new_mesh = PUnstructuredMesh(local_mesh, mesh.mesh_file, mesh.num_ranks, mesh.ranks)
	_complete_set_nodes!(new_mesh)
	return new_mesh
end

function FEC.coarsen(mesh::PUnstructuredMesh, elements = map(m -> m.element_id_map, mesh.mesh))
	return refine(mesh, map(_ -> Int[], mesh.mesh); coarsen_elements = elements)
end

function FEC.transfer_field!(
	u_new::PVector, new_mesh::PUnstructuredMesh, u_old::PVector, old_mesh::PUnstructuredMesh
)
	consistent!(u_old) |> wait
	map(transfer_field!, partition(u_new), new_mesh.mesh, partition(u_old), old_mesh.mesh)
	# removes differences in rounding between the ranks
	consistent!(u_new) |> wait
	return u_new
end

#######################################################################
# FunctionSpace stuff
#######################################################################
struct PFunctionSpace{F, M}
	fspace::F
	mesh::M

	function PFunctionSpace(mesh::PUnstructuredMesh, field_type, interp_type, args...; kwargs...)
		fspace = map(mesh.mesh) do local_mesh
			return FunctionSpace(local_mesh, field_type, interp_type, args...; kwargs...)
		end
		return new{typeof(fspace), typeof(mesh)}(fspace, mesh)
	end
end

function FEC.FunctionSpace(mesh::PUnstructuredMesh, field_type, interp_type, args...; kwargs...)
	return PFunctionSpace(mesh, field_type, interp_type, args...; kwargs...)
end

const PFunction = FEC.AbstractFunction{<:PFunctionSpace}

function FEC.VectorFunction(fspace::PFunctionSpace, sym::String)
	n_dims = map(fs -> size(fs.coords, 1), fspace.fspace) |> PartitionedArrays.getany
	syms = ntuple(i -> sym * ("_x", "_y", "_z")[i], n_dims)
	return VectorFunction(fspace, syms)
end

# rebuild a distributed function on a rank-local function space
_local_function(u::ScalarFunction, fspace) = ScalarFunction(fspace, only(names(u)))
_local_function(u::FEC.AbstractFunction, fspace) = Base.typename(typeof(u)).wrapper(fspace, names(u))

#######################################################################
# Ownership
#######################################################################
# Each shared node is owned by the highest rank that touches it.
# Computed through a uniform "directory" partition of the global node ids
# so every rank only handles O(local) data.
function _node_owners(ranks, node_gids)
	n_nodes = reduction(max, map(x -> maximum(x; init = 0), node_gids); destination = :all, init = 0) |> PartitionedArrays.getany
	directory = uniform_partition(ranks, n_nodes)
	gid_owners = find_owner(directory, node_gids)
	touched = map(union_ghost, directory, node_gids, gid_owners)

	touching_rank = pfill(Int32(0), touched)
	map(local_values(touching_rank), touched, node_gids, ranks) do vals, indices, gids, rank
		gtl = global_to_local(indices)
		for g in gids
			vals[gtl[g]] = rank
		end
	end
	assemble!(max, touching_rank) |> wait
	consistent!(touching_rank) |> wait

	return map(local_values(touching_rank), touched, node_gids) do vals, indices, gids
		gtl = global_to_local(indices)
		return Int32[vals[gtl[g]] for g in gids]
	end, n_nodes
end

#######################################################################
# Topology
#######################################################################
"""
$(TYPEDEF)
$(TYPEDFIELDS)
The topology of each rank together with the global numbering and the ownership
of its edges and facets. Each entity is owned by the highest rank with an
element on it. `facet_num_elems` counts the elements on all ranks, which tells
the facets between ranks from those on the boundary of the mesh.

As in serial, the edges and facets are the same in 2D.
"""
struct PMeshTopology{T, P, N}
	topology::T
	edge_partition::P
	facet_partition::P
	facet_num_elems::N
end

function FEC.MeshTopology(mesh::PUnstructuredMesh)
	ranks = mesh.ranks
	topology = map(FEC.MeshTopology, mesh.mesh)
	node_gids = map(m -> Int.(m.node_id_map), mesh.mesh)
	node_owners, _ = _node_owners(ranks, node_gids)

	facets = map(t -> t.facets, topology)
	num_elems = map(t -> length.(t.facet_to_elem), topology)
	facet_partition, facet_num_elems = _number_entities(ranks, facets, num_elems, node_gids, node_owners)

	if PartitionedArrays.getany(map(t -> t.edges === t.facets, topology))
		edge_partition = facet_partition
	else
		edges = map(t -> t.edges, topology)
		edge_partition, _ = _number_entities(ranks, edges, map(x -> zeros(Int, length(x)), edges), node_gids, node_owners)
	end
	return PMeshTopology(topology, edge_partition, facet_partition, facet_num_elems)
end

"""
$(TYPEDSIGNATURES)
Local facets of each rank that are on the boundary of the whole mesh.
"""
FEC.boundary_facets(topology::PMeshTopology) = map(n -> findall(==(1), n), topology.facet_num_elems)

# The owner of the first vertex of an entity numbers it. All ranks with the
# entity agree on this rank, which need not have the entity itself.
function _number_entities(ranks, entities, local_counts, node_gids, node_owners)
	perm, snd_ids, snd_ptrs = tuple_of_arrays(map(entities, node_owners) do ents, owners
		_group_by_owner(Int32[owners[first(v)] for v in ents.vertices])
	end)
	graph = ExchangeGraph(snd_ids)

	# vertices, padded to 4, and number of local elements of each entity
	snd = map(entities, local_counts, node_gids, perm, snd_ptrs) do ents, counts, gids, p, ptrs
		data = zeros(Int, 5, length(p))
		for (k, i) in enumerate(p)
			for (n, v) in enumerate(ents.vertices[i])
				data[n, k] = gids[v]
			end
			data[5, k] = counts[i]
		end
		return _jagged(data, ptrs)
	end
	rcv = exchange(snd, graph) |> fetch

	slots, owners, counts = tuple_of_arrays(map(_merge_entities, rcv, graph.rcv))
	n_own = map(length, owners)
	n_global = reduction(+, n_own; destination = :all, init = 0) |> PartitionedArrays.getany
	numbering = variable_partition(n_own, n_global)

	reply = map(rcv, slots, owners, counts, numbering) do r, ids, ent_owners, ent_counts, indices
		gids = own_to_global(indices)
		data = Matrix{Int}(undef, 3, length(ids))
		for (k, i) in enumerate(ids)
			data[1, k], data[2, k], data[3, k] = gids[i], ent_owners[i], ent_counts[i]
		end
		return _jagged(data, div.(r.ptrs .- 1, 5) .+ 1)
	end
	answer = exchange(reply, reverse(graph)) |> fetch

	return tuple_of_arrays(map(ranks, perm, answer) do rank, p, ans
		data = reshape(ans.data, 3, :)
		gids, ent_owners, num_elems = zeros(Int, length(p)), zeros(Int32, length(p)), zeros(Int, length(p))
		gids[p], ent_owners[p], num_elems[p] = data[1, :], data[2, :], data[3, :]
		return LocalIndices(n_global, rank, gids, ent_owners), num_elems
	end)
end

# the columns of data grouped by ptrs
_jagged(data::Matrix{Int}, ptrs) = JaggedArray(vec(data), Int32.(size(data, 1) .* (ptrs .- 1) .+ 1))

# slot of each received entity, and the owner and number of elements of each slot
function _merge_entities(rcv, senders)
	slot_map = Dict{NTuple{4, Int}, Int}()
	slots, owners, counts = Int[], Int32[], Int[]
	for (s, sender) in enumerate(senders)
		for k in rcv.ptrs[s]:5:(rcv.ptrs[s + 1] - 1)
			key = ntuple(i -> rcv.data[k + i - 1], Val(4))
			slot = get!(slot_map, key) do
				push!(owners, 0)
				push!(counts, 0)
				length(owners)
			end
			push!(slots, slot)
			owners[slot] = max(owners[slot], sender)
			counts[slot] += rcv.data[k + 4]
		end
	end
	return slots, owners, counts
end

#######################################################################
# DofManager stuff
#######################################################################
struct PDofManager{FP, SP, FU, OU, D, R, Var}
	field_partition::FP
	solution_partition::SP
	field_to_unknown::FU
	own_unknown_to_field::OU
	local_dof_managers::D
	ranks::R
	var::Var
end

function FEC.create_field(dof::PDofManager)
	local_fields = map(_local_field, dof.local_dof_managers)
	return PVector(local_fields, dof.field_partition)
end

_local_field(dof::DofManager) = create_field(dof)
# the local dof managers are condensed, so these are all dofs of every field
_local_field(dofs::Tuple) = create_unknowns(dofs)

function FEC.create_unknowns(dof::PDofManager)
	return pzeros(dof.solution_partition)
end

function FEC.function_space(dof::PDofManager)
	return dof.var.fspace
end

function FEC.update_field_unknowns!(U::PVector, dof::PDofManager, Uu::PVector)
	map(partition(U), own_values(Uu), dof.own_unknown_to_field) do U_local, Uu_own, own_to_field
		for k in eachindex(own_to_field)
			U_local[own_to_field[k]] = Uu_own[k]
		end
	end
	consistent!(U) |> wait
	return nothing
end

# global ids, owners and global number of the entities that hold the dofs
function _entity_ids(::Type{H1Field}, mesh::PUnstructuredMesh)
	node_gids = map(m -> Int.(m.node_id_map), mesh.mesh)
	node_owners, n_nodes = _node_owners(mesh.ranks, node_gids)
	return node_gids, node_owners, n_nodes
end

_entity_ids(::Type{HdivField}, mesh::PUnstructuredMesh) =
	_entity_ids(FEC.MeshTopology(mesh).facet_partition)
_entity_ids(::Type{HcurlField}, mesh::PUnstructuredMesh) =
	_entity_ids(FEC.MeshTopology(mesh).edge_partition)

_entity_ids(field_type, mesh::PUnstructuredMesh, fspaces) = _entity_ids(field_type, mesh)

# the dofs of an element are only on its rank
function _entity_ids(::Type{L2Field}, mesh::PUnstructuredMesh, fspaces)
	n_own = map(FEC.num_entities, fspaces)
	n_global = reduction(+, n_own; destination = :all, init = 0) |> PartitionedArrays.getany
	return _entity_ids(variable_partition(n_own, n_global))
end

function _entity_ids(partition)
	gids = map(x -> collect(Int, local_to_global(x)), partition)
	owners = map(x -> collect(Int32, local_to_owner(x)), partition)
	return gids, owners, PartitionedArrays.getany(map(global_length, partition))
end

# The local ids that are in the list of any rank. The sides of a side set are only
# on the rank of their element, which need not own the facet or its nodes.
function _share_local_ids(partition, local_ids)
	in_list = pfill(Int32(0), partition)
	map((vals, ids) -> vals[ids] .= 1, local_values(in_list), local_ids)
	assemble!(max, in_list) |> wait
	consistent!(in_list) |> wait
	return map(vals -> findall(>(0), vals), local_values(in_list))
end

# unknowns are numbered contiguously per rank
function _number_unknowns(field_partition, own_unknown_to_field)
	n_own = map(length, own_unknown_to_field)
	n_unknowns = reduction(+, n_own; destination = :all, init = 0) |> PartitionedArrays.getany
	solution_partition = variable_partition(n_own, n_unknowns)

	f2u_vector = pfill(FEC.DIRICHLET_DOF, field_partition)
	map(local_values(f2u_vector), own_unknown_to_field, solution_partition) do f2u, own_to_field, indices
		own_gids = own_to_global(indices)
		for k in eachindex(own_to_field)
			f2u[own_to_field[k]] = own_gids[k]
		end
	end
	consistent!(f2u_vector) |> wait
	field_to_unknown = local_values(f2u_vector)
	return solution_partition, field_to_unknown
end

"""
$(TYPEDSIGNATURES)
Distributed dof manager. Each field dof is owned by the rank owning its node, or
its edge or facet for Hcurl and Hdiv fields, and only that rank decides whether the dof is an
unknown, so the global unknown numbering is consistent across ranks. Unknowns are
numbered contiguously per rank.
"""
function FEC.DofManager(
	u::PFunction,
	dbcs::AbstractVector{<:DirichletBC},
	pbcs::AbstractVector{<:PeriodicBC} = PeriodicBC[]
)
	isempty(pbcs) || throw(ArgumentError(
		"PeriodicBCs are not yet supported by PartitionedArraysExt"
	))

	ND = num_fields(u)
	mesh = u.fspace.mesh
	ranks = mesh.ranks

	field_type = map(FEC._field_type, u.fspace.fspace) |> PartitionedArrays.getany
	entity_gids, entity_owners, n_entities = _entity_ids(field_type, mesh, u.fspace.fspace)

	field_partition = map(ranks, entity_gids, entity_owners) do rank, gids, owners
		field_gids = vec([ND * (g - 1) + d for d in 1:ND, g in gids])
		field_owners = repeat(owners; inner = ND)
		return LocalIndices(ND * n_entities, rank, field_gids, field_owners)
	end

	local_dof_managers, dirichlet_dofs = tuple_of_arrays(
		map(u.fspace.fspace, mesh.mesh) do fspace, mesh_local
			dof_local = DofManager(_local_function(u, fspace); use_condensed = true)
			return dof_local, FEC.dirichlet_dofs(mesh_local, dof_local, dbcs)
		end
	)
	if field_type !== H1Field
		dirichlet_dofs = _share_local_ids(field_partition, dirichlet_dofs)
	end

	own_unknown_to_field = map(ranks, field_partition, dirichlet_dofs) do rank, indices, ddofs
		owners = local_to_owner(indices)
		return [i for i in eachindex(owners) if owners[i] == rank && !insorted(i, ddofs)]
	end

	solution_partition, field_to_unknown = _number_unknowns(field_partition, own_unknown_to_field)

	# local dof managers agree with the owner's view of constrained dofs
	map(local_dof_managers, field_to_unknown) do dof_local, f2u
		ddofs = findall(==(FEC.DIRICHLET_DOF), f2u)
		update_dofs!(dof_local, ddofs, Int[], Int[])
	end

	return PDofManager(
		field_partition, solution_partition,
		field_to_unknown, own_unknown_to_field,
		local_dof_managers, ranks, u
	)
end

# mesh file is now carried by the distributed mesh
function FEC.DofManager(
	u::PFunction,
	dbcs::AbstractVector{<:DirichletBC},
	pbcs::AbstractVector{<:PeriodicBC},
	::String
)
	return DofManager(u, dbcs, pbcs)
end

# The dofs of several fields one after another, both locally and globally, so
# that the coupled system is distributed like that of a single field.
function _stack_dof_managers(dofs::Tuple{PDofManager, Vararg{PDofManager}})
	ranks = first(dofs).ranks
	field_partitions = map(dof -> dof.field_partition, dofs)
	n_global = map(x -> PartitionedArrays.getany(map(global_length, x)), field_partitions)
	offsets = cumsum(n_global) .- n_global

	field_partition = map(ranks, field_partitions...) do rank, indices...
		gids = mapreduce((x, offset) -> collect(Int, local_to_global(x)) .+ offset, vcat, indices, offsets)
		owners = mapreduce(x -> collect(Int32, local_to_owner(x)), vcat, indices)
		return LocalIndices(sum(n_global), rank, gids, owners)
	end

	local_dof_managers = map(tuple, map(dof -> dof.local_dof_managers, dofs)...)
	own_unknown_to_field = map(local_dof_managers, map(dof -> dof.own_unknown_to_field, dofs)...) do local_dofs, ids...
		n_local = map(length, local_dofs)
		return mapreduce((x, offset) -> x .+ offset, vcat, ids, cumsum(n_local) .- n_local)
	end
	solution_partition, field_to_unknown = _number_unknowns(field_partition, own_unknown_to_field)

	return PDofManager(
		field_partition, solution_partition,
		field_to_unknown, own_unknown_to_field,
		local_dof_managers, ranks, map(dof -> dof.var, dofs)
	)
end

#######################################################################
# Assembler stuff
#######################################################################
# element dof ordering matches the serial assemblers, node-major with
# field components fastest, and K_el is stored column-major
function _matrix_entries(fspace, field_to_unknown, ND)
	Is, Js, entries = Int[], Int[], Int[]
	n = 0
	for b in 1:FEC.num_blocks(fspace)
		conns = connectivity(fspace, b)
		n_el_dofs = ND * size(conns, 1)
		el_unknowns = Vector{Int}(undef, n_el_dofs)
		for e in axes(conns, 2)
			_element_unknowns!(el_unknowns, conns, e, field_to_unknown, ND)
			for j in 1:n_el_dofs
				gj = el_unknowns[j]
				for i in 1:n_el_dofs
					n += 1
					gi = el_unknowns[i]
					if gi > 0 && gj > 0
						push!(Is, gi)
						push!(Js, gj)
						push!(entries, n)
					end
				end
			end
		end
	end
	return Is, Js, entries
end

function _element_unknowns!(el_unknowns, conns, e, field_to_unknown, ND)
	for n in axes(conns, 1), d in 1:ND
		el_unknowns[ND * (n - 1) + d] = field_to_unknown[ND * (conns[n, e] - 1) + d]
	end
	return nothing
end

#######################################################################
# Ghost exchange
#######################################################################
_parts(a::DebugArray) = a.items
_parts(a::AbstractArray) = a

# f over the parts held by this process, unlike Base.foreach over
# several arrays this does not allocate
@inline function _foreach_part(f::F, args::Vararg{MPIArray, N}) where {F, N}
	f(map(a -> a.item, args)...)
	return nothing
end

@inline function _foreach_part(f::F, args::Vararg{Any, N}) where {F, N}
	parts = map(_parts, args)
	for i in eachindex(first(parts))
		f(map(p -> p[i], parts)...)
	end
	return nothing
end

# permutation sorting items by owner, the owners and the start of each group
function _group_by_owner(owners)
	perm = sortperm(owners)
	neighbors = Int32[]
	ptrs = Int32[1]
	for (k, p) in enumerate(perm)
		if isempty(neighbors) || owners[p] != neighbors[end]
			isempty(neighbors) || push!(ptrs, k)
			push!(neighbors, owners[p])
		end
	end
	isempty(perm) || push!(ptrs, length(perm) + 1)
	return perm, neighbors, ptrs
end

# values sent to the ranks that own them, grouped by rank, through
# buffers that are allocated once
struct GhostExchange{G, B, S}
	graph::G
	buffer_snd::B
	buffer_rcv::B
	setup::S
end

function GhostExchange(snd_ids, snd_ptrs)
	graph = ExchangeGraph(snd_ids)
	buffer_snd = map(ptrs -> JaggedArray(zeros(Float64, ptrs[end] - 1), ptrs), snd_ptrs)
	buffer_rcv = PartitionedArrays.allocate_exchange(buffer_snd, graph)
	setup = _ghost_exchange_setup(buffer_rcv, buffer_snd, graph)
	return GhostExchange(graph, buffer_snd, buffer_rcv, setup)
end

# setup only, sends per slot keys along the same graph as the values
function _exchange_keys(ex::GhostExchange, keys, snd_ptrs)
	return exchange(map(JaggedArray, keys, snd_ptrs), ex.graph) |> fetch
end

# in memory parts, the position of rank r in the send list of each rank it receives from
function _ghost_exchange_setup(rcv, snd, graph)
	snd_ids, rcv_ids = _parts(graph.snd), _parts(graph.rcv)
	return [Int[findfirst(==(r), snd_ids[q]) for q in rcv_ids[r]] for r in eachindex(rcv_ids)]
end

function _ghost_exchange_setup(rcv::MPIArray, snd::MPIArray, graph)
	return PartitionedArrays.setup_exchange(rcv, snd, graph)
end

_ghost_exchange!(ex::GhostExchange) = _ghost_exchange!(ex.buffer_rcv, ex.buffer_snd, ex.graph, ex.setup)

function _ghost_exchange!(rcv, snd, graph, setup)
	rcv_parts, snd_parts, rcv_ids = _parts(rcv), _parts(snd), _parts(graph.rcv)
	for r in eachindex(rcv_parts)
		rcv_r = rcv_parts[r]
		src = setup[r]
		for i in eachindex(src)
			snd_q = snd_parts[rcv_ids[r][i]]
			offset_rcv = rcv_r.ptrs[i] - 1
			offset_snd = snd_q.ptrs[src[i]] - 1
			for k in 1:(rcv_r.ptrs[i + 1] - rcv_r.ptrs[i])
				rcv_r.data[offset_rcv + k] = snd_q.data[offset_snd + k]
			end
		end
	end
	return nothing
end

# MPI message tag for the ghost exchange below. MPI matches a receive to a
# send by communicator, source rank and tag. These messages share the
# communicator of PartitionedArrays, whose own exchanges use tag 0 and may
# still be in flight (e.g. an un-waited consistent!), so a distinct tag keeps
# them from matching ours. The value is arbitrary, it only needs to differ
# from 0 and stay below the MPI guaranteed upper bound of 32767.
# PartitionedArrays also cycles through tags 1:tag_ub when discovering
# neighbors at setup, but those messages never overlap with ours because
# _ghost_exchange! completes with Waitall before returning. If the exchange
# is ever made non-blocking, use a duplicated communicator instead.
const GHOST_ASSEMBLY_TAG = 20549

function _ghost_exchange!(rcv::MPIArray, snd::MPIArray, graph, req_all)
	MPI = PartitionedArrays.MPI
	comm = graph.rcv.comm
	rcv_data, snd_data = rcv.item, snd.item
	n_req = 0
	GC.@preserve rcv_data snd_data begin
		for (i, q) in enumerate(graph.rcv.item)
			n_req += 1
			buf = view(rcv_data.data, rcv_data.ptrs[i]:(rcv_data.ptrs[i + 1] - 1))
			MPI.Irecv!(buf, comm, req_all[n_req]; source = q - 1, tag = GHOST_ASSEMBLY_TAG)
		end
		for (i, q) in enumerate(graph.snd.item)
			n_req += 1
			buf = view(snd_data.data, snd_data.ptrs[i]:(snd_data.ptrs[i + 1] - 1))
			MPI.Isend(buf, comm, req_all[n_req]; dest = q - 1, tag = GHOST_ASSEMBLY_TAG)
		end
		MPI.Waitall(req_all)
	end
	return nothing
end

# vals_dst[dst[k]] += vals_src[src[k]]
struct ScatterAdd
	src::Vector{Int}
	dst::Vector{Int}
end

ScatterAdd() = ScatterAdd(Int[], Int[])

@inline function _scatter_add!(vals_dst, vals_src, s::ScatterAdd)
	@inbounds for k in eachindex(s.src, s.dst)
		vals_dst[s.dst[k]] += vals_src[s.src[k]]
	end
	return nothing
end

function Base.push!(s::ScatterAdd, src::Int, dst::Int)
	push!(s.src, src)
	push!(s.dst, dst)
	return s
end

#######################################################################
# Residual assembly
#######################################################################
# owned unknowns are copied from the local field residual, partial sums on
# ghost dofs are sent to their owners
struct ResidualPlan{I, E}
	snd_field::I
	rcv_own::I
	exchange::E
end

function ResidualPlan(field_to_unknown, solution_partition)
	ghost_fields, ghost_gids = tuple_of_arrays(
		map(field_to_unknown, solution_partition) do f2u, indices
			gto = global_to_own(indices)
			ids = [i for i in eachindex(f2u) if f2u[i] > 0 && gto[f2u[i]] == 0]
			return ids, f2u[ids]
		end
	)
	owners = find_owner(solution_partition, ghost_gids)
	snd_ids, snd_ptrs, snd_field, snd_gids = tuple_of_arrays(
		map(ghost_fields, ghost_gids, owners) do fields, gids, ranks
			perm, neighbors, ptrs = _group_by_owner(ranks)
			return neighbors, ptrs, fields[perm], gids[perm]
		end
	)
	ex = GhostExchange(snd_ids, snd_ptrs)
	rcv_gids = _exchange_keys(ex, snd_gids, snd_ptrs)
	rcv_own = map(rcv_gids, solution_partition) do gids, indices
		gto = global_to_own(indices)
		return Int[gto[g] for g in gids.data]
	end
	return ResidualPlan(snd_field, rcv_own, ex)
end

# fields indexed one after another
struct StackedFields{F}
	fields::F
end

_stacked(field) = field
_stacked(field::FEC.BlockField) = StackedFields(field.fields)
Base.@propagate_inbounds Base.getindex(s::StackedFields, i::Int) = _stacked_getindex(i, s.fields...)
Base.@propagate_inbounds _stacked_getindex(i, field) = field[i]
Base.@propagate_inbounds function _stacked_getindex(i, field, fields...)
	return i <= length(field) ? field[i] : _stacked_getindex(i - length(field), fields...)
end

function _pack_residual!(R_own, local_asm, args...)
	return _pack_field!(R_own, _stacked(local_asm.residual_storage), args...)
end

function _pack_action!(R_own, local_asm, args...)
	return _pack_field!(R_own, local_asm.stiffness_action_storage, args...)
end

function _pack_field!(R_own, storage, own_to_field, snd_field, buffer_snd)
	@inbounds for k in eachindex(own_to_field)
		R_own[k] = storage[own_to_field[k]]
	end
	@inbounds for k in eachindex(snd_field)
		buffer_snd.data[k] = storage[snd_field[k]]
	end
	return nothing
end

function _unpack_residual!(R_own, rcv_own, buffer_rcv)
	@inbounds for k in eachindex(rcv_own)
		R_own[rcv_own[k]] += buffer_rcv.data[k]
	end
	return nothing
end

#######################################################################
# Stiffness assembly
#######################################################################
# Each element matrix entry is added straight into the nonzeros of the
# owned rows of the assembled split matrix, or, for rows owned by another
# rank, into a send slot shared by all entries with the same (row, col).
struct LocalStiffnessPlan
	own_own::ScatterAdd
	own_ghost::ScatterAdd
	snd::ScatterAdd
	rcv_own_own::ScatterAdd
	rcv_own_ghost::ScatterAdd
end

struct StiffnessPlan{L, E}
	local_plans::L
	exchange::E
end

function _owned_row_scatter!(own_own, own_ghost, K_local, rows, cols, src, I, J)
	row_gto, col_gto, col_gth = global_to_own(rows), global_to_own(cols), global_to_ghost(cols)
	i = row_gto[I]
	j = col_gto[J]
	if j > 0
		push!(own_own, src, PartitionedArrays.nzindex(K_local.blocks.own_own, i, j))
	else
		push!(own_ghost, src, PartitionedArrays.nzindex(K_local.blocks.own_ghost, i, col_gth[J]))
	end
	return nothing
end

function StiffnessPlan(K, Is, Js, entries)
	rows, cols = partition(axes(K, 1)), partition(axes(K, 2))

	own_own, own_ghost, ghost = tuple_of_arrays(
		map(partition(K), rows, cols, Is, Js, entries) do K_local, rows, cols, Is, Js, entries
			oo, og, ghost_k = ScatterAdd(), ScatterAdd(), Int[]
			row_gto = global_to_own(rows)
			for k in eachindex(Is)
				if row_gto[Is[k]] == 0
					push!(ghost_k, k)
				else
					_owned_row_scatter!(oo, og, K_local, rows, cols, entries[k], Is[k], Js[k])
				end
			end
			return oo, og, ghost_k
		end
	)

	owners = find_owner(rows, map((Is, g) -> Is[g], Is, ghost))
	snd_ids, snd_ptrs, snd, snd_I, snd_J = tuple_of_arrays(
		map(ghost, owners, Is, Js, entries) do ghost_k, ranks, Is, Js, entries
			perm, neighbors, groups = _group_by_owner(ranks)
			snd_k, keys_I, keys_J, ptrs = ScatterAdd(), Int[], Int[], Int32[1]
			for g in eachindex(neighbors)
				slots = Dict{Tuple{Int, Int}, Int}()
				for p in groups[g]:(groups[g + 1] - 1)
					k = ghost_k[perm[p]]
					slot = get!(slots, (Is[k], Js[k])) do
						push!(keys_I, Is[k])
						push!(keys_J, Js[k])
						length(keys_I)
					end
					push!(snd_k, entries[k], slot)
				end
				push!(ptrs, length(keys_I) + 1)
			end
			return neighbors, ptrs, snd_k, keys_I, keys_J
		end
	)

	ex = GhostExchange(snd_ids, snd_ptrs)
	rcv_I = _exchange_keys(ex, snd_I, snd_ptrs)
	rcv_J = _exchange_keys(ex, snd_J, snd_ptrs)
	rcv_own_own, rcv_own_ghost = tuple_of_arrays(
		map(partition(K), rows, cols, rcv_I, rcv_J) do K_local, rows, cols, I, J
			oo, og = ScatterAdd(), ScatterAdd()
			for p in eachindex(I.data)
				_owned_row_scatter!(oo, og, K_local, rows, cols, p, I.data[p], J.data[p])
			end
			return oo, og
		end
	)

	local_plans = map(LocalStiffnessPlan, own_own, own_ghost, snd, rcv_own_own, rcv_own_ghost)
	return StiffnessPlan(local_plans, ex)
end

function _pack_stiffness!(K_local, local_asm, plan, buffer_snd)
	storage = local_asm.stiffness_storage
	nz_own_own = nonzeros(K_local.blocks.own_own)
	nz_own_ghost = nonzeros(K_local.blocks.own_ghost)
	fill!(nz_own_own, zero(eltype(nz_own_own)))
	fill!(nz_own_ghost, zero(eltype(nz_own_ghost)))
	fill!(buffer_snd.data, zero(eltype(buffer_snd.data)))
	_scatter_add!(nz_own_own, storage, plan.own_own)
	_scatter_add!(nz_own_ghost, storage, plan.own_ghost)
	_scatter_add!(buffer_snd.data, storage, plan.snd)
	return nothing
end

function _unpack_stiffness!(K_local, plan, buffer_rcv)
	_scatter_add!(nonzeros(K_local.blocks.own_own), buffer_rcv.data, plan.rcv_own_own)
	_scatter_add!(nonzeros(K_local.blocks.own_ghost), buffer_rcv.data, plan.rcv_own_ghost)
	return nothing
end

#######################################################################
# Assembler
#######################################################################
abstract type AbstractPAssembler end

struct PSparseMatrixAssembler{A, D, K, KP, R, RO, RP} <: AbstractPAssembler
	local_assemblers::A
	dof::D
	stiffness::K
	stiffness_plan::KP
	residual::R
	residual_own::RO
	residual_plan::RP
end

"""
$(TYPEDSIGNATURES)
Distributed assembler. With ```use_inplace_methods = true``` the local
assemblers call the in-place physics kernels (```residual!```, ```stiffness!```).
"""
function FEC.SparseMatrixAssembler(dof::PDofManager; use_inplace_methods::Bool = false)
	ND = num_fields(dof.var)
	local_assemblers = map(dof.local_dof_managers) do local_dof
		SparseMatrixAssembler(local_dof; use_inplace_methods = use_inplace_methods)
	end

	Is, Js, entries = tuple_of_arrays(
		map(dof.var.fspace.fspace, dof.field_to_unknown) do fspace, f2u
			_matrix_entries(fspace, f2u, ND)
		end
	)
	return _distributed_assembler(local_assemblers, dof, Is, Js, entries)
end

# the entries of the local patterns between two unknowns
function _matrix_entries(asm::FEC.BlockSparseMatrixAssembler, field_to_unknown)
	pattern = asm.matrix_pattern
	Is, Js = field_to_unknown[pattern.Is], field_to_unknown[pattern.Js]
	ids = findall((Is .> 0) .& (Js .> 0))
	return Is[ids], Js[ids], pattern.unknown_dofs[ids]
end

"""
$(TYPEDSIGNATURES)
Distributed assembler for several fields. Every rank must have the same elements in the meshes
of all fields, so decompose one mesh and use [`linear_mesh`](@ref) for lower order fields.
"""
function FEC.BlockSparseMatrixAssembler(
	dofs::Tuple{PDofManager, Vararg{PDofManager}};
	use_inplace_methods::Bool = false
)
	dof = _stack_dof_managers(dofs)
	local_assemblers = map(dof.local_dof_managers) do local_dofs
		BlockSparseMatrixAssembler(local_dofs; use_inplace_methods = use_inplace_methods)
	end
	Is, Js, entries = tuple_of_arrays(map(_matrix_entries, local_assemblers, dof.field_to_unknown))
	return _distributed_assembler(local_assemblers, dof, Is, Js, entries)
end

function FEC.BlockSparseMatrixAssembler(
	vars::Tuple{PFunction, Vararg{PFunction}}, dbcs::AbstractVector{<:DirichletBC};
	kwargs...
)
	return BlockSparseMatrixAssembler(map(DofManager, vars, FEC._split_by_field(vars, dbcs)); kwargs...)
end

function _distributed_assembler(local_assemblers, dof, Is, Js, entries)
	rows = dof.solution_partition
	K = psparse(Is, Js, map(x -> zeros(Float64, length(x)), Is), rows, rows) |> fetch
	stiffness_plan = StiffnessPlan(K, Is, Js, entries)

	R = pzeros(partition(axes(K, 1)))
	residual_plan = ResidualPlan(dof.field_to_unknown, dof.solution_partition)

	return PSparseMatrixAssembler(
		local_assemblers, dof,
		K, stiffness_plan,
		R, own_values(R), residual_plan
	)
end

function FEC._use_inplace_methods(asm::AbstractPAssembler)
	return FEC._use_inplace_methods(PartitionedArrays.getany(asm.local_assemblers))
end

function FEC.assemble_stiffness!(asm::PSparseMatrixAssembler, func::F, u, p) where F <: Function
	_foreach_part(asm.local_assemblers, partition(u), p.local_parameters) do local_asm, local_u, local_p
		assemble_stiffness!(local_asm, func, local_u, local_p)
	end
	return nothing
end

function FEC.assemble_vector!(asm::AbstractPAssembler, func::F, u, p) where F <: Function
	_foreach_part(asm.local_assemblers, partition(u), p.local_parameters) do local_asm, local_u, local_p
		assemble_vector!(local_asm, func, local_u, local_p)
	end
	return nothing
end

function FEC.create_field(asm::AbstractPAssembler)
	return create_field(asm.dof)
end

function FEC.create_unknowns(asm::AbstractPAssembler)
	return create_unknowns(asm.dof)
end

"""
$(TYPEDSIGNATURES)
Assembles the residual into a cached ```PVector``` which is returned.
The same object is updated in place on every call.
"""
function FEC.residual(asm::AbstractPAssembler)
	_sum_to_owners!(_pack_residual!, asm.residual_own, asm)
	return asm.residual
end

function _sum_to_owners!(pack!::F, R_own, asm) where F <: Function
	plan = asm.residual_plan
	_foreach_part(
		pack!, R_own, asm.local_assemblers,
		asm.dof.own_unknown_to_field, plan.snd_field, plan.exchange.buffer_snd
	)
	_ghost_exchange!(plan.exchange)
	_foreach_part(_unpack_residual!, R_own, plan.rcv_own, plan.exchange.buffer_rcv)
	return nothing
end

"""
$(TYPEDSIGNATURES)
Assembles the stiffness into a cached ```PSparseMatrix``` which is returned.
The same object is updated in place on every call.
"""
function FEC.stiffness(asm::PSparseMatrixAssembler)
	plan = asm.stiffness_plan
	K_parts = partition(asm.stiffness)
	_foreach_part(
		_pack_stiffness!, K_parts, asm.local_assemblers,
		plan.local_plans, plan.exchange.buffer_snd
	)
	_ghost_exchange!(plan.exchange)
	_foreach_part(_unpack_stiffness!, K_parts, plan.local_plans, plan.exchange.buffer_rcv)
	return asm.stiffness
end

#######################################################################
# Matrix-free assembler
#######################################################################
struct PMatrixFreeAssembler{A, D, M, K, V, R, RO, RP} <: AbstractPAssembler
	local_assemblers::A
	dof::D
	mass_operator::M
	stiffness_operator::K
	action_field::V
	residual::R
	residual_own::RO
	residual_plan::RP
end

"""
$(TYPEDSIGNATURES)
Distributed [`MatrixFreeAssembler`](@ref). Products with its operators update the ghosts of
the vector, and send the sums at ghost dofs to their owners like `residual`.
"""
function FEC.MatrixFreeAssembler(dof::PDofManager; kwargs...)
	local_assemblers = map(dof.local_dof_managers) do local_dof
		MatrixFreeAssembler(local_dof; kwargs...)
	end
	local_asm = PartitionedArrays.getany(local_assemblers)
	R = create_unknowns(dof)
	return PMatrixFreeAssembler(
		local_assemblers, dof, local_asm.mass_operator, local_asm.stiffness_operator, create_field(dof),
		R, own_values(R), ResidualPlan(dof.field_to_unknown, dof.solution_partition)
	)
end

function FEC._num_system_dofs(dof::PDofManager)
	return PartitionedArrays.getany(map(global_length, dof.solution_partition))
end

FEC.stiffness(asm::PMatrixFreeAssembler, U, p) = MatrixFreeAction(asm.stiffness_operator, asm, U, p)
FEC.mass(asm::PMatrixFreeAssembler, U, p) = MatrixFreeAction(asm.mass_operator, asm, U, p)

for F in (:Function, :(FEC.StoredTangentKernel))
	@eval function FEC._setup_operator!(asm::PMatrixFreeAssembler, func::$F, U, p)
		_foreach_part(asm.local_assemblers, partition(U), p.local_parameters) do local_asm, local_u, local_p
			FEC._setup_operator!(local_asm, func, local_u, local_p)
		end
		return nothing
	end
end

const PMatrixFreeAction = MatrixFreeAction{<:MatrixFreeOperator, <:PMatrixFreeAssembler}

function LinearAlgebra.mul!(y::PVector, A::PMatrixFreeAction, x::PVector)
	(; assembler, operator) = A
	V = assembler.action_field
	update_field_unknowns!(V, assembler.dof, x)
	_foreach_part(
		assembler.local_assemblers, partition(A.Uu), partition(V), A.p.local_parameters
	) do local_asm, local_u, local_v, local_p
		FEC._assemble_operator_action!(local_asm, operator.func, local_u, local_v, local_p)
	end
	_sum_to_owners!(_pack_action!, own_values(y), assembler)
	return y
end

function FEC._diagonal!(d::PVector, A::PMatrixFreeAction)
	(; assembler, operator) = A
	_foreach_part(assembler.local_assemblers, partition(A.Uu), A.p.local_parameters) do local_asm, local_u, local_p
		FEC._assemble_operator_diagonal!(local_asm, operator.diagonal_func, local_u, local_p)
	end
	_sum_to_owners!(_pack_action!, own_values(d), assembler)
	return d
end

# by global ids, so that the preconditioner only depends on the numbering
function FEC._fill_start_vector!(v::PVector)
	map(own_values(v), partition(axes(v, 1))) do vals, indices
		vals .= FEC._start_value.(own_to_global(indices))
	end
	return v
end

#######################################################################
# Parameters
#######################################################################
struct PParameters{P}
	local_parameters::P
end

function FEC.create_parameters(
	mesh::PUnstructuredMesh,
	asm::AbstractPAssembler,
	physics,
	props;
	times = nothing,
	kwargs...
)
	# ranks in the same process must not advance the time of each other
	constrained = map(local_asm -> _constrained_dofs(local_asm.dof), asm.local_assemblers)
	local_parameters = map(mesh.mesh, asm.local_assemblers) do local_mesh, local_asm
		create_parameters(local_mesh, local_asm, physics, props; times = deepcopy(times), kwargs...)
	end
	_check_flux_bcs(asm.local_assemblers, constrained)
	return PParameters(local_parameters)
end

# The sides of a side set are only on the ranks of their elements. That is enough for
# facets on the boundary but not for those between two ranks.
_constrained_dofs(dof::DofManager) = copy(dof.dirichlet_dofs)
_constrained_dofs(dofs::Tuple) = map(_constrained_dofs, dofs)

_missing_flux_values(dof::DofManager, constrained) =
	FEC._field_type(FEC.function_space(dof)) <: FEC.HcurlOrHdivField && constrained != dof.dirichlet_dofs
_missing_flux_values(dofs::Tuple, constrained) = any(map(_missing_flux_values, dofs, constrained))

function _check_flux_bcs(local_assemblers, constrained)
	missing_values = map((local_asm, dofs) -> _missing_flux_values(local_asm.dof, dofs), local_assemblers, constrained)
	if PartitionedArrays.getany(reduction(|, missing_values; init = false, destination = :all))
		throw(ArgumentError(
			"The Dirichlet BCs of an Hcurl or Hdiv field do not match those of its DofManager on all ranks. " *
			"They have to be the same and can only be on the boundary of the mesh."
		))
	end
	return nothing
end

function FEC.create_parameters(
	meshes::Tuple{PUnstructuredMesh, Vararg{PUnstructuredMesh}},
	asm::PSparseMatrixAssembler,
	physics,
	props;
	times = nothing,
	kwargs...
)
	constrained = map(local_asm -> _constrained_dofs(local_asm.dof), asm.local_assemblers)
	local_parameters = map(asm.local_assemblers, map(x -> x.mesh, meshes)...) do local_asm, local_meshes...
		create_parameters(local_meshes, local_asm, physics, props; times = deepcopy(times), kwargs...)
	end
	_check_flux_bcs(asm.local_assemblers, constrained)
	return PParameters(local_parameters)
end

function FEC.update_time!(p::PParameters)
	map(FEC.update_time!, p.local_parameters)
	return nothing
end

function FEC.update_bc_values!(p::PParameters, asm::AbstractPAssembler)
	map(p.local_parameters, asm.local_assemblers) do local_p, local_asm
		update_bc_values!(local_p, local_asm)
	end
	return nothing
end

_update_local_dirichlet_bcs!(U, p) = update_field_dirichlet_bcs!(U, p.dirichlet_bcs)

function _update_local_dirichlet_bcs!(U, p::FEC.BlockParameters)
	offset = 0
	foreach(p.field_parameters) do p_field
		n = length(p_field.field)
		update_field_dirichlet_bcs!(view(U, (offset + 1):(offset + n)), p_field.dirichlet_bcs)
		offset += n
	end
	return nothing
end

function FEC.update_field_dirichlet_bcs!(U::PVector, p::PParameters)
	map(partition(U), p.local_parameters) do U_local, local_p
		_update_local_dirichlet_bcs!(U_local, local_p)
	end
	consistent!(U) |> wait
	return nothing
end

# Sides belong to the rank that owns their element, so each rank adds its own
# sides into its local storage and the residual and stiffness plans send the
# contributions on shared nodes to their owners.
for (f, type) in (
	(:assemble_vector_neumann_bc!, :AbstractPAssembler),
	(:assemble_vector_robin_bc!, :AbstractPAssembler),
	(:assemble_matrix_robin_bc!, :PSparseMatrixAssembler)
)
	@eval function FEC.$f(asm::$type, u, p::PParameters)
		_foreach_part(asm.local_assemblers, partition(u), p.local_parameters) do local_asm, local_u, local_p
			FEC.$f(local_asm, local_u, local_p)
		end
		return nothing
	end
end

#######################################################################
# Stuff for Krylov.jl
# let's eventually open up a PR to either Krylov.jl
# or PartitionedArrays.jl
#######################################################################
function Krylov.CgWorkspace(A::PSparseMatrix, b::PVector)
    start_allocation_time = time_ns()
    S  = typeof(b)
    FC = eltype(S)
    T  = real(FC)
    m  = size(A, 1)
    n  = size(A, 2)
    Δx = similar(b, axes(A, 2))
    x  = similar(b, axes(A, 1))
    r  = similar(b, axes(A, 1))
    npc_dir = similar(b, axes(A, 1))
    p  = similar(b, axes(A, 2))
    Ap = similar(b, axes(A, 1))
    z  = similar(b, axes(A, 1))
    stats = SimpleStats(0, false, false, false, 0, T[], T[], T[], T[], T(0.0), T(0.0), "unknown")
    workspace = CgWorkspace{T, FC, S}(m, n, Δx, x, r, npc_dir, p, Ap, z, false, stats)
    workspace.stats.allocation_timer = start_allocation_time |> Krylov.ktimer
    return workspace
end

# the vectors cannot be created from their type and length
for workspace in (
	:BicgstabWorkspace, :CgWorkspace, :CrWorkspace, :FgmresWorkspace,
	:FomWorkspace, :GmresWorkspace, :MinresWorkspace
)
	@eval function Krylov.$workspace(::PMatrixFreeAction, b::PVector; kwargs...)
		return Krylov.$workspace(KrylovConstructor(b); kwargs...)
	end
end

#######################################################################
# PostProcessor
#######################################################################
struct PPostProcessor{P, R}
	epu_on_close::Bool
	num_ranks::Int
	output_file::String
	pp::P
	ranks::R
end

function FEC.close(pp::PPostProcessor)
	map(close, pp.pp)
	if pp.epu_on_close && pp.num_ranks > 1
		PartitionedArrays.barrier(pp.ranks)
		map_main(pp.ranks) do rank
			epu(_local_mesh_file(pp.output_file, pp.num_ranks, rank))
		end
		PartitionedArrays.barrier(pp.ranks)
	end
	return nothing
end

function FEC.write_field(pp::PPostProcessor, n::Int, names, u::PVector)
	map(pp.pp, partition(u)) do pp_local, u_local
		write_field(pp_local, n, names, u_local)
	end
	return nothing
end

function FEC.write_times(pp::PPostProcessor, n::Int, time::T) where T <: Number
	map(pp.pp) do pp_local
		write_times(pp_local, n, time)
	end
	return nothing
end

# public API (type piracy here)
function FEC.PostProcessor(
	output_file::String,
	mesh::PUnstructuredMesh,
	epu_on_close::Bool = false,
	args...; kwargs...
)
	num_ranks = mesh.num_ranks
	pp = map(mesh.mesh, mesh.ranks) do local_mesh, rank
		# a single file is not a part of a decomposed one, ParaView would look for the others
		local_file = num_ranks == 1 ? output_file : _local_mesh_file(output_file, num_ranks, rank)
		return PostProcessor(local_mesh, local_file, args...; kwargs...)
	end
	return PPostProcessor(epu_on_close, num_ranks, output_file, pp, mesh.ranks)
end

end # module
