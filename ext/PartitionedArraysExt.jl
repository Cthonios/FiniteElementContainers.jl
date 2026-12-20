module PartitionedArraysExt

import FiniteElementContainers as FEC
using DocStringExtensions
using Exodus
using FiniteElementContainers
using Krylov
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
	return UnstructuredMesh(_local_mesh_file(file_name, num_ranks, rank))
end

function FEC.UnstructuredMesh(mesh_file::String, num_ranks::Int, ranks::AbstractArray{<:Integer, 1})
	distribute_mesh(mesh_file, num_ranks, ranks)
	mesh = map(ranks) do rank
		UnstructuredMesh(_local_mesh_file(mesh_file, num_ranks, rank))
	end
	return PUnstructuredMesh(mesh, mesh_file, num_ranks, ranks)
end

function FEC.linear_mesh(mesh::PUnstructuredMesh)
	return PUnstructuredMesh(map(linear_mesh, mesh.mesh), mesh.mesh_file, mesh.num_ranks, mesh.ranks)
end

#######################################################################
# FunctionSpace stuff
#######################################################################
struct PFunctionSpace{F, M}
	fspace::F
	mesh::M

	function PFunctionSpace(mesh::PUnstructuredMesh, field_type, interp_type; kwargs...)
		fspace = map(mesh.mesh) do local_mesh
			return FunctionSpace(local_mesh, field_type, interp_type; kwargs...)
		end
		return new{typeof(fspace), typeof(mesh)}(fspace, mesh)
	end
end

function FEC.FunctionSpace(mesh::PUnstructuredMesh, field_type, interp_type; kwargs...)
	return PFunctionSpace(mesh, field_type, interp_type; kwargs...)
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
Distributed dof manager. Each field dof is owned by the rank owning its node,
and only that rank decides whether the dof is an unknown, so the global
unknown numbering is consistent across ranks. Unknowns are numbered
contiguously per rank.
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

	node_gids = map(m -> Int.(m.node_id_map), mesh.mesh)
	node_owners, n_nodes = _node_owners(ranks, node_gids)

	field_partition = map(ranks, node_gids, node_owners) do rank, gids, owners
		field_gids = vec([ND * (g - 1) + d for d in 1:ND, g in gids])
		field_owners = repeat(owners; inner = ND)
		return LocalIndices(ND * n_nodes, rank, field_gids, field_owners)
	end

	local_dof_managers, dirichlet_dofs = tuple_of_arrays(
		map(u.fspace.fspace, mesh.mesh) do fspace, mesh_local
			dof_local = DofManager(_local_function(u, fspace); use_condensed = true)
			ddofs = FEC.dirichlet_dofs(DirichletBCs(mesh_local, dof_local, dbcs))
			return dof_local, sort(ddofs)
		end
	)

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

function _pack_residual!(R_own, local_asm, own_to_field, snd_field, buffer_snd)
	storage = _stacked(local_asm.residual_storage)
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
struct PSparseMatrixAssembler{A, D, K, KP, R, RO, RP}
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

function FEC._use_inplace_methods(asm::PSparseMatrixAssembler)
	return FEC._use_inplace_methods(PartitionedArrays.getany(asm.local_assemblers))
end

function FEC.assemble_stiffness!(asm::PSparseMatrixAssembler, func::F, u, p) where F <: Function
	_foreach_part(asm.local_assemblers, partition(u), p.local_parameters) do local_asm, local_u, local_p
		assemble_stiffness!(local_asm, func, local_u, local_p)
	end
	return nothing
end

function FEC.assemble_vector!(asm::PSparseMatrixAssembler, func::F, u, p) where F <: Function
	_foreach_part(asm.local_assemblers, partition(u), p.local_parameters) do local_asm, local_u, local_p
		assemble_vector!(local_asm, func, local_u, local_p)
	end
	return nothing
end

function FEC.create_field(asm::PSparseMatrixAssembler)
	return create_field(asm.dof)
end

function FEC.create_unknowns(asm::PSparseMatrixAssembler)
	return create_unknowns(asm.dof)
end

"""
$(TYPEDSIGNATURES)
Assembles the residual into a cached ```PVector``` which is returned.
The same object is updated in place on every call.
"""
function FEC.residual(asm::PSparseMatrixAssembler)
	plan = asm.residual_plan
	_foreach_part(
		_pack_residual!, asm.residual_own, asm.local_assemblers,
		asm.dof.own_unknown_to_field, plan.snd_field, plan.exchange.buffer_snd
	)
	_ghost_exchange!(plan.exchange)
	_foreach_part(_unpack_residual!, asm.residual_own, plan.rcv_own, plan.exchange.buffer_rcv)
	return asm.residual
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
# Parameters
#######################################################################
struct PParameters{P}
	local_parameters::P
end

function FEC.create_parameters(
	mesh::PUnstructuredMesh,
	asm::PSparseMatrixAssembler,
	physics,
	props;
	times = nothing,
	kwargs...
)
	# ranks in the same process must not advance the time of each other
	local_parameters = map(mesh.mesh, asm.local_assemblers) do local_mesh, local_asm
		create_parameters(local_mesh, local_asm, physics, props; times = deepcopy(times), kwargs...)
	end
	return PParameters(local_parameters)
end

function FEC.create_parameters(
	meshes::Tuple{PUnstructuredMesh, Vararg{PUnstructuredMesh}},
	asm::PSparseMatrixAssembler,
	physics,
	props;
	times = nothing,
	kwargs...
)
	local_parameters = map(asm.local_assemblers, map(x -> x.mesh, meshes)...) do local_asm, local_meshes...
		create_parameters(local_meshes, local_asm, physics, props; times = deepcopy(times), kwargs...)
	end
	return PParameters(local_parameters)
end

function FEC.update_time!(p::PParameters)
	map(FEC.update_time!, p.local_parameters)
	return nothing
end

function FEC.update_bc_values!(p::PParameters, asm::PSparseMatrixAssembler)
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
for f in (:assemble_vector_neumann_bc!, :assemble_vector_robin_bc!, :assemble_matrix_robin_bc!)
	@eval function FEC.$f(asm::PSparseMatrixAssembler, u, p::PParameters)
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
	if pp.epu_on_close
		PartitionedArrays.barrier(pp.ranks)
		map_main(pp.ranks) do rank
			epu(pp.output_file * ".$(pp.num_ranks).$(rank - 1)")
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
		output_file_temp = output_file * ".$(num_ranks).$(rank - 1)"
		return PostProcessor(local_mesh, output_file_temp, args...; kwargs...)
	end
	return PPostProcessor(epu_on_close, num_ranks, output_file, pp, mesh.ranks)
end

end # module
