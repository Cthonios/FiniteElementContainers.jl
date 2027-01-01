module T8codeExt

import FiniteElementContainers: GmshMesh, T8codeMesh
using DocStringExtensions
using FiniteElementContainers
using Gmsh: gmsh
using LinearAlgebra
using ReferenceFiniteElements
using StaticArrays
using T8code
using T8code: MPI
using T8code.Libt8: SC_LP_ERROR, sc_init

"""
$(TYPEDEF)
Owns a reference to a t8code forest. Freeing a forest is collective, but the garbage
collector runs at different times on each rank. It therefore only sets `is_dead`, and
[`_free_forests`](@ref) frees the forest later.
"""
mutable struct Forest
    pointer::Ptr{t8_forest}
    comm::MPI.Comm
    is_dead::Threads.Atomic{Bool}

    function Forest(pointer::Ptr{t8_forest}, comm::MPI.Comm)
        forest = new(pointer, comm, Threads.Atomic{Bool}(false))
        push!(FORESTS, (pointer, comm, forest.is_dead))
        finalizer(f -> f.is_dead[] = true, forest)
        return forest
    end
end

# all forests that are not freed, in the order they were created, which is the same on all ranks
const FORESTS = Tuple{Ptr{t8_forest}, MPI.Comm, Threads.Atomic{Bool}}[]

"""
$(TYPEDSIGNATURES)
Frees the forests that no rank of `comm` uses anymore. Collective.
"""
function _free_forests(comm::MPI.Comm)
    ids = findall(((_, c, _),) -> c == comm, FORESTS)
    isempty(ids) && return nothing
    # Each forest has MPI windows, of which there are only about 2000, but the garbage
    # collector does not know that.
    length(ids) % 64 == 0 && GC.gc()
    is_dead = MPI.Allreduce(Bool[FORESTS[i][3][] for i in ids], MPI.LAND, comm)
    foreach(i -> t8_forest_unref(Ref(FORESTS[i][1])), ids[is_dead])
    deleteat!(FORESTS, ids[is_dead])
    return nothing
end

"""
$(TYPEDEF)
$(TYPEDFIELDS)
The Gmsh mesh `mesh` of triangles (`N = 3`) or tetrahedra (`N = 4`) with one t8code tree per
element. Every rank has all of it. t8code only knows the vertices of the elements, all other
nodes are added in this extension.
"""
struct CoarseMesh{N, M <: UnstructuredMesh}
    comm::MPI.Comm
    mesh::M
    "nodes of `mesh` at the corners of each tree"
    tree_nodes::Vector{SVector{N, Int}}
    "element of each tree and its block"
    tree_elems::Vector{Int}
    tree_blocks::Vector{Int}
    "nodes in the middle of the edges, by the sorted nodes at the ends. Empty for linear elements"
    edge_nodes::Dict{NTuple{2, Int}, Int}
    "node numbers without the nodes that are not in an element, which are 0"
    node_ids::Vector{Int}
    "vertices, edges and faces that are in each side set, as sorted nodes after zeros"
    sideset_entities::Dict{String, Set{SVector{N, Int}}}
end

# Barycentric coordinates in a tree. They are multiples of 2^-level and therefore
# exact, and so are the midpoints computed from them.
const Vertices{N} = SVector{N, SVector{N, Float64}}

# Tree and range of the finest possible leaves that a leaf covers on the space-filling curve
const LeafRange = Tuple{Int, UInt64, UInt64}

"""
$(TYPEDEF)
$(TYPEDFIELDS)
The part of a refined mesh on one rank. Elements are numbered as in the mesh of the rank.
"""
struct ForestMesh{N, M <: UnstructuredMesh}
    forest::Forest
    coarse::CoarseMesh{N, M}
    leaf_ranges::Vector{LeafRange}
    "leaf that each element is in"
    elem_leaves::Vector{Int}
    "vertices of each element in its tree"
    elem_vertices::Vector{Vertices{N}}
    "id of the first element minus 1"
    elem_offset::Int
end

const T8codeFile{N, M} = FileMesh{ForestMesh{N, M}, T8codeMesh}

FiniteElementContainers.num_dimensions(::T8codeFile{N}) where N = N - 1

FiniteElementContainers.copy_mesh(mesh, file_2::String, ::Type{T8codeMesh}) =
    FiniteElementContainers.write_to_file(mesh, file_2)

function _initialize()
    MPI.Initialized() || MPI.Init()
    if t8_get_package_id() < 0
        sc_init(MPI.COMM_SELF, 0, 0, C_NULL, SC_LP_ERROR)
        t8_init(SC_LP_ERROR)
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

Reads a `.geo` or `.msh` file of linear or quadratic triangles or tetrahedra into a t8code
forest. Use `refine` and `coarsen` to change the mesh.

The elements are distributed over the ranks of `comm`, and each rank gets the mesh of its own.
This function, `refine`, `coarsen` and `transfer_field!` are collective. With PartitionedArrays,
use `UnstructuredMesh(T8codeMesh(), file_name, num_ranks, ranks)` instead of `comm`.
"""
function FiniteElementContainers.UnstructuredMesh(
    ::T8codeMesh, file_name::String; comm::MPI.Comm = MPI.COMM_SELF, kwargs...
)
    _initialize()
    # the other ranks need not have the file
    result = MPI.Comm_rank(comm) > 0 ? nothing : try
        _read_gmsh(file_name; kwargs...)
    catch e
        MPI.Comm_size(comm) == 1 && rethrow()
        e
    end
    result = MPI.bcast(result, comm)
    result isa Exception && throw(result)
    mesh, msh = result
    # function barrier
    return _forest_mesh(file_name, msh, mesh, comm, Val(size(mesh.nodal_coords, 1) + 1))
end

# the mesh and a file of its linear elements that t8code can read
function _read_gmsh(file_name; kwargs...)
    file = FileMesh(GmshMesh(), file_name)
    try
        mesh = UnstructuredMesh(file; kwargs...)
        _check_element_types(mesh)
        gmsh.model.mesh.setOrder(1)
        for (option, value) in (
            ("MshFileVersion", 4.1), ("Binary", 0), ("SaveAll", 0), ("SaveParametric", 0)
        )
            gmsh.option.setNumber("Mesh.$option", value)
        end
        msh = mktempdir() do dir
            gmsh.write(joinpath(dir, "mesh.msh"))
            read(joinpath(dir, "mesh.msh"), String)
        end
        return mesh, msh
    finally
        FiniteElementContainers.finalize(file)
    end
end

function _check_element_types(mesh)
    isempty(block_names(mesh)) && throw(ArgumentError(
        "The mesh has no element blocks. Add a physical group for them."
    ))
    for name in block_names(mesh)
        type = mesh.element_types[name]
        type in ("Tri3", "Tri6", "Tet4", "Tetra10") || throw(ArgumentError(
            "T8codeMesh only supports Tri3, Tri6, Tet4 and Tet10 elements but block $name has type $type"
        ))
    end
end

function _forest_mesh(file_name, msh, mesh::M, comm, ::Val{N}) where {M, N}
    cmesh = mktempdir() do dir
        write(joinpath(dir, "mesh.msh"), msh)
        t8_cmesh_from_msh_file(joinpath(dir, "mesh"), 0, comm, N - 1, 0, 0)
    end
    cmesh == C_NULL && error("t8code failed to read the mesh of $file_name")

    # Gmsh numbers and writes the elements in the same order
    ids = reduce(vcat, FiniteElementContainers.block_id_maps(mesh))
    conns = reduce(hcat, FiniteElementContainers.block_conns(mesh))
    blocks = reduce(vcat, fill(b, length(e)) for (b, e) in enumerate(FiniteElementContainers.block_id_maps(mesh)))
    perm = sortperm(ids)
    if t8_cmesh_get_num_trees(cmesh) != length(ids)
        t8_cmesh_destroy(Ref(cmesh))
        error("t8code did not read the same elements of $file_name as Gmsh. " *
              "Each element has to be in exactly one physical group.")
    end
    tree_nodes = map(enumerate(perm)) do (tree, e)
        vertices = Ptr{Float64}(t8_cmesh_get_tree_vertices(cmesh, tree - 1))
        _tree_nodes(vertices, SVector{N, Int}(@view conns[1:N, e]), mesh.nodal_coords)
    end
    node_ids = zeros(Int, size(mesh.nodal_coords, 2))
    node_ids[conns] .= 1
    node_ids .*= cumsum(node_ids)
    coarse = CoarseMesh{N, M}(
        comm, mesh, tree_nodes, ids[perm], blocks[perm], _edge_nodes(conns, Val(N)), node_ids,
        _sideset_entities(mesh, size(conns, 1), Val(N))
    )
    _free_forests(comm)
    forest = Forest(t8_forest_new_uniform(cmesh, t8_scheme_new_default(), 0, 0, comm), comm)
    return _conforming_mesh(file_name, forest, coarse)
end

function _sideset_entities(mesh, n_nodes, ::Val{N}) where N
    n_side_nodes = size(boundary_dofs(n_nodes == N ? _element(Val(N)) : _quadratic_element(Val(N))), 1)
    return Dict(map(collect(values(mesh.sideset_names))) do name
        entities = Set{SVector{N, Int}}()
        for side in eachcol(reshape(mesh.sideset_side_nodes[name], n_side_nodes, :))
            # all subsets of the vertices of the side
            for bits in 1:2^(N - 1) - 1
                push!(entities, sort(SVector{N, Int}(ntuple(
                    i -> i < N && isodd(bits >> (i - 1)) ? side[i] : 0, Val(N)
                ))))
            end
        end
        name => entities
    end)
end

function _edge_nodes(conns, ::Val{N}) where N
    edge_nodes = Dict{NTuple{2, Int}, Int}()
    size(conns, 1) == N && return edge_nodes
    for conn in eachcol(conns), (k, (i, j)) in enumerate(eachcol(edge_vertices(_element(Val(N)))))
        edge_nodes[minmax(conn[i], conn[j])] = conn[N + k]
    end
    return edge_nodes
end

# t8code swaps the vertices of some elements and the file has rounded coordinates
function _tree_nodes(vertices, nodes::SVector{N, Int}, X) where N
    dist2(i, n) = sum(d -> abs2(unsafe_load(vertices, 3 * (i - 1) + d) - X[d, n]), 1:N - 1)
    tree_nodes = SVector{N, Int}(ntuple(i -> argmin(n -> dist2(i, n), nodes), Val(N)))
    size2 = sum(d -> abs2(X[d, nodes[1]] - X[d, nodes[2]]), 1:N - 1)
    matches = allunique(tree_nodes) && all(i -> dist2(i, tree_nodes[i]) < 1e-12 * size2, 1:N)
    matches || error("The elements of t8code and Gmsh are in a different order")
    return tree_nodes
end

"""
$(TYPEDSIGNATURES)

New mesh where the elements with the ids `elements`, by default all of them, are
split into 4 triangles or 8 tetrahedra. The original mesh is still valid.

Neighbors are split as well where needed to keep the mesh conforming. An element
that only exists for this reason is replaced by the children of the t8code
element it is part of, so the element quality does not degrade with repeated
refinement.

The elements with the ids `coarsen_elements` are coarsened as in `coarsen`, unless they
are also in an element that is refined. The elements are distributed evenly over the
ranks again. Each rank passes the ids of its own elements.
"""
function FiniteElementContainers.refine(
    mesh::UnstructuredMesh{<:T8codeFile{N}}, elements = mesh.element_id_map;
    coarsen_elements = Int[]
) where N
    (; forest, coarse, leaf_ranges, elem_leaves, elem_offset) = mesh.mesh_obj.mesh_obj
    _free_forests(coarse.comm)
    # a leaf is coarsened if all elements in it are
    keep = trues(length(elem_leaves))
    keep[coarsen_elements .- elem_offset] .= false
    flags = fill(Cint(-1), length(leaf_ranges))
    flags[elem_leaves[keep]] .= 0
    flags[elem_leaves[elements .- elem_offset]] .= 1
    return _conforming_mesh(mesh.mesh_obj.file_name, _adapt(forest, flags, Val(N)), coarse)
end

"""
$(TYPEDSIGNATURES)

New mesh where the elements with the ids `elements`, by default all of them, are merged
into the t8code elements they were refined from, by one level. This needs all elements
that came from the same one, so the others are not changed. Neither are elements that are
needed to keep the mesh conforming, and those of the original mesh are never merged.
"""
function FiniteElementContainers.coarsen(
    mesh::UnstructuredMesh{<:T8codeFile}, elements = mesh.element_id_map
)
    return refine(mesh, Int[]; coarsen_elements = elements)
end

function _adapt_callback(forest, forest_from, tree, _, leaf, _, is_family, n_leaves, _)::Cint
    flags = Ptr{Cint}(t8_forest_get_user_data(forest))
    offset = t8_forest_get_tree_element_offset(forest_from, tree) + leaf
    is_family != 0 && all(i -> unsafe_load(flags, offset + i) < 0, 1:n_leaves) && return -1
    return max(unsafe_load(flags, offset + 1), Cint(0))
end

# Refines the leaves with a positive flag and coarsens the families with only negative ones
function _adapt(forest::Forest, flags::Vector{Cint}, ::Val{N}) where N
    GC.@preserve forest flags begin
        # t8code takes ownership of one reference
        t8_forest_ref(forest.pointer)
        callback = @t8_adapt_callback(_adapt_callback)
        pointer = t8_forest_new_adapt(forest.pointer, callback, 0, 0, Base.pointer(flags))
    end
    MPI.Comm_size(forest.comm) == 1 && return Forest(pointer, forest.comm)

    offset = _partition_offset(first(_leaves(pointer, Val(N))), forest.comm, Val(N))
    new_forest = Ref{Ptr{t8_forest}}(C_NULL)
    t8_forest_init(new_forest)
    t8_forest_set_partition(new_forest[], pointer, 0)
    t8_forest_set_partition_offset(new_forest[], offset)
    t8_forest_commit(new_forest[])
    return Forest(new_forest[], forest.comm)
end

# Number of leaves before those of this rank in an even partition that has families on one
# rank, since t8code only coarsens these. Its own option for this crashes in t8code_jll 4.0.1.
function _partition_offset(ranges::Vector{LeafRange}, comm, ::Val{N}) where N
    n_family = 2^(N - 1)
    n_ranks, offset = MPI.Comm_size(comm), _offset(length(ranges), comm)
    n_leaves = MPI.Allreduce(length(ranges), +, comm)
    ideal = [r * n_leaves ÷ n_ranks for r in 0:n_ranks - 1]
    # a family that is split is within these leaves
    near = [
        (i, ranges[i - offset]) for i in unique!(reduce(vcat, [o - n_family + 2:o + n_family for o in ideal]))
        if i - offset in eachindex(ranges)
    ]
    counts = MPI.Allgather(Cint(length(near)), comm)
    all_near = Vector{eltype(near)}(undef, sum(counts))
    MPI.Allgatherv!(near, MPI.VBuffer(all_near, counts), comm)
    leaves = Dict(all_near)

    first_leaf = ideal[MPI.Comm_rank(comm) + 1] + 1
    haskey(leaves, first_leaf) || return first_leaf - 1
    tree, first, last = leaves[first_leaf]
    size = last - first + 1
    child = Int((first ÷ size) % n_family)
    start = first - child * size
    is_family = all(0:n_family - 1) do i
        get(leaves, first_leaf - child + i, nothing) == (tree, start + i * size, start + (i + 1) * size - 1)
    end
    return is_family ? first_leaf - child - 1 : first_leaf - 1
end

_barycentric(x, ::Val{3}) = SVector{3, Float64}(1 - x[1], x[1] - x[2], x[2])
_barycentric(x, ::Val{4}) = SVector{4, Float64}(1 - x[1], x[1] - x[3], x[3] - x[2], x[2])

_leaves(forest::Forest, n::Val) = GC.@preserve forest _leaves(forest.pointer, n)

function _leaves(ptr::Ptr{t8_forest}, ::Val{N}) where N
    ranges = LeafRange[]
    leaves = Vertices{N}[]
    x = zeros(Float64, 3)
    scheme = t8_forest_get_scheme(ptr)
    for tree in 0:t8_forest_get_num_local_trees(ptr) - 1
        class = t8_forest_get_tree_class(ptr, tree)
        max_level = t8_element_get_maxlevel(scheme, class)
        for e in 0:t8_forest_get_tree_num_leaf_elements(ptr, tree) - 1
            leaf = t8_forest_get_leaf_element_in_tree(ptr, tree, e)
            first = UInt64(t8_element_get_linear_id(scheme, class, leaf, max_level))
            n = UInt64(1) << ((N - 1) * (max_level - t8_element_get_level(scheme, class, leaf)))
            push!(ranges, (t8_forest_global_tree_id(ptr, tree) + 1, first, first + (n - 1)))
            push!(leaves, Vertices{N}(ntuple(Val(N)) do i
                t8_element_get_vertex_reference_coords(scheme, class, leaf, i - 1, x)
                _barycentric(x, Val(N))
            end))
        end
    end
    return ranges, leaves
end

# The same for all trees that share the point: the coarse nodes of the edge, face
# or element it is in, with their coordinates.
const NodeKey{N} = SVector{N, Tuple{Int, Float64}}

function _node_key(nodes::SVector{N, Int}, x::SVector{N, Float64}) where N
    return sort(NodeKey{N}(ntuple(i -> iszero(x[i]) ? (0, 0.) : (nodes[i], x[i]), Val(N))))
end

# Sends items[r] to rank r - 1. Also returns the number of items from each rank.
function _exchange(items::Vector{Vector{T}}, comm) where T
    n_snd = Cint.(length.(items))
    n_rcv = MPI.Alltoall(MPI.UBuffer(n_snd, 1), comm)
    rcv = Vector{T}(undef, sum(n_rcv))
    MPI.Alltoallv!(MPI.VBuffer(reduce(vcat, items), n_snd), MPI.VBuffer(rcv, n_rcv), comm)
    return rcv, n_rcv
end

# Every key has a home, which is a rank that all others can compute. Ranks that share a node
# find out about it there, so no rank needs to know its neighbors.
function _by_home(keys, comm)
    ids = [Int[] for _ in 1:MPI.Comm_size(comm)]
    for (i, key) in enumerate(keys)
        push!(ids[mod1(hash(key), length(ids))], i)
    end
    return ids
end

# f gives the answers for all keys that have this rank as their home
function _ask_home(f, keys, comm)
    ids = _by_home(keys, comm)
    questions, n = _exchange([keys[i] for i in ids], comm)
    answers = f(questions)
    ends = cumsum(n)
    replies, _ = _exchange([answers[(e - m + 1):e] for (e, m) in zip(ends, n)], comm)
    return invpermute!(replies, reduce(vcat, ids))
end

# The vertices of the leaves, and those on other ranks that are inside of their edges and faces
function _find_vertices((; tree_nodes, comm)::CoarseMesh{N}, ranges, leaves, edges) where N
    vertices = Set{NodeKey{N}}()
    for ((tree, _, _), leaf) in zip(ranges, leaves), x in leaf
        push!(vertices, _node_key(tree_nodes[tree], x))
    end
    MPI.Comm_size(comm) == 1 && return vertices

    all_keys = collect(vertices)
    at_home = Set(first(_exchange([all_keys[i] for i in _by_home(all_keys, comm)], comm)))
    function find!(points)
        keys = NodeKey{N}[]
        for ((tree, _, _), leaf) in zip(ranges, leaves), x in points(tree_nodes[tree], leaf)
            push!(keys, _node_key(tree_nodes[tree], x))
        end
        filter!(!in(vertices), unique!(keys))
        union!(vertices, keys[_ask_home(qs -> Bool[q in at_home for q in qs], keys, comm)])
    end
    find!((_, leaf) -> [_midpoint(leaf[i], leaf[j]) for (i, j) in eachcol(edges)])
    # these can only exist next to the ones above
    find!() do nodes, leaf
        hanging = _hanging_edges(x -> _node_key(nodes, x) in vertices, leaf, edges)
        mids = [_midpoint(leaf[i], leaf[j]) for (i, j) in hanging]
        points = [_midpoint(leaf[i], mid) for (edge, mid) in zip(hanging, mids) for i in edge]
        length(mids) == 3 && append!(points, _midpoint.(mids, mids[SVector{3, Int}(2, 3, 1)]))
        points
    end
    return vertices
end

# Ids of the nodes, which are the same on all ranks. The nodes of the coarse mesh come first.
function _global_node_ids((; comm, node_ids, edge_nodes)::CoarseMesh, keys)
    ids = [n == typemax(Int) ? 0 : node_ids[n] for n in (_coarse_node(key, edge_nodes) for key in keys)]
    new = findall(iszero, ids)
    ids[new] = _ask_home(keys[new], comm) do questions
        at_home = Dict{eltype(keys), Int}()
        numbers = Int[get!(at_home, key, length(at_home) + 1) for key in questions]
        numbers .+ maximum(node_ids) .+ _offset(length(at_home), comm)
    end
    return ids
end

# sum of n over the ranks before this one
_offset(n::Int, comm) = MPI.Scan(n, +, comm) - n

function _coarse_node(key::NodeKey{N}, edge_nodes) where N
    (a, x), (b, y) = key[N - 1], key[N]
    y == 1 && return b
    return x == y == 0.5 ? get(edge_nodes, (a, b), typemax(Int)) : typemax(Int)
end

# Uses the shape functions of the coarse element, so the refined elements have
# exactly the same shape as the coarse one. Only depends on the nodes in the key,
# which all elements that share the point have.
function _add_coordinates!(x_out, key::NodeKey{N}, X, edge_nodes) where N
    for (i, (a, x)) in enumerate(key)
        a == 0 && continue
        x_out .+= (isempty(edge_nodes) ? x : x * (2 * x - 1)) .* @view X[:, a]
        isempty(edge_nodes) && continue
        for (b, y) in key[i + 1:N]
            x_out .+= 4 * x * y .* @view X[:, edge_nodes[(a, b)]]
        end
    end
    return nothing
end

_element(::Val{3}) = Tri{Lagrange, 1}()
_element(::Val{4}) = Tet{Lagrange, 1}()
_quadratic_element(::Val{3}) = Tri{Lagrange, 2}()
_quadratic_element(::Val{4}) = Tet{Lagrange, 2}()

_midpoint(a, b) = (a + b) / 2

# local vertices of the edges with a node in the middle
function _hanging_edges(is_vertex, vertices, edges)
    return [(i, j) for (i, j) in eachcol(edges) if is_vertex(_midpoint(vertices[i], vertices[j]))]
end

# The leaves are closed like in red-green refinement: only leaves with up to two
# hanging edges, or with a single refined face, are split into fewer elements
# than their children.
function _needs_refinement(is_vertex, vertices::Vertices{N}, edges) where N
    hanging = _hanging_edges(is_vertex, vertices, edges)
    isempty(hanging) && return false
    is_hanging(a, b) = is_vertex(_midpoint(a, b))
    for (i, j) in hanging
        mid = _midpoint(vertices[i], vertices[j])
        (is_hanging(vertices[i], mid) || is_hanging(mid, vertices[j])) && return true
    end
    length(hanging) <= 2 && return false
    (N == 4 && _is_face(hanging)) || return true
    a, b, c = map(((i, j),) -> _midpoint(vertices[i], vertices[j]), hanging)
    return is_hanging(a, b) || is_hanging(b, c) || is_hanging(c, a)
end

_is_face(edges) = length(edges) == 3 && length(union(edges...)) == 3

# Splits a leaf along its hanging edges. Bisecting at the node with the lowest key first
# makes the elements on both sides of a face agree on its diagonal, also between ranks.
function _split!(elements, is_vertex, nodes, vertices::Vertices{N}, edges) where N
    hanging = _hanging_edges(is_vertex, vertices, edges)
    if isempty(hanging)
        push!(elements, vertices)
    elseif N == 4 && _is_face(hanging)
        face = union(hanging...)
        a, b, c = vertices[face[1]], vertices[face[2]], vertices[face[3]]
        d = vertices[only(setdiff(1:4, face))]
        ab, bc, ca = _midpoint(a, b), _midpoint(b, c), _midpoint(c, a)
        for tri in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
            push!(elements, Vertices{N}(tri..., d))
        end
    else
        i, j = argmin(((i, j),) -> _node_key(nodes, _midpoint(vertices[i], vertices[j])), hanging)
        mid = _midpoint(vertices[i], vertices[j])
        _split!(elements, is_vertex, nodes, setindex(vertices, mid, i), edges)
        _split!(elements, is_vertex, nodes, setindex(vertices, mid, j), edges)
    end
    return nothing
end

function _conforming_mesh(file_name, forest::Forest, coarse::CoarseMesh{N, M}) where {N, M}
    (; comm, mesh, tree_nodes, tree_blocks, edge_nodes) = coarse
    edges = edge_vertices(_element(Val(N)))
    ranges, leaves = _leaves(forest, Val(N))
    vertices = _find_vertices(coarse, ranges, leaves, edges)
    is_vertex(tree) = x -> _node_key(tree_nodes[tree], x) in vertices

    # This never refines past the finest level so it ends
    while true
        flags = Cint[_needs_refinement(is_vertex(r[1]), leaf, edges) for (r, leaf) in zip(ranges, leaves)]
        MPI.Allreduce(any(!iszero, flags), |, comm) || break
        old_forest, forest = forest, _adapt(forest, flags, Val(N))
        old_forest.is_dead[] = true
        ranges, leaves = _leaves(forest, Val(N))
        vertices = _find_vertices(coarse, ranges, leaves, edges)
    end

    # elements of each block
    names = block_names(mesh)
    block_elems = [Vertices{N}[] for _ in names]
    block_leaves = [Int[] for _ in names]
    for (l, ((tree, _, _), leaf)) in enumerate(zip(ranges, leaves))
        b = tree_blocks[tree]
        _split!(block_elems[b], is_vertex(tree), tree_nodes[tree], leaf, edges)
        append!(block_leaves[b], fill(l, length(block_elems[b]) - length(block_leaves[b])))
    end
    elem_vertices, elem_leaves = reduce(vcat, block_elems), reduce(vcat, block_leaves)

    ids = Dict{NodeKey{N}, Int}()
    conn = Matrix{Int}(undef, isempty(edge_nodes) ? N : N + size(edges, 2), length(elem_leaves))
    for (e, l) in enumerate(elem_leaves)
        nodes = tree_nodes[ranges[l][1]]
        elem_vertices[e] = _orient(elem_vertices[e], nodes, mesh.nodal_coords)
        for (i, x) in enumerate(_element_nodes(elem_vertices[e], edges, size(conn, 1)))
            conn[i, e] = get!(() -> length(ids) + 1, ids, _node_key(nodes, x))
        end
    end
    keys = Vector{NodeKey{N}}(undef, length(ids))
    foreach(((key, id),) -> keys[id] = key, ids)
    node_id_map = _global_node_ids(coarse, keys)
    perm = sortperm(node_id_map)
    keys, node_id_map = keys[perm], node_id_map[perm]
    conn = invperm(perm)[conn]
    X = zeros(Float64, N - 1, length(keys))
    foreach((key, x) -> _add_coordinates!(x, key, mesh.nodal_coords, edge_nodes), keys, eachcol(X))

    offset = _offset(length(elem_leaves), comm)
    elem_ids = collect(offset .+ eachindex(elem_leaves))
    ends = cumsum(length.(block_elems))
    blocks = Dict(name => (e - length(elems) + 1):e for (name, e, elems) in zip(names, ends, block_elems))

    sset_elems, sset_sides, sset_nodes, sset_side_nodes =
        _sidesets(coarse, ranges, elem_leaves, elem_vertices, conn, keys)
    foreach(elems -> elems .+= offset, values(sset_elems))
    file = T8codeFile{N, M}(
        file_name, ForestMesh{N, M}(forest, coarse, ranges, elem_leaves, elem_vertices, offset)
    )
    return UnstructuredMesh(
        file, H1Field(X),
        names, mesh.element_block_names_map, mesh.element_types,
        Dict(name => conn[:, elems] for (name, elems) in blocks),
        elem_ids, Dict(name => elem_ids[elems] for (name, elems) in blocks), node_id_map,
        # Gmsh makes a node set and a side set from each group
        mesh.nodeset_names, Dict(name => copy(nodes) for (name, nodes) in sset_nodes),
        mesh.sideset_names, sset_elems, sset_nodes, sset_sides, sset_side_nodes
    )
end

# all nodes of an element, those on the edges come after the vertices
function _element_nodes(vertices::Vertices{N}, edges, n_nodes) where N
    return ntuple(n_nodes) do i
        i <= N ? vertices[i] : _midpoint(vertices[edges[1, i - N]], vertices[edges[2, i - N]])
    end
end

function _orient(vertices::Vertices{N}, nodes, X) where N
    x = map(λ -> sum(ntuple(i -> λ[i] * SVector{N - 1, Float64}(@view X[:, nodes[i]]), Val(N))), vertices)
    det(hcat(ntuple(i -> x[i + 1] - x[1], Val(N - 1))...)) > 0 && return vertices
    return vertices[SVector{N, Int}(ntuple(i -> i <= N - 2 ? i : 2 * N - 1 - i, Val(N)))]
end

function _sidesets(
    (; mesh, tree_nodes, tree_elems, edge_nodes, sideset_entities)::CoarseMesh{N},
    ranges, elem_leaves, elem_vertices, conn, keys
) where N
    # the vertices of a side come first
    sides = boundary_dofs(isempty(edge_nodes) ? _element(Val(N)) : _quadratic_element(Val(N)))
    # element and side number of the element sides on each side of a tree, which
    # is identified by the coarse node opposite to it
    tree_sides = Dict{NTuple{2, Int}, Vector{NTuple{2, Int}}}()
    for (e, (vertices, l)) in enumerate(zip(elem_vertices, elem_leaves))
        tree = ranges[l][1]
        for (s, side) in enumerate(eachcol(@view sides[1:N - 1, :])), k in 1:N
            all(i -> iszero(vertices[i][k]), side) || continue
            push!(get!(Vector{NTuple{2, Int}}, tree_sides, (tree, tree_nodes[tree][k])), (e, s))
        end
    end

    elems, side_nums = Dict{String, Vector{Int}}(), Dict{String, Vector{Int}}()
    nodes, side_nodes = Dict{String, Vector{Int}}(), Dict{String, Matrix{Int}}()
    trees = Dict(zip(tree_elems, eachindex(tree_elems)))
    for name in values(mesh.sideset_names)
        set = NTuple{2, Int}[]
        coarse_sides = reshape(mesh.sideset_side_nodes[name], size(sides, 1), :)
        for (elem, side) in zip(mesh.sideset_elems[name], eachcol(coarse_sides))
            tree = trees[elem]
            append!(set, get(tree_sides, (tree, only(setdiff(tree_nodes[tree], side))), ()))
        end
        sort!(set)
        elems[name], side_nums[name] = first.(set), last.(set)
        set_nodes = Int[conn[i, e] for (e, s) in set for i in @view sides[:, s]]
        side_nodes[name] = reshape(set_nodes, 1, length(set_nodes))
        # also has the nodes of sides that are on other ranks
        nodes[name] = findall(key -> map(first, key) in sideset_entities[name], keys)
    end
    return elems, side_nums, nodes, side_nodes
end

# an element with the values of a field at its nodes
struct Donor{N, NN, NF, T, L}
    range::LeafRange
    vertices::Vertices{N}
    values::SMatrix{NF, NN, T, L}
end

"""
$(TYPEDSIGNATURES)

Sets `u_new` on `new_mesh` to the interpolant of `u_old` on `old_mesh`. Both meshes must come
from the same call to `UnstructuredMesh`, with any refinement and coarsening between them.
Refinement does not change the field, coarsening only keeps the values at the remaining nodes.
"""
function FiniteElementContainers.transfer_field!(
    u_new::H1Field, new_mesh::UnstructuredMesh{<:T8codeFile},
    u_old::H1Field, old_mesh::UnstructuredMesh{<:T8codeFile}
)
    new, old = new_mesh.mesh_obj.mesh_obj, old_mesh.mesh_obj.mesh_obj
    new.coarse === old.coarse || throw(ArgumentError("The meshes are not refined from the same mesh"))
    NF = size(u_old, 1)
    size(u_new, 1) == NF && size(u_new, 2) == length(new_mesh.node_id_map) &&
        size(u_old, 2) == length(old_mesh.node_id_map) ||
        throw(DimensionMismatch("The fields do not match each other or the nodes of the meshes"))
    new_conn, old_conn = map((new_mesh, old_mesh)) do mesh
        reduce(hcat, FiniteElementContainers.block_conns(mesh))
    end
    U = reshape(Array(u_old.data), NF, :)
    U_new = zeros(eltype(u_new), size(u_new))
    # function barrier
    _transfer!(U_new, new, new_conn, U, old, old_conn, Val(size(new_conn, 1)), Val(NF))
    copyto!(u_new.data, vec(U_new))
    return u_new
end

function _transfer!(
    U_new, new::ForestMesh{N}, new_conn, U::Matrix{T}, old::ForestMesh{N}, old_conn, ::Val{NN}, ::Val{NF}
) where {N, T, NN, NF}
    comm = new.coarse.comm
    edges = edge_vertices(_element(Val(N)))
    # Where the leaves of each rank start on the space-filling curve. Those of a rank without
    # leaves start where the ones of the next rank do.
    start = isempty(new.leaf_ranges) ? (typemax(Int), typemax(UInt64)) : first(new.leaf_ranges)[1:2]
    starts = reverse!(accumulate(min, reverse!(MPI.Allgather(start, comm))))

    D = Donor{N, NN, NF, T, NF * NN}
    snd = [D[] for _ in starts]
    for (e, l) in enumerate(old.elem_leaves)
        range = tree, first, last = old.leaf_ranges[l]
        donor = D(range, old.elem_vertices[e], SMatrix{NF, NN, T, NF * NN}(@view U[:, @view old_conn[:, e]]))
        for r in searchsortedlast(starts, (tree, first)):searchsortedlast(starts, (tree, last))
            push!(snd[r], donor)
        end
    end
    donors = sort!(Base.first(_exchange(snd, comm)); by = d -> d.range)
    donor_starts = [d.range[1:2] for d in donors]
    to_element = [inv(SMatrix{N, N, Float64, N * N}(reduce(vcat, d.vertices))) for d in donors]

    is_done = falses(size(U_new, 2))
    for (e, l) in enumerate(new.elem_leaves)
        # leaves are either inside of each other or do not overlap
        tree, first, last = new.leaf_ranges[l]
        i = searchsortedlast(donor_starts, (tree, first))
        candidates = searchsortedfirst(donor_starts, donor_starts[i]):searchsortedlast(donor_starts, (tree, last))
        for (n, x) in zip(@view(new_conn[:, e]), _element_nodes(new.elem_vertices[e], edges, NN))
            is_done[n] && continue
            is_done[n] = true
            d = argmax(d -> minimum(to_element[d] * x), candidates)
            U_new[:, n] = donors[d].values * _shape_functions(to_element[d] * x, edges, Val(NN))
        end
    end
    return nothing
end

function _shape_functions(λ::SVector{N, Float64}, edges, ::Val{NN}) where {N, NN}
    N == NN && return λ
    return SVector{NN, Float64}(ntuple(Val(NN)) do i
        i <= N ? λ[i] * (2 * λ[i] - 1) : 4 * λ[edges[1, i - N]] * λ[edges[2, i - N]]
    end)
end

end # module
