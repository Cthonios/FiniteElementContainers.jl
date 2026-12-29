# Plotting helpers for values in the elements of a mesh of triangles

using CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 1.5)

_blocks(mesh) = map(name -> mesh.element_conns[name], mesh.element_block_names)
_point(mesh, n) = Point2f(mesh.nodal_coords[1, n], mesh.nodal_coords[2, n])

"""
Color each triangle by its entry of `vals`, with the elements numbered over all blocks.
"""
function plot_elements!(ax, mesh, vals; kwargs...)
    nodes = mapreduce(vec, vcat, _blocks(mesh))
    faces = [Makie.GLTriangleFace(n, n + 1, n + 2) for n in 1:3:length(nodes)]
    return mesh!(
        ax, [_point(mesh, n) for n in nodes], faces;
        color = repeat(vals; inner = 3), shading = NoShading, kwargs...
    )
end

"""
Average at each node over the values of its elements.
"""
function average_at_nodes(mesh, vals)
    conns = reduce(hcat, _blocks(mesh))
    sums, counts = zeros(size(mesh.nodal_coords, 2)), zeros(size(mesh.nodal_coords, 2))
    for e in axes(conns, 2), n in conns[:, e]
        sums[n] += vals[e]
        counts[n] += 1
    end
    return sums ./ counts
end

"""
Linear interpolation of values at the nodes on the grid `xs × ys`, `NaN` outside of the mesh.
"""
function sample(mesh, nodal, xs, ys)
    grid = fill(NaN, length(xs), length(ys))
    for conn in eachcol(reduce(hcat, _blocks(mesh)))
        a, b, c = map(n -> _point(mesh, n), conn)
        area = (b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2])
        x_min, x_max = extrema((a[1], b[1], c[1])) .+ (-1e-6, 1e-6)
        y_min, y_max = extrema((a[2], b[2], c[2])) .+ (-1e-6, 1e-6)
        for i in searchsortedfirst(xs, x_min):searchsortedlast(xs, x_max),
            j in searchsortedfirst(ys, y_min):searchsortedlast(ys, y_max)

            x, y = xs[i], ys[j]
            λ_b = ((x - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (y - a[2])) / area
            λ_c = ((b[1] - a[1]) * (y - a[2]) - (x - a[1]) * (b[2] - a[2])) / area
            λ = (1 - λ_b - λ_c, λ_b, λ_c)
            minimum(λ) > -1e-4 && (grid[i, j] = sum(λ .* nodal[conn]))
        end
    end
    return grid
end
