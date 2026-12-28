# julia --project=envs/plot plot.jl [TSV] [PNG]: draws the figure of the documentation
using CairoMakie, Statistics
const TSV = get(ARGS, 1, joinpath(@__DIR__, "results", "time.tsv"))
const PNG = get(ARGS, 2, joinpath(@__DIR__, "..", "..", "src", "assets", "performance_total.png"))

const PACKAGES = ["FEC in-place" => "This package, in-place", "FEC default" => "This package, default",
                  "FinEtools" => "FinEtools", "Ferrite" => "Ferrite", "LowLevelFEM" => "LowLevelFEM", "Gridap" => "Gridap"]
const BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
const VIOLET, MAGENTA = "#6a4ce2", "#ee7fac"
const BOTH = Makie.LinePattern(; direction = Vec2f(1, 1), width = 5, tilesize = (12, 12),
                               linecolor = AQUA, backgroundcolor = ORANGE)
const INK, MUTED = "#191919", "#666666"

data = Dict{NTuple{3, String}, Vector{Float64}}()
for line in eachline(TSV)
    pkg, mesh, key, val = split(line, '\t')
    push!(get!(data, (pkg, mesh, key), Float64[]), parse(Float64, val))
end
avg(pkg, mesh, key) = mean(data[pkg, mesh, key])

# the rest of the run time, less than 1%, is only in the total
function runtime(pkg, mesh)
    r, k, l = (avg(pkg, mesh, key) for key in ("residual", "stiffness", "linsolve"))
    # LowLevelFEM computes both in one call
    pkg == "LowLevelFEM" && return [l => BLUE, r + k => BOTH]
    return [l => BLUE, k => ORANGE, r => AQUA]
end
startup(pkg) = [mean(avg(pkg, m, key) for m in ("hex8", "hex16", "hex24")) => color
                for (key, color) in ("load" => VIOLET, "compile" => MAGENTA)]

label(x) = string(x < 10 ? round(x; digits = 1) : round(Int, x), " s")

function panel!(pos, title, parts, totals; names)
    ys = length(parts):-1:1
    ax = Axis(pos; title, titlealign = :left, titlesize = 17, titlecolor = INK, xlabel = "Seconds, each panel has its own scale",
              xlabelcolor = MUTED, xticklabelcolor = MUTED, yticklabelcolor = INK,
              yticks = (ys, last.(PACKAGES)), yticklabelsvisible = names, yticksvisible = false, ygridvisible = false,
              topspinevisible = false, rightspinevisible = false, leftspinevisible = false)
    for (y, part, total) in zip(ys, parts, totals)
        x = 0.0
        for (width, color) in part
            barplot!(ax, [y], [x + width]; fillto = x, direction = :x, width = 0.6, color = color,
                     strokecolor = :white, strokewidth = 1.5)
            x += width
        end
        text!(ax, total, y; text = label(total), align = (:left, :center), offset = (6, 0), color = INK, fontsize = 14)
    end
    xlims!(ax, 0, 1.17 * maximum(totals)); ylims!(ax, 0.4, length(parts) + 0.6)
end

fig = Figure(; size = (1100, 760), fontsize = 14)
swatch(color) = PolyElement(; color)
legend!(pos, title, entries) = Legend(pos, [PolyElement(; color) for (color, _) in entries], last.(entries), title;
    orientation = :horizontal, titleposition = :left, framevisible = false, halign = :left, tellwidth = false,
    tellheight = true, padding = (0, 0, 0, 0), labelsize = 14, titlesize = 14, patchsize = (18, 12), colgap = 14, titlegap = 10)
legend!(fig[1, 1:2], "Run time", [BLUE => "Linear solver, same for all", ORANGE => "Stiffness", AQUA => "Residual",
                                  BOTH => "Stiffness and residual in one call"])
legend!(fig[2, 1:2], "Startup", [VIOLET => "Loading the package", MAGENTA => "Compiling"])
for (n, pos) in ((8, (3, 1)), (16, (3, 2)), (24, (4, 1)))
    panel!(fig[pos...], "Run time of 100 steps, $(n)³ mesh", [runtime(p, "hex$n") for (p, _) in PACKAGES],
           [avg(p, "hex$n", "run") for (p, _) in PACKAGES]; names = pos[2] == 1)
end
parts = [startup(p) for (p, _) in PACKAGES]
panel!(fig[4, 2], "Startup, once per session", parts, map(p -> sum(first, p), parts); names = false)
rowgap!(fig.layout, 18); rowgap!(fig.layout, 1, 6); colgap!(fig.layout, 24)
save(PNG, fig; px_per_unit = 2)
