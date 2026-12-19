const T0 = time_ns()
using LowLevelFEM, ForwardDiff, StaticArrays
const T1 = time_ns()
include("common.jl")
# g holds the rows of the displacement gradient
@inline function piola(g)
    F = SMatrix{3,3}(1 + g[1], g[4], g[7], g[2], 1 + g[5], g[8], g[3], g[6], 1 + g[9])
    Fit = inv(F)'
    P = μ_*(F - Fit) + (λ_*log(det(F)))*Fit
    return SVector{9}(P[1,1], P[1,2], P[1,3], P[2,1], P[2,2], P[2,3], P[3,1], P[3,2], P[3,3])
end
function load()
    gmsh.isInitialized() == 1 || gmsh.initialize(["gmsh", "-v", "0"])
    gmsh.clear(); gmsh.open(MESHFILE)
    return nothing
end
function build(_)
    U = Field([Material("domain"; E = E_, ν = ν_)]; type = :VectorField, dim = 3, fieldName = :u)
    tags, X, _ = gmsh.model.mesh.getNodes(); @assert tags == 1:length(tags)
    u = vectorField(U, "domain", [(x, y, z) -> u0((x, y, z))[c] for c in 1:3])
    a0 = zeros(ndofs(U)); for n in eachindex(tags), c in 1:3; a0[3(n-1)+c] = u0(view(X, 3n-2:3n))[c]; end
    fr = freeDoFs(U, [BoundaryCondition(n; field = U, ux = 0.0, uy = 0.0, uz = 0.0) for n in ("x0", "x1")])
    P = Nonlinear(piola); G = Grad(U); cache = AssemblyCache()
    Kl = Ref{Any}(nothing); xl = zeros(0)
    function both(x)
        @views u.a[fr, 1] .= x
        ∫(G' ⋅ P(G(u)); Ω = "domain", cache = cache)
    end
    u.a[:, 1] .= a0
    # every assembly gives the residual and tangent, so the tangent is kept for the next K(x)
    R(x) = ((r, k) = both(x); Kl[] = k.A; xl = copy(x); r.a[fr, 1])
    function K(x)
        k = Kl[] !== nothing && xl == x ? Kl[] : both(x)[2].A
        Kl[] = nothing
        return k[fr, fr]
    end
    d1 = [3(n-1)+1 for n in eachindex(tags) if abs(X[3n-2] - 1) < 1e-8]; fx = setdiff(1:length(a0), fr)
    setload!(x, t) = (u.a[fx, 1] .= 0.0; u.a[d1, 1] .= 0.1t; Kl[] = nothing; x)
    full(x) = (u.a[fr, 1] .= x; vec(copy(u.a)))
    return (; setload!, x0 = () -> a0[fr], K, R, full, free = identity)
end
report("LowLevelFEM", load, build, T0, T1)
