const T0 = time_ns()
using FinEtools, Tensors, Gmsh
const T1 = time_ns()
include("common.jl"); include("materials.jl")
using FinEtools.IntegDomainModule: integrationdata, Jacobianvolume
using FinEtools.FESetModule: gradN!
using FinEtools.MatrixUtilityModule: locjac!
using FinEtools.AssemblyModule: startassembly!, assemble!, makematrix!, makevector!
function readmesh(file)
    Gmsh.initialize(); g = Gmsh.gmsh; g.option.setNumber("General.Terminal", 0); g.open(file)
    tags, c, _ = g.model.mesh.getNodes(); X = zeros(length(tags), 3)
    X[Int.(tags), :] = permutedims(reshape(c, 3, :))
    et, _, nt = g.model.mesh.getElements(3)
    conn = permutedims(reshape(Int.(nt[1]), 8, :))
    fes = FESetH8(conn)
    Gmsh.finalize()
    return (; fens = FENodeSet(X), fes)
end
# finite strain kernel written for this benchmark on the FinEtools core API
struct Work; loc::Matrix{Float64}; J::Matrix{Float64}; X::Matrix{Float64}; U::Matrix{Float64}; G::Matrix{Float64}; dofs::Vector{Int}; end
Work(n) = Work(zeros(1, 3), zeros(3, 3), zeros(n, 3), zeros(n, 3), zeros(n, 3), zeros(Int, 3n))
@inline grd(G, a) = @inbounds Vec{3}((G[a, 1], G[a, 2], G[a, 3]))
@inline function dispgrad(w)
    H = zero(Tensor{2,3,Float64,9})
    for a in axes(w.G, 1); H += Vec{3}((w.U[a, 1], w.U[a, 2], w.U[a, 3])) ⊗ grd(w.G, a); end
    return H
end
function loop(asm, id, geom, u, kernel!, el, w)
    fes = id.fes; npts, Ns, gNp, wt, _ = integrationdata(id)
    for i in 1:count(fes)
        gathervalues_asmat!(geom, w.X, fes.conn[i]); gathervalues_asmat!(u, w.U, fes.conn[i])
        fill!(el, 0.0)
        for j in 1:npts
            locjac!(w.loc, w.J, w.X, Ns[j], gNp[j])
            dV = Jacobianvolume(id, w.J, w.loc, fes.conn[i], Ns[j])*wt[j]
            gradN!(fes, w.G, gNp[j], w.J)
            kernel!(el, w, dV)
        end
        gatherdofnums!(u, w.dofs, fes.conn[i])
        el isa Matrix ? assemble!(asm, el, w.dofs, w.dofs) : assemble!(asm, el, w.dofs)
    end
end
function ke!(ke, w, dV)
    A = tangent(dispgrad(w)); n = size(w.G, 1)
    for b in 1:n
        gb = grd(w.G, b)*dV
        Ab = Tensor{3,3,Float64,27}((c, J, d) -> @inbounds A[c,J,d,1]*gb[1] + A[c,J,d,2]*gb[2] + A[c,J,d,3]*gb[3])
        for a in 1:n
            k = contract1(Ab, grd(w.G, a))
            @inbounds for d in 1:3, c in 1:3; ke[3(a-1)+c, 3(b-1)+d] += k[c, d]; end
        end
    end
end
# k[c,d] = g[J] A_cJdL gb[L]
@inline contract1(Ab, g) = Tensor{2,3,Float64,9}((c, d) -> @inbounds g[1]*Ab[c,1,d] + g[2]*Ab[c,2,d] + g[3]*Ab[c,3,d])
function re!(re, w, dV)
    P = stress(dispgrad(w))*dV
    for a in axes(w.G, 1)
        f = P ⋅ grd(w.G, a)
        @inbounds for c in 1:3; re[3(a-1)+c] += f[c]; end
    end
end
function build(mesh)
    (; fens, fes) = mesh; X = fens.xyz; N = count(fens); ϵ = 1e-8
    geom = NodalField(X); u = NodalField(zeros(N, 3))
    on(i, v) = findall(n -> abs(X[n, i] - v) < ϵ, 1:N)
    for c in 1:3
        setebc!(u, on(1, 0.0), true, c, 0.0); setebc!(u, on(1, 1.0), true, c, c == 1 ? 0.1 : 0.0)
    end
    applyebc!(u); numberdofs!(u); nf = nfreedofs(u); nall = nalldofs(u)
    id = IntegDomain(fes, GaussRule(3, 2)); nn = nodesperelem(fes)
    w = Work(nn); kel = zeros(3nn, 3nn); rel = zeros(3nn)
    Ka = SysmatAssemblerFFBlock(nf); Ra = SysvecAssemblerFBlock(nf)
    function x0()
        v = zeros(nf)
        for n in 1:N, c in 1:3
            d = u.dofnums[n, c]; d <= nf && (v[d] = u0(view(X, n, :))[c])
        end
        v
    end
    function K(x)
        scattersysvec!(u, x)
        startassembly!(Ka, 3nn, 3nn, count(fes), nall, nall)
        loop(Ka, id, geom, u, ke!, kel, w); makematrix!(Ka)
    end
    function R(x)
        scattersysvec!(u, x); startassembly!(Ra, nall)
        loop(Ra, id, geom, u, re!, rel, w); makevector!(Ra)
    end
    full(x) = (scattersysvec!(u, x); vec(u.values))
    n1 = on(1, 1.0)
    setload!(x, t) = (u.values[n1, 1] .= 0.1t; x)
    return (; setload!, x0, K, R, full, free = identity)
end
load() = readmesh(MESHFILE)
report("FinEtools", load, build, T0, T1)
