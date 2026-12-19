const T0 = time_ns()
using Ferrite, FerriteGmsh, Tensors
const T1 = time_ns()
include("common.jl"); include("materials.jl")
function ke_solid!(ke, cv, ue)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        A = tangent(function_gradient(cv, q, ue))
        for i in 1:getnbasefunctions(cv)
            ∇vA = shape_gradient(cv, q, i) ⊡ A
            for j in 1:getnbasefunctions(cv)
                ke[i, j] += (∇vA ⊡ shape_gradient(cv, q, j)) * dΩ
            end
        end
    end
end
function re_solid!(re, cv, ue)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q); P = stress(function_gradient(cv, q, ue))
        for i in 1:getnbasefunctions(cv)
            re[i] += (shape_gradient(cv, q, i) ⊡ P) * dΩ
        end
    end
end
function loopK!(K, f, dh, cv, x)
    n = ndofs_per_cell(dh); ke = zeros(n, n); ue = zeros(n); a = start_assemble(K)
    for cell in CellIterator(dh)
        reinit!(cv, cell); fill!(ke, 0); copyto!(ue, view(x, celldofs(cell)))
        ke_solid!(ke, cv, ue)
        assemble!(a, celldofs(cell), ke)
    end
end
function loopR!(r, dh, cv, x)
    n = ndofs_per_cell(dh); re = zeros(n); ue = zeros(n); fill!(r, 0)
    for cell in CellIterator(dh)
        reinit!(cv, cell); fill!(re, 0); copyto!(ue, view(x, celldofs(cell)))
        re_solid!(re, cv, ue)
        assemble!(r, celldofs(cell), re)
    end
end
function build(grid)
    shape = getrefshape(getcelltype(grid))
    ip = Lagrange{shape,1}()^3
    cv = CellValues(QuadratureRule{shape}(2), ip)
    dh = DofHandler(grid); add!(dh, :u, ip); close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "x0"), (x, t) -> Vec(0.0, 0.0, 0.0), [1, 2, 3]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "x1"), (x, t) -> Vec(0.1t, 0.0, 0.0), [1, 2, 3]))
    close!(ch); update!(ch, 0.0)
    A = allocate_matrix(dh, ch); r = zeros(ndofs(dh)); scratch = zeros(ndofs(dh))
    x0() = (v = zeros(ndofs(dh)); apply_analytical!(v, dh, :u, x -> Vec(u0(x))); apply!(v, ch); v)
    K(x) = (loopK!(A, r, dh, cv, x); apply_zero!(A, scratch, ch); A)
    R(x) = (loopR!(r, dh, cv, x); apply_zero!(r, ch); r)
    free(K) = K[ch.free_dofs, ch.free_dofs]
    setload!(x, t) = (update!(ch, t); apply!(x, ch); x)
    return (; setload!, x0, K, R, full = copy, free)
end
load() = togrid(MESHFILE)
report("Ferrite", load, build, T0, T1)
