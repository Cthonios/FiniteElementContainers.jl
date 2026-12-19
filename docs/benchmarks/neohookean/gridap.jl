const T0 = time_ns()
using Gridap, GridapGmsh
const T1 = time_ns()
include("common.jl")
using Gridap.FESpaces, Gridap.Algebra, Gridap.TensorValues
# Gridap's ∇u is the transpose of the usual displacement gradient; the isotropic law keeps its form
function P(G)
    X = G + one(G); Xit = inv(X)'
    μ_*(X - Xit) + λ_*log(det(X))*Xit
end
function dP(dG, G)
    X = G + one(G); Xit = inv(X)'
    μ_*dG + (μ_ - λ_*log(det(X)))*(Xit ⋅ dG' ⋅ Xit) + (λ_*(Xit ⊙ dG))*Xit
end
function build(model)
    Ω = Triangulation(model); dΩ = Measure(Ω, 2)
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1); dirichlet_tags = ["x0", "x1"])
    U = TrialFESpace(V, [VectorValue(0.0,0.0,0.0), VectorValue(0.1,0.0,0.0)]); ui = x -> VectorValue(u0(x))
    res = (u, v) -> ∫(∇(v) ⊙ (P∘∇(u)))dΩ
    jac = (u, du, v) -> ∫(∇(v) ⊙ (dP∘(∇(du), ∇(u))))dΩ
    op = get_algebraic_operator(FEOperator(res, jac, U, V))
    x0() = copy(get_free_dof_values(interpolate(ui, U)))
    r = allocate_residual(op, zeros(num_free_dofs(U))); A = Ref{Any}(nothing)
    K(x) = (A[] === nothing ? (A[] = jacobian(op, x)) : jacobian!(A[], op, x); A[])
    R(x) = (residual!(r, op, x); r)
    full(x) = vcat(x, get_dirichlet_dof_values(U))
    setload!(x, t) = (TrialFESpace!(U, [VectorValue(0.0,0.0,0.0), VectorValue(0.1t,0.0,0.0)]); x)
    return (; setload!, x0, K, R, full, free = identity)
end
load() = GmshDiscreteModel(MESHFILE)
report("Gridap", load, build, T0, T1)
