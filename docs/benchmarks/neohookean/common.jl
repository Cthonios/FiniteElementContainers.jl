# Shared by all packages. Each package file defines load() and build(mesh), which returns
# x0(), K(x), R(x), full(x), free(K) and setload!(x, t).
using LinearAlgebra, SparseArrays, Krylov, Statistics
BLAS.set_num_threads(1)
@assert Threads.nthreads() == 1

MODE::String, MESHFILE::String, OUT::String = ARGS
const E_, ν_ = 1.0, 0.3
const λ_, μ_ = E_*ν_/((1+ν_)*(1-2ν_)), E_/(2*(1+ν_))
const NSTEPS = MODE == "asm" ? 1 : 100
u0(x) = (0.1x[1] + 0.02sinpi(x[1]), 0.02sinpi(x[1])*x[2], 0.02sinpi(x[1])*x[2]*x[3])

function cgsolve(K, r)
    x, st = Krylov.cg(K, r; M = Diagonal(1 ./ diag(K)), atol = 0.0, rtol = 1e-10, itmax = 5000)
    st.solved || error("CG failed")
    return x, st.niter
end

# Seconds spent in f(), without compilation, are added to t[k]
function timed!(f, t, k)
    r = @timed f()
    t[k] += r.time - r.compile_time
    return r.value
end

# t holds the seconds spent on residuals, stiffnesses and linear solves
function newton!(t, s, x0)
    x = copy(x0); R = timed!(() -> s.R(x), t, 1); r0 = norm(R); its = 0; cgits = 0
    while norm(R) > 1e-8r0
        its += 1; its > 15 && error("Newton failed")
        K = timed!(() -> s.K(x), t, 2)
        dx, n = timed!(() -> cgsolve(K, R), t, 3)
        cgits += n; x .-= dx
        R = timed!(() -> s.R(x), t, 1)
    end
    return x, its, cgits
end

function march(s, n)
    x = zero(s.x0()); its = 0; cg = 0; t = zeros(3)
    for i in 1:n
        x = s.setload!(x, i/NSTEPS)
        x, a, b = newton!(t, s, x); its += a; cg += b
    end
    return x, its, cg, t
end
run1(load, build, n) = (m = load(); s = build(m); (m, s, march(s, n)))

function held(load, build)
    m = load(); s = build(m); x, = march(s, 2); K = s.K(x)
    GC.@preserve m s x K (GC.gc(true); GC.gc(true); Base.gc_live_bytes())
end

function sample(f)
    f(); ts = Float64[]; t0 = time()
    while length(ts) < 10 || (time() - t0 < 2 && length(ts) < 60)
        GC.gc(); push!(ts, @elapsed f())
    end
    return ts
end

function timeasm(rec, s)
    x0 = s.setload!(s.x0(), 1.0)
    rec("normR", norm(s.R(x0))); rec("normK", norm(s.free(s.K(x0)).nzval))
    for (m, f) in (("R", s.R), ("K", s.K))
        ts = sample(() -> f(x0))
        rec(m, minimum(ts)); rec(m*"_med", median(ts))
        f(x0); rec(m*"_alloc", @allocated f(x0))
    end
end

# T0 and T1 are the times before and after loading the packages
function report(pkg, load, build, T0, T1)
    mesh = splitext(basename(MESHFILE))[1]
    rec(k, v) = (println(join((pkg, mesh, k, v), '\t')); open(io -> println(io, join((pkg, mesh, k, v), '\t')), OUT, "a"))
    if MODE == "asm"
        @eval timeasm($rec, $build($load()))
    elseif MODE == "time"
        # Two steps on the smallest mesh compile everything, @timed is outside @eval so that
        # all of it is counted. The 100 steps are timed after that, including mesh and setup.
        big = MESHFILE; global MESHFILE = joinpath(dirname(big), "hex8.msh")
        warm = @timed @eval run1($load, $build, 2)
        rec("load", (T1 - T0)/1e9); rec("compile", warm.compile_time)
        global MESHFILE = big; GC.gc(true)
        st = @timed @eval run1($load, $build, NSTEPS)
        (_, s, (x, its, cg, t)) = st.value
        rec("run", st.time); rec("run_compile", st.compile_time)
        rec("residual", t[1]); rec("stiffness", t[2]); rec("linsolve", t[3])
        rec("gc", st.gctime); rec("bytes", st.bytes)
        rec("its", its); rec("cg", cg); rec("normU", norm(@eval $(s.full)($x)))
    elseif MODE == "mem"
        big = MESHFILE; global MESHFILE = joinpath(dirname(big), "hex8.msh")
        @eval held($load, $build); GC.gc(true); GC.gc(true)
        b = Base.gc_live_bytes(); global MESHFILE = big
        rec("held", (@eval held($load, $build)) - b); rec("rss_peak", Sys.maxrss())
    end
end
