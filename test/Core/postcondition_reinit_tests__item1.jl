using NonlinearSolve
using NonlinearSolveBase
using SciMLBase
using Test

# Regression for SciML/NonlinearSolve.jl#1506: after `reinit!(cache, u0; p)`,
# `postcondition` must receive the restarted `u0` as `u_prev` and the updated `p`,
# matching a freshly initialized cache across first-order, quasi-Newton, and spectral
# solver families (in-place and out-of-place).
f_iip!(fu, u, p) = (fu .= u .^ 2 .- p; nothing)
f_oop(u, p) = u .^ 2 .- p

algs = (
    ("NewtonRaphson", NewtonRaphson()),
    ("TrustRegion", TrustRegion()),
    ("LevenbergMarquardt", LevenbergMarquardt()),
    ("Broyden", Broyden()),
    ("Klement", Klement()),
    ("DFSane", DFSane()),
)

for (name, alg) in algs
    @testset "$name (iip)" begin
        calls = Tuple{Vector{Float64}, Float64}[]
        H! = (u, uprev, p, cache) -> (push!(calls, (copy(uprev), p)); nothing)
        cache = init(NonlinearProblem(f_iip!, [2.0, 3.0], 2.0), alg; postcondition = H!)
        step!(cache)
        empty!(calls)
        reinit!(cache, [5.0, 6.0]; p = 9.0)
        step!(cache)
        @test !isempty(calls)
        @test calls[1] == ([5.0, 6.0], 9.0)
    end

    @testset "$name (oop)" begin
        calls = Tuple{Vector{Float64}, Float64}[]
        H = (u, uprev, p, cache) -> (push!(calls, (copy(uprev), p)); u)
        cache = init(NonlinearProblem(f_oop, [2.0, 3.0], 2.0), alg; postcondition = H)
        step!(cache)
        empty!(calls)
        reinit!(cache, [5.0, 6.0]; p = 9.0)
        step!(cache)
        @test !isempty(calls)
        @test calls[1] == ([5.0, 6.0], 9.0)
    end
end

@testset "NewtonRaphson limited step after reinit! matches fresh cache" begin
    limit!(u, uprev, p, cache) = (@. u = uprev + clamp(u - uprev, -1, 1); nothing)
    cache = init(NonlinearProblem(f_iip!, [2.0], 2.0), NewtonRaphson(); postcondition = limit!)
    solve!(cache)
    reinit!(cache, [100.0])
    step!(cache)

    fresh = init(
        NonlinearProblem(f_iip!, [100.0], 2.0), NewtonRaphson(); postcondition = limit!
    )
    step!(fresh)
    @test cache.u ≈ fresh.u
    @test cache.u ≈ [99.0]

    # evaluate_residual = false
    calls = Tuple{Vector{Float64}, Float64}[]
    H! = (u, uprev, p, cache) -> (push!(calls, (copy(uprev), p)); nothing)
    dcache = init(NonlinearProblem(f_iip!, [2.0, 3.0], 2.0), NewtonRaphson(); postcondition = H!)
    step!(dcache; evaluate_residual = false)
    empty!(calls)
    reinit!(dcache, [5.0, 6.0]; p = 9.0)
    step!(dcache; evaluate_residual = false)
    @test !isempty(calls)
    @test calls[1] == ([5.0, 6.0], 9.0)

    # bounded NewtonRaphson: verify both Original (mapped back) and Transformed spaces
    bcalls = Tuple{Vector{Float64}, Float64}[]
    Hb! = (u, uprev, p, cache) -> (push!(bcalls, (copy(uprev), p)); nothing)
    bprob = NonlinearProblem(f_iip!, [2.0, 3.0], 2.0; lb = [0.0, 0.0], ub = [10.0, 10.0])
    bcache = init(bprob, NewtonRaphson(); postcondition = Hb!)
    step!(bcache)
    empty!(bcalls)
    reinit!(bcache, [5.0, 6.0]; p = 9.0)
    expected_orig = NonlinearSolveBase._from_unbounded.([5.0, 6.0], bprob.lb, bprob.ub)
    step!(bcache)
    @test !isempty(bcalls)
    @test bcalls[1][2] == 9.0
    @test bcalls[1][1] ≈ expected_orig

    btcalls = Tuple{Vector{Float64}, Float64}[]
    Hbt! = (u, uprev, p, cache) -> (push!(btcalls, (copy(uprev), p)); nothing)
    btcache = init(
        bprob, NewtonRaphson();
        postcondition = PostconditionSpecifier(Hbt!; space = PostconditionSpace.Transformed),
    )
    step!(btcache)
    empty!(btcalls)
    reinit!(btcache, [5.0, 6.0]; p = 9.0)
    step!(btcache)
    @test !isempty(btcalls)
    @test btcalls[1] == ([5.0, 6.0], 9.0)
end

@testset "DFSane reinit! refreshes fu_cache together with u_cache" begin
    fsqrt_oop(u, p) = sqrt.(4 .- u) .- sqrt(2.0)
    fsqrt_iip!(fu, u, p) = (fu .= sqrt.(4 .- u) .- sqrt(2.0); nothing)
    for (name, f) in (("oop", fsqrt_oop), ("iip", fsqrt_iip!))
        c = init(NonlinearProblem(f, [1.0]), DFSane())
        reinit!(c, [3.0])
        fresh = init(NonlinearProblem(f, [3.0]), DFSane())
        step!(c)
        step!(fresh)
        @test c.σ_n ≈ fresh.σ_n
        sol = solve!(c)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [2.0] atol = 1.0e-8
    end

    flin(u, p) = u .- 2
    clin = init(NonlinearProblem(flin, [1.0]), DFSane())
    @test SciMLBase.successful_retcode(solve!(clin))
    reinit!(clin, [3.0]; maxiters = 2)
    sol_lin = solve!(clin)
    @test SciMLBase.successful_retcode(sol_lin)
    @test sol_lin.u ≈ [2.0] atol = 1.0e-8
end
