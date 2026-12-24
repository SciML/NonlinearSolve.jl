using BracketingNonlinearSolve
include("setup_rootfindingtestsnippet.jl")

using ForwardDiff: Dual, Partials, Tag, partials

const NEWTON_ALGS = (
    NewtonBisection(),
    NewtonBracket(Alefeld()),
    NewtonBracket(Brent()),
    NewtonBracket(Falsi()),
    NewtonBracket(ITP()),
    NewtonBracket(ModAB()),
    NewtonBracket(Ridder()),
)

function newton(f, jac, tspan, p = nothing; alg = NewtonBisection(), kwargs...)
    prob = IntervalNonlinearProblem{false}(IntervalNonlinearFunction{false}(f; jac), tspan, p)
    return solve(prob, alg; kwargs...)
end

function solve_allocs(prob, alg)
    solve(prob, alg; abstol = 1.0e-12)
    return @allocated solve(prob, alg; abstol = 1.0e-12)
end

@testset "Constructors and alias" begin
    @test NewtonBisection === NewtonBracket{Bisection}
    @test NewtonBisection() === NewtonBracket(Bisection())
    @test NewtonBracket() === NewtonBracket(Bisection())
    @test NewtonBracket(Bisection()) isa NewtonBisection
    @test NewtonBisection(; autodiff = BracketingNonlinearSolve.AutoFiniteDiff()) isa NewtonBisection
    @test NewtonBracket(ModAB()) isa NewtonBracket
    @test NewtonBracket(ModAB(); autodiff = BracketingNonlinearSolve.AutoForwardDiff()).autodiff isa BracketingNonlinearSolve.AutoForwardDiff
    @test_throws ArgumentError NewtonBracket(Muller())
    @test_throws ArgumentError NewtonBracket(NewtonBisection())
    @test_throws ArgumentError NewtonBracket(NewtonBracket(ModAB()))
    @test_throws ArgumentError NewtonBracket(Bisection(); autodiff = :invalid)
    @test_throws ArgumentError NewtonBisection(; autodiff = :invalid)
end

@testset "SciMLBase.alg_spec" begin
    if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :NonlinearAlgSpec)
        s_nbis = SciMLBase.alg_spec(NewtonBisection)
        s_nb = SciMLBase.alg_spec(NewtonBracket)
        @test s_nbis.id === :newton_bisection
        @test s_nb.id === :newton_bracket
        @test s_nbis.bracketing === true
        @test s_nb.bracketing === true
        @test s_nbis.autodiff === true
        @test s_nb.autodiff === true
        @test s_nbis.domains == (:interval_nonlinear,)
        @test s_nb.domains == (:interval_nonlinear,)
    end
end

@testset "Tolerances ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    # In the second bracket, the root is far from the middle.
    @testset for abstol in (1.0, 0.1, 1.0e-3, 1.0e-6, 1.0e-9), (tspan, p) in (((1.0, 20.0), 2.0), ((0.0, 1.9), 1.5625))
        sol = solve(IntervalNonlinearProblem(quadratic_fn, tspan, p), alg; abstol)
        @test sol.retcode == ReturnCode.Success
        @test sol.left ≤ sqrt(p) ≤ sol.right
        @test abs(sol.u - sqrt(p)) < abstol
    end
end

@testset "Derivative right after f, at the same point ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    @testset for (tspan, abstol) in (((1.0, 20.0), 0.0), ((20.0, 1.0), 0.0), ((1.0, 20.0), 1.0e-6), ((1.0f0, 20.0f0), 1.0e-6))
        calls = Tuple{Symbol, Real}[]
        newton((u, p) -> (push!(calls, (:f, u)); u^2 - p), (u, p) -> (push!(calls, (:jac, u)); 2u), tspan, 2.0; alg, abstol)
        jacs = findall(call -> first(call) == :jac, calls)
        @test all(i -> calls[i - 1] === (:f, last(calls[i])), jacs)
        # No derivative after the last evaluation of `f`
        @test isempty(jacs) || last(jacs) < findlast(call -> first(call) == :f, calls)
        if alg isa NewtonBisection
            @test length(jacs) == length(calls) - length(jacs) - 1
        end
    end
end

@testset "Exact root at an end of a reversed tspan ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    @test newton((u, p) -> u - 1, (u, p) -> one(u), (2.0, 1.0); alg).retcode == ReturnCode.ExactSolutionRight
    @test newton((u, p) -> u - 1, (u, p) -> one(u), (1.0, 0.0); alg).retcode == ReturnCode.ExactSolutionLeft
end

@testset "Hard cases ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    @testset for (f, df, tspan) in (
            ((u, p) -> (u - 1)^3, (u, p) -> 3 * (u - 1)^2, (0.0, 3.0)),   # triple root
            ((u, p) -> atan(u), (u, p) -> 1 / (1 + u^2), (-10.0, 20.0)),   # Newton leaves the bracket
            ((u, p) -> u^3 - 2, (u, p) -> 3u^2, (0.0, 2.0)),   # zero derivative at an end
        )
        sol = newton(f, df, tspan; alg, abstol = 0.0)
        @test SciMLBase.successful_retcode(sol)
        @test iszero(f(sol.u, nothing)) || sign(f(sol.left, nothing)) != sign(f(sol.right, nothing))
    end
end

@testset "Bracket near floatmax ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    # The Newton step and `left + right` both overflow.
    s = 1.0e308
    outside = Float64[]
    function f(u, p)
        s ≤ u ≤ 1.5s || push!(outside, u)
        return atan(100 * (u / s - 1.25))
    end
    df(u, p) = (100 / s) / (1 + (100 * (u / s - 1.25))^2)
    sol = newton(f, df, (s, 1.5s); alg, abstol = 0.0)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ 1.25s
    @test isempty(outside)
end

# At the ends of the bracket, and at the first Newton point
@testset "NaN residual at $nan_at ($(typeof(alg.alg)))" for alg in NEWTON_ALGS, nan_at in (1.0, 2.0, 4.0)
    sol = newton((u, p) -> u == nan_at ? NaN : log(u) - 1, (u, p) -> inv(u), (1.0, 4.0); alg)
    @test sol.retcode == ReturnCode.Failure
    @test sol.u == nan_at
    @test sol.left ≤ exp(1) ≤ sol.right
end

@testset "Derivative $d: bisection" for d in (0.0, Inf, NaN, -1000.0)
    points = Float64[]
    f(u, p) = (push!(points, u); u - 0.25)
    df(u, p) = d
    sol = newton(f, df, (0.0, 1.0); abstol = 0.0, maxiters = 2)
    @test sol.retcode == ReturnCode.Success
    @test points == [0.0, 1.0, 0.5, 0.25]
    # Converged on the last iteration
    sol = newton(f, df, (0.0, 1.0); abstol = 0.6, maxiters = 1)
    @test sol.retcode == ReturnCode.Success
    @test sol.right == 0.5
end

@testset "Bad derivative falls back ($(typeof(alg.alg)))" for alg in NEWTON_ALGS, d in (0.0, Inf, NaN, -1000.0)
    sol = newton((u, p) -> u^3 - 2, (u, p) -> d, (0.0, 2.0); alg, abstol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol)
    @test abs(sol.u - cbrt(2.0)) < 1.0e-9
end

@testset "Points of the bracket's float type ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    f(u::Float64, _) = u^2 - 2
    df(u::Float64, _) = 2u
    @testset for tspan in ((0, 2), (0.0f0, 2.0), (0 // 1, 2.0))
        sol = newton(f, df, tspan; alg, abstol = 1.0e-12)
        @test sol.retcode == ReturnCode.Success
        @test abs(sol.u - sqrt(2)) < 1.0e-12
    end
end

@testset "Mixed precision ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    # Float64 residuals on a Float32 bracket, with the root between two Float32 values
    r = 1 + 33 * 2.0^-23 + 2.0^-25
    sol = @inferred newton((u, p) -> (u - r) + 0.001 * (u - r)^2, (u, p) -> 1 + 0.002 * (u - r), (1.0f0, 2.0f0); alg, abstol = 3.0e-6)
    @test sol.retcode == ReturnCode.Success
    @test sol.left < r < sol.right

    # A derivative wider than the residuals
    sol = @inferred newton((u, p) -> u^2 - 2.0f0, (u, p) -> 2.0 * u, (1.0f0, 2.0f0); alg, abstol = 0.0)
    @test sol.left^2 < 2 < sol.right^2
end

@testset "$T ($(typeof(alg.alg)))" for alg in NEWTON_ALGS, T in (Float32, BigFloat)
    sol = solve(IntervalNonlinearProblem(quadratic_fn, T.((1, 20)), T(2)), alg; abstol = zero(T))
    @test sol.retcode == ReturnCode.FloatingPointLimit
    @test nextfloat(sol.left) == sol.right
    @test sol.left ≤ sqrt(T(2)) ≤ sol.right
end

@testset "Zero allocations ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    prob = IntervalNonlinearProblem(quadratic_fn, (1.0, 20.0), 2.0)
    @test solve_allocs(prob, alg) == 0
end

@testset "Fewer evaluations than ModAB" begin
    @testset for (f, df, tspan, root) in (
            ((u, p) -> u^2 - 2, (u, p) -> 2u, (1.0, 20.0), sqrt(2)),
            ((u, p) -> u^3 - 2u - 5, (u, p) -> 3u^2 - 2, (2.0, 3.0), 2.0945514815423265),
            ((u, p) -> cos(u) - u, (u, p) -> -sin(u) - 1, (0.0, 1.0), 0.7390851332151607),
        )
        calls = Ref(0)
        counted = IntervalNonlinearFunction((u, p) -> (calls[] += 1; f(u, p)); jac = df)
        newton_calls, modab_calls = map((NewtonBisection(), ModAB())) do alg
            calls[] = 0
            sol = solve(IntervalNonlinearProblem(counted, tspan), alg; abstol = 0.0)
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ root
            calls[]
        end
        @test newton_calls < modab_calls
    end
end

struct NewtonADCustomTag end
@testset "Automatic derivative without jac ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    # Default autodiff uses single-pass ForwardDiff when ForwardDiff is loaded.
    prob_plain = IntervalNonlinearProblem{false}(quadratic_f, (1.0, 20.0), 2.0)
    sol_def = solve(prob_plain, alg; abstol = 1.0e-12)
    @test sol_def.retcode == ReturnCode.Success
    @test abs(sol_def.u - sqrt(2.0)) < 1.0e-12
    @test solve_allocs(prob_plain, alg) == 0

    # Single-pass count matches analytic jac on NewtonBisection.
    if alg isa NewtonBisection
        calls_jac = Ref(0)
        calls_ad = Ref(0)
        prob_j = IntervalNonlinearProblem{false}(
            IntervalNonlinearFunction{false}((u, p) -> (calls_jac[] += 1; u^2 - p); jac = (u, p) -> 2u),
            (1.0, 20.0), 2.0
        )
        prob_a = IntervalNonlinearProblem{false}((u, p) -> (calls_ad[] += 1; u^2 - p), (1.0, 20.0), 2.0)
        solve(prob_j, alg; abstol = 0.0)
        solve(prob_a, alg; abstol = 0.0)
        @test calls_ad[] == calls_jac[]
    end

    # Explicit AutoForwardDiff (default and custom tag) and AutoFiniteDiff variants.
    inner = alg.alg
    for ad in (
            BracketingNonlinearSolve.AutoForwardDiff(),
            BracketingNonlinearSolve.AutoForwardDiff(; tag = NewtonADCustomTag()),
            BracketingNonlinearSolve.AutoFiniteDiff(),
            BracketingNonlinearSolve.AutoFiniteDiff(; fdtype = Val(:central)),
            BracketingNonlinearSolve.AutoFiniteDiff(; fdtype = Val(:complex)),
            BracketingNonlinearSolve.AutoFiniteDiff(; relstep = 1.0e-6, absstep = 1.0e-7),
        )
        alg_ad = NewtonBracket(inner; autodiff = ad)
        sol_ad = solve(prob_plain, alg_ad; abstol = 1.0e-12)
        @test sol_ad.retcode == ReturnCode.Success
        @test abs(sol_ad.u - sqrt(2.0)) < 1.0e-12
        @test solve_allocs(prob_plain, alg_ad) == 0
    end

    # AutoFiniteDiff keeps all evaluations inside the bracket.
    lo, hi = 0.01, 1.0
    outside = Float64[]
    function f_bounded(u, p)
        lo ≤ u ≤ hi || push!(outside, u)
        return u * sin(1 / u) - 0.1 - p
    end
    for fdtype in (Val(:forward), Val(:central))
        empty!(outside)
        alg_fd = NewtonBracket(inner; autodiff = BracketingNonlinearSolve.AutoFiniteDiff(; fdtype))
        sol_b = solve(IntervalNonlinearProblem{false}(f_bounded, (lo, hi), 0.01), alg_fd; abstol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol_b)
        @test isempty(outside)
        @test abs(f_bounded(sol_b.u, 0.01)) < 1.0e-9
    end

    # Mixed precision and Float32/BigFloat without jac.
    r = 1 + 33 * 2.0^-23 + 2.0^-25
    prob_mp = IntervalNonlinearProblem{false}((u, p) -> (u - r) + 0.001 * (u - r)^2, (1.0f0, 2.0f0))
    sol_mp = @inferred solve(prob_mp, alg; abstol = 3.0e-6)
    @test sol_mp.retcode == ReturnCode.Success
    @test sol_mp.left < r < sol_mp.right

    for T in (Float32, BigFloat)
        sol_t = solve(IntervalNonlinearProblem{false}(quadratic_f, T.((1, 20)), T(2)), alg; abstol = zero(T))
        @test sol_t.retcode == ReturnCode.FloatingPointLimit
        @test nextfloat(sol_t.left) == sol_t.right
        @test sol_t.left ≤ sqrt(T(2)) ≤ sol_t.right
    end

    # NaN residual without jac (interval predicate works with Dual comparisons).
    sol_nan = solve(
        IntervalNonlinearProblem{false}((u, p) -> 1.9 < u < 2.1 ? NaN : log(u) - 1, (1.0, 4.0)), alg
    )
    @test sol_nan.retcode == ReturnCode.Failure
    @test 1.9 < sol_nan.u < 2.1
    @test sol_nan.left ≤ exp(1) ≤ sol_nan.right
end

@testset "AutoFiniteDiff floatmax and BigFloat" begin
    s = 1.0e308
    outside = Float64[]
    function f_big(u, p)
        s ≤ u ≤ 1.5s || push!(outside, u)
        return atan(100 * (u / s - 1.25))
    end
    alg_fd = NewtonBisection(; autodiff = BracketingNonlinearSolve.AutoFiniteDiff())
    sol = solve(IntervalNonlinearProblem{false}(f_big, (s, 1.5s)), alg_fd; abstol = 0.0)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ 1.25s
    @test isempty(outside)

    sol_bf = solve(IntervalNonlinearProblem{false}(quadratic_f, (BigFloat(1), BigFloat(20)), BigFloat(2)), alg_fd; abstol = zero(BigFloat))
    @test sol_bf.retcode == ReturnCode.FloatingPointLimit
    @test sol_bf.left ≤ sqrt(BigFloat(2)) ≤ sol_bf.right
end

struct NewtonBracketNoJacTag end
@testset "Outer ForwardDiff without jac" begin
    for alg in (NewtonBisection(), NewtonBracket(ModAB()))
        # Dual in p
        g(p) = solve(IntervalNonlinearProblem{false}(quadratic_f, (1.0, 20.0), p), alg; abstol = 1.0e-12).u
        @test partials(g(Dual{typeof(Tag(NewtonBracketNoJacTag(), Float64))}(2.0, Partials((1.0,)))), 1) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-6

        # Dual in tspan with closure-captured Dual (falls through to secant path when jac is absent)
        p = Dual{typeof(Tag(NewtonBracketNoJacTag(), Float64))}(0.0, Partials((1.0,)))
        tspan = (-0.1 + 0p, 0.2 + 0p)
        sol = solve(IntervalNonlinearProblem{false}((u, _) -> exp(u + p) - 1, tspan), alg; abstol = 1.0e-12)
        @test partials(sol.u, 1) ≈ -1 atol = 1.0e-6
    end
end

struct NewtonBracketTestTag end
@testset "Duals in tspan and in f, sensitivity from jac ($(typeof(alg.alg)))" for alg in NEWTON_ALGS
    p = Dual{typeof(Tag(NewtonBracketTestTag(), Float64))}(0.0, Partials((1.0,)))
    tspan = (-1.0e-9 + 0p, 1.0e-9 + 0p)

    # A secant through a nearby point would leave the domain of `f`, and be inaccurate.
    f(u, _) = (abs(u) ≤ 1.0e-9 || throw(DomainError(u)); p + u + 1.0e7 * u^2)
    @test partials(newton(f, (u, _) -> 1 + 2.0e7 * u, tspan; alg, abstol = 0.0).u, 1) ≈ -1

    # With a loose tolerance, the residual at `sol.u` is not zero.
    sol = newton((u, _) -> exp(u + p) - 1, (u, _) -> exp(u + p), (-0.1 + 0p, 0.2 + 0p); alg, abstol = 1.0)
    @test partials(sol.u, 1) ≈ -1

    # The other methods ignore `jac`.
    g = IntervalNonlinearFunction{false}((u, _) -> p + u; jac = (u, _) -> NaN)
    @test partials(solve(IntervalNonlinearProblem{false}(g, tspan)).u, 1) ≈ -1
end
