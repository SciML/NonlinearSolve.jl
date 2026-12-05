using BracketingNonlinearSolve
include("setup_rootfindingtestsnippet.jl")

using ForwardDiff: ForwardDiff, Dual, Partials, Tag, partials, value

function newton(f, jac, tspan, p = nothing; kwargs...)
    prob = IntervalNonlinearProblem{false}(IntervalNonlinearFunction{false}(f; jac), tspan, p)
    return solve(prob, NewtonBisection(); kwargs...)
end

@testset "Tolerances" begin
    # In the second bracket, the root is far from the middle.
    @testset for abstol in (1.0, 0.1, 1.0e-3, 1.0e-6, 1.0e-9), (tspan, p) in (((1.0, 20.0), 2.0), ((0.0, 1.9), 1.5625))
        sol = solve(IntervalNonlinearProblem(quadratic_fn, tspan, p), NewtonBisection(); abstol)
        @test sol.retcode == ReturnCode.Success
        @test sol.left ≤ sqrt(p) ≤ sol.right
        @test abs(sol.u - sqrt(p)) < abstol
    end
end

@testset "Tolerance between floats of the bracket type" begin
    root = 24999 // 50000
    abstol = 5001 // 10000
    f(u, _) = Float16(expm1(1.0e5 * (Float64(u) - root)))
    jac(u, _) = 1.0e5 * exp(1.0e5 * (Float64(u) - root))
    bounds = (Float16(-0.0002), Float16(0.5))
    @testset for tspan in (bounds, reverse(bounds))
        @test newton(f, jac, tspan; abstol, maxiters = 0).retcode == ReturnCode.MaxIters
        sol = newton(f, jac, tspan; abstol)
        left, right = minmax(Float64(sol.left), Float64(sol.right))
        @test sol.retcode == ReturnCode.Success
        @test left ≤ root ≤ right
        @test right - left < abstol
        @test abs(Float64(sol.u) - root) < abstol
    end
end

@testset "Tolerance wider in precision than the endpoints" begin
    root = 0.49995
    abstol = 0.5003
    f(u, _) = expm1(1.0e5 * (u - root))
    jac(u, _) = 1.0e5 * exp(1.0e5 * (u - root))
    bounds = (Float16(-0.0004), Float16(0.5))
    @testset for tspan in (bounds, reverse(bounds))
        @test newton(f, jac, tspan; abstol, maxiters = 0).retcode == ReturnCode.MaxIters
        sol = newton(f, jac, tspan; abstol)
        @test sol.retcode == ReturnCode.Success
        @test abs(sol.right - sol.left) <= abstol
        @test abs(sol.u - root) <= abstol
    end

    narrow_residual(u, p) = Float16(f(u, p))
    narrow_bounds = (Float16(-0.0001), Float16(0.5))
    @test newton(narrow_residual, jac, narrow_bounds; abstol = 0.50005, maxiters = 0).retcode == ReturnCode.MaxIters
end

@testset "Derivative right after f, at the same point" begin
    @testset for (tspan, abstol) in (((1.0, 20.0), 0.0), ((20.0, 1.0), 0.0), ((1.0, 20.0), 1.0e-6), ((1.0f0, 20.0f0), 1.0e-6))
        calls = Tuple{Symbol, Real}[]
        newton((u, p) -> (push!(calls, (:f, u)); u^2 - p), (u, p) -> (push!(calls, (:jac, u)); 2u), tspan, 2.0; abstol)
        jacs = findall(call -> first(call) == :jac, calls)
        @test all(i -> calls[i - 1] === (:f, last(calls[i])), jacs)
        @test all(i -> last(calls[i]) isa Float64, jacs)
        # No derivative after the last evaluation of `f`
        unpaired_residuals = eltype(tspan) === Float32 ? 2 : 1
        @test length(calls) == 2 * length(jacs) + unpaired_residuals
    end
end

@testset "Exact root at an end of a reversed tspan" begin
    @test newton((u, p) -> u - 1, (u, p) -> one(u), (2.0, 1.0)).retcode == ReturnCode.ExactSolutionRight
    @test newton((u, p) -> u - 1, (u, p) -> one(u), (1.0, 0.0)).retcode == ReturnCode.ExactSolutionLeft
end

@testset "One-pass reversed tspan" begin
    reversed_tspan() = Iterators.Stateful((2.0, 1.0))
    @test newton((u, p) -> u - 1, (u, p) -> one(u), reversed_tspan()).retcode == ReturnCode.ExactSolutionRight
    sol = newton((u, p) -> u^2 - 2, (u, p) -> 2u, reversed_tspan(); abstol = 1.0e-12)
    @test sol.retcode == ReturnCode.Success
    @test sol.left ≥ sqrt(2) ≥ sol.right
    @test sol.left > sol.right
end

@testset "Hard cases" begin
    @testset for (f, df, tspan) in (
            ((u, p) -> (u - 1)^3, (u, p) -> 3 * (u - 1)^2, (0.0, 3.0)),   # triple root
            ((u, p) -> atan(u), (u, p) -> 1 / (1 + u^2), (-10.0, 20.0)),   # Newton leaves the bracket
            ((u, p) -> u^3 - 2, (u, p) -> 3u^2, (0.0, 2.0)),   # zero derivative at an end
        )
        sol = newton(f, df, tspan; abstol = 0.0)
        @test SciMLBase.successful_retcode(sol)
        @test iszero(f(sol.u, nothing)) || sign(f(sol.left, nothing)) != sign(f(sol.right, nothing))
    end
end

@testset "Bracket near floatmax" begin
    # The Newton step and `left + right` both overflow.
    s = 1.0e308
    outside = Float64[]
    function f(u, p)
        s ≤ u ≤ 1.5s || push!(outside, u)
        return atan(100 * (u / s - 1.25))
    end
    df(u, p) = (100 / s) / (1 + (100 * (u / s - 1.25))^2)
    sol = newton(f, df, (s, 1.5s); abstol = 0.0)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ 1.25s
    @test isempty(outside)
end

# At the ends of the bracket, and at the first Newton point
@testset "NaN residual at $nan_at" for nan_at in (1.0, 2.0, 4.0)
    sol = newton((u, p) -> u == nan_at ? NaN : log(u) - 1, (u, p) -> inv(u), (1.0, 4.0))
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

@testset "Mixed precision" begin
    # Float64 residuals: rounding the points to the Float32 bracket would lose the root.
    r = 1 + 33 * 2.0^-23 + 2.0^-25
    sol = @inferred newton((u, p) -> (u - r) + 0.001 * (u - r)^2, (u, p) -> 1 + 0.002 * (u - r), (1.0f0, 2.0f0); abstol = 3.0e-6)
    @test sol.retcode == ReturnCode.Success
    @test sol.left < r < sol.right

    # A derivative wider than the residuals
    sol = @inferred newton((u, p) -> u^2 - 2.0f0, (u, p) -> 2.0 * u, (1.0f0, 2.0f0); abstol = 0.0)
    @test sol.left^2 < 2 < sol.right^2
end

@testset "Residuals at widened bracket endpoints" begin
    abstol = 1.0e-12
    @testset for p in (1.2100000381469727, 1.2100000452995303),
            tspan in ((1.0f0, 1.1f0), (1.1f0, 1.0f0))
        root = sqrt(BigFloat(p))
        sol = solve(IntervalNonlinearProblem(quadratic_fn, tspan, p), NewtonBisection(); abstol)
        lo, hi = minmax(sol.left, sol.right)
        @test SciMLBase.successful_retcode(sol)
        @test lo ≤ Float64(root) ≤ hi
        @test abs(sol.u - root) ≤ abstol
        @test sol.resid == quadratic_f(sol.u, p)
    end
end

@testset "Callbacks stay inside the exact bracket" begin
    @testset for (lo, hi) in ((1 // 3, 2 // 3), (0 // 1, 4 // 5), (0.0, 4 // 5)),
            tspan in ((lo, hi), (hi, lo))
        calls = Tuple{Symbol, Real}[]
        function checked(u, callback)
            lo ≤ u ≤ hi || throw(DomainError(u))
            push!(calls, (callback, u))
            return u
        end
        f(u, p) = checked(u, :f) - 1 // 2
        df(u, p) = one(checked(u, :jac))
        sol = newton(f, df, tspan; abstol = 1.0e-12)
        @test sol.retcode == ReturnCode.Success
        @test sol.u == 0.5
        @test all(i -> calls[i - 1] === (:f, last(calls[i])), findall(c -> first(c) == :jac, calls))
    end
end

@testset "Rounded endpoint outside a non-enclosing bracket" begin
    lo, hi = 0 // 1, 4 // 5
    f(u, p) = Float64(BigFloat(u) - BigFloat(p))
    @testset for tspan in ((lo, hi), (hi, lo))
        sol = newton(f, (u, p) -> one(u), tspan, 0.8; abstol = 1.0e-12)
        @test sol.retcode == ReturnCode.InitialFailure
        @test lo ≤ sol.u ≤ hi
    end
end

@testset "Floating-point limit at exact bounds" begin
    hi = 1 + 1 // 2^54
    root = 1 + big(2.0)^(-55)
    @testset for lo in (1 - 1 // 2^54, 1 // 1), tspan in ((lo, hi), (hi, lo))
        points = Real[]
        f(u, p) = (push!(points, u); Float64(BigFloat(u) - p))
        sol = newton(f, (u, p) -> one(u), tspan, root; abstol = 0.0)
        @test sol.retcode == ReturnCode.FloatingPointLimit
        @test (sol.left, sol.right) === (issorted(tspan) ? (1.0, hi) : (hi, 1.0))
        @test issorted((sol.left, sol.right)) == issorted(tspan)
        @test Tuple(points) === (lo < 1.0 ? (lo, hi, 1.0) : (lo, 1.0, hi))
        @test sol.resid == Float64(BigFloat(sol.u) - root)
    end
end

@testset "Typed callbacks with a mixed-type bracket" begin
    f(u::Float64, _) = u^2 - 2
    df(u::Float64, _) = 2u
    root = sqrt(BigFloat(2))
    @testset for lo in (0, 0.0f0, 0 // 1), tspan in ((lo, 2.0), (2.0, lo))
        sol = newton(f, df, tspan; abstol = 1.0e-12)
        left, right = minmax(sol.left, sol.right)
        @test sol.retcode == ReturnCode.Success
        @test left ≤ root ≤ right
        @test abs(sol.u - root) < 1.0e-12
    end
end

@testset "Rational callbacks whose Newton quotient overflows" begin
    f(u, _) = u^2 - 2
    df(u, _) = 2u
    lo, hi = 1 // 1, 3000000001 // 2000000003
    @test all(u -> f(u, nothing) isa Rational && df(u, nothing) isa Rational, (lo, hi))
    @testset for tspan in ((lo, hi), (hi, lo))
        sol = newton(f, df, tspan; abstol = 1.0e-12)
        @test sol.retcode == ReturnCode.Success
        @test lo ≤ sol.u ≤ hi
        @test abs(sol.u - sqrt(BigFloat(2))) < 1.0e-12
    end
end

@testset "$T" for T in (Float32, BigFloat)
    sol = solve(IntervalNonlinearProblem(quadratic_fn, T.((1, 20)), T(2)), NewtonBisection(); abstol = zero(T))
    @test sol.retcode == ReturnCode.FloatingPointLimit
    @test nextfloat(sol.left) == sol.right
    @test sol.left ≤ sqrt(T(2)) ≤ sol.right
end

@testset "Fewer evaluations than ModAB" begin
    @testset for (f, df, tspan, root) in (
            ((u, p) -> u^2 - 2, (u, p) -> 2u, (1.0, 20.0), sqrt(2)),
            ((u, p) -> exp(u) - 10, (u, p) -> exp(u), (0.0, 5.0), log(10)),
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

@testset "Missing derivative" begin
    @test_throws ArgumentError newton(quadratic_f, nothing, (1.0, 20.0), 2.0)
end

struct NewtonBisectionTestTag end
@testset "Duals in tspan and in f, sensitivity from jac" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0.0, Partials((1.0,)))
    tspan = (-1.0e-9 + 0p, 1.0e-9 + 0p)

    # A secant through a nearby point would leave the domain of `f`, and be inaccurate.
    f(u, _) = (abs(u) ≤ 1.0e-9 || throw(DomainError(u)); p + u + 1.0e7 * u^2)
    @test partials(newton(f, (u, _) -> 1 + 2.0e7 * u, tspan; abstol = 0.0).u, 1) ≈ -1

    # With a loose tolerance, the residual at `sol.u` is not zero.
    sol = newton((u, _) -> exp(u + p) - 1, (u, _) -> exp(u + p), (-0.1 + 0p, 0.2 + 0p); abstol = 1.0)
    @test partials(sol.u, 1) ≈ -1

    # The other methods ignore `jac`.
    g = IntervalNonlinearFunction{false}((u, _) -> p + u; jac = (u, _) -> NaN)
    @test partials(solve(IntervalNonlinearProblem{false}(g, tspan)).u, 1) ≈ -1
end

@testset "Sensitivity where jac is $d at the root" for d in (NaN, Inf, 0.0)
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0.0, Partials((1.0,)))
    df(u, _) = iszero(u) ? d : cos(u)
    @testset for hi in (0.25, 1.0e-9), tspan in ((-hi + 0p, hi + 0p), (hi + 0p, -hi + 0p))
        f(u, q) = (abs(u) ≤ hi || throw(DomainError(u)); sin(u) + q)
        @testset "$layout" for (layout, residual, endpoints, parameter) in (
                ("closure and endpoints", (u, _) -> f(u, p), tspan, nothing),
                ("parameter and endpoints", f, tspan, p),
                ("parameter", f, value.(tspan), p),
            )
            sol = newton(residual, df, endpoints, parameter; abstol = 0.0)
            @test value(sol.u) == 0.0
            if iszero(d) || parameter === nothing
                @test sol.retcode == ReturnCode.Failure
                @test isnan(partials(sol.u, 1))
            else
                @test sol.retcode == ReturnCode.Success
                @test partials(sol.u, 1) ≈ -1 atol = 1.0e-10
            end
        end
    end
end

@testset "Steep residual whose jac is 0/0 at the root" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0.0, 1.0)
    k = 1.0e8
    f(u, q) = tanh(k * (u - q))
    removable(u, q) = (z = k * (u - q); k * tanh(z) / (sinh(z) * cosh(z)))
    finite(u, q) = k * sech(k * (u - q))^2
    @testset for tspan in ((-1.0e-7, 1.0e-7), (1.0e-7, -1.0e-7))
        dual_tspan = tspan .+ 0p
        sol = newton((u, _) -> f(u, p), (u, _) -> removable(u, p), dual_tspan)
        @test sol.retcode == ReturnCode.Failure
        @test value(sol.u) == 0.0
        @test all(x -> isnan(partials(x, 1)), (sol.u, sol.left, sol.right))
        for sol in (
                newton((u, _) -> f(u, p), (u, _) -> finite(u, p), dual_tspan),
                newton(f, removable, dual_tspan, p),
                newton(f, removable, tspan, p),
            )
            @test SciMLBase.successful_retcode(sol)
            @test value(sol.u) == 0.0
            @test partials(sol.u, 1) ≈ 1
        end
    end
end

@testset "Sensitivity at an exact Rational endpoint" begin
    T = typeof(Tag(NewtonBisectionTestTag(), Float64))
    root = 4 // 5
    f(u, q) = u - root - q
    @testset for q in (Dual{T}(0 // 1, 1 // 1), Dual{T}(0.0, 1.0)), (tspan, retcode) in (
                ((0.0, root), ReturnCode.ExactSolutionRight),
                ((root, 0.0), ReturnCode.ExactSolutionLeft),
            )
        sol = newton(f, (u, _) -> one(u), tspan, q)
        @test sol.retcode == retcode
        @test all(x -> value(x) === root && partials(x, 1) == 1, (sol.u, sol.left, sol.right))

        sol = newton(f, (u, _) -> zero(u), tspan, q)
        @test sol.retcode == ReturnCode.Failure
        @test all(x -> value(x) === root && isnan(partials(x, 1)), (sol.u, sol.left, sol.right))
    end
end

@testset "Singular root sensitivity" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0.0, 1.0)
    f(u, q) = u^3 * (5 - 3u^2) - q
    jac(u, _) = 15u^2 * (1 - u^2)
    @testset "$layout" for (layout, residual, tspan, parameter) in (
            ("parameter", f, (-1.0, 1.0), p),
            ("closure and endpoints", (u, _) -> f(u, p), (-1.0 + 0p, 1.0 + 0p), nothing),
        )
        sol = newton(residual, jac, tspan, parameter)
        @test sol.retcode == ReturnCode.Failure
        @test value(sol.u) === 0.0
        @test all(x -> isnan(partials(x, 1)), (sol.u, sol.left, sol.right))
    end
end

@testset "No usable slope at the root" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0.0, Partials((1.0,)))
    sol = newton((u, p) -> (abs(u) < 0.1 ? zero(u) : u) + p, (u, _) -> 0.0, (-1.0, 1.0), p)
    @test sol.retcode == ReturnCode.Failure
    @test isnan(partials(sol.u, 1))
end

@testset "Parameter sensitivity with a typed state" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(2.0, Partials((1.0,)))
    f(u::Float64, p) = u^2 - only(p)
    df(u::Float64, p) = 2u
    @testset for tspan in ((1.0, 2.0), (1.0 + 0p, 2.0 + 0p)), q in (p, [p])
        sol = newton(f, df, tspan, q; abstol = 1.0e-12)
        @test sol.retcode == ReturnCode.Success
        @test value(sol.u) ≈ sqrt(2) atol = 1.0e-10
        @test partials(sol.u, 1) ≈ 1 / (2sqrt(2)) atol = 1.0e-10
    end
end

@testset "Nonfinite jac where f cannot be differentiated in u" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0.0, 1.0)
    typed(u::Float64, q) = expm1(u) - q
    untyped(u, q) = expm1(u) - q
    guarded(u, q) = 0.0 ≤ u ≤ 0.0 ? u - q : throw(DomainError(u))
    jac(u, _) = iszero(u) ? NaN : exp(u)
    @testset "$f, $tspan" for (f, tspan) in (
                (typed, (-1.0, 1.0)), (guarded, (0.0, 0.0)), (guarded, (-0.0, 0.0)),
            ), endpoints in (tspan, tspan .+ 0p)
        sol = newton(f, jac, endpoints, p; abstol = 0.0)
        @test sol.retcode == ReturnCode.Failure
        @test value(sol.u) == 0.0
        @test all(x -> isnan(partials(x, 1)), (sol.u, sol.left, sol.right))
    end
    @testset for endpoints in ((-1.0, 1.0), (-1.0 + 0p, 1.0 + 0p))
        sol = newton(untyped, jac, endpoints, p; abstol = 0.0)
        @test SciMLBase.successful_retcode(sol)
        @test value(sol.u) == 0.0
        @test partials(sol.u, 1) == 1.0
    end
    root(q) = newton(typed, jac, (-1.0, 1.0), q; abstol = 0.0).u
    @test isnan(ForwardDiff.derivative(q -> ForwardDiff.derivative(root, q), 0.0))
    rational = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0 // 1, 1 // 1)
    sol = newton((u, q) -> (u - 4 // 5)^3 - q, (u, _) -> NaN, (0.0, 4 // 5), rational)
    @test sol.retcode == ReturnCode.Failure
    @test value(sol.u) === 4 // 5
    @test isnan(partials(sol.u, 1))
    failing(u, q) = u isa Dual ? throw(DomainError(u)) : expm1(u) - q
    @test_throws DomainError newton(failing, jac, (-1.0, 1.0), p; abstol = 0.0)
end

@testset "Mixed-precision ForwardDiff sensitivity" begin
    T = typeof(Tag(NewtonBisectionTestTag(), Float32))
    p = Dual{T}(2.0f0, 1.0f0)
    f(u, q) = u^2 - q
    jac(u, _) = 2u
    root = sqrt(2.0)
    abstol = 1.0e-12
    @testset "$layout" for (layout, residual, tspan, parameter) in (
            ("parameter", f, (1.0, 2.0), p),
            ("closure and endpoints", (u, _) -> f(Float64(u), p), (1.0f0 + 0p, 2.0f0 + 0p), nothing),
            ("parameter and endpoints", f, (1.0 + 0p, 2.0 + 0p), p),
        )
        sol = newton(residual, jac, tspan, parameter; abstol)
        @test sol.retcode == ReturnCode.Success
        @test value(sol.left) ≤ root ≤ value(sol.right)
        @test abs(value(sol.u) - root) <= abstol
        for x in (sol.u, sol.left, sol.right)
            @test x isa Dual{T, Float64, 1}
            @test partials(x, 1) ≈ 1 / (2root) atol = abstol rtol = 0
        end
    end
end

@testset "Sensitivity refreshes the Jacobian cache" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(2.0, Partials((1.0,)))
    @testset for tspan in ((1.0, 2.0), (1.0 + 0p, 2.0 + 0p))
        last_u = Ref(NaN)
        f(u, q) = (last_u[] = u; u^2 - q)
        jac(u, _) = last_u[] === u ? 2u : error("Stale Jacobian cache")
        sol = newton(f, jac, tspan, p; abstol = 1.0e-12)
        @test sol.retcode == ReturnCode.Success
        @test value(sol.u) ≈ sqrt(2) atol = 1.0e-10
        @test partials(sol.u, 1) ≈ 1 / (2sqrt(2)) atol = 1.0e-10
    end
end

@testset "Sensitivity at an endpoint of a one-ULP bracket" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0.0, Partials((1.0,)))
    lo, hi = prevfloat(1.0), 1.0
    tspan = (lo, hi)
    dual_tspan = (lo + 0p, hi + 0p)
    f(u, q) = (lo ≤ u ≤ hi || throw(DomainError(u)); u - hi + q)
    jac(u, _) = u == hi ? NaN : 1.0
    @testset "$layout" for (layout, residual, endpoints, parameter) in (
            ("parameter", f, tspan, p),
            ("parameter and endpoints", f, dual_tspan, p),
        )
        sol = newton(residual, jac, endpoints, parameter)
        @test sol.retcode == ReturnCode.ExactSolutionRight
        @test value(sol.u) == hi
        @test partials(sol.u, 1) == -1
    end
    sol = newton((u, _) -> f(u, p), jac, dual_tspan)
    @test sol.retcode == ReturnCode.Failure
    @test value(sol.u) == hi
    @test isnan(partials(sol.u, 1))
end

@testset "Failed primal solve bypasses sensitivity callbacks" begin
    p = Dual{typeof(Tag(NewtonBisectionTestTag(), Float64))}(0.0, Partials((1.0,)))
    tspan = (-1.0, 1.0)
    dual_tspan = (-1.0 + 0p, 1.0 + 0p)
    f(u, q) = (u == -1.0 ? NaN : u) + q
    @testset "$layout" for (layout, residual, endpoints, parameter) in (
            ("parameter", f, tspan, p),
            ("parameter and endpoints", f, dual_tspan, p),
            ("closure and endpoints", (u, _) -> f(u, p), dual_tspan, nothing),
        )
        residual_calls = Ref(0)
        jac_calls = Ref(0)
        counted_f(u, q) = (residual_calls[] += 1; residual(u, q))
        jac(u, _) = (jac_calls[] += 1; throw(DomainError(u)))
        sol = newton(counted_f, jac, endpoints, parameter)
        @test sol.retcode == ReturnCode.Failure
        @test value(sol.u) == -1.0
        @test isnan(sol.resid)
        @test (value(sol.left), value(sol.right)) == tspan
        @test isnan(partials(sol.u, 1))
        @test residual_calls[] == 1
        @test jac_calls[] == 0
    end
end

@testset "Hessian with respect to the parameters" begin
    root(p) = sqrt(p[1] * p[2])
    f(u, p) = u^2 - p[1] * p[2]
    p0 = [2.0, 1.0]
    @testset for tspan in (p -> (1.0, 3.0), p -> (1.0 + 0p[1], 3.0 + 0p[1]))
        hessian = ForwardDiff.hessian(p -> newton(f, (u, p) -> 2u, tspan(p), p; abstol = 1.0e-14).u, p0)
        @test hessian ≈ ForwardDiff.hessian(root, p0)
    end
end
