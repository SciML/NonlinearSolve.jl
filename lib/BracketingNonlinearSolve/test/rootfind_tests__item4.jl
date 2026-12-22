using BracketingNonlinearSolve

using ForwardDiff: ForwardDiff, Dual, Partials, Tag, partials

# Mixed case: tspan has Duals AND f's closure captures Dual-valued state.
# The derivative w.r.t. the boundary point is zero, but dt*/dθ is nonzero
# via the implicit function theorem: dt*/dθ = -(∂f/∂θ)/(∂f/∂t).
# Uses a proper ForwardDiff Tag (not Nothing) so nested Dual ordering works.
struct TestMixedTag end
@testset "mixed: closure captures Duals" for alg in (
        Alefeld(), Bisection(), Brent(), Falsi(), ITP(), Ridder(), ModAB(), nothing,
    )
    @testset for p_val in [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
        TTag = typeof(Tag(TestMixedTag(), Float64))
        p = Dual{TTag}(p_val, Partials((1.0,)))
        exact_root = sqrt(2 / p_val)
        exact_deriv = -sqrt(2) / (2 * p_val^(3 / 2))

        cond(t, _ = nothing) = 1 - p / 2 * t^2

        t_left = Dual{TTag}(0.0, Partials((0.0,)))
        t_right = Dual{TTag}(exact_root + 0.5, Partials((0.0,)))

        prob = IntervalNonlinearProblem{false}(cond, (t_left, t_right))
        sol = solve(prob, alg; abstol = 0.0, reltol = 0.0)

        @test ForwardDiff.value(sol.u) ≈ exact_root atol = 1.0e-10
        @test partials(sol.u, 1) ≈ exact_deriv rtol = 1.0e-3
        @test all(isfinite, [partials(sol.left, 1), partials(sol.right, 1)])
    end
end

# Pure tspan-Dual case: f returns plain floats, derivative w.r.t. boundary is zero.
struct TestPureTag end
@testset "pure: f returns Float64" for alg in (
        Alefeld(), Bisection(), Brent(), Falsi(), ITP(), Ridder(), ModAB(), nothing,
    )
    f_plain(t, _ = nothing) = t^2 - 2.0

    TTag = typeof(Tag(TestPureTag(), Float64))
    t_left = Dual{TTag}(0.0, Partials((1.0,)))
    t_right = Dual{TTag}(3.0, Partials((1.0,)))

    prob = IntervalNonlinearProblem{false}(f_plain, (t_left, t_right))
    sol = solve(prob, alg; abstol = 0.0, reltol = 0.0)

    @test ForwardDiff.value(sol.u) ≈ sqrt(2.0) atol = 1.0e-10
    @test partials(sol.u, 1) == 0.0
    @test partials(sol.left, 1) == 0.0
    @test partials(sol.right, 1) == 0.0
end

# Solver kwargs stored in the problem survive the value-typed inner solve.
struct TestStoredKwargsTag end
@testset "stored problem kwargs" for alg in (
        Alefeld(), Bisection(), Brent(), Falsi(), ITP(), Ridder(), ModAB(), nothing,
    )
    TTag = typeof(Tag(TestStoredKwargsTag(), Float64))

    f_plain(t, _ = nothing) = t^2 - 2.0
    t_left = Dual{TTag}(0.0, Partials((1.0,)))
    t_right = Dual{TTag}(3.0, Partials((1.0,)))
    prob = IntervalNonlinearProblem(f_plain, (t_left, t_right); abstol = 0.0, reltol = 0.0)
    sol = solve(prob, alg)
    @test ForwardDiff.value(sol.u) ≈ sqrt(2.0) atol = 1.0e-10
    @test partials(sol.u, 1) == 0.0
    @test partials(sol.left, 1) == 0.0
    @test partials(sol.right, 1) == 0.0

    p_val = 2.0
    p = Dual{TTag}(p_val, Partials((1.0,)))
    exact_root = sqrt(2 / p_val)
    exact_deriv = -sqrt(2) / (2 * p_val^(3 / 2))
    cond(t, _ = nothing) = 1 - p / 2 * t^2
    t_left = Dual{TTag}(0.0, Partials((0.0,)))
    t_right = Dual{TTag}(exact_root + 0.5, Partials((0.0,)))
    prob = IntervalNonlinearProblem(cond, (t_left, t_right); abstol = 0.0, reltol = 0.0)
    sol = solve(prob, alg)
    @test ForwardDiff.value(sol.u) ≈ exact_root atol = 1.0e-10
    @test partials(sol.u, 1) ≈ exact_deriv rtol = 1.0e-3

    g(s) = solve(
        IntervalNonlinearProblem((t, _) -> t^2 - 2, (0.0 * s, 2.0 * s); abstol = 1.0e-12),
        alg
    ).u
    @test ForwardDiff.derivative(g, 1.0) == 0.0
end

@testset "stored abstol matches solve-time abstol" for alg in (Bisection(), Falsi(), ITP())
    TTag = typeof(Tag(TestStoredKwargsTag(), Float64))
    f_plain(t, _ = nothing) = t^2 - 2.0
    tspan = (Dual{TTag}(1.0, Partials((1.0,))), Dual{TTag}(20.0, Partials((1.0,))))
    abstol = 1.0e-3
    sol_stored = solve(IntervalNonlinearProblem(f_plain, tspan; abstol), alg)
    sol_passed = solve(IntervalNonlinearProblem(f_plain, tspan), alg; abstol)
    @test abs(ForwardDiff.value(sol_stored.u) - sqrt(2)) < abstol
    @test abs(ForwardDiff.value(sol_stored.u) - sqrt(2)) > eps(Float64)
    @test ForwardDiff.value(sol_stored.u) == ForwardDiff.value(sol_passed.u)
end

@testset "captured Duals with real and Dual endpoints" begin
    for alg in (Bisection(), Brent(), ModAB()),
            (dualspan, capture) in ((false, true), (true, true), (true, false))
        local last_sol = nothing
        deriv = ForwardDiff.derivative(2.0) do x
            shift = capture ? x : 1.0
            f(t, p) = t - p - (shift > 0 ? 1.0 : -1.0)
            span = dualspan ? (zero(x), 5 * one(x)) : (0.0, 5.0)
            sol = solve(IntervalNonlinearProblem{false}(f, span, x), alg; abstol = 1.0e-13)
            @test sol !== nothing
            last_sol = sol
            return sol.u
        end
        @test ForwardDiff.value(last_sol.u) ≈ 3.0 atol = 1.0e-10
        @test deriv ≈ 1.0 atol = 1.0e-6
        @test partials(last_sol.left, 1) ≈ 1.0 atol = 1.0e-6
        @test partials(last_sol.right, 1) ≈ 1.0 atol = 1.0e-6
    end

    for alg in (Bisection(), Brent(), ModAB())
        local last_sol = nothing
        deriv = ForwardDiff.derivative(2.0) do x
            f(t, p) = t - p.a - (x > 0 ? 1.0 : -1.0)
            sol = solve(
                IntervalNonlinearProblem{false}(f, (0.0, 5.0), (; a = x)), alg;
                abstol = 1.0e-13
            )
            @test sol !== nothing
            last_sol = sol
            return sol.u
        end
        @test ForwardDiff.value(last_sol.u) ≈ 3.0 atol = 1.0e-10
        @test deriv ≈ 1.0 atol = 1.0e-6
        @test partials(last_sol.left, 1) ≈ 1.0 atol = 1.0e-6
        @test partials(last_sol.right, 1) ≈ 1.0 atol = 1.0e-6
    end
end

@testset "captured Duals in narrow Float32 brackets" begin
    a = 1.0f-4
    for span in ((0.0f0, 3a), (3a, 0.0f0))
        local last_sol = nothing
        deriv = ForwardDiff.derivative(1.0f0) do x
            function f(t, p)
                0.0f0 ≤ t ≤ 3a || throw(DomainError(t))
                return (t / a)^2 - (x > 0 ? p : -p)
            end
            sol = solve(IntervalNonlinearProblem{false}(f, span, x), Falsi(); abstol = eps(a))
            last_sol = sol
            return sol.u
        end
        expected_deriv = a / (2 * sqrt(1.0f0))
        @test ForwardDiff.value(last_sol.u) ≈ a rtol = 1.0f-4
        @test deriv ≈ expected_deriv rtol = 1.0f-2
        @test partials(last_sol.left, 1) ≈ expected_deriv rtol = 1.0f-2
        @test partials(last_sol.right, 1) ≈ expected_deriv rtol = 1.0f-2
    end
end
