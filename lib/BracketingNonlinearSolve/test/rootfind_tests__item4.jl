using BracketingNonlinearSolve

using ForwardDiff: ForwardDiff, Dual, Partials, Tag, partials

# Mixed case: tspan has Duals AND f's closure captures Dual-valued state.
# The derivative w.r.t. the boundary point is zero, but dt*/dθ is nonzero
# via the implicit function theorem: dt*/dθ = -(∂f/∂θ)/(∂f/∂t).
# Uses a proper ForwardDiff Tag (not Nothing) so nested Dual ordering works.
struct TestMixedTag end
@testset "mixed: closure captures Duals" for alg in (
        Alefeld(), Bisection(), Brent(), Falsi(), ITP(), Ridder(), ModAB(), NewtonBisection(),
        nothing,
    )
    @testset for p_val in [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
        TTag = typeof(Tag(TestMixedTag(), Float64))
        p = Dual{TTag}(p_val, Partials((1.0,)))
        exact_root = sqrt(2 / p_val)
        exact_deriv = -sqrt(2) / (2 * p_val^(3 / 2))

        cond = IntervalNonlinearFunction{false}((t, _) -> 1 - p / 2 * t^2; jac = (t, _) -> -p * t)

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

@testset "captured Duals recover local interval slopes" begin
    for (T, k, widths) in (
                (Float64, 1000.0, (2.0, 1024.0)),
                (Float32, 100.0f0, (2.0f0, 1024.0f0)),
            ), width in widths, alg in (Bisection(), ModAB(), NewtonBracket(ModAB()))
        local last_sol = nothing
        deriv = ForwardDiff.derivative(zero(T)) do x
            function f(t, p)
                t isa T || throw(TypeError(:f, "real time argument", T, t))
                return tanh(k * (t - one(T))) - (p.a + x) / T(2)
            end
            sol = solve(
                IntervalNonlinearProblem{false}(f, (zero(x), width * one(x)), (; a = x)),
                alg; abstol = eps(T)
            )
            @test SciMLBase.successful_retcode(sol)
            last_sol = sol
            return sol.u
        end
        expected = inv(k)
        @test last_sol.alg == alg
        @test ForwardDiff.value(last_sol.u) ≈ one(T) atol = sqrt(eps(T))
        @test deriv ≈ expected rtol = 1.0e-3
        @test partials(last_sol.left, 1) ≈ expected rtol = 1.0e-3
        @test partials(last_sol.right, 1) ≈ expected rtol = 1.0e-3
    end
end

@testset "Dual tspan with real-only, Ref-backed, and nested AD residuals" begin
    for alg in (Bisection(), ModAB(), NewtonBisection(), NewtonBracket(ModAB()), nothing)
        d = ForwardDiff.derivative(0.0) do x
            f(t::Float64, _) = t - 0.3
            return solve(
                IntervalNonlinearProblem{false}(f, (0.0 + zero(x), 1.0 + zero(x))), alg
            ).u
        end
        @test d == 0.0
    end

    ref = Ref{Any}(0.0)
    f_ref(t, _) = t - ref[]
    for alg in (Bisection(), ModAB(), NewtonBisection(), NewtonBracket(ModAB()), nothing)
        d = ForwardDiff.derivative(0.3) do x
            ref[] = x
            return solve(
                IntervalNonlinearProblem{false}(f_ref, (0.0 + zero(x), 1.0 + zero(x))),
                alg; abstol = 1.0e-13
            ).u
        end
        @test d ≈ 1.0 atol = 1.0e-8
    end

    for alg in (Bisection(), ModAB(), NewtonBisection(), NewtonBracket(ModAB()))
        g_dualspan(x) = solve(
            IntervalNonlinearProblem{false}(
                (t, _) -> t^2 - x, (1.0 + zero(x), 3.0 + zero(x))
            ),
            alg; abstol = 1.0e-14
        ).u
        @test ForwardDiff.derivative(g_dualspan, 4.0) ≈ 0.25 atol = 1.0e-8
        @test ForwardDiff.derivative(x -> ForwardDiff.derivative(g_dualspan, x), 4.0) ≈
            -1 / 32 atol = 1.0e-6

        g_realspan(x) = solve(
            IntervalNonlinearProblem{false}(
                (t, p) -> t^2 - (p.a + x) / 2, (1.0, 3.0), (; a = x)
            ),
            alg; abstol = 1.0e-14
        ).u
        @test ForwardDiff.derivative(g_realspan, 4.0) ≈ 0.25 atol = 1.0e-8
        @test ForwardDiff.derivative(x -> ForwardDiff.derivative(g_realspan, x), 4.0) ≈
            -1 / 32 atol = 1.0e-6
    end
end

@testset "Nested AD tag ordering across structured p, tspan, and closure" begin
    for alg in (Bisection(), ModAB(), NewtonBracket(ModAB()))
        mixed_inner_span = ForwardDiff.derivative(3.0) do a
            ForwardDiff.derivative(0.5) do b
                prob = IntervalNonlinearProblem{false}(
                    (t, p) -> t - p.a * b, (zero(b), 4one(b)), (; a)
                )
                return solve(prob, alg; abstol = 1.0e-14).u
            end
        end
        @test mixed_inner_span ≈ 1.0 atol = 1.0e-8

        mixed_nested_span = ForwardDiff.derivative(3.0) do a
            ForwardDiff.derivative(0.5) do b
                z = zero(a + b)
                prob = IntervalNonlinearProblem{false}(
                    (t, p) -> t - p.a * b, (z, 4one(z)), (; a)
                )
                return solve(prob, alg; abstol = 1.0e-14).u
            end
        end
        @test mixed_nested_span ≈ 1.0 atol = 1.0e-8

        mixed_real_span = ForwardDiff.derivative(3.0) do a
            ForwardDiff.derivative(0.5) do b
                prob = IntervalNonlinearProblem{false}(
                    (t, p) -> t - p.a * b, (0.0, 4.0), (; a)
                )
                return solve(prob, alg; abstol = 1.0e-14).u
            end
        end
        @test mixed_real_span ≈ 1.0 atol = 1.0e-8

        mixed_scalar_p = ForwardDiff.derivative(3.0) do a
            ForwardDiff.derivative(0.5) do b
                prob = IntervalNonlinearProblem{false}(
                    (t, p) -> t - p * b, (zero(b), 4one(b)), a
                )
                return solve(prob, alg; abstol = 1.0e-14).u
            end
        end
        @test mixed_scalar_p ≈ 1.0 atol = 1.0e-8
    end
end

@testset "Exact-root bracketing: zero-width and reversed spans" begin
    for alg in (Bisection(), ModAB(), NewtonBracket(ModAB()))
        rev_deriv = ForwardDiff.derivative(0.0) do p
            function f(t, _)
                t == 1 && error("callback evaluated the unused right endpoint")
                return t - p
            end
            return solve(IntervalNonlinearProblem{false}(f, (one(p), zero(p))), alg).u
        end
        @test rev_deriv ≈ 1.0 atol = 1.0e-8

        deg_deriv = ForwardDiff.derivative(0.3) do p
            f(t, _) = t - p
            t = 0.3 + zero(p)
            return solve(IntervalNonlinearProblem{false}(f, (t, t)), alg).u
        end
        @test deg_deriv ≈ 1.0 atol = 1.0e-8
    end
end

@testset "Captured Dual with Float64-returning callback stays unwrapped" begin
    for alg in (Bisection(), ModAB(), NewtonBisection(), nothing)
        d = ForwardDiff.derivative(2.0) do p
            f(t, _) = (p > 0 ? 1.0 : -1.0) * (t - 0.3)
            sol = solve(IntervalNonlinearProblem{false}(f, (0.0, 1.0)), alg)
            @test sol.u isa Float64
            return sol.u
        end
        @test d == 0.0
    end
end

@testset "Nested AD with Float64-only callback" begin
    for alg in (Bisection(), ModAB(), nothing)
        d_real = ForwardDiff.derivative(0.0) do a
            ForwardDiff.derivative(0.0) do b
                f(t::Float64, _) = t - 0.3
                return solve(IntervalNonlinearProblem{false}(f, (0.0, 1.0)), alg).u
            end
        end
        @test d_real == 0.0
    end

    for alg in (Bisection(), ModAB(), NewtonBisection(), nothing)
        d_nested = ForwardDiff.derivative(0.0) do a
            ForwardDiff.derivative(0.0) do b
                f(t::Float64, _) = t - 0.3
                return solve(
                    IntervalNonlinearProblem{false}(f, (0.0 + zero(a + b), 1.0 + zero(a + b))),
                    alg
                ).u
            end
        end
        @test d_nested == 0.0
    end
end

@testset "NewtonBisection with maxiters = 1" begin
    deriv = ForwardDiff.derivative(0.3) do x
        sol = solve(
            IntervalNonlinearProblem{false}((t, p) -> t - p, (0.0, 1.0), x),
            NewtonBisection(); maxiters = 1
        )
        @test sol.retcode == ReturnCode.Success
        return sol.u
    end
    @test deriv ≈ 1.0 atol = 1.0e-8
end

@testset "Non-indexable 2-element tspan and 3-element tuple rejection" begin
    for alg in (Bisection(), Falsi(), ModAB())
        d_p = ForwardDiff.derivative(0.3) do x
            span = Iterators.filter(isfinite, (0.0, 1.0))
            return solve(IntervalNonlinearProblem{false}((t, p) -> t - p, span, x), alg).u
        end
        @test d_p ≈ 1.0 atol = 1.0e-8

        d_t = ForwardDiff.derivative(0.0) do x
            span = Iterators.filter(isfinite, (0.0 + zero(x), 1.0 + zero(x)))
            return solve(IntervalNonlinearProblem{false}((t, _) -> t - 0.3, span), alg).u
        end
        @test d_t == 0.0

        d_c = ForwardDiff.derivative(0.3) do x
            span = Iterators.filter(isfinite, (0.0, 1.0))
            return solve(IntervalNonlinearProblem{false}((t, _) -> t - x, span), alg).u
        end
        @test d_c ≈ 1.0 atol = 1.0e-8
    end

    @test_throws ArgumentError solve(
        IntervalNonlinearProblem{false}(
            (t, p) -> t - p, (0.0, 0.5, 1.0), ForwardDiff.Dual{:bad}(0.3, 1.0)
        ),
        Bisection()
    )
end

@testset "Adjacent-float, zero-width DomainError, and Muller outside bracket" begin
    d_adj = ForwardDiff.derivative(0.5) do p
        span = (prevfloat(0.5), 0.5)
        return solve(IntervalNonlinearProblem{false}((t, _) -> t - p, span), Bisection()).u
    end
    @test d_adj ≈ 1.0 atol = 1.0e-6

    d_zw = ForwardDiff.derivative(0.5) do p
        function f(t, _)
            t > 0.5 && throw(DomainError(t))
            return t - p
        end
        return solve(IntervalNonlinearProblem{false}(f, (0.5, 0.5)), Bisection()).u
    end
    @test d_zw ≈ 1.0 atol = 1.0e-6

    d_mul = ForwardDiff.derivative(2.0) do p
        return solve(IntervalNonlinearProblem{false}((t, _) -> t - p, (0.0, 1.0)), Muller()).u
    end
    @test d_mul ≈ 1.0 atol = 1.0e-6
end


@testset "Dual tspan zero-alloc inference, unorderable tags, and forward zero-width" begin
    D_iv = ForwardDiff.Dual{ForwardDiff.Tag{:p3, Float64}, Float64, 1}
    alloc_solve(prob, alg) = @allocated solve(prob, alg)
    for alg in (ModAB(), Bisection())
        prob_iv = IntervalNonlinearProblem{false}(
            (u, p) -> u^2 - p, (D_iv(0.0, Partials((1.0,))), D_iv(2.0, Partials((1.0,)))), 2.0
        )
        sol_iv = @inferred solve(prob_iv, alg)
        @test SciMLBase.successful_retcode(sol_iv)
        @test alloc_solve(prob_iv, alg) == 0
    end

    prob_unord = IntervalNonlinearProblem(
        (t, p) -> t - p,
        (ForwardDiff.Dual{:t}(0.0, 1.0), ForwardDiff.Dual{:t}(5.0, 1.0)),
        ForwardDiff.Dual{:p}(2.0, 1.0),
    )
    sol_unord = solve(prob_unord, Bisection())
    @test sol_unord.u isa ForwardDiff.Dual{:p, Float64, 1}
    @test ForwardDiff.value(sol_unord.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_unord.u, 1) ≈ 1.0 atol = 1.0e-10

    d_zw_fwd = ForwardDiff.derivative(0.5) do p
        function f(t, _)
            t < 0.5 && throw(DomainError(t))
            return t - p
        end
        return solve(IntervalNonlinearProblem{false}(f, (0.5, 0.5)), Bisection()).u
    end
    @test d_zw_fwd ≈ 1.0 atol = 1.0e-6
end


@testset "Mixed Dual tspan and captured Dual stays zero-alloc and inferred" begin
    D_iv = ForwardDiff.Dual{ForwardDiff.Tag{:p3, Float64}, Float64, 1}
    p_d = D_iv(2.0, Partials((1.0,)))
    prob_mix = IntervalNonlinearProblem{false}(
        (u, _) -> u^2 - p_d,
        (D_iv(0.0, Partials((0.0,))), D_iv(2.0, Partials((0.0,)))),
    )
    alloc_solve(prob, alg) = @allocated solve(prob, alg)
    for alg in (ModAB(), Bisection(), NewtonBracket(ModAB()))
        sol_m = @inferred solve(prob_mix, alg)
        @test SciMLBase.successful_retcode(sol_m)
        @test alloc_solve(prob_mix, alg) == 0
    end
end

@testset "IntervalNonlinearProblem with Symbol fields and nested Symbol-tagged closure" begin
    sol_sym = solve(
        IntervalNonlinearProblem{false}(
            (t, p) -> t^2 - p.vals[1], (0.0, 5.0), (; mode = :fast, vals = Any[4.0]),
        ),
        ModAB(),
    )
    @test SciMLBase.successful_retcode(sol_sym)
    @test sol_sym.u ≈ 2.0 atol = 1.0e-10

    D2 = ForwardDiff.Dual{:ivc2, Float64, 1}
    D1 = ForwardDiff.Dual{:ivc1, D2, 1}
    d = D1(
        D2(4.0, Partials((1.0,))),
        Partials((D2(1.0, Partials((0.0,))),)),
    )
    prob = IntervalNonlinearProblem{false}((t, _) -> t^2 - d, (0.0, 5.0))
    u = solve(prob, ModAB(); abstol = 1.0e-13).u
    @test ForwardDiff.value(ForwardDiff.value(u)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u), 1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u, 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u, 1), 1) ≈ -1 / 32 atol = 1.0e-10
end

@testset "Unorderable tspan and captured closure Dual tags preserve captured sensitivity" begin
    D1 = ForwardDiff.Dual{:tag1, Float64, 1}
    D2 = ForwardDiff.Dual{:tag2, Float64, 1}
    c = D2(2.0, Partials((1.0,)))
    tspan = (D1(0.0, Partials((1.0,))), D1(3.0, Partials((1.0,))))
    for alg in (Bisection(), Brent(), ModAB(), ITP(), Falsi(), Ridder(), NewtonBracket(ModAB()))
        sol = solve(IntervalNonlinearProblem{false}((t, _) -> t^2 - c, tspan), alg; abstol = 1.0e-12)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u isa D2
        @test ForwardDiff.value(sol.u) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(sol.u, 1) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-9

        # Real ForwardDiff.derivative with untagged Dual(0.0, 0.0) endpoints
        d = ForwardDiff.derivative(2.0) do x
            solve(
                IntervalNonlinearProblem{false}(
                    (t, _) -> t^2 - x, (ForwardDiff.Dual(0.0, 0.0), ForwardDiff.Dual(3.0, 0.0))
                ),
                alg; abstol = 1.0e-12,
            ).u
        end
        @test d ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-9
    end

    # Unused captured Dual falls back to zero tspan sensitivity
    unused = D2(0.0, Partials((1.0,)))
    sol_unused = solve(
        IntervalNonlinearProblem{false}((t, _) -> t^2 - 2.0 + 0.0 * (unused - unused), tspan), Brent()
    )
    @test SciMLBase.successful_retcode(sol_unused)
    @test ForwardDiff.value(sol_unused.u) ≈ sqrt(2.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol_unused.u, 1) == 0.0
end

@testset "Nested interval Dual return type stays symmetric across tag order" begin
    Da = ForwardDiff.Dual{ForwardDiff.Tag{:ta, Float64}, Float64, 1}
    Db = ForwardDiff.Dual{ForwardDiff.Tag{:tb, Float64}, Float64, 1}
    s_a = solve(
        IntervalNonlinearProblem{false}(
            (t, p) -> t^2 - p,
            (Da(0.0, Partials((1.0,))), Da(5.0, Partials((1.0,)))),
            Db(2.0, Partials((1.0,))),
        ),
        Brent(),
    )
    s_b = solve(
        IntervalNonlinearProblem{false}(
            (t, p) -> t^2 - p,
            (Db(0.0, Partials((1.0,))), Db(5.0, Partials((1.0,)))),
            Da(2.0, Partials((1.0,))),
        ),
        Brent(),
    )
    @test typeof(s_a.u) === typeof(s_b.u)
end

@testset "Nested interval solves preserve inner Dual tags for non-separable residuals" begin
    # 3-level nested ForwardDiff with captured Duals (non-separable f)
    u_exact(a, b, c) = (-b + sqrt(b^2 + 4 * a * c)) / 2
    expected = ForwardDiff.derivative(
        a -> ForwardDiff.derivative(
            b -> ForwardDiff.derivative(c -> u_exact(a, b, c), 5.0), 3.0
        ),
        2.0,
    )
    for alg in (ModAB(), Brent())
        got = ForwardDiff.derivative(2.0) do a
            ForwardDiff.derivative(3.0) do b
                ForwardDiff.derivative(5.0) do c
                    prob = IntervalNonlinearProblem{false}(
                        (u, _) -> u^2 + b * u - a * c, (0.0, 10.0)
                    )
                    return solve(prob, alg; abstol = 1.0e-14).u
                end
            end
        end
        @test got ≈ expected atol = 1.0e-8
    end

    got_nb = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            ForwardDiff.derivative(5.0) do c
                fn = IntervalNonlinearFunction{false}(
                    (u, _) -> u^2 + b * u - a * c; jac = (u, _) -> 2 * u + b
                )
                return solve(
                    IntervalNonlinearProblem{false}(fn, (0.0, 10.0)),
                    NewtonBracket(ModAB()); abstol = 1.0e-14,
                ).u
            end
        end
    end
    @test got_nb ≈ expected atol = 1.0e-8

    # 2-level nested ForwardDiff with captured Duals and third-tag Dual tspan
    u_exact2(a, b) = (-b + sqrt(b^2 + 4 * a)) / 2
    expected2 = ForwardDiff.derivative(
        a -> ForwardDiff.derivative(b -> u_exact2(a, b), 3.0), 2.0
    )
    struct _Tspan3Tag end
    got2 = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            Ts = typeof(ForwardDiff.Tag(_Tspan3Tag(), Float64))
            tspan = (ForwardDiff.Dual{Ts}(0.0, 1.0), ForwardDiff.Dual{Ts}(10.0, 1.0))
            sol = solve(
                IntervalNonlinearProblem{false}((u, _) -> u^2 + b * u - a, tspan),
                ModAB(); abstol = 1.0e-14,
            )
            return ForwardDiff.value(sol.u)
        end
    end
    @test got2 ≈ expected2 atol = 1.0e-8
end

struct _BufTagT end
struct _BufTagF end
@testset "Float64-buffer callback with nested Dual tspan tags" begin
    T_t = typeof(Tag(_BufTagT(), Float64))
    T_f = typeof(Tag(_BufTagF(), Float64))
    dt(x) = Dual{T_t}(x, Partials((1.0,)))
    df(x) = Dual{T_f}(x, Partials((1.0,)))

    expected = 1 / (2 * sqrt(2.0))
    buf = zeros(1)

    # T_t ≺ T_f: inner tspan tag, outer captured Dual
    c_outer = df(2.0)
    f_buf_outer(t, _) = (buf[1] = t; buf[1]^2 - c_outer)
    fn_jac_outer = IntervalNonlinearFunction{false}(
        f_buf_outer; jac = (t, _) -> (buf[1] = t; 2 * buf[1])
    )
    for alg in (ModAB(), Bisection(), Brent(), NewtonBracket(ModAB()))
        sol = solve(IntervalNonlinearProblem{false}(f_buf_outer, (dt(0.0), dt(2.0))), alg)
        @test sol.u isa Dual{T_f, Dual{T_t, Float64, 1}, 1}
        @test ForwardDiff.value(ForwardDiff.value(sol.u)) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.value(ForwardDiff.partials(sol.u, 1)) ≈ expected atol = 1.0e-10
    end
    sol_nbj = solve(
        IntervalNonlinearProblem{false}(fn_jac_outer, (dt(0.0), dt(2.0))),
        NewtonBracket(ModAB()),
    )
    @test sol_nbj.u isa Dual{T_f, Dual{T_t, Float64, 1}, 1}
    @test ForwardDiff.value(ForwardDiff.partials(sol_nbj.u, 1)) ≈ expected atol = 1.0e-10

    # Reverse order: outer tspan-only tag (T_f ≺ T_t or using fresh tag ordered after T_f)
    c_inner = Dual{T_t}(2.0, Partials((1.0,)))
    f_buf_inner(t, _) = (buf[1] = t; buf[1]^2 - c_inner)
    for alg in (ModAB(), NewtonBracket(ModAB()))
        sol_rev = solve(
            IntervalNonlinearProblem{false}(f_buf_inner, (df(0.0), df(2.0))), alg
        )
        @test ForwardDiff.value(ForwardDiff.value(sol_rev.u)) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.value(sol_rev.u), 1) ≈ expected atol = 1.0e-10
        @test ForwardDiff.value(ForwardDiff.partials(sol_rev.u, 1)) ≈ 0.0 atol = 1.0e-10
    end
end

@testset "IntervalNonlinearProblem with Complex{Dual} parameter" begin
    f_c(t, p) = t^2 - real(p.c)
    g = ForwardDiff.derivative(2.0) do x
        prob = IntervalNonlinearProblem{false}(f_c, (0.0, 4.0), (; c = Complex(x, one(x))))
        solve(prob, ModAB()).u
    end
    @test g ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
end

@testset "Zero-partial Dual in IntervalNonlinearProblem" begin
    d0 = Dual{:z}(2.0)
    sol_p = solve(IntervalNonlinearProblem((u, p) -> u^2 - p, (0.0, 3.0), d0), ModAB())
    @test SciMLBase.successful_retcode(sol_p)
    @test sol_p.u isa Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_p.u) ≈ sqrt(2.0) atol = 1.0e-10

    sol_cap = solve(
        IntervalNonlinearProblem((u, _) -> u^2 - d0, (0.0, 3.0)), ModAB()
    )
    @test SciMLBase.successful_retcode(sol_cap)
    @test sol_cap.u isa Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_cap.u) ≈ sqrt(2.0) atol = 1.0e-10
end

@testset "Unorderable Dual in p and tspan for IntervalNonlinearProblem" begin
    d_a = Dual{:a}(2.0, Partials((1.0,)))
    d_b = Dual{:b}(0.0, Partials((1.0,)))
    expected = 1 / (2 * sqrt(2.0))

    for alg in (ModAB(), Brent(), NewtonBracket(ModAB()))
        sol_sc = solve(
            IntervalNonlinearProblem((u, p) -> u^2 - p, (d_b, 5.0 + d_b), d_a), alg
        )
        @test sol_sc.u isa Dual{:a, Float64, 1}
        @test ForwardDiff.value(sol_sc.u) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(sol_sc.u, 1) ≈ expected atol = 1.0e-10

        sol_nt = solve(
            IntervalNonlinearProblem((u, p) -> u^2 - p.a, (d_b, 5.0 + d_b), (; a = d_a)),
            alg,
        )
        @test sol_nt.u isa Dual{:a, Float64, 1}
        @test ForwardDiff.value(sol_nt.u) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(sol_nt.u, 1) ≈ expected atol = 1.0e-10
    end
end


@testset "Mutually unorderable Dual tags in tspan endpoints" begin
    t1 = Dual{:ta}(0.0, Partials((1.0,)))
    t2 = Dual{:tb}(2.0, Partials((1.0,)))
    expected = 1 / (2 * sqrt(2.0))

    for alg in (Brent(), Bisection(), NewtonBisection())
        sol_a = solve(
            IntervalNonlinearProblem((u, p) -> u^2 - p, (t1, t2), Dual{:tp}(2.0, Partials((1.0,)))),
            alg,
        )
        @test SciMLBase.successful_retcode(sol_a)
        @test sol_a.u isa Dual{:tp, Float64, 1}
        @test ForwardDiff.value(sol_a.u) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(sol_a.u, 1) ≈ expected atol = 1.0e-10
    end

    for alg in (Brent(), Bisection())
        sol_b = solve(IntervalNonlinearProblem((u, p) -> u^2 - p, (t1, t2), 2.0), alg)
        @test SciMLBase.successful_retcode(sol_b)
        @test !(sol_b.u isa Dual)
        @test sol_b.u ≈ sqrt(2.0) atol = 1.0e-10
    end
end


@testset "Constant interval residual with nested non-standard inner tag" begin
    d = Dual{:sym}(2.0, Partials((1.0,)))
    r = ForwardDiff.derivative(
        x -> solve(IntervalNonlinearProblem{false}((t, p) -> t - 1.0, (0.0, 3.0), (; a = x)), ModAB()).u,
        d,
    )
    @test r isa Dual{:sym, Float64, 1}
    @test ForwardDiff.value(r) ≈ 0.0 atol = 1.0e-10
    @test ForwardDiff.partials(r, 1) ≈ 0.0 atol = 1.0e-10
end

@testset "Three-level nested interval Dual with non-standard middle tag" begin
    for T1 in (Tag{:iv1, Float64}, :iv1_sym)
        T2 = Tag{:iv2, Float64}
        D2 = Dual{T2, Float64, 1}
        Dm = Dual{:ivmid, D2, 1}
        D1 = Dual{T1, Dm, 1}
        d3 = D1(
            Dm(
                D2(4.0, Partials((1.0,))),
                Partials((D2(1.0, Partials((0.0,))),)),
            ),
            Partials(
                (
                    Dm(
                        D2(1.0, Partials((0.0,))),
                        Partials((D2(0.0, Partials((0.0,))),)),
                    ),
                )
            ),
        )
        sol = solve(
            IntervalNonlinearProblem{false}((t, _) -> t^2 - d3, (0.0, 5.0)),
            ModAB();
            abstol = 1.0e-13,
        )
        @test SciMLBase.successful_retcode(sol)
        @test sol.u isa D1
        u = sol.u
        @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(u))) ≈ 2.0 atol = 1.0e-10
        @test partials(ForwardDiff.value(ForwardDiff.value(u)), 1) ≈ 0.25 atol = 1.0e-10
        @test ForwardDiff.value(partials(ForwardDiff.value(u), 1)) ≈ 0.25 atol = 1.0e-10
        @test ForwardDiff.value(ForwardDiff.value(partials(u, 1))) ≈ 0.25 atol = 1.0e-10
        @test partials(partials(ForwardDiff.value(u), 1), 1) ≈ -1 / 32 atol = 1.0e-10
        @test partials(ForwardDiff.value(partials(u, 1)), 1) ≈ -1 / 32 atol = 1.0e-10
        @test ForwardDiff.value(partials(partials(u, 1), 1)) ≈ -1 / 32 atol = 1.0e-10
        @test partials(partials(partials(u, 1), 1), 1) ≈ 3 / 256 atol = 1.0e-10
    end
end


@testset "Interval time derivative wraps unorderable t with N zero partials" begin
    x = Dual{:outer}(2.0, Partials((1.0,)))
    r = ForwardDiff.derivative(x) do a
        prob = IntervalNonlinearProblem{false}(
            (t, _) -> begin
                val = t^2 - a
                if t isa Dual
                    buf = Ref(t)
                    buf[] = val
                    return buf[]
                end
                return val
            end,
            (0.0, 10.0),
        )
        solve(prob, Brent()).u
    end
    @test r isa Dual{:outer, Float64, 1}
    @test ForwardDiff.value(r) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
    @test partials(r, 1) ≈ -1 / (4 * 2.0^(3 / 2)) atol = 1.0e-10
end

@testset "NewtonBracket jac capturing Dual with structured p and Dual tspan" begin
    r_iv = ForwardDiff.derivative(2.0) do a
        fn = IntervalNonlinearFunction{false}(
            (t, p) -> t^2 - p.b * t - 1.0;
            jac = (t, p) -> 2 * t - a,
        )
        prob = IntervalNonlinearProblem(fn, (0.0 + zero(a), 5.0 + zero(a)), (; b = a))
        return solve(prob, NewtonBracket(ModAB())).u
    end
    @test r_iv isa Float64
    @test r_iv ≈ 0.5 + 0.5 / sqrt(2.0) atol = 1.0e-10
end

struct _R26UnstrippableBox{T}
    a::T
end

@testset "IntervalNonlinearProblem InitialFailure gives zero derivative" begin
    d_strip = ForwardDiff.derivative(2.0) do a
        solve(IntervalNonlinearProblem((u, p) -> u^2 + p, (1.0, 2.0), a), ITP()).u
    end
    d_cap = ForwardDiff.derivative(2.0) do a
        solve(IntervalNonlinearProblem((u, _) -> u^2 + a, (1.0, 2.0)), ITP()).u
    end
    d_box = ForwardDiff.derivative(2.0) do a
        solve(
            IntervalNonlinearProblem(
                (u, p) -> u^2 + p.a, (1.0, 2.0), _R26UnstrippableBox(a)
            ),
            ITP(),
        ).u
    end
    d_nb = ForwardDiff.derivative(2.0) do a
        fn = IntervalNonlinearFunction((u, _) -> u^2 + a; jac = (u, _) -> 2u)
        solve(IntervalNonlinearProblem(fn, (1.0, 2.0)), NewtonBracket()).u
    end
    @test d_strip == 0.0
    @test d_cap == 0.0
    @test d_box == 0.0
    @test d_nb == 0.0
end

@testset "Muller complex/Dual middle and captured Set{Dual}" begin
    # (a) Complex tspan + Dual p
    da = ForwardDiff.derivative(4.0) do p
        prob = IntervalNonlinearProblem((u, p) -> u^2 + p, (0.0 + 0.0im, 2.0 + 1.0im), p)
        return imag(solve(prob, Muller()).u)
    end
    @test da isa Float64
    @test da ≈ 0.25 atol = 1.0e-8

    # (b) Real tspan + Complex Muller.middle + Dual p
    db = ForwardDiff.derivative(4.0) do p
        prob = IntervalNonlinearProblem((u, p) -> u^2 + p, (0.0, 2.0), p)
        return imag(solve(prob, Muller(1.0 + 0.1im)).u)
    end
    @test db isa Float64
    @test db ≈ 0.25 atol = 1.0e-8

    # (c) Complex tspan + captured Dual
    dc = ForwardDiff.derivative(4.0) do p
        prob = IntervalNonlinearProblem((u, _) -> u^2 + p, (0.0 + 0.0im, 2.0 + 1.0im))
        return imag(solve(prob, Muller()).u)
    end
    @test dc isa Float64
    @test dc ≈ 0.25 atol = 1.0e-8

    # (d) Dual Muller.middle + Dual p
    dd = ForwardDiff.derivative(4.0) do p
        prob = IntervalNonlinearProblem((u, p) -> u^2 - p, (0.0, 3.0), p)
        return solve(prob, Muller(p / 2)).u
    end
    @test dd isa Float64
    @test dd ≈ 0.25 atol = 1.0e-8

    # (e) Dual Muller.middle + captured Dual
    de = ForwardDiff.derivative(4.0) do p
        prob = IntervalNonlinearProblem((u, _) -> u^2 - p, (0.0, 3.0))
        return solve(prob, Muller(p / 2)).u
    end
    @test de isa Float64
    @test de ≈ 0.25 atol = 1.0e-8

    # Set{Dual} captured in closure + IntervalNonlinearProblem
    ds = ForwardDiff.derivative(4.0) do x
        s = Set([x])
        prob = IntervalNonlinearProblem{false}((u, _) -> u^2 - sum(s), (0.0, 5.0))
        return solve(prob, Brent()).u
    end
    @test ds isa Float64
    @test ds ≈ 0.25 atol = 1.0e-8
end

@testset "Muller complex root from real tspan or Complex{Dual} p" begin
    d = ForwardDiff.Dual{ForwardDiff.Tag{:r28_muller, Float64}, Float64, 1}(
        1.0, ForwardDiff.Partials((1.0,))
    )
    dc = Complex(d, zero(d))

    for alg in (Muller(), Muller(0.2))
        s1 = solve(IntervalNonlinearProblem((t, p) -> t^2 + p + 0im, (-1.0, 1.0), d), alg)
        @test s1.retcode == SciMLBase.ReturnCode.Success
        @test ForwardDiff.value(real(s1.u)) ≈ 0.0 atol = 1.0e-8
        @test ForwardDiff.value(imag(s1.u)) ≈ 1.0 atol = 1.0e-8
        @test ForwardDiff.partials(imag(s1.u), 1) ≈ 0.5 atol = 1.0e-8
    end

    for p in (dc, (; a = dc))
        fn = p isa NamedTuple ? ((t, q) -> t^2 + q.a) : ((t, q) -> t^2 + q)
        s2 = solve(IntervalNonlinearProblem(fn, (-1.0, 1.0), p), Muller())
        @test s2.retcode == SciMLBase.ReturnCode.Success
        @test ForwardDiff.value(real(s2.u)) ≈ 0.0 atol = 1.0e-8
        @test ForwardDiff.value(imag(s2.u)) ≈ 1.0 atol = 1.0e-8
        @test ForwardDiff.partials(imag(s2.u), 1) ≈ 0.5 atol = 1.0e-8
    end

    dt_lo = ForwardDiff.Dual{ForwardDiff.Tag{:r28_muller, Float64}, Float64, 1}(
        -1.0, ForwardDiff.Partials((0.0,))
    )
    dt_hi = ForwardDiff.Dual{ForwardDiff.Tag{:r28_muller, Float64}, Float64, 1}(
        1.0, ForwardDiff.Partials((0.0,))
    )
    s3 = solve(
        IntervalNonlinearProblem((t, _) -> t^2 + d + 0im, (dt_lo, dt_hi)), Muller()
    )
    @test s3.retcode == SciMLBase.ReturnCode.Success
    @test ForwardDiff.value(real(s3.u)) ≈ 0.0 atol = 1.0e-8
    @test ForwardDiff.value(imag(s3.u)) ≈ 1.0 atol = 1.0e-8
    @test ForwardDiff.partials(imag(s3.u), 1) ≈ 0.5 atol = 1.0e-8

    # Nested AD stationary root with df/dt = Dual(0.0, nonzero) returns finite zero derivative
    res_stat = ForwardDiff.derivative(0.0) do x
        ForwardDiff.derivative(0.0) do y
            f_stat = IntervalNonlinearFunction{false}(
                (t, _) -> x * (t - 1) + (t - 1)^3 - y;
                jac = (t, _) -> x + 3 * (t - 1)^2,
            )
            solve(IntervalNonlinearProblem{false}(f_stat, (1.0, 1.0)), NewtonBracket()).u
        end
    end
    @test res_stat === 0.0

    # Zero-partial outer Dual over inner Dual does not crash StripDual
    T1_z0 = typeof(ForwardDiff.Tag(exp, Float64))
    T2_z0 = typeof(ForwardDiff.Tag(log, Float64))
    D2_z0 = ForwardDiff.Dual{T2_z0, Float64, 1}
    d2_z0 = D2_z0(3.0, ForwardDiff.Partials((1.0,)))
    d1_z0 = ForwardDiff.Dual{T1_z0}(d2_z0, ForwardDiff.Partials{0, D2_z0}(()))
    s_z0 = solve(
        IntervalNonlinearProblem{false}((u, p) -> u^2 - p.a - p.b, (0.0, 3.0), (; a = d1_z0, b = d2_z0)),
        Brent(),
    )
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(s_z0.u))) ≈ sqrt(6.0) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(s_z0.u, 1))) ≈
        0.5 / sqrt(6.0) atol = 1.0e-10

    D2_z0_ord = ForwardDiff.Dual{T1_z0, Float64, 1}
    d2_z0_ord = D2_z0_ord(3.0, ForwardDiff.Partials((1.0,)))
    d1_z0_ord = ForwardDiff.Dual{T2_z0}(d2_z0_ord, ForwardDiff.Partials{0, D2_z0_ord}(()))
    s_z0_ord = solve(
        IntervalNonlinearProblem{false}((u, p) -> u^2 - p.a - p.b, (0.0, 3.0), (; a = d1_z0_ord, b = d2_z0_ord)),
        Brent(),
    )
    @test ForwardDiff.value(ForwardDiff.value(s_z0_ord.u)) ≈ sqrt(6.0) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(s_z0_ord.u), 1) ≈ 1.0 / sqrt(6.0) atol = 1.0e-10
end

@testset "R48: ForwardDiff.hessian on IntervalNonlinearProblem" begin
    expected_h = fill(-1 / (4 * 3^(3 / 2)), 2, 2)
    for alg in (Brent(), ModAB())
        g_p(x) = solve(
            IntervalNonlinearProblem((u, p) -> u^2 - p[1] - p[2], (0.0, 5.0), x), alg
        ).u
        @test ForwardDiff.hessian(g_p, [1.0, 2.0]) ≈ expected_h atol = 1.0e-8

        g_cap(x) = solve(
            IntervalNonlinearProblem((u, _) -> u^2 - x[1] - x[2], (0.0, 5.0)), alg
        ).u
        @test ForwardDiff.hessian(g_cap, [1.0, 2.0]) ≈ expected_h atol = 1.0e-8
    end

    g_p_nb(x) = solve(
        IntervalNonlinearProblem(
            IntervalNonlinearFunction{false}((u, p) -> u^2 - p[1] - p[2]; jac = (u, _) -> 2u),
            (0.0, 5.0), x,
        ),
        NewtonBracket(),
    ).u
    @test ForwardDiff.hessian(g_p_nb, [1.0, 2.0]) ≈ expected_h atol = 1.0e-8

    g_cap_nb(x) = solve(
        IntervalNonlinearProblem(
            IntervalNonlinearFunction{false}((u, _) -> u^2 - x[1] - x[2]; jac = (u, _) -> 2u),
            (0.0, 5.0),
        ),
        NewtonBracket(),
    ).u
    @test ForwardDiff.hessian(g_cap_nb, [1.0, 2.0]) ≈ expected_h atol = 1.0e-8

    g_tspan(x) = solve(
        IntervalNonlinearProblem(
            (u, p) -> u^2 - p[1] - p[2], (zero(x[1]), x[1] + x[2] + 2.0), x
        ),
        Brent(),
    ).u
    @test ForwardDiff.hessian(g_tspan, [1.0, 2.0]) ≈ expected_h atol = 1.0e-8
end

@testset "R49: mixed-depth same-tag Symbol Duals" begin
    D1_sm = Dual{:sym_mix_iv, Float64, 1}
    D2_sm = Dual{:sym_mix_iv, D1_sm, 1}
    a2_sm = D2_sm(
        D1_sm(4.0, Partials((1.0,))),
        Partials((D1_sm(1.0, Partials((0.0,))),)),
    )
    b1_sm = D1_sm(3.0, Partials((1.0,)))
    ref_sm = sqrt(a2_sm + b1_sm)

    for alg in (Brent(), ModAB())
        sol_iv = solve(
            IntervalNonlinearProblem(
                (u, p) -> u^2 - (p.a + p.b), (0.5, 5.0), (a = a2_sm, b = b1_sm)
            ),
            alg,
        )
        u_iv = sol_iv.u
        @test ForwardDiff.value(ForwardDiff.value(u_iv)) ≈
            ForwardDiff.value(ForwardDiff.value(ref_sm)) atol = 1.0e-10
        @test partials(ForwardDiff.value(u_iv), 1) ≈
            partials(ForwardDiff.value(ref_sm), 1) atol = 1.0e-10
        @test ForwardDiff.value(partials(u_iv, 1)) ≈
            ForwardDiff.value(partials(ref_sm, 1)) atol = 1.0e-10
        @test partials(partials(u_iv, 1), 1) ≈
            partials(partials(ref_sm, 1), 1) atol = 1.0e-10
    end
end
