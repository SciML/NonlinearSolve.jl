using NonlinearSolveFirstOrder, LinearAlgebra, Test
using LinearSolve: CholeskyFactorization, QRFactorization

rosenbrock(u, p) = [10 * (u[2] - u[1]^2), 1 - u[1]]

@testset "LevenbergMarquardt step acceptance" begin
    @testset "Unrepresentable damping after a rejected step ($linsolve)" for linsolve in
        (QRFactorization(), CholeskyFactorization())
        residual(u, p) = 2 .* (u .- 2)
        u0 = ones(2)
        prob = NonlinearProblem(residual, u0)
        abstol = 1.0e-12

        # The exact step 1/(1 + λ) rounds away when added to 1. The next increase
        # overflows either the damped diagonal (4λ) or λ itself.
        for damping_increase_factor in (4.0, 16.0)
            alg = LevenbergMarquardt(;
                linsolve, disable_geodesic = Val(true), damping_initial = 2.0^1020,
                damping_increase_factor
            )
            sol = solve(prob, alg; abstol, maxiters = 3)
            @test sol.retcode == SciMLBase.ReturnCode.Stalled
            @test sol.stats.nsteps == 1
            @test sol.u == [1.0, 1.0]
            @test sol.resid == [-2.0, -2.0]
        end

        alg = LevenbergMarquardt(; linsolve, disable_geodesic = Val(true))
        sol = solve(prob, alg; abstol)
        @test sol.retcode == SciMLBase.ReturnCode.Success
        @test norm(residual(sol.u, prob.p), Inf) ≤ abstol
        @test norm(sol.u .- 2, Inf) ≤ abstol / 2
    end

    @testset "b_uphill = 0 never accepts an uphill step" begin
        prob = NonlinearLeastSquaresProblem(rosenbrock, [-1.2, 1.0])
        alg = LevenbergMarquardt(;
            b_uphill = 0.0, disable_geodesic = Val(true), damping_initial = 1.0e-8
        )
        cache = init(prob, alg; abstol = 1.0e-12)
        for _ in 1:30
            cost = norm(cache.fu)
            step!(cache)
            @test norm(cache.fu) ≤ cost
        end
    end

    # A trial step that lowers the cost is accepted, and one that raises it while
    # turning back on the last accepted step (β ≤ 0) is rejected
    @testset "b_uphill = 1, damping_initial = $λ" for λ in (1.0, 1.0e-8)
        prob = NonlinearLeastSquaresProblem(rosenbrock, [-2.0, 3.0])
        alg = LevenbergMarquardt(; disable_geodesic = Val(true), damping_initial = λ)
        cache = init(prob, alg; abstol = 1.0e-12)
        tr = cache.trustregion_cache
        for _ in 1:50
            cost, u, v_old = norm(cache.fu), copy(cache.u), copy(tr.v_cache)
            has_previous_velocity = !iszero(tr.velocity_scale_old)
            nf = cache.stats.nf
            step!(cache)
            cache.stats.nf == nf && continue
            trial = norm(tr.fu_cache)
            δu = tr.u_cache - u
            β = has_previous_velocity ? dot(δu, v_old) / (norm(δu) * norm(v_old)) : 0.0
            trial < cost && @test tr.last_step_accepted
            trial > cost && β ≤ 0 && @test !tr.last_step_accepted
        end
    end

    @testset "A finite equal-cost step can reach a different basin" begin
        function bracketed_residual(u, direction)
            x = direction * only(u)
            return 0.24 < x < 0.49 || x > 0.975 ? [oftype(x, NaN)] :
                [1 + x * (x - 0.5) * (2 - 5x)]
        end

        prob = NonlinearLeastSquaresProblem(bracketed_residual, [0.0], 1.0)
        alg = LevenbergMarquardt(; disable_geodesic = Val(true))
        abstol = 1.0e-12
        cache = init(prob, alg; abstol)
        step!(cache)
        @test 0.49 ≤ only(cache.u) ≤ 0.975
        @test norm(cache.fu) == norm(bracketed_residual(prob.u0, prob.p))

        reinit!(cache; u0 = [0.0], p = -1.0)
        step!(cache)
        @test 0.49 ≤ -only(cache.u) ≤ 0.975

        for solver in (alg, nothing)
            sol = solve(prob, solver; abstol, maxiters = 150)
            @test sol.retcode == SciMLBase.ReturnCode.Success
            @test norm(bracketed_residual(sol.u, prob.p)) ≤ abstol
            # Reference from bisection on the valid interval [0.49, 0.975].
            @test isapprox(only(sol.u), 0.919142015709652; atol = abstol, rtol = 0)
        end
    end

    @testset "Trust region uses the direction on plateaus and uphill trials" begin
        trial_cost = Ref(1.0)
        prob = NonlinearLeastSquaresProblem((u, p) -> [p[]], zeros(2), trial_cost)
        tr = init(prob, LevenbergMarquardt()).trustregion_cache
        function accepts(cost, u, velocity; trustregion = tr)
            trial_cost[] = cost
            accepted, _, _ = NonlinearSolveBase.InternalAPI.solve!(
                trustregion, nothing, [1.0], u, velocity, nothing
            )
            return accepted
        end

        @testset "Equal-cost steps at velocity scale $scale" for scale in
            (nextfloat(0.0), 1.0e-200, 1.0e200, 1.6e308)
            NonlinearSolveBase.InternalAPI.reinit!(tr; u0 = prob.u0)
            velocity = fill(scale, 2)
            @test !accepts(1.0, prob.u0, zeros(2))
            @test accepts(1.0, -velocity, velocity)
            @test !accepts(1.0, prob.u0, -velocity)
            @test accepts(1.0, prob.u0, velocity)
        end

        NonlinearSolveBase.InternalAPI.reinit!(tr; u0 = prob.u0)
        velocity = [1.0, 0.0]
        @test accepts(1.0, prob.u0, velocity)
        @test !accepts(1.5, velocity, -velocity)
        @test !accepts(2.5, velocity, [3.0, 4.0])
        @test accepts(1.5, velocity, [3.0, 4.0])

        NonlinearSolveBase.InternalAPI.reinit!(tr; u0 = prob.u0)
        subnormal_product_scale = 2.0^-537
        velocity = [subnormal_product_scale, 0.0]
        @test accepts(1.0, prob.u0, velocity)
        @test !accepts(4.0, velocity, fill(subnormal_product_scale, 2))

        tr_inf = init(
            prob, LevenbergMarquardt(; b_uphill = 0.5); internalnorm = Base.Fix2(norm, Inf)
        ).trustregion_cache
        velocity = [1.0, 0.0]
        @test accepts(1.0, prob.u0, velocity; trustregion = tr_inf)
        @test !accepts(1.8, velocity, [3.0, 4.0]; trustregion = tr_inf)
    end

    @testset "Nonfinite trial residual $bad" for bad in (Inf, NaN)
        residual(u, p) = only(u) > 0.75 ? [oftype(only(u), p)] : [1 - only(u)]
        prob = NonlinearLeastSquaresProblem(residual, [0.0], bad)
        cache = init(prob, LevenbergMarquardt(; disable_geodesic = Val(true)))
        step!(cache)
        @test only(cache.u) ≈ 0.5
        u = copy(cache.u)
        step!(cache)
        @test only(cache.trustregion_cache.u_cache) > 0.75
        @test !isfinite(only(cache.trustregion_cache.fu_cache))
        @test cache.u == u
        @test !cache.trustregion_cache.last_step_accepted
    end

    @testset "Reject an overflowed trial iterate before evaluating the residual" begin
        api = NonlinearSolveBase.InternalAPI
        calls = Ref(0)
        function residual(u, p)
            p[] += 1
            return exp.(-u)
        end

        u0 = [floatmax(Float64) / 2, 0.0]
        prob = NonlinearLeastSquaresProblem(residual, u0, calls)
        alg = LevenbergMarquardt()
        tr = api.init(
            prob, alg.trustregion, prob.f, exp.(-u0), u0, calls;
            stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
        accepted, _, _ = api.solve!(tr, nothing, exp.(-u0), u0, u0, nothing)
        @test accepted
        u, fu = copy(tr.u_cache), copy(tr.fu_cache)
        previous_velocity = copy(tr.v_cache)
        previous_scale = tr.velocity_scale_old

        accepted, trial, _ = api.solve!(tr, nothing, fu, u, u, nothing)
        @test isinf(first(trial))
        @test !accepted
        @test calls[] == tr.stats.nf == 1
        @test u == [floatmax(Float64), 0.0]
        @test tr.v_cache == previous_velocity
        @test tr.velocity_scale_old == previous_scale
    end

    @testset "A custom cost norm cannot hide a nonfinite trial residual" begin
        api = NonlinearSolveBase.InternalAPI
        residual(u, p) = [1.0, Inf]
        u0 = zeros(2)
        prob = NonlinearLeastSquaresProblem(residual, u0)
        alg = LevenbergMarquardt()
        fu = [1.0, 0.0]
        tr = api.init(
            prob, alg.trustregion, prob.f, fu, u0, prob.p;
            stats = SciMLBase.NLStats(0, 0, 0, 0, 0), internalnorm = r -> abs(first(r))
        )
        accepted, _, _ = api.solve!(tr, nothing, fu, u0, ones(2), nothing)
        @test !accepted
    end

    @testset "Finite complex velocity components can yield a downhill step" begin
        api = NonlinearSolveBase.InternalAPI
        calls = Ref(0)
        function residual(u, p)
            p[] += 1
            return [iszero(only(u)) ? 1.0 : 0.5]
        end

        u0, fu = zeros(ComplexF64, 1), [1.0]
        prob = NonlinearLeastSquaresProblem(residual, u0, calls)
        alg = LevenbergMarquardt()
        tr = api.init(
            prob, alg.trustregion, prob.f, fu, u0, calls;
            stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
        a = 0.9 * floatmax(Float64)
        velocity = [complex(a, a)]
        accepted, u, trial_fu = api.solve!(tr, nothing, fu, u0, velocity, nothing)
        @test all(isfinite, u) && u == velocity
        @test accepted && trial_fu == [0.5]
        @test calls[] == tr.stats.nf == 1

        accepted, _, _ = api.solve!(tr, nothing, [0.5], copy(u), -velocity, nothing)
        @test !accepted
        @test calls[] == tr.stats.nf == 2
    end

    @testset "Velocity alignment uses the Euclidean norm" begin
        residual(u, p) = u .- 1
        prob = NonlinearLeastSquaresProblem(residual, zeros(2))
        alg = LevenbergMarquardt(; b_uphill = 0.5, disable_geodesic = Val(true))
        cache = init(prob, alg; internalnorm = Base.Fix2(norm, Inf))
        for _ in 1:2
            cost = norm(residual(cache.u, prob.p), Inf)
            step!(cache)
            @test norm(residual(cache.u, prob.p), Inf) < cost
        end
    end
end
