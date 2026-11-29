using NonlinearSolveFirstOrder, LinearAlgebra, Test

rosenbrock(u, p) = [10 * (u[2] - u[1]^2), 1 - u[1]]

@testset "LevenbergMarquardt step acceptance" begin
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
            cost, u, v_old, norm_v_old = norm(cache.fu), copy(cache.u), copy(tr.v_cache),
                tr.norm_v_old
            nf = cache.stats.nf
            step!(cache)
            cache.stats.nf == nf && continue
            trial = norm(tr.fu_cache)
            δu = tr.u_cache - u
            β = dot(δu, v_old) / (norm(δu) * norm_v_old)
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

        sol = solve(prob; abstol, maxiters = 150)
        @test sol.retcode == SciMLBase.ReturnCode.Success
        @test norm(bracketed_residual(sol.u, prob.p)) ≤ abstol
        # Reference from bisection on the valid interval [0.49, 0.975].
        @test isapprox(only(sol.u), 0.919142015709652; atol = abstol, rtol = 0)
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
