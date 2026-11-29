@testitem "Iterator Interface Error" tags=[:core] begin
    using SimpleNonlinearSolve
    using CommonSolve: step!

    f(u, p) = u .* u .- 2.0
    u0 = 1.5
    prob = NonlinearProblem(f, u0)

    for alg in (
            SimpleNewtonRaphson(), SimpleBroyden(), SimpleTrustRegion(),
            SimpleDFSane(), SimpleKlement(), SimpleLimitedMemoryBroyden()
        )
        cache = init(prob, alg)
        algname = nameof(typeof(alg))
        @test_throws ArgumentError(
            "`$algname` does not support `step!`. Use an algorithm that supports stepping, or call `solve!` to solve to completion."
        ) step!(cache)
    end

    for alg in [SimpleNewtonRaphson(), SimpleBroyden(), SimpleTrustRegion()]
        sol = solve(prob, alg)
        @test sol.retcode == ReturnCode.Success
        @test abs(sol.u^2 - 2.0) < 1e-6
    end
end

@testitem "SimpleNewtonRaphson solve-only cache" tags=[:core] begin
    using SimpleNonlinearSolve
    using CommonSolve: step!
    using SimpleNonlinearSolve: ImmutableNonlinearProblem

    f(u, p) = u^2 - p
    least_squares_f(u, p) = [f(only(u), p), 2 * f(only(u), p)]
    root = NonlinearProblem(f, 1.5, 2.0)
    least_squares = NonlinearLeastSquaresProblem(least_squares_f, [1.5], 2.0)
    immutable_root = convert(ImmutableNonlinearProblem, root)
    alg = SimpleNewtonRaphson()

    @testset "problem=$(nameof(typeof(prob))), keyword_alg=$keyword_alg" for prob in
            (root, least_squares, immutable_root), keyword_alg in (false, true)
        cache = keyword_alg ? init(prob; alg) : init(prob, alg)
        @test cache isa NonlinearSolveBase.NonlinearSolveNoInitCache
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test maximum(abs, prob.f(sol.u, 2.0)) < 1e-6

        reinit!(cache, 1.5 .* prob.u0; p = 5.0)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test maximum(abs, prob.f(sol.u, 5.0)) < 1e-6

        @test_throws ArgumentError(
            "`SimpleNewtonRaphson` does not support `step!`. Use an algorithm that supports stepping, or call `solve!` to solve to completion."
        ) step!(cache)
    end
end
