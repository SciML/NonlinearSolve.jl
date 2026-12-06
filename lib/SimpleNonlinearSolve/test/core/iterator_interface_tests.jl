using SimpleNonlinearSolve
using CommonSolve: step!
using LinearAlgebra: norm
using SciMLBase: ImmutableNonlinearProblem, successful_retcode

f(u, p) = u^2 - p
root = NonlinearProblem(f, 1.5, 2.0)
immutable_root = convert(ImmutableNonlinearProblem, root)
least_squares = NonlinearLeastSquaresProblem(
    (u, p) -> [f(only(u), p), f(only(u), p)], [1.5], 2.0
)
root_algorithms = (
    SimpleNewtonRaphson(), SimpleBroyden(), SimpleTrustRegion(), SimpleDFSane(),
    SimpleKlement(), SimpleLimitedMemoryBroyden(), SimpleHalley(),
)

for (prob, algorithms) in (
            (root, root_algorithms),
            (immutable_root, (SimpleNewtonRaphson(),)),
            (least_squares, (SimpleNewtonRaphson(), SimpleGaussNewton())),
        ), alg in algorithms
    @testset "$(nameof(typeof(prob))) with $(nameof(typeof(alg))) ($style)" for style in (:positional, :keyword)
        cache = style === :positional ? init(prob, alg) : init(prob; alg)
        @test_throws ArgumentError(
            "$(nameof(typeof(alg))) does not support `step!`. Use an algorithm that supports stepping, such as `NewtonRaphson()`."
        ) step!(cache)
        sol = solve!(cache)
        @test successful_retcode(sol)
        @test norm(prob.f(sol.u, prob.p)) < 1.0e-6
    end
end
