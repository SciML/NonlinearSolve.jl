using BracketingNonlinearSolve, Test

# A bracketing method given a problem without a bracket is an error, not a stack overflow (#631).
f(u, p) = u - 1
@testset for alg in (Alefeld(), Bisection(), Brent(), Falsi(), ITP(), Muller(), Ridder(), ModAB())
    for prob in (NonlinearProblem(f, 1.0), NonlinearProblem(f, 0.0, 4.0))
        @test_throws ArgumentError solve(prob, alg)
        @test_throws ArgumentError solve!(init(prob, alg))
    end
    @test solve(IntervalNonlinearProblem(f, (0.0, 4.0)), alg).u ≈ 1.0
end

fn_jac = IntervalNonlinearFunction(f; jac = (u, p) -> one(u))
@testset for alg in (NewtonBisection(), NewtonBracket(ModAB()))
    for prob in (NonlinearProblem(f, 1.0), NonlinearProblem(f, 0.0, 4.0))
        @test_throws ArgumentError solve(prob, alg)
        @test_throws ArgumentError solve!(init(prob, alg))
    end
    @test solve(IntervalNonlinearProblem(fn_jac, (0.0, 4.0)), alg).u ≈ 1.0
end
