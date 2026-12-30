using ForwardDiff, LinearSolve, NonlinearSolveQuasiNewton, SciMLBase, Test

@testset "QuasiNewton true_jacobian stops on a singular Jacobian" begin
    f_sing(u, p) = [u[1] - 1.0, u[1] - 2.0]
    prob = NonlinearProblem(f_sing, [0.5, 0.5])
    linear = solve(LinearProblem([1.0 0.0; 1.0 0.0], [0.5, 1.5]), LUFactorization())
    # Matched by name: not every supported SciMLBase version has `ReturnCode.Singular`
    expected = Symbol(linear.retcode) === :Singular ? linear.retcode :
        ReturnCode.InternalLinearSolveFailed
    sol = solve(
        prob,
        Klement(; init_jacobian = Val(:true_jacobian), linsolve = LUFactorization())
    )
    @test sol.retcode === expected
end
