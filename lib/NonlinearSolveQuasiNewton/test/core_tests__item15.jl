using LinearSolve, NonlinearSolveQuasiNewton, SciMLBase, Test

@testset "QuasiNewton true_jacobian singular Jacobian surfaces ReturnCode.Singular" begin
    f_sing(u, p) = [u[1] - 1.0, u[1] - 2.0]
    prob = NonlinearProblem(f_sing, [0.5, 0.5])
    sol = solve(
        prob,
        Klement(; init_jacobian = Val(:true_jacobian), linsolve = LUFactorization())
    )
    @test sol.retcode === ReturnCode.Singular
end
