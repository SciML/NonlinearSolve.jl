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

@testset "Klement stops on a singular Diagonal Jacobian (#1528)" begin
    expected = @static isdefined(ReturnCode, :Singular) ?
        ReturnCode.Singular : ReturnCode.InternalLinearSolveFailed

    # Large initial iterate overflows L2_NORM(u), producing α = 0 in IdentityInitialization.
    sol_atan = solve(NonlinearProblem((u, p) -> atan.(u) .+ 2, [1.0e155]), Klement())
    @test !SciMLBase.successful_retcode(sol_atan)
    @test sol_atan.retcode === expected

    # Iterates diverge across resets until L2_NORM(u) overflows and reset yields Diagonal([0.0, 0.0]).
    f_tanh(u, p) = [tanh(u[1]) - 0.5 * tanh(u[2]) - 0.2, 2.4 * tanh(u[1] - u[2]) - 0.3]
    sol_tanh = solve(NonlinearProblem(f_tanh, [4.9, 1.6]), Klement())
    @test !SciMLBase.successful_retcode(sol_tanh)
    @test sol_tanh.retcode === expected

    # Zero diagonal entry in true_jacobian_diagonal initialization.
    f_zero_diag(u, p) = [u[2]^2, u[1]^2] .+ 1.0
    sol_tjd = solve(
        NonlinearProblem(f_zero_diag, [1.0, 1.0]),
        Klement(; init_jacobian = Val(:true_jacobian_diagonal))
    )
    @test !SciMLBase.successful_retcode(sol_tjd)
    @test sol_tjd.retcode === expected
end
