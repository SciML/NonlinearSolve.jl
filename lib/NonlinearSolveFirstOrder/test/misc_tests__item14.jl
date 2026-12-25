using NonlinearSolveFirstOrder, SciMLBase, Test

@testset "$(name)" for (name, f, u0) in (
        ("singular Jacobian", (u, p) -> [u[1] + u[2] - 1, u[1] + u[2] - 2], [1.0e200, 1.0e200]),
        ("overflowing residual", (u, p) -> 1.0e200 .* u .- 1.0, [1.0e200]),
    )
    # The initial radius overflows to `Inf` together with the norm of the start
    sol = solve(NonlinearProblem(f, u0), TrustRegion())
    @test !SciMLBase.successful_retcode(sol)
end
