using ForwardDiff, LinearAlgebra, NonlinearSolveBase, NonlinearSolveQuasiNewton, SciMLBase, Test

@testset "Broyden records forward Jacobian J (not J^-1) at iter 0 and later steps" begin
    f(u, p) = [u[1]^2 - 2.0, u[1] * u[2] - 1.0]
    prob = NonlinearProblem(f, [1.0, 1.5])
    J0 = [2.0 0.0; 1.5 1.0]
    alg = Broyden(; init_jacobian = Val(:true_jacobian))
    sol = solve(
        prob, alg;
        abstol = 1.0e-10,
        store_trace = Val(true),
        trace_level = NonlinearSolveBase.TraceAll()
    )
    @test SciMLBase.successful_retcode(sol)
    hist = sol.trace.history
    @test length(hist) >= 2
    @test hist[1].J ≈ J0
    @test hist[2].J ≈ J0
    @test hist[1].condJ ≈ cond(J0)
    @test all(e -> e.J !== nothing && isfinite(e.condJ) && e.condJ > 0, hist)
end
