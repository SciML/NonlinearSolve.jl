using SimpleNonlinearSolve, SciMLBase, StaticArrays, LinearAlgebra, Test

# Linear problems whose residual at `u0 = 0` is tiny compared with the distance to the root.
@testset "Residual much smaller than the distance to the root: $(name)" for (name, A, root) in (
        ("nearly collinear", [1.0 1.0; 1.0 1.0 + 1.0e-8; 1.0 1.0 - 1.0e-8], [1.0, -1.0]),
        ("scaled residual", [1.0e-8 0.0; 0.0 1.0e-8; 0.0 0.0], [1.0, 2.0]),
        ("scaled square", [1.0e-8 0.0; 0.0 1.0e-8], [1.0, 2.0]),
    )
    # The default `abstol` bounds each residual entry, hence this bound on the error in `u`
    abstol = eps()^(4 // 5)
    atol = sqrt(size(A, 1)) * abstol / minimum(svdvals(A))
    ProblemType = size(A, 1) == size(A, 2) ? NonlinearProblem : NonlinearLeastSquaresProblem
    sA = SMatrix{size(A, 1), 2}(A)
    for (B, u0) in ((A, zeros(2)), (sA, @SVector zeros(2)))
        f = NonlinearFunction{false}((u, p) -> B * u .- p; jac = (u, p) -> B)
        sol = solve(ProblemType(f, u0, B * root), SimpleTrustRegion())
        @test SciMLBase.successful_retcode(sol)
        @test norm(sol.u - root) ≤ atol
    end
end

@testset "Scaled scalar residual" begin
    prob = NonlinearProblem((u, p) -> 1.0e-8 * (u - 2), 0.0)
    sol = solve(prob, SimpleTrustRegion())
    @test SciMLBase.successful_retcode(sol)
    @test abs(sol.u - 2) ≤ eps()^(4 // 5) / 1.0e-8
end

@testset "Near-singular Jacobian at u0" begin
    # The Newton step from here has length 1e20
    sol = solve(NonlinearProblem((u, p) -> u^2 - 2, 1.0e-20), SimpleTrustRegion())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ sqrt(2)
end

@testset "Singular Jacobian at a u0 that is a root" begin
    sol = solve(NonlinearProblem((u, p) -> u .^ 2, zeros(2)), SimpleTrustRegion())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u == zeros(2)
end
