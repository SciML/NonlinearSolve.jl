using NonlinearSolve, SciMLBase, Test

# The intersections of the circle u₁² + u₂² = 2 with the line u₁ = u₂ are ±(1, 1). From the
# guess (1, 0.2), Newton converges to (1, 1) and Broyden to (-1, -1), so the initial values
# show which algorithm solved the initialization problem.
circle(u, p) = [u[1]^2 + u[2]^2 - 2, u[1] - u[2]]

@testset "`OverrideInit(; nlsolve)` selects the initialization algorithm" begin
    initprob = NonlinearProblem(circle, [1.0, 0.2])
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    f = NonlinearFunction((u, p) -> u .- p; initialization_data)
    prob = NonlinearProblem(f, zeros(2), [3.0, 4.0])
    for (nlsolve, expected) in ((NewtonRaphson(), [1.0, 1.0]), (Broyden(), [-1.0, -1.0]))
        initializealg = SciMLBase.OverrideInit(; nlsolve, abstol = 1.0e-10, reltol = 1.0e-10)
        @test init(prob, TrustRegion(); initializealg).u ≈ expected
        @test solve(prob, TrustRegion(); initializealg).u ≈ [3.0, 4.0]
    end
end
