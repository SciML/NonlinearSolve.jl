using ForwardDiff, LinearAlgebra, NonlinearSolveFirstOrder, SciMLBase, StaticArrays, Test

# A tuple of parameters keeps the solver on dual numbers, as in the implicit stages of an ODE
# solver: the state, the residual and the Jacobian all carry the derivative.
residual(u, p) = (p[1] - 1) .* (1 .- u .^ 3) .- u .* p[2]
residual!(du, u, p) = (du .= residual(u, p); nothing)

function solution(p, f, u0, alg)
    prob = NonlinearProblem(f, u0 .* one(p), (p, 1.0))
    sol = solve(prob, alg; abstol = 1.0e-12, reltol = 1.0e-12)
    @test SciMLBase.successful_retcode(sol)
    return sol.u[1]
end

@testset "$name" for (name, alg) in (
        "NewtonRaphson" => NewtonRaphson(),
        "TrustRegion" => TrustRegion(),
        "TrustRegion, dogleg" => TrustRegion(; subproblem = TrustRegionSubproblem.Dogleg),
        "LevenbergMarquardt" => LevenbergMarquardt(),
        "LevenbergMarquardt, no acceleration" =>
            LevenbergMarquardt(; disable_geodesic = Val(true)),
    )
    p = 1.5
    @testset "$f, $(typeof(u0))" for (f, u0) in (
            (residual!, [0.2, 0.2]), (residual, [0.2, 0.2]), (residual, SA[0.2, 0.2]),
            (residual!, zeros(2)),
        )
        u = solution(p, f, u0, alg)
        exact = (1 - u^3) / (3 * (p - 1) * u^2 + 1)
        @test ForwardDiff.derivative(p -> solution(p, f, u0, alg), p) ≈ exact rtol = 1.0e-6
    end
end
