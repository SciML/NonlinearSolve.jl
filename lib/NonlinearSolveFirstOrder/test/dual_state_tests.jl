using ForwardDiff, LinearAlgebra, LinearSolve, NonlinearSolveFirstOrder, SciMLBase
using StaticArrays, Test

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

@testset "rank-deficient Jacobian, $m equations, $name" for m in 1:2,
        (name, alg) in (
            "TrustRegion" => TrustRegion(),
            "TrustRegion, QR" => TrustRegion(; linsolve = QRFactorization()),
            "LevenbergMarquardt, QR" => LevenbergMarquardt(; linsolve = QRFactorization()),
        )

    function minimizer(p)
        f = NonlinearFunction(
            (r, u, p) -> (r .= (1:m) .* (u[1] + u[2] - p[1]^3); nothing);
            resid_prototype = zeros(typeof(p), m)
        )
        prob = NonlinearLeastSquaresProblem(f, zeros(typeof(p), 2), (p, 1))
        sol = solve(prob, alg)
        @test SciMLBase.successful_retcode(sol)
        return sol.u
    end
    first_derivative(p) = ForwardDiff.derivative(minimizer, p)

    @test minimizer(big"1.5") ≈ [1.6875, 1.6875] rtol = 1.0e-5
    @test first_derivative(1.5) ≈ [3.375, 3.375]
    @test ForwardDiff.derivative(first_derivative, 1.5) ≈ [4.5, 4.5]
end
