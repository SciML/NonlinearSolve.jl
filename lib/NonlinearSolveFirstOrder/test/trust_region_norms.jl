using LinearAlgebra: Diagonal, norm
using NonlinearSolveFirstOrder: GenericTrustRegionScheme, InternalAPI, RadiusUpdateSchemes
using SciMLBase: NLStats, NonlinearFunction, NonlinearProblem
using Test

@testset "$label" for (label, method, step, expected_radius) in (
        ("NLsolve shrink", RadiusUpdateSchemes.NLsolve, 7 / 8, 1 / 2),
        ("Yuan intermediate", RadiusUpdateSchemes.Yuan, 5 / 8, 533 / 128),
    )
    u = [1.0]
    δu = [step]
    residual(u, p) = u .^ 2 .- 2
    jac(u, p) = Diagonal(2 .* u)
    f = NonlinearFunction(residual; jac)
    prob = NonlinearProblem(f, u)
    fu = f(u, prob.p)
    step_norm_calls = Ref(0)
    function counting_norm(x)
        x === δu && (step_norm_calls[] += 1)
        return norm(x)
    end
    cache = InternalAPI.init(
        prob, GenericTrustRegionScheme(; method), f, fu, u, prob.p;
        stats = NLStats(0, 0, 0, 0, 0), internalnorm = counting_norm
    )
    InternalAPI.solve!(cache, jac(u, prob.p), fu, u, δu, (;))
    @test cache.trust_region ≈ expected_radius
    @test step_norm_calls[] == 0
end
