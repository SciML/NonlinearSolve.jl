using NonlinearSolveBase: InternalAPI, MoreTrustRegionDescent
using SciMLBase: NLStats, NonlinearProblem
using Test

@testset "Nonfinite Gauss-Newton solve" begin
    f(u, p) = 1.0e200 .* u .- 1.0
    u = [1.0e200]
    fu = f(u, nothing)
    J = fill(1.0e200, 1, 1)
    cache = InternalAPI.init(
        NonlinearProblem(f, u), MoreTrustRegionDescent(), J, fu, u;
        stats = NLStats(0, 0, 0, 0, 0)
    )
    for new_jacobian in (true, false)
        res = InternalAPI.solve!(cache, J, fu, u; new_jacobian, trust_region = Inf)
        @test !res.success
    end
end
