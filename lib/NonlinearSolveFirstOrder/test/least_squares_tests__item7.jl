using NonlinearSolveFirstOrder, SciMLBase, LinearAlgebra, Test

# The residual is only finite for u[1] >= -0.5, so a too-large trust radius steps
# into a NaN region. A NaN actual reduction used to poison ρ: every comparison in
# the radius-update branches is false for NaN, so the rejected step left the radius
# frozen and the solver stalled on the same trial point.
function nan_basin_resid(u, p)
    u[1] < -0.5 && return fill(NaN, 2)
    return [sqrt(u[1] + 0.5) - 0.5, u[2] - 4.0]
end

@testset "trust region shrinks away from a nonfinite residual region" begin
    prob = NonlinearLeastSquaresProblem(nan_basin_resid, [4.5, 4.0])
    @testset "$name" for (name, solver) in (
            ("More", TrustRegion()),
            (
                "Simple",
                TrustRegion(;
                    subproblem = TrustRegionSubproblem.Dogleg,
                    radius_update_scheme = RadiusUpdateSchemes.Simple,
                    initial_trust_radius = 10.0
                ),
            ),
            (
                "NLsolve",
                TrustRegion(;
                    subproblem = TrustRegionSubproblem.Dogleg,
                    radius_update_scheme = RadiusUpdateSchemes.NLsolve,
                    initial_trust_radius = 10.0
                ),
            ),
            (
                "NocedalWright",
                TrustRegion(;
                    subproblem = TrustRegionSubproblem.Dogleg,
                    radius_update_scheme = RadiusUpdateSchemes.NocedalWright,
                    initial_trust_radius = 10.0
                ),
            ),
            (
                "Hei",
                TrustRegion(;
                    subproblem = TrustRegionSubproblem.Dogleg,
                    radius_update_scheme = RadiusUpdateSchemes.Hei,
                    initial_trust_radius = 10.0
                ),
            ),
            (
                "Yuan",
                TrustRegion(;
                    subproblem = TrustRegionSubproblem.Dogleg,
                    radius_update_scheme = RadiusUpdateSchemes.Yuan
                ),
            ),
            (
                "Fan",
                TrustRegion(;
                    subproblem = TrustRegionSubproblem.Dogleg,
                    radius_update_scheme = RadiusUpdateSchemes.Fan
                ),
            ),
            (
                "Bastin",
                TrustRegion(;
                    subproblem = TrustRegionSubproblem.Dogleg,
                    radius_update_scheme = RadiusUpdateSchemes.Bastin
                ),
            ),
        )
        sol = solve(prob, solver; maxiters = 100)
        @test SciMLBase.successful_retcode(sol)
        @test norm(sol.resid) < 1.0e-8
    end
end

@testset "a large component doesn't hide progress in a small one" begin
    resid(u, p) = [u[1] < -0.25f0 ? NaN32 : sqrt(u[1] + 0.5f0) - 0.5f0, u[2] - 1000]
    prob = NonlinearLeastSquaresProblem(resid, Float32[4.5, 1000])
    alg = TrustRegion(;
        subproblem = TrustRegionSubproblem.Dogleg,
        radius_update_scheme = RadiusUpdateSchemes.Simple,
        initial_trust_radius = 10.0f0
    )
    sol = solve(prob, alg; abstol = 1.0e-6)
    @test norm(sol.resid) <= 1.0e-6
end

@testset "stalls when the step is lost to rounding" begin
    prob = NonlinearProblem((u, p) -> (u .- 1000) .+ 1.0f-6, Float32[1000])
    sol = solve(prob, TrustRegion(); abstol = 1.0e-9)
    @test sol.retcode == ReturnCode.Stalled
    @test sol.stats.nsteps == 1
end
