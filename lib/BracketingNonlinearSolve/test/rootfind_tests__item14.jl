using BracketingNonlinearSolve
using Unitful
import DynamicQuantities as DQ

@testset "Unitful residual" begin
    prob = IntervalNonlinearProblem((x, p) -> (x - 0.3) * u"m", (0.0, 1.0))
    sol = solve(prob, ModAB())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ 0.3
end

@testset "DynamicQuantities bracket" begin
    prob = IntervalNonlinearProblem(
        (x, p) -> DQ.ustrip(x) - 0.3, (0.0 * DQ.u"s", 1.0 * DQ.u"s")
    )
    sol = solve(prob, ModAB(); abstol = 0.0)
    @test SciMLBase.successful_retcode(sol)
    @test DQ.dimension(sol.u) == DQ.dimension(DQ.u"s")
    @test DQ.ustrip(sol.u) ≈ 0.3
end

@testset "Tolerance in bracket units" begin
    prob = IntervalNonlinearProblem(
        (x, p) -> DQ.ustrip(x)^2 - 2, (0.0 * DQ.u"s", 2.0 * DQ.u"s")
    )
    for abstol in (nothing, 1.0e-6, 1.0e-6 * DQ.u"s")
        sol = solve(prob, ModAB(); abstol)
        @test SciMLBase.successful_retcode(sol)
        @test DQ.dimension(sol.u) == DQ.dimension(DQ.u"s")
        @test DQ.ustrip(sol.u) ≈ sqrt(2.0) atol = 1.0e-6
    end
end
