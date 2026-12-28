using ForwardDiff, SciMLBase, SimpleNonlinearSolve, StaticArrays

@testset "Captured dual, $(typeof(u0)), initial guess $(only(u0))" for u0 in (
        [7.0], [2.0], SA[7.0], SA[2.0],
    )
    x = 4.0
    derivative = ForwardDiff.derivative(x) do p
        prob = NonlinearProblem{false}((u, _) -> u .^ 2 .- p, u0 .* one(p))
        sol = solve(prob, SimpleTrustRegion())
        @test sol.retcode == ReturnCode.Success
        @test ForwardDiff.value(only(sol.u)) ≈ sqrt(x)
        return only(sol.u)
    end
    @test derivative ≈ inv(2 * sqrt(x))
end

@testset "Captured dual at a singular root" begin
    for u0 in ([0.0], SA[0.0])
        ForwardDiff.derivative(0.0) do p
            prob = NonlinearProblem{false}((u, _) -> u .^ 2 .- p, u0 .* one(p))
            sol = solve(prob, SimpleTrustRegion())
            @test sol.retcode == ReturnCode.ConvergenceFailure
            return only(sol.u)
        end
    end
end
