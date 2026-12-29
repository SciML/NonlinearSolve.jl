using ForwardDiff, SciMLBase, SimpleNonlinearSolve, StaticArrays
using SparseArrays

@testset "Captured dual, $(typeof(u0)), initial guess $(only(u0))" for u0 in (
        7.0, 2.0, [7.0], [2.0], SA[7.0], SA[2.0],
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

@testset "Satisfied singular dual warm start" begin
    for wrap in (identity, x -> [x], x -> SA[x])
        derivative = ForwardDiff.derivative(4.0) do p
            prob = NonlinearProblem{false}((u, _) -> (u .- p) .^ 3, wrap(p))
            sol = solve(prob, SimpleTrustRegion())
            @test sol.retcode == ReturnCode.Success
            @test ForwardDiff.value(only(sol.u)) == 4.0
            @test all(iszero, ForwardDiff.partials(only(sol.resid)))
            return only(sol.u)
        end
        @test derivative == 1.0
    end
end

@testset "Coupled sparse Jacobian dual warm start" begin
    A = sparse([2.0 1.0; 1.0 3.0])
    for correct_seed in (true, false)
        derivative = ForwardDiff.derivative(4.0) do p
            f = NonlinearFunction{false}((u, _) -> A * (u - [p, 2p]); jac = (u, _) -> A)
            u0 = correct_seed ? [p, 2p] : [4one(p), 8one(p)]
            sol = solve(NonlinearProblem{false}(f, u0), SimpleTrustRegion())
            @test sol.retcode == ReturnCode.Success
            @test ForwardDiff.value.(sol.u) ≈ [4.0, 8.0]
            @test all(abs(only(ForwardDiff.partials(r))) ≤ 8eps(Float64) for r in sol.resid)
            return sol.u
        end
        @test derivative ≈ [1.0, 2.0]
    end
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
