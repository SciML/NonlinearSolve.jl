using SCCNonlinearSolve, NonlinearSolve, SciMLBase, Test

# `2 - 2u₁³ = 0` is a nonlinear block, `4u₂ = u₁` a linear block fed by it
function f!(du, u, p, t)
    du[1] = 2 - 2u[1]^3
    return du[2] = u[1] - 4u[2]
end
b = [0.0]
sccprob = SciMLBase.SCCNonlinearProblem(
    (NonlinearProblem((u, p) -> [2 - 2u[1]^3], [0.5]), LinearProblem(fill(4.0, 1, 1), b, b)),
    (Returns(nothing), (p, sols) -> (p[1] = sols[1].u[1]; nothing))
)

@testset "Nonlinear `verbose`/`alias` are not forwarded as-is to linear blocks" begin
    kw = (; verbose = NonlinearVerbosity(), alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = false))
    for alg in (nothing, NewtonRaphson())
        sol = solve(sccprob, alg; kw...)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [1.0, 0.25]
    end
end

# SCC lowering requires SciMLBase 3.55 or newer.
if :lowered_problem in fieldnames(SteadyStateProblem)
    @testset "Default solve and init of a SteadyStateProblem with an SCC lowering" begin
        prob = SteadyStateProblem(f!, [0.5, 0.0]; lowered_problem = sccprob)
        for sol in (solve(prob), solve(prob, nothing))
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ [1.0, 0.25]
        end
        for cache in (init(prob), init(prob, nothing))
            @test cache isa SCCNonlinearSolve.SCCNonlinearCache
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ [1.0, 0.25]
        end
    end

    # The lowering starts at `u₁ = 0.5` and reaches the root `+1`; Newton on the
    # unlowered residual from `u₁ = -3` would reach `-1`, so `init` must keep the lowering.
    @testset "Default init keeps the SCC lowering's root" begin
        function g!(du, u, p, t)
            du[1] = 1 - u[1]^2
            return du[2] = u[1] - 4u[2]
        end
        c = [0.0]
        lowered = SciMLBase.SCCNonlinearProblem(
            (
                NonlinearProblem((u, p) -> [1 - u[1]^2], [0.5]),
                LinearProblem(fill(4.0, 1, 1), c, c),
            ),
            (Returns(nothing), (p, sols) -> (p[1] = sols[1].u[1]; nothing))
        )
        prob = SteadyStateProblem(g!, [-3.0, 0.0]; lowered_problem = lowered)
        expected = [1.0, 0.25]
        for sol in (
                solve(prob), solve(prob, nothing),
                solve!(init(prob)), solve!(init(prob, nothing)),
            )
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ expected
        end
    end
end
