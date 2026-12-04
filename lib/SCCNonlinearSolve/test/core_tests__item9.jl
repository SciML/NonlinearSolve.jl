using ChainRulesCore: rrule
using NonlinearSolve: SimpleNewtonRaphson, init, solve!
using SCCNonlinearSolve: SCCAlg
using SciMLBase: NonlinearProblem, SCCNonlinearProblem, reinit!, step!
using StaticArrays: SVector
using Test

function coupled_problem(p)
    u0 = SVector(0.0)
    block1 = NonlinearProblem((u, p) -> u .- p[1], u0, p)
    block2 = NonlinearProblem((u, q) -> u .- q[1], u0, [0.0])
    couple!(q, sols) = (q[1] = 3sols[1].u[1]; nothing)
    return SCCNonlinearProblem((block1, block2), (Returns(nothing), couple!))
end

const alg = SCCAlg(; nlalg = SimpleNewtonRaphson())
const cache_error = ArgumentError(
    "Reverse-mode differentiation of a partly stepped SCCNonlinearCache is unsupported, " *
        "including a completed cache. Use solve(prob, alg) for reverse-mode differentiation."
)

@testset "ChainRules rejects recorded block solutions" begin
    cache = init(coupled_problem([2.0]), alg)
    @test rrule(solve!, cache) === nothing
    @test rrule(step!, cache) === nothing
    for block_count in 1:2
        step!(cache)
        recorded_sols = cache.sols
        @test_throws cache_error rrule(solve!, cache)
        @test_throws cache_error rrule(step!, cache)
        @test cache.idx == block_count + 1
        @test cache.sols === recorded_sols
    end
    reinit!(cache)
    @test cache.idx == 1
    @test isempty(cache.sols)
    @test rrule(solve!, cache) === nothing
    @test rrule(step!, cache) === nothing
end

@testset "Primal solve resumes after a step" begin
    cache = init(coupled_problem([2.0]), alg)
    step!(cache)
    @test solve!(cache).u == [2.0, 6.0]
end
