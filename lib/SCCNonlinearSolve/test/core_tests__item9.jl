using ChainRulesCore: rrule
using Enzyme: Enzyme, Active, Duplicated, Reverse, autodiff, make_zero
using NonlinearSolve: SimpleNewtonRaphson, init, solve, solve!
using SCCNonlinearSolve: SCCAlg
using SciMLBase: NonlinearProblem, SCCNonlinearProblem, reinit!, step!
using StaticArrays: SVector
using Test

function coupled_problem(p)
    block1 = NonlinearProblem((u, p) -> u - SVector(p[1]), SVector(0.0), p)
    block2 = NonlinearProblem((u, q) -> u - SVector(q[1]), SVector(0.0), [0.0])
    couple!(q, sols) = (q[1] = 3sols[1].u[1]; nothing)
    return SCCNonlinearProblem((block1, block2), (Returns(nothing), couple!))
end

const alg = SCCAlg(; nlalg = SimpleNewtonRaphson())
const reverse_mode = Enzyme.set_runtime_activity(Reverse)
const cache_error = "Reverse-mode differentiation of a partly stepped SCCNonlinearCache"

cache_loss(cache) = solve!(cache).u[2]
step_loss(cache) = step!(cache).sols[end].u[1]
direct_loss(p) = solve(coupled_problem(p), alg).u[2]
fresh_loss(p) = cache_loss(init(coupled_problem(p), alg))

@testset "Reverse mode rejects recorded block solutions" begin
    cache = init(coupled_problem([2.0]), alg)
    for block_count in 1:2
        step!(cache)
        for loss in (cache_loss, step_loss)
            @test_throws cache_error autodiff(
                reverse_mode, loss, Active, Duplicated(cache, make_zero(cache))
            )
        end
        @test_throws cache_error rrule(solve!, cache)
        @test_throws cache_error rrule(step!, cache)
        @test cache.idx == block_count + 1
        @test length(cache.sols) == block_count
    end
    reinit!(cache)
    @test cache.idx == 1
    @test isempty(cache.sols)
    @test rrule(solve!, cache) === nothing
    @test rrule(step!, cache) === nothing

    shadow = make_zero(cache)
    autodiff(reverse_mode, cache_loss, Active, Duplicated(cache, shadow))
    @test only(shadow.prob.probs[1].p) ≈ 3.0
end

@testset "Primal solve resumes after a step" begin
    cache = init(coupled_problem([2.0]), alg)
    step!(cache)
    @test solve!(cache).u == [2.0, 6.0]
end

@testset "Full SCC reverse-mode derivative" begin
    for loss in (direct_loss, fresh_loss)
        p = [2.0]
        dp = [0.0]
        @test loss(p) == 6.0
        autodiff(reverse_mode, loss, Active, Duplicated(p, dp))
        @test only(dp) ≈ 3.0
    end
end
