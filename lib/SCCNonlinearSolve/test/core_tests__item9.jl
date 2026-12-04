using ChainRulesCore: rrule
using Enzyme: Enzyme, Active, Const, Duplicated, Reverse, autodiff, make_zero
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
const cache_error = ArgumentError(
    "Reverse-mode differentiation of a partly stepped SCCNonlinearCache is unsupported, " *
        "including a completed cache. Use solve(prob, alg) for reverse-mode differentiation."
)

cache_loss(cache) = solve!(cache).u[2]
outer_loss(x, cache) = x * cache_loss(cache)
direct_loss(p) = solve(coupled_problem(p), alg).u[2]
fresh_loss(p) = cache_loss(init(coupled_problem(p), alg))

function two_steps_loss(p)
    cache = init(coupled_problem(p), alg)
    step!(cache)
    step!(cache)
    return cache.sols[end].u[1]
end

function step_then_solve_loss(p)
    cache = init(coupled_problem(p), alg)
    step!(cache)
    return cache_loss(cache)
end

@testset "Reverse mode rejects recorded block solutions" begin
    cache = init(coupled_problem([2.0]), alg)
    for block_count in 1:2
        step!(cache)
        recorded_sols = cache.sols
        @test_throws cache_error autodiff(
            reverse_mode, cache_loss, Active, Duplicated(cache, make_zero(cache))
        )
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

    shadow = make_zero(cache)
    autodiff(reverse_mode, cache_loss, Active, Duplicated(cache, shadow))
    @test only(shadow.prob.probs[1].p) ≈ 3.0
end

@testset "Reverse mode rejects active step! followed by solve!" begin
    p = [2.0]
    dp = [0.0]
    @test_throws cache_error autodiff(
        reverse_mode, step_then_solve_loss, Active, Duplicated(p, dp)
    )
    @test dp == [0.0]
end

@testset "Const cache after $block_count steps" for block_count in 1:2
    cache = init(coupled_problem([2.0]), alg)
    for _ in 1:block_count
        step!(cache)
    end
    @test first(autodiff(reverse_mode, outer_loss, Active, Active(2.0), Const(cache))) == (6.0, nothing)
    @test cache.idx == 3
    @test map(sol -> sol.u[1], cache.sols) == (2.0, 6.0)
end

@testset "Primal solve resumes after a step" begin
    cache = init(coupled_problem([2.0]), alg)
    step!(cache)
    @test solve!(cache).u == [2.0, 6.0]
end

@testset "Full SCC reverse-mode derivative" begin
    @testset "$loss" for loss in (direct_loss, fresh_loss, two_steps_loss)
        p = [2.0]
        dp = [0.0]
        @test loss(p) == 6.0
        autodiff(reverse_mode, loss, Active, Duplicated(p, dp))
        @test dp == [3.0]
    end
end
