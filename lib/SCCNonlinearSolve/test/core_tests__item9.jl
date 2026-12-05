using ChainRulesCore: rrule
using NonlinearSolve: SimpleNewtonRaphson, init, solve!
using SCCNonlinearSolve: SCCAlg
using SciMLBase: NonlinearProblem, SCCNonlinearProblem, reinit!, step!
using StaticArrays: SVector
using Test
import SciMLBase
import Zygote

function coupled_problem(p, container = Tuple)
    u0 = SVector(0.0)
    block1 = NonlinearProblem((u, p) -> u .- p[1], u0, p)
    block2 = NonlinearProblem((u, q) -> u .- q[1], u0, [0.0])
    couple!(q, sols) = (q[1] = 3sols[1].u[1]; nothing)
    return SCCNonlinearProblem(container((block1, block2)), container((Returns(nothing), couple!)))
end

const alg = SCCAlg(; nlalg = SimpleNewtonRaphson())
const cache_error = ArgumentError(
    "Reverse-mode differentiation of a partly stepped SCCNonlinearCache is unsupported, " *
        "including a completed cache. Use solve(prob, alg) for reverse-mode differentiation."
)

@testset "ChainRules rejects recorded block solutions ($container)" for container in (Tuple, collect)
    cache = init(coupled_problem([2.0], container), alg)
    @test rrule(solve!, cache) === nothing
    @test rrule(step!, cache) === nothing
    for block_count in 1:2
        step!(cache)
        recorded_sols = cache.sols
        @test_throws cache_error rrule(solve!, cache)
        @test_throws cache_error rrule(step!, cache)
        @test_throws cache_error rrule(step!, cache, :ignored; abstol = 1.0e-8)
        @test cache.idx == block_count + 1
        @test length(cache.sols) == block_count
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

struct AnalyticBlockAlgorithm <: SciMLBase.AbstractNonlinearAlgorithm end

function SciMLBase.solve(prob::NonlinearProblem, ::AnalyticBlockAlgorithm; target = prob.p, kwargs...)
    u = SVector(first(target))
    return SciMLBase.build_solution(prob, nothing, u, prob.f(u, target); retcode = SciMLBase.ReturnCode.Success)
end

function single_block_cache(p)
    block = NonlinearProblem((u, target) -> u .- first(target), SVector(0.0), p)
    prob = SCCNonlinearProblem((block,), (Returns(nothing),))
    return init(prob, SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
end

@testset "Zygote differentiates fresh SCC cache writes and keywords" begin
    for advance! in (solve!, step!)
        @testset "$advance!" begin
            function recorded_root(p)
                cache = single_block_cache(p)
                advance!(cache)
                return cache.sols[1].u[1]
            end
            @test recorded_root(2.0) == 2.0
            @test Zygote.gradient(recorded_root, 2.0) == (1.0,)
        end
    end

    function keyword_root(p)
        cache = single_block_cache(0.0)
        return step!(cache; target = p).sols[1].u[1]
    end
    @test keyword_root(2.0) == 2.0
    @test Zygote.gradient(keyword_root, 2.0) == (1.0,)
    p = [2.0]
    @test Zygote.gradient(() -> keyword_root(p[1]), Zygote.Params([p]))[p] == [1.0]
end

@testset "Zygote differentiates an unrelated scalar through a fresh SCC solve" begin
    block = NonlinearProblem((u, p) -> u .- p, SVector(0.0), 2.0)
    prob = SCCNonlinearProblem((block, block), (Returns(nothing), Returns(nothing)))
    cache = init(prob, SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
    @test Zygote.gradient(x -> x * length(solve!(cache).u), 2.0) == (2.0,)
end

@testset "Zygote differentiates sequential calls on a fresh SCC cache" begin
    for (first!, second!) in Iterators.product((step!, solve!), (step!, solve!))
        @testset "$first! followed by $second!" begin
            function recorded_roots(p)
                u0 = SVector(0.0)
                block1 = NonlinearProblem((u, target) -> u .- target, u0, p)
                block2 = NonlinearProblem((u, target) -> u .- target, u0, 2p)
                prob = SCCNonlinearProblem((block1, block2), (Returns(nothing), Returns(nothing)))
                cache = init(prob, SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
                first!(cache)
                second!(cache)
                return only(cache.sols[1].u) + only(cache.sols[2].u)
            end
            @test recorded_roots(2.0) == 6.0
            @test Zygote.gradient(recorded_roots, 2.0) == (3.0,)
        end
    end
end

@testset "Zygote pullbacks on SCC caches ($container)" for container in (Tuple, collect)
    prob = coupled_problem([2.0], container)
    analytic_alg = SCCAlg(; nlalg = AnalyticBlockAlgorithm())

    @testset "Fresh and reinitialized" begin
        solve_cache = init(prob, analytic_alg)
        step_cache = init(prob, analytic_alg)
        keyword_cache = init(prob, analytic_alg)
        for _ in 1:2
            @test first(Zygote.pullback(solve!, solve_cache)).u == [2.0, 6.0]
            @test first(Zygote.pullback(step!, step_cache)) === step_cache
            @test step_cache.idx == 2
            @test step_cache.sols[1].u == SVector(2.0)

            stepped, _ = Zygote.pullback(c -> step!(c, :ignored; abstol = 1.0e-8), keyword_cache)
            @test stepped === keyword_cache
            @test keyword_cache.idx == 2
            @test keyword_cache.sols[1].u == SVector(2.0)

            reinit!(solve_cache)
            reinit!(step_cache)
            reinit!(keyword_cache)
        end
    end
end
