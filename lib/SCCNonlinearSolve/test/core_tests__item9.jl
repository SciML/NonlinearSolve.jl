using ChainRulesCore: ChainRulesCore, NoTangent, Tangent, frule, rrule, unthunk
using Enzyme: Enzyme, Active, Const, Duplicated, Forward, Reverse, autodiff, make_zero
using ForwardDiff: ForwardDiff
using NonlinearSolve: SimpleNewtonRaphson, init, solve!
using SCCNonlinearSolve: SCCAlg, SCCNonlinearCache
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

struct AnalyticBlockAlgorithm <: SciMLBase.AbstractNonlinearAlgorithm end

function SciMLBase.solve(prob::NonlinearProblem, ::AnalyticBlockAlgorithm; target = prob.p, kwargs...)
    u = SVector(first(target))
    return SciMLBase.build_solution(prob, nothing, u, prob.f(u, target); retcode = SciMLBase.ReturnCode.Success)
end

const step_error = ArgumentError(
    "Differentiating step! on an SCCNonlinearCache is unsupported. Differentiate solve! on a fresh or reinitialized cache instead."
)

@testset "AD rejects a vector-backed first SCC step before mutation" begin
    @testset "$differentiate" for differentiate in (ForwardDiff.derivative, Zygote.gradient)
        p = [1.0]
        block = NonlinearProblem((u, target) -> u .- first(target), SVector(0.0), p)
        increment!(p, sols) = (p[1] += 1.0; nothing)
        prob = SCCNonlinearProblem([block], [increment!])
        cache = init(prob, SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
        root(x) = only(step!(cache; target = x).sols[1].u)

        @test_throws step_error differentiate(root, 3.0)
        @test p == [1.0]
        @test cache.idx == 1
        @test isempty(cache.sols)
        @test only(step!(cache).sols[1].u) == 2.0
    end
end

@testset "SCC step differentiation ($container)" for container in (Tuple, collect)
    for (steps, reset) in ((0, false), (1, false), (2, false), (2, true))
        cache = init(coupled_problem([2.0], container), SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
        foreach(_ -> step!(cache), 1:steps)
        reset && reinit!(cache)
        block_count = reset ? 0 : steps
        recorded_sols = cache.sols
        if iszero(block_count) && container === Tuple
            @test rrule(step!, cache) === nothing
            @test rrule(step!, cache, :ignored; abstol = 1.0e-8) === nothing
            @test frule((NoTangent(), NoTangent()), step!, cache) === nothing
        else
            @test_throws step_error rrule(step!, cache)
            @test_throws step_error rrule(step!, cache, :ignored; abstol = 1.0e-8)
            @test_throws step_error frule((NoTangent(), NoTangent()), step!, cache)
            @test_throws step_error Zygote.pullback(step!, cache)
            @test_throws step_error Zygote.pullback(c -> step!(c, :ignored; abstol = 1.0e-8), cache)
        end
        @test cache.idx == block_count + 1
        @test length(cache.sols) == block_count
        @test cache.sols === recorded_sols
        if iszero(block_count) && container === Tuple
            for advance! in (step!, c -> step!(c, :ignored; abstol = 1.0e-8))
                result, _ = Zygote.pullback(advance!, cache)
                @test result === cache
                @test only(cache.sols[1].u) == 2.0
                reinit!(cache)
            end
        end
    end
end

const progressed_solve_error = ArgumentError(
    "Differentiating solve! on an SCCNonlinearCache with recorded block solutions is unsupported, including a completed cache. Call reinit!(cache) and differentiate solve! on the fresh cache."
)

@testset "Bare solve! rule on fresh and progressed SCC caches ($container)" for container in (Tuple, collect)
    cache = init(coupled_problem([2.0], container), alg)
    @test rrule(solve!, cache) === nothing
    for steps in 1:2
        step!(cache)
        recorded_sols = cache.sols
        @test_throws progressed_solve_error rrule(solve!, cache)
        @test cache.idx == steps + 1
        @test cache.sols === recorded_sols
    end
    reinit!(cache)
    @test rrule(solve!, cache) === nothing
    solve!(cache)
    @test_throws progressed_solve_error rrule(solve!, cache)
    reinit!(cache)
    @test rrule(solve!, cache) === nothing
end

@testset "Primal solve resumes after a step" begin
    cache = init(coupled_problem([2.0]), alg)
    step!(cache)
    @test solve!(cache).u == [2.0, 6.0]
end

function single_block_cache(p)
    block = NonlinearProblem((u, target) -> u .- first(target), SVector(0.0), p)
    prob = SCCNonlinearProblem((block,), (Returns(nothing),))
    return init(prob, SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
end

@testset "AD of a fresh SCC cache and step keywords" begin
    function recorded_root(p)
        cache = single_block_cache(p)
        solve!(cache)
        return cache.sols[1].u[1]
    end
    @test recorded_root(2.0) == 2.0
    @test Zygote.gradient(recorded_root, 2.0) == (1.0,)
    @test ForwardDiff.derivative(recorded_root, 2.0) == 1.0

    step_root(p) = only(step!(single_block_cache(p)).sols[1].u)
    keyword_root(p) = only(step!(single_block_cache(0.0); target = p).sols[1].u)
    for root in (step_root, keyword_root)
        @test root(2.0) == 2.0
        @test Zygote.gradient(root, 2.0) == (1.0,)
        @test ForwardDiff.derivative(root, 2.0) == 1.0
    end
    p = [2.0]
    @test Zygote.gradient(() -> keyword_root(p[1]), Zygote.Params([p]))[p] == [1.0]
end

@testset "ForwardDiff rejects a step on a partly stepped SCC cache" begin
    cache = init(coupled_problem([2.0]), SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
    step!(cache)
    recorded_sols = cache.sols
    next_root(p) = only(step!(cache; target = p).sols[2].u)
    @test_throws step_error ForwardDiff.derivative(next_root, 2.0)
    @test cache.idx == 2
    @test cache.sols === recorded_sols
end

@testset "step! on a completed cache is a no-op for $(typeof(p))" for p in (2.0, ForwardDiff.Dual(2.0, 1.0))
    block = NonlinearProblem((u, target) -> u .- first(target), SVector(0.0), p)
    prob = SCCNonlinearProblem((block,), (Returns(nothing),), p)
    cache = init(prob, SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
    solve!(cache)
    recorded_sols = cache.sols
    @test step!(cache) === cache
    @test cache.idx == 2
    @test cache.sols === recorded_sols
    @test only(cache.sols[1].u) == p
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
            if second! === solve!
                @test Zygote.gradient(recorded_roots, 2.0) == (3.0,)
            else
                @test_throws step_error Zygote.gradient(recorded_roots, 2.0)
            end
        end
    end
end

@testset "Zygote solve! pullbacks on SCC caches ($container)" for container in (Tuple, collect)
    prob = coupled_problem([2.0], container)
    analytic_alg = SCCAlg(; nlalg = AnalyticBlockAlgorithm())
    cache = init(prob, analytic_alg)
    for _ in 1:2
        @test first(Zygote.pullback(solve!, cache)).u == [2.0, 6.0]
        @test_throws progressed_solve_error Zygote.pullback(solve!, cache)
        reinit!(cache)
    end
end

@testset "Zygote rejects solve! on blocks recorded before the trace ($container)" for container in (Tuple, collect)
    cache = init(coupled_problem([2.0], container), SCCAlg(; nlalg = AnalyticBlockAlgorithm()))
    for steps in 1:2
        step!(cache)
        recorded_sols = cache.sols
        @test_throws progressed_solve_error Zygote.gradient(c -> sum(solve!(c).u), cache)
        @test cache.idx == steps + 1
        @test cache.sols === recorded_sols
        constant_solve(x) = x * sum(ChainRulesCore.ignore_derivatives(() -> solve!(deepcopy(cache))).u)
        @test Zygote.gradient(constant_solve, 1.0) == (8.0,)
    end
end

struct CustomRuleBlockAlgorithm <: SciMLBase.AbstractNonlinearAlgorithm end

function SciMLBase.solve(prob::NonlinearProblem, ::CustomRuleBlockAlgorithm; kwargs...)
    return SciMLBase.solve(prob, AnalyticBlockAlgorithm(); kwargs...)
end

function ChainRulesCore.rrule(
        ::typeof(step!), cache::SCCNonlinearCache{<:SCCAlg{CustomRuleBlockAlgorithm}}
    )
    return step!(cache), _ -> (NoTangent(), NoTangent())
end

@testset "Zygote uses a downstream step! rule on a vector-backed cache" begin
    block = NonlinearProblem((u, p) -> u .- p, SVector(0.0), 2.0)
    prob = SCCNonlinearProblem([block], [Returns(nothing)])
    cache = init(prob, SCCAlg(; nlalg = CustomRuleBlockAlgorithm()))
    result, back = Zygote.pullback(c -> only(step!(c).sols[1].u), cache)
    @test result == 2.0
    @test back(1.0) == (nothing,)
end

function ChainRulesCore.rrule(
        ::typeof(solve!), cache::C
    ) where {C <: SCCNonlinearCache{<:SCCAlg{CustomRuleBlockAlgorithm}}}
    function pullback(Δ)
        prob = cache.prob
        blocks = map(prob.probs, unthunk(Δ.u)) do block, dp
            return Tangent{typeof(block)}(; p = dp)
        end
        return NoTangent(), Tangent{C}(; prob = Tangent{typeof(prob)}(; probs = blocks))
    end
    return solve!(cache), pullback
end

@testset "Zygote uses a downstream solve! rule on a vector-backed cache" begin
    residual(u, p) = u .- p
    blocks = [NonlinearProblem(residual, SVector(0.0), p) for p in (2.0, 3.0)]
    prob = SCCNonlinearProblem(blocks, [Returns(nothing), Returns(nothing)])
    cache = init(prob, SCCAlg(; nlalg = CustomRuleBlockAlgorithm()))
    @test first(rrule(Zygote.ZygoteRuleConfig(), solve!, cache)).u == [2.0, 3.0]
    reinit!(cache)
    result, back = Zygote.pullback(c -> sum(solve!(c).u), cache)
    @test result == 5.0
    @test map(block -> block.p, only(back(1.0)).prob.probs) == [1.0, 1.0]
end

const reverse_mode = Enzyme.set_runtime_activity(Reverse)
step_state!(cache) = (step!(cache; abstol = 1.0e-8); nothing)
whole_root(cache) = last(solve!(cache).u)

@testset "Enzyme rejects SCC steps before mutation" begin
    for block_count in 0:2
        cache = init(coupled_problem([2.0]), alg)
        foreach(_ -> step!(cache), 1:block_count)
        recorded_sols = cache.sols
        for mode in (reverse_mode, Forward)
            @test_throws step_error autodiff(mode, step_state!, Const, Duplicated(cache, make_zero(cache)))
        end
        @test cache.idx == block_count + 1
        @test cache.sols === recorded_sols
    end
end

@testset "Enzyme differentiates the whole SCC solve" begin
    cache = init(coupled_problem([2.0]), alg)
    shadow = make_zero(cache)
    autodiff(reverse_mode, whole_root, Active, Duplicated(cache, shadow))
    @test cache.sols[2].u[1] == 6.0
    @test only(shadow.prob.probs[1].p) == 3.0
end

@testset "Enzyme rejects solve! on blocks recorded before the trace" begin
    cache = init(coupled_problem([2.0]), alg)
    for steps in 1:2
        step!(cache)
        recorded_sols = cache.sols
        @test_throws progressed_solve_error autodiff(
            reverse_mode, whole_root, Active, Duplicated(cache, make_zero(cache))
        )
        @test cache.idx == steps + 1
        @test cache.sols === recorded_sols
    end

    reinit!(cache)
    for _ in 1:2
        shadow = make_zero(cache)
        autodiff(reverse_mode, whole_root, Active, Duplicated(cache, shadow))
        @test only(shadow.prob.probs[1].p) == 3.0
        @test_throws progressed_solve_error autodiff(
            reverse_mode, whole_root, Active, Duplicated(cache, make_zero(cache))
        )
        reinit!(cache)
    end
end

@testset "Enzyme forward mode requires the tangents of recorded blocks" begin
    function seeded_shadow(cache)
        shadow = make_zero(cache)
        shadow.prob.probs[1].p[1] = 1.0
        return shadow
    end
    cache = init(coupled_problem([2.0]), alg)
    for steps in 1:2
        step!(cache)
        @test_throws progressed_solve_error autodiff(Forward, whole_root, Duplicated(cache, seeded_shadow(cache)))
        @test cache.idx == steps + 1
    end

    reinit!(cache)
    shadow = seeded_shadow(cache)
    for _ in 1:2
        @test only(autodiff(Forward, whole_root, Duplicated(cache, shadow))) == 3.0
    end
    @test_throws progressed_solve_error autodiff(Forward, whole_root, Duplicated(cache, seeded_shadow(cache)))
end

@testset "Enzyme differentiates repeated solves within one trace" begin
    function repeated_root(cache)
        solve!(cache)
        return last(solve!(cache).u)
    end
    cache = init(coupled_problem([2.0]), alg)
    shadow = make_zero(cache)
    autodiff(reverse_mode, repeated_root, Active, Duplicated(cache, shadow))
    @test only(shadow.prob.probs[1].p) == 3.0
end

@testset "Enzyme keeps a stepped constant SCC cache as a primal solve" begin
    scaled_root(x, cache) = x * last(solve!(cache).u)
    for steps in 0:2
        cache = init(coupled_problem([2.0]), alg)
        foreach(_ -> step!(cache), 1:steps)
        @test only(autodiff(reverse_mode, scaled_root, Active, Active(2.0), Const(cache)))[1] == 6.0
    end
end
