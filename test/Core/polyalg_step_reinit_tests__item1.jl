using NonlinearSolve
using SciMLBase
import NonlinearSolveBase

step_drive!(cache) = while NonlinearSolveBase.not_terminated(cache)
    SciMLBase.step!(cache)
end

@testset "solve! preserves a converged step!" for alias_u0 in (true, false)
    linear(u, p) = u .- p
    prob = NonlinearProblem(linear, [1.0], 2.0)
    alg = NonlinearSolvePolyAlgorithm((NewtonRaphson(), Broyden()))
    cache = init(
        prob, alg; alias = SciMLBase.NonlinearAliasSpecifier(; alias_u0),
        termination_condition = NonlinearSolveBase.AbsNormTerminationMode(Base.Fix1(maximum, abs))
    )
    reinit!(cache, [1.0]; p = 2.0)
    step!(cache)
    sol = solve!(cache)
    @test sol.u == [2.0]
    @test sol.resid == linear(sol.u, 2.0)
    @test sol.retcode == ReturnCode.Success
    @test (sol.u === prob.u0) == alias_u0
end

struct NoStatsPolyalgSolver <: NonlinearSolveBase.AbstractNonlinearSolveAlgorithm end

struct NoStatsPolyalgCache{P, U, F, T} <: NonlinearSolveBase.AbstractNonlinearSolveCache
    prob::P
    alg::NoStatsPolyalgSolver
    u::U
    fu::F
    trace::T
end

function SciMLBase.__init(prob::SciMLBase.AbstractNonlinearProblem, alg::NoStatsPolyalgSolver; kwargs...)
    u = fill(cbrt(prob.p), size(prob.u0))
    trace = NonlinearSolveBase.get_trace(init(prob, NewtonRaphson()))
    return NoStatsPolyalgCache(prob, alg, u, prob.f(u, prob.p), trace)
end

function NonlinearSolve.solve!(cache::NoStatsPolyalgCache)
    return SciMLBase.build_solution(
        cache.prob, cache.alg, cache.u, cache.fu; retcode = ReturnCode.Success, cache.trace
    )
end

@testset "polyalgorithm forwards absent child stats" for fallback in (false, true)
    prob = NonlinearProblem((u, p) -> u .^ 3 .- p, [0.0], 8.0)
    child = NoStatsPolyalgSolver()
    algs = fallback ? (NewtonRaphson(), child) : (child, NewtonRaphson())
    cache = init(prob, NonlinearSolvePolyAlgorithm(algs))
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.stats === nothing
    @test sol.u == [2.0]
    @test cache.best == (fallback ? 2 : 1)
end

@testset "Fallback cache uses the latest initial state and options" for retain_best in (false, true), use_steps in (false, true)
    alg = NonlinearSolvePolyAlgorithm((NewtonRaphson(), Broyden()))
    cubic(u, p) = u .^ 3 .- p
    prob = NonlinearProblem(cubic, [100.0], 2.0)
    cache = init(prob, alg)
    slots = getfield(cache, :caches)
    @test slots[2] === nothing
    @test SciMLBase.successful_retcode(solve!(cache))
    @test slots[2] === nothing

    reinit!(cache, [1.0]; p = 4.0, retain_best, abstol = 1.0e-8)
    reinit!(cache, [0.0]; p = 8.0, retain_best, reltol = 1.0e-9)
    @test slots[2] === nothing
    if use_steps
        step_drive!(cache)
        @test SciMLBase.successful_retcode(cache.retcode)
    else
        @test SciMLBase.successful_retcode(solve!(cache))
    end
    @test cache.best == 2
    @test NonlinearSolveBase.get_u(cache) ≈ [2.0] atol = 1.0e-6
    @test NonlinearSolveBase.get_fu(cache) ≈ [0.0] atol = 1.0e-6
    @test NonlinearSolveBase.get_abstol(cache) == 1.0e-8
    @test NonlinearSolveBase.get_reltol(cache) == 1.0e-9
    @test NonlinearSolveBase.get_trace(cache) === NonlinearSolveBase.get_trace(slots[2])
    @test NonlinearSolveBase.get_termination_cache(cache) === NonlinearSolveBase.get_termination_cache(slots[2])
    @test occursin("Current Algorithm: [2 / 2]", sprint(show, MIME"text/plain"(), cache))
end

@testset "Lazy fallback option replay preserves solve counts" begin
    prob = NonlinearProblem((u, p) -> u .^ 3 .- p, [1.0], 8.0)
    alg = NonlinearSolvePolyAlgorithm((NewtonRaphson(), Broyden()))
    cache = init(prob, alg; maxiters = 1)
    reinit!(cache, [1.0]; abstol = 1.0e-10)
    slots = getfield(cache, :caches)
    @test slots[2] === nothing
    @test cache.stats.nsolve == 0
    step!(cache)
    @test cache.current == 2
    @test slots[2] !== nothing
    @test slots[2].stats === cache.stats
    @test cache.stats.nsolve == 1
end

@testset "In-place restart retains the seed for fallback" for copy_seed in (false, true)
    function residual!(du, u, p)
        du[1] = u[1]^2 - p
        return nothing
    end
    prob = NonlinearProblem(residual!, [1.0], 2.0)
    alg = NonlinearSolvePolyAlgorithm((NewtonRaphson(), Broyden()))
    cache = init(prob, alg; maxiters = 1)
    seed = NonlinearSolveBase.get_u(cache)
    reinit!(cache, copy_seed ? copy(seed) : seed)
    slots = getfield(cache, :caches)
    @test slots[2] === nothing
    step!(cache)
    @test seed ≈ [1.5]
    @test cache.current == 2
    @test NonlinearSolveBase.get_u(cache) == [1.0]
    @test NonlinearSolveBase.get_fu(cache) == [-1.0]
end

struct RestartJacobianProbe <: NonlinearSolveBase.AbstractNonlinearSolveAlgorithm end

mutable struct RestartJacobianCache{P, U} <: NonlinearSolveBase.AbstractNonlinearSolveCache
    prob::P
    alg::RestartJacobianProbe
    u::U
    p::Float64
    jacobian::Float64
    fu::Vector{Float64}
    trace::Nothing
    retcode::ReturnCode.T
end

function SciMLBase.__init(prob::SciMLBase.AbstractNonlinearProblem, alg::RestartJacobianProbe; kwargs...)
    u = copy(prob.u0)
    return RestartJacobianCache(prob, alg, u, prob.p, prob.p, prob.f(u, prob.p), nothing, ReturnCode.Default)
end

function NonlinearSolveBase.InternalAPI.reinit!(cache::RestartJacobianCache; u, u0, p)
    if u0 != NonlinearSolveBase.get_u(cache)
        cache.jacobian = p
    end
    cache.u = u0
    cache.p = p
    cache.fu = cache.prob.f(u0, p)
    cache.retcode = ReturnCode.Default
    return nothing
end

function NonlinearSolve.solve!(cache::RestartJacobianCache)
    x = only(cache.u) - only(cache.fu) / cache.jacobian
    cache.u = typeof(cache.u)([x])
    cache.fu = cache.prob.f(cache.u, cache.p)
    retcode = cache.retcode = iszero(only(cache.fu)) ? ReturnCode.Success : ReturnCode.Failure
    return SciMLBase.build_solution(cache.prob, cache.alg, cache.u, cache.fu; retcode)
end

@testset "Restart detects a changed child iterate" for (wrapped, alias_u0) in ((false, true), (true, true), (true, false))
    f(u, p) = [only(u) * p - 1]
    prob = NonlinearProblem(f, [1.0], 1.0)
    child = RestartJacobianProbe()
    alg = wrapped ? NonlinearSolvePolyAlgorithm((child,)) : child
    alias = SciMLBase.NonlinearAliasSpecifier(; alias_u0)
    cache = init(prob, alg; alias)
    reinit!(cache, [0.25]; p = 2.0)
    reinit!(cache, [0.0]; p = 4.0)
    sol = solve!(cache)
    @test sol.u == [0.25]
    @test sol.resid == f(sol.u, 4.0) == [0.0]
    @test sol.retcode == ReturnCode.Success
end

struct ReadOnlyRestartSeed <: AbstractVector{Float64}
    value::Float64
end

ReadOnlyRestartSeed(u::AbstractVector) = ReadOnlyRestartSeed(only(u))
Base.size(::ReadOnlyRestartSeed) = (1,)
Base.getindex(u::ReadOnlyRestartSeed, i::Int) = (checkbounds(u, i); u.value)
Base.copy(u::ReadOnlyRestartSeed) = u
Base.setindex!(::ReadOnlyRestartSeed, args...) = throw(ArgumentError("read-only restart seed"))

@testset "Read-only restart seeds are not mutated" begin
    f(u, p) = [only(u) * p - 1]
    u0 = ReadOnlyRestartSeed(1.0)
    prob = NonlinearProblem(f, u0, 1.0)
    cache = init(prob, NonlinearSolvePolyAlgorithm((RestartJacobianProbe(),)))
    reinit!(cache, ReadOnlyRestartSeed(0.0); p = 2.0)
    sol = solve!(cache)
    @test sol.u isa ReadOnlyRestartSeed
    @test sol.u == [0.5]
    @test sol.resid == f(sol.u, 2.0) == [0.0]
    @test sol.retcode == ReturnCode.Success
    @test only(u0) == 1.0
end

@testset "Failed steps do not select an excluded lazy cache" for materialize in (false, true)
    alg = NonlinearSolvePolyAlgorithm((Broyden(), NewtonRaphson()); start_index = 2)
    prob = NonlinearProblem((u, p) -> u .^ 3 .- p, [0.0], 8.0)
    cache = init(prob, alg)
    @test getfield(cache, :caches)[1] === nothing
    excluded = materialize ? cache.caches[1] : nothing
    step_drive!(cache)
    @test !SciMLBase.successful_retcode(cache.retcode)
    @test cache.best == 2
    @test NonlinearSolveBase.get_u(cache) == [0.0]
    @test getfield(cache, :caches)[1] === excluded
    if materialize
        selected = cache.caches[2]
        @test excluded.nsteps == 0
        @test cache.retcode == selected.retcode
        @test NonlinearSolveBase.get_u(cache) === NonlinearSolveBase.get_u(selected)
        @test NonlinearSolveBase.get_fu(cache) === NonlinearSolveBase.get_fu(selected)
    end
end

struct SeedProbeSolver <: NonlinearSolveBase.AbstractNonlinearSolveAlgorithm
    fallback::Bool
    seeds::Vector{Float64}
    validate_seed::Bool
end

SeedProbeSolver(fallback, seeds) = SeedProbeSolver(fallback, seeds, false)

mutable struct SeedProbeCache{P, Params} <: NonlinearSolveBase.AbstractNonlinearSolveCache
    prob::P
    p::Params
    alg::SeedProbeSolver
    u::Vector{Float64}
    fu::Vector{Float64}
    trace::Nothing
    force_stop::Bool
    retcode::ReturnCode.T
    nsteps::Int
    maxiters::Int
end

function SciMLBase.__init(prob::SciMLBase.AbstractNonlinearProblem, alg::SeedProbeSolver; kwargs...)
    u = copy(prob.u0)
    return SeedProbeCache(prob, prob.p, alg, u, prob.f(u, prob.p), nothing, false, ReturnCode.Default, 0, 1)
end

NonlinearSolveBase.get_abstol(::SeedProbeCache) = 1.0e-12
NonlinearSolveBase.get_reltol(::SeedProbeCache) = 1.0e-12

function NonlinearSolveBase.InternalAPI.reinit!(cache::SeedProbeCache; u, u0, p)
    if cache.alg.validate_seed && only(u0) < 0
        throw(ArgumentError("restart seed must be nonnegative"))
    end
    copyto!(u, u0)
    cache.p = p
    cache.fu = cache.prob.f(u, p)
    cache.force_stop = false
    cache.retcode = ReturnCode.Default
    cache.nsteps = 0
    return nothing
end

function NonlinearSolveBase.InternalAPI.step!(cache::SeedProbeCache)
    seed = only(cache.u)
    push!(cache.alg.seeds, seed)
    if !cache.alg.fallback && seed > 0
        cache.retcode = ReturnCode.MaxIters
    else
        cache.u[1] = cache.alg.fallback && seed < 0 ? -1.0 : 1.0
        cache.retcode = ReturnCode.Success
    end
    cache.fu = cache.prob.f(cache.u, cache.p)
    cache.force_stop = true
    return nothing
end

function NonlinearSolve.solve!(cache::SeedProbeCache)
    cache.force_stop || NonlinearSolveBase.InternalAPI.step!(cache)
    return SciMLBase.build_solution(cache.prob, cache.alg, cache.u, cache.fu; cache.retcode)
end

@testset "Lazy fallback keeps the last accepted restart" for alias_u0 in (false, true),
        update_values in (false, true)
    residual(u, p) = u .- p
    prob = NonlinearProblem(residual, [0.25], 0.25)
    first, second = SeedProbeSolver(false, Float64[], true), SeedProbeSolver(true, Float64[])
    alg = NonlinearSolvePolyAlgorithm((first, second))
    alias = SciMLBase.NonlinearAliasSpecifier(; alias_u0)
    cache = init(prob, alg; alias)
    seed, p = [0.5], 1.0
    reset!(cache, u0, p) = update_values ?
        NonlinearSolveBase.update_initial_values!(cache, u0, p) : reinit!(cache, u0; p)
    reset!(cache, seed, p)
    @test_throws ArgumentError reset!(cache, [-0.5], -1.0)
    @test getfield(cache, :caches)[2] === nothing
    sol = solve!(cache)
    @test first.seeds == second.seeds == seed
    @test cache.best == 2
    @test sol.u == [1.0]
    @test sol.resid == residual(sol.u, p) == [0.0]
    @test sol.retcode == ReturnCode.Success
end

@testset "Fresh fallback uses the OverrideInit seed" for alias_u0 in (true, false), use_steps in (true, false)
    old, new = -0.5, 0.5773502691896257
    residual(u, p) = u .^ 3 .- u
    initprob = NonlinearProblem((u, p) -> u .- p, [new], new)
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    prob = NonlinearProblem(NonlinearFunction(residual; initialization_data), [old], 0.0)
    first, second = SeedProbeSolver(false, Float64[]), SeedProbeSolver(true, Float64[])
    alg = NonlinearSolvePolyAlgorithm((first, second))
    alias = SciMLBase.NonlinearAliasSpecifier(; alias_u0)
    cache = init(prob, alg; alias, initializealg = SciMLBase.OverrideInit(; nlsolve = NewtonRaphson()))
    @test getfield(cache, :caches)[2] === nothing
    if use_steps
        step_drive!(cache)
        @test cache.retcode == ReturnCode.Success
        @test NonlinearSolveBase.get_u(cache) == [1.0]
    end
    sol = solve!(cache)
    @test first.seeds == second.seeds == [new]
    @test cache.best == 2
    @test sol.u == [1.0]
    @test sol.resid == residual(sol.u, 0.0)
    @test sol.retcode == ReturnCode.Success
    @test (sol.u === prob.u0) == alias_u0
    if alias_u0
        @test cache.deferred_u0 !== sol.u
        @test cache.deferred_u0 == sol.u
    end
    reinit!(cache, sol.u; retain_best = true)
    repeated = solve!(cache)
    @test second.seeds == [new, 1.0]
    @test repeated.u == [1.0]
    @test repeated.retcode == ReturnCode.Success
end

@testset "Initial value updates reach unconstructed fallback caches" begin
    alg = NonlinearSolvePolyAlgorithm((NewtonRaphson(), Broyden()))
    prob = NonlinearProblem((u, p) -> u .^ 3 .- p, [100.0], 2.0)
    cache = init(prob, alg)
    NonlinearSolveBase.update_initial_values!(cache, [0.0], 8.0)
    @test getfield(cache, :caches)[2] === nothing
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test cache.best == 2
    @test sol.u ≈ [2.0] atol = 1.0e-6
end

f(u, p) = u .^ 2 .- p

@testset "step!-driven polyalgorithm cache survives reinit! ($(nameof(typeof(alg))))" for alg in (
        RobustMultiNewton(), FastShortcutNonlinearPolyalg(),
    )
    prob = NonlinearProblem(f, [1.0], 4.0)
    cache = init(prob, alg)

    step_drive!(cache)
    @test SciMLBase.successful_retcode(cache.retcode)
    @test NonlinearSolveBase.get_u(cache) ≈ [2.0] atol = 1.0e-6

    SciMLBase.reinit!(cache, [1.0]; p = 9.0)
    @test NonlinearSolveBase.not_terminated(cache)
    @test cache.retcode == SciMLBase.ReturnCode.Default
    step_drive!(cache)
    @test SciMLBase.successful_retcode(cache.retcode)
    @test NonlinearSolveBase.get_u(cache) ≈ [3.0] atol = 1.0e-6
    @test NonlinearSolveBase.get_fu(cache) ≈ [0.0] atol = 1.0e-6
end
