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

@testset "Failed steps do not select an excluded lazy cache" begin
    alg = NonlinearSolvePolyAlgorithm((Broyden(), NewtonRaphson()); start_index = 2)
    prob = NonlinearProblem((u, p) -> u .^ 3 .- p, [0.0], 8.0)
    cache = init(prob, alg)
    @test getfield(cache, :caches)[1] === nothing
    step_drive!(cache)
    @test !SciMLBase.successful_retcode(cache.retcode)
    @test cache.best == 2
    @test NonlinearSolveBase.get_u(cache) == [0.0]
    @test getfield(cache, :caches)[1] === nothing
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
