using CommonSolve, ForwardDiff, LinearAlgebra, LineSearch, NonlinearSolveQuasiNewton, SciMLBase, StaticArrays, Test
import CommonSolve

# `ad_calls[]` counts evaluations of `f` on dual numbers, i.e. the work of AD Jacobians.
const ad_calls = Ref(0)
function f!(du, u, p)
    eltype(u) <: ForwardDiff.Dual && (ad_calls[] += 1)
    du .= u .^ 3 .+ 2 .* u .- p
    return nothing
end

function f(u, p)
    eltype(u) <: ForwardDiff.Dual && (ad_calls[] += 1)
    return u .^ 3 .+ 2 .* u .- p
end

u0, p = collect(range(0.5, 1.5; length = 8)), 3.0
probs = (
    NonlinearProblem(NonlinearFunction{true}(f!), u0, p),
    NonlinearProblem(NonlinearFunction{false}(f), u0, p),
    NonlinearProblem(NonlinearFunction{false}(f), SVector{8}(u0), p),
)
algs = (
    Broyden(; init_jacobian = Val(:true_jacobian)),
    Klement(; init_jacobian = Val(:true_jacobian)),
    Klement(; init_jacobian = Val(:true_jacobian_diagonal)),
)

@testset "first step reuses the true Jacobian from init: $(alg.name)" for alg in algs
    for prob in probs
        cache = CommonSolve.init(prob, alg)
        calls, njacs = ad_calls[], cache.stats.njacs
        CommonSolve.step!(cache)
        @test ad_calls[] == calls
        @test cache.stats.njacs == njacs
        @test SciMLBase.successful_retcode(CommonSolve.solve!(cache))
    end

    for prob in probs, recompute in (true, false)
        cache = CommonSolve.init(prob, alg)
        calls, njacs = ad_calls[], cache.stats.njacs
        CommonSolve.step!(cache; recompute_jacobian = recompute)
        @test (ad_calls[] > calls) == recompute
        @test cache.stats.njacs - njacs == recompute
    end

    cache = CommonSolve.init(probs[1], alg)
    cache.u .= 2 .* u0
    calls = ad_calls[]
    CommonSolve.step!(cache)
    @test ad_calls[] > calls

    for (u0_new, p_new) in ((2 .* u0, p), (u0, 5.0), (2 .* u0, 5.0))
        fresh = solve(remake(probs[1]; u0 = u0_new, p = p_new), alg)
        cache = CommonSolve.init(probs[1], alg)
        CommonSolve.solve!(cache)
        reinit!(cache, u0_new; p = p_new)
        calls = ad_calls[]
        CommonSolve.step!(cache)
        @test ad_calls[] > calls
        reinit!(cache, u0_new; p = p_new)
        reinit_sol = CommonSolve.solve!(cache)
        @test reinit_sol.u == fresh.u
        @test reinit_sol.retcode == fresh.retcode
        @test reinit_sol.stats.njacs == fresh.stats.njacs
    end
end

@testset "first-step true Jacobian with editable parameters: $(alg.name)" for alg in algs
    residual(u, p) = p[1] .* u .- [2.0, 4.0]
    for recompute in (nothing, true, false)
        cache = CommonSolve.init(NonlinearProblem(residual, zeros(2), [1.0]), alg)
        njacs = cache.stats.njacs
        cache.ps[1] = 2.0
        CommonSolve.step!(cache; recompute_jacobian = recompute)
        @test cache.u == (recompute === false ? [2.0, 4.0] : [1.0, 2.0])
        @test cache.stats.njacs - njacs == (recompute !== false)
    end

    cache = CommonSolve.init(NonlinearProblem(residual, zeros(2), [1.0]), alg)
    njacs = cache.stats.njacs
    CommonSolve.step!(cache)
    @test cache.u == [2.0, 4.0]
    @test cache.stats.njacs == njacs

    reinit!(cache, zeros(2); p = [2.0])
    njacs = cache.stats.njacs
    CommonSolve.step!(cache)
    @test cache.u == [1.0, 2.0]
    @test cache.stats.njacs - njacs == 1

    residual_with_ref(u, p) = p[1][] .* u .- [2.0, 4.0]
    cache = CommonSolve.init(NonlinearProblem(residual_with_ref, zeros(2), [Ref(1.0)]), alg)
    njacs = cache.stats.njacs
    cache.ps[1][] = 2.0
    CommonSolve.step!(cache)
    @test cache.u == [1.0, 2.0]
    @test cache.stats.njacs - njacs == 1
end

@testset "a signed-zero edit of an aliased state refreshes the true Jacobian: $(alg.name)" for alg in algs
    residual(u, p) = abs.(u) .- [2.0, 4.0]
    for edit in (true, false)
        u0 = zeros(2)
        cache = CommonSolve.init(NonlinearProblem(residual, u0), alg; alias_u0 = true)
        njacs = cache.stats.njacs
        edit && (u0[1] = -0.0)
        CommonSolve.step!(cache)
        @test cache.u == (edit ? [-2.0, 4.0] : [2.0, 4.0])
        @test cache.stats.njacs - njacs == edit
    end
end

# On a linear residual one secant fixes the slope along the step, whatever share of the
# quasi-Newton step the line search takes.
A = [4.0 1.0; 0.0 3.0]
prob = NonlinearProblem((u, p) -> A * u .- [8.0, 5.0], zeros(2))

@testset "$(rule) share $(share)" for rule in (Val(:good_broyden), Val(:bad_broyden)),
        share in (1.0, 0.3)

    alg = Broyden(; alpha = 2.0, update_rule = rule, linesearch = NoLineSearch(; alpha = share))
    cache = init(prob, alg; abstol = 1.0e-12)
    u_prev, fu_prev = copy(cache.u), copy(cache.fu)
    step!(cache)
    @test cache.J * (cache.fu - fu_prev) ≈ cache.u - u_prev
end

@testset "Klement share $(share)" for share in (1.0, 0.3)
    diagonal = NonlinearProblem((u, p) -> [4.0, 3.0] .* u .- [8.0, 5.0], zeros(2))
    alg = Klement(; alpha = 2.0, linesearch = NoLineSearch(; alpha = share))
    sol = solve(diagonal, alg; abstol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [2.0, 5 / 3]
end
