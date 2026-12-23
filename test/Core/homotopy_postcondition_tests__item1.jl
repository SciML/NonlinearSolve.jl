using NonlinearSolve
using NonlinearSolveBase
using SciMLBase
using Test

# Regression for SciML/NonlinearSolve.jl#1511: `postcondition` limiters in the homotopy
# continuation solvers (`HomotopySweep`, `KantorovichHomotopy`, `ArcLengthContinuation`,
# `HomotopyPolyAlgorithm`).
const Is, Vt, Vs, R, G = 1.0e-14, 0.02585, 5.0, 1.0e3, 1.0e-3
const vcrit = fill(Vt * log(Vt / (sqrt(2) * Is)), 2)

function diode_H!(res, u, p, λ)
    i = @. λ * Is * (exp(u / Vt) - 1) + (1 - λ) * G * u
    res[1] = (Vs - u[1] - u[2]) / R - i[1]
    res[2] = i[1] - i[2]
    return nothing
end

function diode_H_oop(u, p, λ)
    i = @. λ * Is * (exp(u / Vt) - 1) + (1 - λ) * G * u
    return [(Vs - u[1] - u[2]) / R - i[1], i[1] - i[2]]
end

function pnjlim(vnew, vold, vcrit_k)
    (vnew > vcrit_k && abs(vnew - vold) > 2Vt) || return vnew
    vold > 0 || return Vt * log(vnew / Vt)
    a = 1 + (vnew - vold) / Vt
    return a > 0 ? vold + Vt * log(a) : vcrit_k
end

# Independent reference solution from direct limited Newton at λ = 1
function direct_limit!(u, uprev, p, cache)
    u .= pnjlim.(u, uprev, vcrit)
    return nothing
end
u_ref = solve(
    NonlinearProblem((res, u, p) -> diode_H!(res, u, p, 1.0), [0.0, 0.0]),
    NewtonRaphson(); postcondition = direct_limit!, abstol = 1.0e-10
).u

@testset "HomotopySweep and KantorovichHomotopy: fresh uprev and λ visibility" begin
    newton = NewtonRaphson()
    for (name, alg) in (
            ("HomotopySweep", HomotopySweep(; inner = newton, tracking_maxiters = nothing)),
            (
                "KantorovichHomotopy",
                KantorovichHomotopy(; inner = newton, tracking_maxiters = nothing),
            ),
        )
        start = Ref((NaN, [NaN, NaN]))
        function H_track!(res, u, p, λ)
            if eltype(u) === Float64 && λ isa Float64 && λ != start[][1]
                start[] = (λ, copy(u))
            end
            return diode_H!(res, u, p, λ)
        end
        calls = NamedTuple[]
        function limit!(u, uprev, p, cache)
            lam = NonlinearSolveBase.get_homotopy_lambda(cache)
            push!(
                calls,
                (; λ_obs = lam, λ_eval = start[][1], start = start[][2], uprev = copy(uprev), n = length(u))
            )
            u .= pnjlim.(u, uprev, vcrit)
            return nothing
        end

        prob = SciMLBase.HomotopyProblem(H_track!, [0.0, 0.0])
        sol = solve(prob, alg; postcondition = limit!, abstol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ u_ref atol = 1.0e-8
        @test sort(unique(c.n for c in calls)) == [2]

        cache_calls = filter(c -> c.λ_obs !== nothing, calls)
        @test !isempty(cache_calls)
        @test first(cache_calls).λ_obs == 0.0
        @test last(cache_calls).λ_obs == 1.0
        @test all(c -> c.λ_obs ≈ c.λ_eval, cache_calls)

        firsts = [
            cache_calls[i] for i in 2:length(cache_calls) if
                cache_calls[i].λ_obs != cache_calls[i - 1].λ_obs
        ]
        @test !isempty(firsts)
        stale = filter(c -> !(c.uprev ≈ c.start), firsts)
        @test isempty(stale)
    end
end

@testset "get_homotopy_lambda lets limiter skip λ == 0 anchor" begin
    anchor_steps = Ref(0)
    limit_skip_zero! = (u, uprev, p, cache) -> begin
        lam = NonlinearSolveBase.get_homotopy_lambda(cache)
        if lam == 0.0
            anchor_steps[] += 1
            return nothing
        end
        u .= pnjlim.(u, uprev, vcrit)
        return nothing
    end
    prob = SciMLBase.HomotopyProblem(diode_H!, [0.0, 0.0])
    sol = solve(
        prob, HomotopySweep(; inner = NewtonRaphson(), tracking_maxiters = nothing);
        postcondition = limit_skip_zero!, abstol = 1.0e-10
    )
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ u_ref atol = 1.0e-8
    # The simplified λ = 0 system is linear: without limiting it takes 1 Newton step.
    @test anchor_steps[] == 1
end

@testset "ArcLengthContinuation and default polyalg: u-only view and λ untouched" begin
    newton = NewtonRaphson()
    prob_iip = SciMLBase.HomotopyProblem(diode_H!, [0.0, 0.0])
    prob_oop = SciMLBase.HomotopyProblem(diode_H_oop, [0.0, 0.0])

    for (name, alg, extra_kw) in (
            (
                "ArcLengthContinuation secant",
                ArcLengthContinuation(;
                    inner = newton, predictor = :secant, tracking_maxiters = nothing
                ),
                (;),
            ),
            (
                "ArcLengthContinuation tangent",
                ArcLengthContinuation(;
                    inner = newton, predictor = :tangent, tracking_maxiters = nothing
                ),
                (;),
            ),
            ("default", nothing, (; maxiters = 100)),
        )
        seen_n = Int[]
        seen_lam = Float64[]
        limit_bcast! = (u, uprev, p, cache) -> begin
            push!(seen_n, length(u))
            lam = NonlinearSolveBase.get_homotopy_lambda(cache)
            lam !== nothing && push!(seen_lam, lam)
            u .= pnjlim.(u, uprev, vcrit)
            return nothing
        end
        sol = solve(prob_iip, alg; postcondition = limit_bcast!, abstol = 1.0e-10, extra_kw...)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ u_ref atol = 1.0e-8
        @test sort(unique(seen_n)) == [2]
        @test !isempty(seen_lam)
        @test first(seen_lam) == 0.0
        @test last(seen_lam) == 1.0
    end

    # OOP ArcLengthContinuation with broadcast limiter
    seen_oop = Int[]
    limit_oop = (u, uprev, p, cache) -> (push!(seen_oop, length(u)); pnjlim.(u, uprev, vcrit))
    sol_oop = solve(
        prob_oop, ArcLengthContinuation(; inner = newton, tracking_maxiters = nothing);
        postcondition = limit_oop, abstol = 1.0e-10
    )
    @test SciMLBase.successful_retcode(sol_oop)
    @test sol_oop.u ≈ u_ref atol = 1.0e-8
    @test sort(unique(seen_oop)) == [2]

    # postcondition carried on prob.kwargs
    limit_kw! = (u, uprev, p, cache) -> (u .= pnjlim.(u, uprev, vcrit); nothing)
    prob_kw = SciMLBase.HomotopyProblem(diode_H!, [0.0, 0.0]; postcondition = limit_kw!)
    sol_kw = solve(
        prob_kw, ArcLengthContinuation(; inner = newton, tracking_maxiters = nothing);
        abstol = 1.0e-10
    )
    @test SciMLBase.successful_retcode(sol_kw)
    @test sol_kw.u ≈ u_ref atol = 1.0e-8
end

@testset "Domain-guarding postcondition works at anchor and through reinit!" begin
    Hlog!(res, u, p, λ) = (res[1] = (1 - λ) * (log(u[1]) - 0.0) + λ * (log(u[1]) - p[1]); nothing)
    clamp_pos! = (u, uprev, p, cache) -> (u .= clamp.(u, 1.0e-8, Inf); nothing)
    prob = SciMLBase.HomotopyProblem(Hlog!, [-1.0], [1.0])

    sol_sweep = solve(prob, HomotopySweep(; inner = NewtonRaphson()); postcondition = clamp_pos!)
    @test SciMLBase.successful_retcode(sol_sweep)
    @test sol_sweep.u[1] ≈ exp(1.0) atol = 1.0e-6

    cache = init(
        prob, HomotopySweep(; inner = NewtonRaphson());
        postcondition = clamp_pos!, abstol = 1.0e-8
    )
    sol1 = solve!(cache)
    @test SciMLBase.successful_retcode(sol1)
    @test sol1.u[1] ≈ exp(1.0) atol = 1.0e-6
    reinit!(cache, [-2.0]; p = [0.5], abstol = 1.0e-9)
    sol2 = solve!(cache)
    @test SciMLBase.successful_retcode(sol2)
    @test sol2.u[1] ≈ exp(0.5) atol = 1.0e-6

    sol_arc = solve(
        prob, ArcLengthContinuation(; inner = NewtonRaphson()); postcondition = clamp_pos!
    )
    @test SciMLBase.successful_retcode(sol_arc)
    @test sol_arc.u[1] ≈ exp(1.0) atol = 1.0e-6
end

@testset "ArcLengthContinuation rounds a fold with postcondition leaving λ untouched" begin
    # S-curve fold: u^3 - u - (λ - 0.5) = 0, starting at λ = 0 on the lower branch.
    Hfold!(res, u, p, λ) = (res[1] = u[1]^3 - u[1] - (λ - 0.5); nothing)
    # Clamp u step magnitude only; if λ were touched or length mismatch occurred, this would fail.
    step_limit! = (u, uprev, p, cache) -> begin
        @assert length(u) == 1
        u[1] = uprev[1] + clamp(u[1] - uprev[1], -0.5, 0.5)
        return nothing
    end
    prob = SciMLBase.HomotopyProblem(Hfold!, [-1.1]; λspan = (0.0, 1.0))
    sol = solve(
        prob, ArcLengthContinuation(; inner = NewtonRaphson(), predictor = :tangent);
        postcondition = step_limit!, abstol = 1.0e-10
    )
    @test SciMLBase.successful_retcode(sol)
    @test abs(sol.u[1]^3 - sol.u[1] - 0.5) < 1.0e-8
end
