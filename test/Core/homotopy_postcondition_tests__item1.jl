using NonlinearSolve
using NonlinearSolveBase
using SciMLBase
using SciMLLogging
using StaticArrays
using Test

# Regression for SciML/NonlinearSolve.jl#1511: `postcondition` limiters in the homotopy
# continuation solvers (`HomotopySweep`, `KantorovichHomotopy`, `ArcLengthContinuation`,
# `HomotopyPolyAlgorithm`).
mutable struct MutableSweepRate
    rate::Float64
end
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

# Independent physical reference: both identical series diodes satisfy the strictly
# monotone scalar current-balance equation `(Vs - 2v) / R = Is * expm1(v / Vt)`.
const v_phys = let lo = 0.0, hi = Vs / 2
    for _ in 1:80
        mid = (lo + hi) / 2
        if (Vs - 2 * mid) / R - Is * expm1(mid / Vt) > 0
            lo = mid
        else
            hi = mid
        end
    end
    (lo + hi) / 2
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
@test u_ref ≈ [v_phys, v_phys] atol = 1.0e-9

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
            # Strong diode limiting exceeds the default 10-iteration tracking cap; pass an
            # explicit `maxiters` override so the default polyalgorithm has sufficient budget.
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
        @test sol.u ≈ [v_phys, v_phys] atol = 1.0e-8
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

    # Initial hook (cache === nothing) must run exactly once per start, with or without kwargs.
    # Use `tracking_maxiters = nothing` so the anchor converges without triggering `_sweep_exempt_solve`.
    init_calls = Ref(0)
    count_clamp! = (u, uprev, p, cache) -> begin
        cache === nothing && (init_calls[] += 1)
        u .= clamp.(u, 1.0e-8, Inf)
        return nothing
    end
    cc = init(
        prob, HomotopySweep(; inner = NewtonRaphson(), tracking_maxiters = nothing);
        postcondition = count_clamp!, abstol = 1.0e-8,
    )
    @test init_calls[] == 1
    @test SciMLBase.successful_retcode(solve!(cc))
    @test init_calls[] == 1

    reinit!(cc, [-2.0])
    @test SciMLBase.successful_retcode(solve!(cc))
    @test init_calls[] == 2

    reinit!(cc, [-3.0]; abstol = 1.0e-9)
    @test init_calls[] == 3
    @test SciMLBase.successful_retcode(solve!(cc))
    @test init_calls[] == 3

    # A bare second solve! without reinit! must still apply the initial hook once.
    @test SciMLBase.successful_retcode(solve!(cc))
    @test init_calls[] == 4

    # Plain mutable record parameter: unchanged start runs initial guard once; mutating
    # its field before `solve!` refreshes the correction against the live field value.
    mut_init = Ref(0)
    mut_guard = (u, v, p, c) -> begin
        if isnothing(c)
            mut_init[] += 1
            return u[1] > 2.9 ? [1.5 * sign(p.rate)] : u
        end
        return u
    end
    H_mut(u, p, λ) = [u[1]^2 - (p.rate^2 + λ)]
    mp = MutableSweepRate(1.0)
    c_mut = init(
        SciMLBase.HomotopyProblem(H_mut, [3.0], mp),
        HomotopySweep(; inner = NewtonRaphson(), tracking_maxiters = nothing, nsteps = 2);
        postcondition = mut_guard, abstol = 1.0e-10,
    )
    @test mut_init[] == 1
    s_mut1 = solve!(c_mut)
    @test SciMLBase.successful_retcode(s_mut1)
    @test s_mut1.u ≈ [sqrt(2.0)] atol = 1.0e-8
    @test mut_init[] == 1

    # Now mutate mp.rate between init and first solve! -> must refresh initial guard.
    mp2 = MutableSweepRate(-1.0)
    mut_init[] = 0
    c_mut2 = init(
        SciMLBase.HomotopyProblem(H_mut, [3.0], mp2),
        HomotopySweep(; inner = NewtonRaphson(), tracking_maxiters = nothing, nsteps = 2);
        postcondition = mut_guard, abstol = 1.0e-10,
    )
    @test mut_init[] == 1
    mp2.rate = 1.0
    s_mut2 = solve!(c_mut2)
    @test SciMLBase.successful_retcode(s_mut2)
    @test s_mut2.u ≈ [sqrt(2.0)] atol = 1.0e-8
    @test mut_init[] == 2

    # Distinguish reused predictor steps (no cache === nothing call) from fresh standalone
    # landing/anchor solves (which do invoke cache === nothing with their starting guess).
    h_lin(u, p, λ) = u .- (p .+ λ)
    prob_lin = SciMLBase.HomotopyProblem(h_lin, [0.0], [1.0])

    reused_inputs = Float64[]
    rec_reused = (u, v, p, c) -> (c === nothing && push!(reused_inputs, u[1]); u)
    sol_reused = solve(
        prob_lin,
        HomotopySweep(;
            inner = NewtonRaphson(), nsteps = 4, adaptive = false,
            tracking_maxiters = nothing, tracking_abstol = nothing,
        );
        postcondition = rec_reused,
    )
    @test SciMLBase.successful_retcode(sol_reused)
    @test sol_reused.u ≈ [2.0] atol = 1.0e-8
    @test reused_inputs == [0.0]

    landing_inputs = Float64[]
    rec_landing = (u, v, p, c) -> (c === nothing && push!(landing_inputs, u[1]); u)
    sol_landing = solve(
        prob_lin,
        HomotopySweep(;
            inner = NewtonRaphson(), nsteps = 4, adaptive = false,
            tracking_maxiters = nothing, tracking_abstol = 1.0e-4,
        );
        postcondition = rec_landing,
    )
    @test SciMLBase.successful_retcode(sol_landing)
    @test sol_landing.u ≈ [2.0] atol = 1.0e-8
    @test any(x -> isapprox(x, 0.0; atol = 1.0e-8), landing_inputs)
    @test any(x -> isapprox(x, 2.0; atol = 1.0e-3), landing_inputs)
    # Reused interior tracking steps (at λ = 0.25, 0.5, 0.75 → u ∈ (1.25, 1.75)) never invoke cache === nothing.
    @test !any(x -> 1.1 < x < 1.9, landing_inputs)

    arc_inputs = Float64[]
    rec_arc = (u, v, p, c) -> (c === nothing && push!(arc_inputs, u[1]); u)
    sol_arc_lin = solve(
        prob_lin, ArcLengthContinuation(; inner = NewtonRaphson(), tracking_maxiters = nothing);
        postcondition = rec_arc,
    )
    @test SciMLBase.successful_retcode(sol_arc_lin)
    @test sol_arc_lin.u ≈ [2.0] atol = 1.0e-8
    @test any(x -> isapprox(x, 0.0; atol = 1.0e-8), arc_inputs)
    @test any(x -> isapprox(x, 2.0; atol = 1.0e-3), arc_inputs)
end

struct AliasGuardPostcondition
    hits::Base.RefValue{Int}
end
function (g::AliasGuardPostcondition)(u, v, p, c)
    isnothing(c) && (g.hits[] += 1)
    return isnothing(c) && u == p ? p : u
end

@testset "Sweep initial postcondition does not alias caller inputs" begin
    h(u, p, λ) = u .- p .* (1 + λ)
    guard_p(u, v, p, c) = u[1] < 0 ? p : u
    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), nsteps = 4, adaptive = false),
            KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 4, strict = false),
        )
        u0, p = [-1.0], [2.0]
        cache = init(SciMLBase.HomotopyProblem(h, u0, p), alg; postcondition = guard_p)
        sol1 = solve!(cache)
        @test SciMLBase.successful_retcode(sol1)
        @test sol1.u ≈ [4.0] atol = 1.0e-8
        @test p == [2.0]
        @test u0 == [-1.0]
        sol2 = solve!(cache)
        @test SciMLBase.successful_retcode(sol2)
        @test sol2.u ≈ [4.0] atol = 1.0e-8
        @test p == [2.0]
    end

    # With alias_u0 = true, alias_p = false, an OOP initial corrector returning `p` must
    # copy into sweep-owned storage before the inner Newton cache aliases it — on init,
    # repeated solves, and callback replacement via reinit!.
    h_alias(u, p, λ) = u .- p .* (2 + λ)
    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), nsteps = 2, adaptive = false),
            KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 2, strict = false),
        )
        g1 = AliasGuardPostcondition(Ref(0))
        g2 = AliasGuardPostcondition(Ref(0))
        p = [2.0]
        c = init(
            SciMLBase.HomotopyProblem(h_alias, [2.0], p), alg;
            postcondition = g1, maxiters = 5,
            alias = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = true, alias_p = false),
        )
        @test g1.hits[] == 1
        s1 = solve!(c)
        @test SciMLBase.successful_retcode(s1)
        @test s1.u ≈ [6.0] atol = 1.0e-8
        @test p == [2.0]
        @test g1.hits[] == 1

        s2 = solve!(c)
        @test SciMLBase.successful_retcode(s2)
        @test s2.u ≈ [6.0] atol = 1.0e-8
        @test p == [2.0]
        @test g1.hits[] == 2

        reinit!(c, [2.0]; p, postcondition = g2)
        @test g2.hits[] == 1
        s3 = solve!(c)
        @test SciMLBase.successful_retcode(s3)
        @test s3.u ≈ [6.0] atol = 1.0e-8
        @test p == [2.0]
        @test g1.hits[] == 2
        @test g2.hits[] == 1
    end

    guard_v(u, v, p, c) = u[1] < 0 ? v : u
    u0, p = [-1.0], [2.0]
    # Use a positive-only problem so returning `v` starts from the negative guess without mutation.
    cache_v = init(
        SciMLBase.HomotopyProblem(h, u0, p),
        HomotopySweep(; inner = NewtonRaphson(), nsteps = 4, adaptive = false);
        postcondition = guard_v,
    )
    sol_v = solve!(cache_v)
    @test SciMLBase.successful_retcode(sol_v)
    @test sol_v.u ≈ [4.0] atol = 1.0e-8
    @test u0 == [-1.0]
    @test p == [2.0]
end

@testset "Explicit postcondition = nothing overrides stored problem limiter" begin
    calls = Ref(0)
    limit = (u, v, p, c) -> (calls[] += 1; isnothing(c) ? u : v .+ clamp.(u .- v, -0.01, 0.01))
    prob_arc = SciMLBase.HomotopyProblem((u, p, λ) -> u .- 2λ, [0.0]; postcondition = limit)
    sol_arc = solve(
        prob_arc, ArcLengthContinuation(; inner = NewtonRaphson(), maxsteps = 10);
        postcondition = nothing,
    )
    @test SciMLBase.successful_retcode(sol_arc)
    @test sol_arc.u ≈ [2.0] atol = 1.0e-8
    @test calls[] == 0

    branch_calls = Ref(0)
    stored_guard = (u, v, p, c) -> begin
        branch_calls[] += 1
        return u[1] < -1.5 ? abs.(u) : u
    end
    rep_calls = Ref(0)
    rep_guard = (u, v, p, c) -> (rep_calls[] += 1; u)
    hbranch(u, p, λ) = u .^ 2 .- (1 + 0.2λ)
    prob_b = SciMLBase.HomotopyProblem(hbranch, [-2.0]; postcondition = stored_guard)
    for alg in (
            HomotopySweep(; inner = NewtonRaphson()),
            KantorovichHomotopy(; inner = NewtonRaphson(), strict = false),
        )
        branch_calls[] = 0
        sol_omit = solve(prob_b, alg)
        @test SciMLBase.successful_retcode(sol_omit)
        @test sol_omit.u[1] > 0
        @test branch_calls[] > 0

        branch_calls[] = 0
        sol_none = solve(prob_b, alg; postcondition = nothing)
        @test SciMLBase.successful_retcode(sol_none)
        @test sol_none.u[1] < 0
        @test branch_calls[] == 0

        branch_calls[] = 0
        rep_calls[] = 0
        sol_rep = solve(prob_b, alg; postcondition = rep_guard)
        @test SciMLBase.successful_retcode(sol_rep)
        @test sol_rep.u[1] < 0
        @test branch_calls[] == 0
        @test rep_calls[] > 0
    end
end

@testset "ArcLengthContinuation supports Vector-typed correctors" begin
    hvec!(r, u, p, λ) = (r[1] = u[1]^2 - (1 + λ); nothing)
    hvec_oop(u, p, λ) = [u[1]^2 - (1 + λ)]
    seen_len = Int[]
    lim_iip!(u::Vector{Float64}, v::Vector{Float64}, p, c) = (
        push!(seen_len, length(u)); u[1] = max(u[1], 1.0e-4); nothing
    )
    sol_iip = solve(
        SciMLBase.HomotopyProblem(hvec!, [0.8]),
        ArcLengthContinuation(; inner = NewtonRaphson());
        postcondition = lim_iip!, abstol = 1.0e-10,
    )
    @test SciMLBase.successful_retcode(sol_iip)
    @test sol_iip.u ≈ [√2] atol = 1.0e-8
    @test sort(unique(seen_len)) == [1]

    seen_oop = Int[]
    lim_oop(u::Vector{Float64}, v::Vector{Float64}, p, c) = (
        push!(seen_oop, length(u)); w = copy(u); w[1] = max(w[1], 1.0e-4); w
    )
    sol_oop = solve(
        SciMLBase.HomotopyProblem(hvec_oop, [0.8]),
        ArcLengthContinuation(; inner = NewtonRaphson());
        postcondition = lim_oop, abstol = 1.0e-10,
    )
    @test SciMLBase.successful_retcode(sol_oop)
    @test sol_oop.u ≈ [√2] atol = 1.0e-8
    @test sort(unique(seen_oop)) == [1]

    seen_spec = Int[]
    lim_spec!(u::Vector{Float64}, v::Vector{Float64}, p, c) = (
        push!(seen_spec, length(u)); u[1] = max(u[1], 1.0e-4); nothing
    )
    sol_spec = solve(
        SciMLBase.HomotopyProblem(hvec!, [0.8]),
        ArcLengthContinuation(; inner = NewtonRaphson());
        postcondition = PostconditionSpecifier(lim_spec!), abstol = 1.0e-10,
    )
    @test SciMLBase.successful_retcode(sol_spec)
    @test sol_spec.u ≈ [√2] atol = 1.0e-8
    @test sort(unique(seen_spec)) == [1]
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

@testset "Unsupported inner solvers reject postcondition before calling corrector" begin
    h_unsup(u, p, λ) = u .- (1 + λ)
    prob_unsup = SciMLBase.HomotopyProblem(h_unsup, [0.5])

    for alg in (
            HomotopySweep(; inner = SimpleNewtonRaphson()),
            KantorovichHomotopy(; inner = SimpleNewtonRaphson()),
            ArcLengthContinuation(; inner = SimpleNewtonRaphson()),
            SimpleNewtonRaphson(),
        )
        calls = Ref(0)
        cb = (u, v, p, c) -> (calls[] += 1; u)
        @test_throws ErrorException solve(prob_unsup, alg; postcondition = cb)
        @test calls[] == 0
    end

    # Supported NewtonRaphson control succeeds and invokes the corrector.
    ok_calls = Ref(0)
    ok_cb = (u, v, p, c) -> (ok_calls[] += 1; u)
    sol_ok = solve(
        prob_unsup, HomotopySweep(; inner = NewtonRaphson()); postcondition = ok_cb
    )
    @test SciMLBase.successful_retcode(sol_ok)
    @test sol_ok.u ≈ [2.0] atol = 1.0e-8
    @test ok_calls[] > 0

    # Verbosity normalization: true and Standard preset throw before callbacks;
    # false and silent presets suppress the diagnostic and solve cleanly.
    for v in (true, SciMLLogging.Standard())
        calls = Ref(0)
        cb = (u, v_, p, c) -> (calls[] += 1; u)
        @test_throws ErrorException solve(
            prob_unsup, HomotopySweep(; inner = SimpleNewtonRaphson());
            postcondition = cb, verbose = v,
        )
        @test calls[] == 0
    end
    for v in (
            false, SciMLLogging.None(),
            NonlinearVerbosity(unsupported_postcondition = SciMLLogging.Silent()),
        )
        cb = (u, v_, p, c) -> u
        sol_silent = solve(
            prob_unsup, HomotopySweep(; inner = SimpleNewtonRaphson());
            postcondition = cb, verbose = v,
        )
        @test SciMLBase.successful_retcode(sol_silent)
        @test sol_silent.u ≈ [2.0] atol = 1.0e-8
    end

    # Unrecognized keywords must be rejected before invoking the initial corrector.
    for alg in (
            NewtonRaphson(),
            HomotopySweep(; inner = NewtonRaphson()),
            ArcLengthContinuation(; inner = NewtonRaphson()),
        )
        calls = Ref(0)
        cb = (u, v_, p, c) -> (calls[] += 1; u)
        @test_throws SciMLBase.CommonKwargError solve(
            prob_unsup, alg; postcondition = cb, misspelled_tol = 1.0e-9,
        )
        @test calls[] == 0

        sol_kw = solve(
            prob_unsup, alg;
            postcondition = cb, misspelled_tol = 1.0e-9,
            kwargshandle = SciMLBase.KeywordArgSilent,
        )
        @test SciMLBase.successful_retcode(sol_kw)
        @test sol_kw.u ≈ [2.0] atol = 1.0e-8
    end
end

@testset "ArcLengthContinuation solve-time overrides and integer u0 with postcondition" begin
    # Solve-time `p` override: anchor, augmented corrector, and landing must all see effective p.
    f_arc_ov(u, p, λ) = [u[1]^2 - (p^2 + λ)]
    seen_p = Float64[]
    function arc_ov_guard(u, v, p, c)
        push!(seen_p, p)
        w = copy(u)
        isnothing(c) && abs(u[1]) > 2.9 && (w[1] = sign(p) * 1.5)
        return w
    end
    prob_arc_ov = SciMLBase.HomotopyProblem(f_arc_ov, [3.0], -1.0)
    sol_arc_ov = solve(
        prob_arc_ov, ArcLengthContinuation(; inner = NewtonRaphson());
        p = 1.0, postcondition = arc_ov_guard, abstol = 1.0e-10,
    )
    @test SciMLBase.successful_retcode(sol_arc_ov)
    @test sol_arc_ov.u ≈ [sqrt(2.0)] atol = 1.0e-8
    @test !isempty(seen_p) && all(==(1.0), seen_p)
    @test sol_arc_ov.prob.p == 1.0
    @test f_arc_ov(sol_arc_ov.u, sol_arc_ov.prob.p, 1.0) ≈ sol_arc_ov.resid atol = 1.0e-10

    # Domain-guarded log with solve-time `p` override: stored p = 0.0, override p = 3.0.
    f_arc_log(u, p, λ) = [log(u[1] - p) - λ]
    arc_log_guard(u, v, p, c) = [max(u[1], p + 0.5)]
    sol_arc_log = solve(
        SciMLBase.HomotopyProblem(f_arc_log, [1.0], 0.0),
        ArcLengthContinuation(; inner = NewtonRaphson());
        p = 3.0, postcondition = arc_log_guard, abstol = 1.0e-10,
    )
    @test SciMLBase.successful_retcode(sol_arc_log)
    @test sol_arc_log.u ≈ [3.0 + exp(1.0)] atol = 1.0e-8

    # Integer initial guess `[-1]` must be concretized to floating point before guards run
    # across ArcLengthContinuation, HomotopySweep, and KantorovichHomotopy.
    f_int_iip!(r, u, p, λ) = (r[1] = log(u[1]) - λ; nothing)
    f_int_oop(u, p, λ) = [log(u[1]) - λ]
    for alg in (
            ArcLengthContinuation(; inner = NewtonRaphson()),
            HomotopySweep(; inner = NewtonRaphson()),
            KantorovichHomotopy(; inner = NewtonRaphson(), strict = false),
        )
        u0_int_iip = [-1]
        seen_T_iip = DataType[]
        guard_int_iip! = (u, v, p, c) -> begin
            push!(seen_T_iip, eltype(u))
            u[1] = max(u[1], 0.5)
            return nothing
        end
        sol_int_iip = solve(
            SciMLBase.HomotopyProblem(f_int_iip!, u0_int_iip), alg;
            postcondition = guard_int_iip!, abstol = 1.0e-10,
        )
        @test SciMLBase.successful_retcode(sol_int_iip)
        @test sol_int_iip.u ≈ [exp(1.0)] atol = 1.0e-8
        @test !isempty(seen_T_iip) && all(T -> T <: AbstractFloat, seen_T_iip)
        @test u0_int_iip == [-1]

        u0_int_oop = [-1]
        seen_T_oop = DataType[]
        guard_int_oop = (u, v, p, c) -> begin
            push!(seen_T_oop, eltype(u))
            return [max(u[1], 0.5)]
        end
        sol_int_oop = solve(
            SciMLBase.HomotopyProblem(f_int_oop, u0_int_oop), alg;
            postcondition = guard_int_oop, abstol = 1.0e-10,
        )
        @test SciMLBase.successful_retcode(sol_int_oop)
        @test sol_int_oop.u ≈ [exp(1.0)] atol = 1.0e-8
        @test !isempty(seen_T_oop) && all(T -> T <: AbstractFloat, seen_T_oop)
        @test u0_int_oop == [-1]
    end

    # Static integer start `SA[-1]` must preserve Float64 state on initial solve, repeat
    # solve, and keyword `reinit!` for both cached sweep drivers.
    f_int_sa(u, p, λ) = log.(u) .- λ
    guard_sa(u::SVector{1, Float64}, v::SVector{1, Float64}, p, c) = SA[max(u[1], 0.5)]
    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), nsteps = 2),
            KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 2, strict = false),
        )
        c_sa = init(
            SciMLBase.HomotopyProblem(f_int_sa, SA[-1]), alg;
            postcondition = guard_sa, abstol = 1.0e-10,
        )
        @test solve!(c_sa).u ≈ SA[exp(1.0)] atol = 1.0e-8
        @test solve!(c_sa).u ≈ SA[exp(1.0)] atol = 1.0e-8
        reinit!(c_sa, SA[-1]; abstol = 1.0e-9)
        @test solve!(c_sa).u ≈ SA[exp(1.0)] atol = 1.0e-8
    end
end

# Untyped wrappers, functors, and `PostconditionSpecifier`s delegating to `Vector`-typed
# helpers must receive length-`n` `Vector` buffers rather than `SubArray` views inside
# `ArcLengthContinuation`, leaving λ untouched.
_arclength_vec_helper(u::Vector{Float64}) = [max(u[1], 0.25)]
_arclength_vec_helper_iip!(u::Vector{Float64}) = (u[1] = max(u[1], 0.25); nothing)

struct ArcLengthVecHelperFunctor
    calls::Base.RefValue{Int}
    lengths::Vector{Int}
    lambdas::Vector{Float64}
end
function (f::ArcLengthVecHelperFunctor)(u, u_prev, p, cache)
    f.calls[] += 1
    push!(f.lengths, length(u))
    if cache !== nothing
        lam = NonlinearSolveBase.get_homotopy_lambda(cache)
        lam === nothing || push!(f.lambdas, lam)
    end
    return _arclength_vec_helper(u)
end

@testset "ArcLengthContinuation Vector-typed postcondition delegates" begin
    alg = ArcLengthContinuation(; inner = NewtonRaphson())
    f_oop(u, p, λ) = [log(u[1]) - λ]
    f_iip!(r, u, p, λ) = (r[1] = log(u[1]) - λ; nothing)
    prob_oop = SciMLBase.HomotopyProblem(f_oop, [0.5])
    prob_iip = SciMLBase.HomotopyProblem(f_iip!, [0.5])

    calls_oop = Ref(0)
    lens_oop = Int[]
    wrap_oop = (u, u_prev, p, cache) -> begin
        calls_oop[] += 1
        push!(lens_oop, length(u))
        return _arclength_vec_helper(u)
    end
    sol_oop = solve(prob_oop, alg; postcondition = wrap_oop, abstol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol_oop)
    @test sol_oop.u ≈ [exp(1.0)] atol = 1.0e-8
    @test calls_oop[] > 0 && all(==(1), lens_oop)

    calls_func = Ref(0)
    lens_func = Int[]
    lams_func = Float64[]
    sol_func = solve(
        prob_oop, alg;
        postcondition = ArcLengthVecHelperFunctor(calls_func, lens_func, lams_func),
        abstol = 1.0e-10,
    )
    @test SciMLBase.successful_retcode(sol_func)
    @test sol_func.u ≈ [exp(1.0)] atol = 1.0e-8
    @test calls_func[] > 0 && all(==(1), lens_func)
    @test !isempty(lams_func) && all(isfinite, lams_func)

    calls_spec = Ref(0)
    lens_spec = Int[]
    spec = PostconditionSpecifier(
        (u, u_prev, p, cache) -> begin
            calls_spec[] += 1
            push!(lens_spec, length(u))
            return _arclength_vec_helper(u)
        end
    )
    sol_spec = solve(prob_oop, alg; postcondition = spec, abstol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol_spec)
    @test sol_spec.u ≈ [exp(1.0)] atol = 1.0e-8
    @test calls_spec[] > 0 && all(==(1), lens_spec)

    calls_iip = Ref(0)
    lens_iip = Int[]
    wrap_iip! = (u, u_prev, p, cache) -> begin
        calls_iip[] += 1
        push!(lens_iip, length(u))
        _arclength_vec_helper_iip!(u)
        return nothing
    end
    sol_iip = solve(prob_iip, alg; postcondition = wrap_iip!, abstol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol_iip)
    @test sol_iip.u ≈ [exp(1.0)] atol = 1.0e-8
    @test calls_iip[] > 0 && all(==(1), lens_iip)

    # Confirm λ at index n + 1 is left untouched by the OOP wrapper on AugmentedPostcondition.
    ap_oop = NonlinearSolveBase.AugmentedPostcondition{false}(wrap_oop, 1, Float64)
    x = [0.1, 0.75]
    x_new = ap_oop(x, [0.1, 0.5], SciMLBase.NullParameters(), nothing)
    @test x_new == [0.25, 0.75]
    @test x == [0.1, 0.75]

    ap_iip = NonlinearSolveBase.AugmentedPostcondition{true}(wrap_iip!, 1, Float64)
    x_iip = [0.1, 0.75]
    ap_iip(x_iip, [0.1, 0.5], SciMLBase.NullParameters(), nothing)
    @test x_iip == [0.25, 0.75]
end
