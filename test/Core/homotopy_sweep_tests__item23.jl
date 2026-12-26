using NonlinearSolve
using NonlinearSolveBase
using CommonSolve
using SciMLBase
import SymbolicIndexingInterface as SII
using Test

function Hcache!(du, u, p, λ)
    du[1] = (1 - λ) * (u[1] - p[1]) + λ * (u[1]^2 - p[1])
    return nothing
end

prob = HomotopyProblem(Hcache!, [4.0], [4.0])
algs = (
    HomotopySweep(; inner = NewtonRaphson(), adaptive = false, nsteps = 10),
    KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 10, strict = false),
    HomotopySweep(; adaptive = false, nsteps = 10),
)

for alg in algs
    cache = init(prob, alg; abstol = 0.0)
    @test reinit!(cache, prob.u0; prob.p, abstol = 1.0e-10) === cache
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u[1] ≈ 2.0 atol = 1.0e-10

    u0 = [9.0]
    p = [9.0]
    @test reinit!(cache, u0; p, abstol = 1.0e-10) === cache
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u[1] ≈ 3.0 atol = 1.0e-10
    @test sol.prob.u0 === u0
    @test sol.prob.p === p
end

mutable struct CountingPostcondition
    init_calls::Int
    step_calls::Int
end
function (cp::CountingPostcondition)(u, uprev, p, cache)
    if cache === nothing
        cp.init_calls += 1
    else
        cp.step_calls += 1
    end
    return nothing
end

for inner in (NewtonRaphson(), nothing)
    p1 = CountingPostcondition(0, 0)
    p2 = CountingPostcondition(0, 0)
    alg = HomotopySweep(; inner, adaptive = false, nsteps = 4)
    cache = init(prob, alg; postcondition = p1)
    @test SciMLBase.successful_retcode(solve!(cache))
    @test p1.init_calls == 1
    @test p1.step_calls > 0

    p1.init_calls = 0
    p1.step_calls = 0
    reinit!(cache, [9.0]; p = [9.0], postcondition = p2)
    @test SciMLBase.successful_retcode(solve!(cache))
    @test p1.init_calls == 0
    @test p1.step_calls == 0
    @test p2.init_calls == 1
    @test p2.step_calls > 0
end

# Mutating aliased `p` after `init` or keyword `reinit!` must refresh the anchor's residual
# and Jacobian from live `p` rather than solving against stale cached state.
let
    f_branch(u, p, λ) = (1 - λ) .* (u .- p) .+ λ .* (u .^ 2 .- 4)
    alg_branch = HomotopySweep(;
        inner = NewtonRaphson(), nsteps = 1, adaptive = false, max_step_factor = 1.0
    )
    alias_p_only = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = false, alias_p = true)

    # After keyword reinit! (with abstol update)
    p = [-1.0]
    c_kw = init(
        HomotopyProblem(f_branch, [-1.0], p), alg_branch;
        abstol = 1.0e-10, alias = alias_p_only,
    )
    reinit!(c_kw, [-1.0]; p, abstol = 1.0e-9)
    p[1] = 1.0
    s_kw = solve!(c_kw)
    @test SciMLBase.successful_retcode(s_kw)
    @test s_kw.u ≈ [2.0] atol = 1.0e-8

    # After bare reinit! (without abstol update)
    p2 = [-1.0]
    c_bare = init(
        HomotopyProblem(f_branch, [-1.0], p2), alg_branch;
        abstol = 1.0e-10, alias = alias_p_only,
    )
    reinit!(c_bare, [-1.0]; p = p2)
    p2[1] = 1.0
    s_bare = solve!(c_bare)
    @test SciMLBase.successful_retcode(s_bare)
    @test s_bare.u ≈ [2.0] atol = 1.0e-8

    # Directly after init (no reinit!)
    p3 = [-1.0]
    c_init = init(
        HomotopyProblem(f_branch, [-1.0], p3), alg_branch;
        abstol = 1.0e-10, alias = alias_p_only,
    )
    p3[1] = 1.0
    s_init = solve!(c_init)
    @test SciMLBase.successful_retcode(s_init)
    @test s_init.u ≈ [2.0] atol = 1.0e-8

    # Zero-span (0, 0) control: residual must reflect live p, not stale anchor state.
    pz = [1.0]
    hz(u, p, λ) = u .- p .- λ
    cz = init(
        HomotopyProblem(hz, [1.0], pz; λspan = (0.0, 0.0)), alg_branch;
        abstol = 1.0e-10, alias = alias_p_only,
    )
    reinit!(cz, [1.0]; p = pz, abstol = 1.0e-9)
    pz[1] = 3.0
    sz = solve!(cz)
    @test SciMLBase.successful_retcode(sz)
    @test sz.u ≈ [3.0] atol = 1.0e-9
    @test maximum(abs, sz.resid) < 1.0e-9
end

# Mutating aliased `u0` (or `(u0, p)`) after `init` or keyword `reinit!` must follow the
# live anchor on the FIRST `solve!`, both without and with a postcondition.
let
    f_sq(u, p, λ) = u .^ 2 .- (1 + λ)
    alias_u0 = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = true)
    alias_both = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = true, alias_p = true)

    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), nsteps = 2),
            KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 2, strict = false),
        )
        # After init
        x1 = [-1.0]
        c1 = init(
            HomotopyProblem(f_sq, x1), alg; alias = alias_u0, abstol = 1.0e-10
        )
        x1[1] = 1.0
        u_first = copy(solve!(c1).u)
        u_second = copy(solve!(c1).u)
        @test u_first ≈ [sqrt(2.0)] atol = 1.0e-8
        @test u_second ≈ [sqrt(2.0)] atol = 1.0e-8

        # After keyword reinit!
        x2 = [-1.0]
        c2 = init(
            HomotopyProblem(f_sq, x2), alg; alias = alias_u0, abstol = 1.0e-10
        )
        reinit!(c2, x2; abstol = 1.0e-9)
        x2[1] = 1.0
        u_kw1 = copy(solve!(c2).u)
        u_kw2 = copy(solve!(c2).u)
        @test u_kw1 ≈ [sqrt(2.0)] atol = 1.0e-8
        @test u_kw2 ≈ [sqrt(2.0)] atol = 1.0e-8

        # Log residual with aliased `(u0, p)` mutated together, with identity corrector
        h_log(u, p, λ) = [log(u[1] - p[1]) - λ]
        id_post = (u, v, p, c) -> u
        u_log = [1.0]
        p_log = [0.0]
        c_log = init(
            HomotopyProblem(h_log, u_log, p_log), alg;
            alias = alias_both, postcondition = id_post, abstol = 1.0e-10,
        )
        u_log[1] = 4.0
        p_log[1] = 3.0
        s_log = solve!(c_log)
        @test SciMLBase.successful_retcode(s_log)
        @test s_log.u ≈ [3.0 + exp(1.0)] atol = 1.0e-8
    end
end

mutable struct GuardedCountingPost
    init_calls::Int
    step_calls::Int
    reject_negative::Bool
end
function (gp::GuardedCountingPost)(u, uprev, p, cache)
    if cache === nothing
        gp.reject_negative && p[1] < 0 && error("negative parameter rejected")
        gp.init_calls += 1
    else
        gp.step_calls += 1
    end
    return nothing
end

# Rejected callback replacement: if a new postcondition throws during `reinit!`, the cache
# must keep the old active corrector metadata so a subsequent retry installs the new one
# on both initial calls and step updates.
let
    pA = GuardedCountingPost(0, 0, false)
    pB = GuardedCountingPost(0, 0, true)
    alg = HomotopySweep(; inner = NewtonRaphson(), adaptive = false, nsteps = 4)
    cache = init(prob, alg; postcondition = pA)
    @test SciMLBase.successful_retcode(solve!(cache))
    @test pA.init_calls == 1 && pA.step_calls > 0

    pA.init_calls = 0
    pA.step_calls = 0
    @test_throws ErrorException reinit!(cache, [4.0]; p = [-1.0], postcondition = pB)

    reinit!(cache, [9.0]; p = [9.0], postcondition = pB)
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u[1] ≈ 3.0 atol = 1.0e-8
    @test pA.init_calls == 0
    @test pA.step_calls == 0
    @test pB.init_calls == 1
    @test pB.step_calls > 0
end

# Parameter-only invalidation of a corrected sweep anchor: mutating only aliased `p`
# while keeping `u0` fixed must re-run the initial guard against live `p`.
let
    f_pguard(u, p, λ) = [u[1]^2 - (p[1]^2 + λ)]
    p_guard(u, v, p, c) = isnothing(c) && u[1] > 2.9 ? [1.5 * sign(p[1])] : u
    alias_p = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = false, alias_p = true)
    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), nsteps = 2),
            KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 2, strict = false),
        )
        # After init
        p1 = [-1.0]
        c1 = init(
            HomotopyProblem(f_pguard, [3.0], p1), alg;
            alias = alias_p, postcondition = p_guard, abstol = 1.0e-10,
        )
        p1[1] = 1.0
        @test copy(solve!(c1).u) ≈ [sqrt(2.0)] atol = 1.0e-8
        @test copy(solve!(c1).u) ≈ [sqrt(2.0)] atol = 1.0e-8

        # After keyword reinit!
        p2 = [-1.0]
        c2 = init(
            HomotopyProblem(f_pguard, [3.0], p2), alg;
            alias = alias_p, postcondition = p_guard, abstol = 1.0e-10,
        )
        reinit!(c2, [3.0]; p = p2, abstol = 1.0e-9)
        p2[1] = 1.0
        @test copy(solve!(c2).u) ≈ [sqrt(2.0)] atol = 1.0e-8
        @test copy(solve!(c2).u) ≈ [sqrt(2.0)] atol = 1.0e-8
    end
end

# Failed restart with the active guard must invalidate the prepared anchor so subsequent
# solves recover from the retained problem rather than reading overwritten guess state.
let
    f_rec!(r, u, p, λ) = (r[1] = u[1]^2 - (p + λ); nothing)
    guard_rec! = (u, v, p, c) -> begin
        p < 0 && error("negative p rejected")
        return nothing
    end
    c_rec = init(
        HomotopyProblem(f_rec!, [1.0], 1.0),
        HomotopySweep(; inner = NewtonRaphson(), nsteps = 2);
        postcondition = guard_rec!, abstol = 1.0e-10,
    )
    @test_throws ErrorException reinit!(c_rec, [-1.0]; p = -1.0, abstol = 1.0e-9)
    @test copy(solve!(c_rec).u) ≈ [sqrt(2.0)] atol = 1.0e-8
    @test copy(solve!(c_rec).u) ≈ [sqrt(2.0)] atol = 1.0e-8

    # Aliased warm-start (`solve!(c).u` passed back into `reinit!`): a later rejected
    # `reinit!` must not overwrite `cache.u === cache.prob.u0` or switch branches on
    # recovery for either sweep driver (tested both with aliased seed and `copy(seed)`).
    h_alias!(r, u, p, λ) = (r[1] = u[1]^2 - 1 - λ * sqrt(p); nothing)
    noop_guard! = (u, v, p, c) -> nothing
    for alg in (
                HomotopySweep(; inner = NewtonRaphson(), adaptive = false, nsteps = 2),
                KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 2, strict = false),
            ),
            copy_seed in (false, true)
        c_al = init(
            HomotopyProblem(h_alias!, [1.0], 0.0), alg;
            postcondition = noop_guard!, abstol = 1.0e-10,
        )
        seed = solve!(c_al).u
        reinit!(c_al, copy_seed ? copy(seed) : seed; p = 4.0)
        @test_throws DomainError reinit!(c_al, [-1.0]; p = -1.0, abstol = 1.0e-10)
        @test c_al.prob.u0 == [1.0]
        for _ in 1:2
            s_al = solve!(c_al)
            @test SciMLBase.successful_retcode(s_al)
            @test s_al.u ≈ [sqrt(3.0)] atol = 1.0e-8
        end
    end
end

struct SweepRates
    rate::Float64
end

# Same-type structured parameter replacements (`struct`, `Dict`, `Vector{struct}`) together
# with tolerance updates must work cleanly for both sweep drivers.
let
    id_post = (u, v, p, c) -> u
    alias_p = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = false, alias_p = true)
    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), nsteps = 2),
            KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 2, strict = false),
        )
        # Immutable struct
        H_rec(u, p, λ) = [u[1]^2 - p.rate - λ]
        u_a = [1.5]
        u_b = [2.5]
        c_rec = init(
            HomotopyProblem(H_rec, u_a, SweepRates(3.0)), alg;
            postcondition = id_post, abstol = 1.0e-10,
        )
        @test copy(solve!(c_rec).u) ≈ [2.0] atol = 1.0e-8
        reinit!(c_rec, u_b; p = SweepRates(8.0), abstol = 1.0e-9)
        s_rec = solve!(c_rec)
        s_rec_fresh = solve(
            HomotopyProblem(H_rec, copy(u_b), SweepRates(8.0)), alg;
            postcondition = id_post, abstol = 1.0e-9,
        )
        @test SciMLBase.successful_retcode(s_rec)
        @test s_rec.u ≈ [3.0] atol = 1.0e-8
        @test s_rec.u ≈ s_rec_fresh.u atol = 1.0e-8
        @test u_a == [1.5] && u_b == [2.5]

        # Dict parameter: unchanged dict calls initial guard once per start; live dict
        # mutation before first solve still invalidates and refreshes the branch.
        H_dict(u, p, λ) = [u[1]^2 - p[:rate] - λ]
        dict_init_calls = Ref(0)
        dict_post = (u, v, p, c) -> begin
            isnothing(c) && (dict_init_calls[] += 1)
            return u
        end
        p_d1 = Dict(:rate => 3.0)
        p_d2 = Dict(:rate => 8.0)
        c_dict = init(
            HomotopyProblem(H_dict, copy(u_a), p_d1), alg;
            postcondition = dict_post, abstol = 1.0e-10,
        )
        @test dict_init_calls[] == 1
        @test copy(solve!(c_dict).u) ≈ [2.0] atol = 1.0e-8
        @test dict_init_calls[] == 1
        reinit!(c_dict, copy(u_b); p = p_d2, abstol = 1.0e-9)
        @test dict_init_calls[] == 2
        s_dict = solve!(c_dict)
        @test SciMLBase.successful_retcode(s_dict)
        @test s_dict.u ≈ [3.0] atol = 1.0e-8
        @test dict_init_calls[] == 2
        @test p_d1[:rate] == 3.0 && p_d2[:rate] == 8.0

        # Flat dictionary snapshot threshold: 128 -> 129 -> 128 entries
        d_thresh = Dict{Symbol, Float64}(
            Symbol(:k, i) => Float64(i) for i in 1:127
        )
        d_thresh[:rate] = 3.0
        thresh_calls = Ref(0)
        thresh_post = (u, v, p, c) -> begin
            isnothing(c) && (thresh_calls[] += 1)
            return u
        end
        c_th = init(
            HomotopyProblem(H_dict, copy(u_a), d_thresh), alg;
            postcondition = thresh_post, abstol = 1.0e-10,
        )
        @test thresh_calls[] == 1
        @test copy(solve!(c_th).u) ≈ [2.0] atol = 1.0e-8
        @test thresh_calls[] == 1

        d_129 = copy(d_thresh)
        d_129[:extra] = 1.0
        d_129[:rate] = 8.0
        reinit!(c_th, copy(u_b); p = d_129, abstol = 1.0e-9)
        @test thresh_calls[] == 2
        s_129 = solve!(c_th)
        @test thresh_calls[] == 3  # +1 replay on 129-entry dict
        s_129_fresh = solve(
            HomotopyProblem(H_dict, copy(u_b), d_129), alg;
            postcondition = id_post, abstol = 1.0e-9,
        )
        @test s_129.u ≈ [3.0] atol = 1.0e-8
        @test s_129.u ≈ s_129_fresh.u atol = 1.0e-8

        d_128_b = copy(d_thresh)
        d_128_b[:rate] = 15.0
        reinit!(c_th, copy(u_b); p = d_128_b, abstol = 1.0e-9)
        @test thresh_calls[] == 4
        @test copy(solve!(c_th).u) ≈ [4.0] atol = 1.0e-8
        @test thresh_calls[] == 4

        H_dict_live(u, p, λ) = [u[1]^2 - (p[:rate]^2 + λ)]
        dict_live_guard = (u, v, p, c) ->
        isnothing(c) && u[1] > 2.9 ? [1.5 * sign(p[:rate])] : u
        p_live = Dict(:rate => -1.0)
        c_dlive = init(
            HomotopyProblem(H_dict_live, [3.0], p_live), alg;
            alias = alias_p, postcondition = dict_live_guard, abstol = 1.0e-10,
        )
        p_live[:rate] = 1.0
        @test copy(solve!(c_dlive).u) ≈ [sqrt(2.0)] atol = 1.0e-8

        # Vector of structs
        H_vrec(u, p, λ) = [u[1]^2 - p[1].rate - λ]
        p_v1 = [SweepRates(3.0)]
        p_v2 = [SweepRates(8.0)]
        c_vrec = init(
            HomotopyProblem(H_vrec, copy(u_a), p_v1), alg;
            postcondition = id_post, abstol = 1.0e-10,
        )
        @test copy(solve!(c_vrec).u) ≈ [2.0] atol = 1.0e-8
        reinit!(c_vrec, copy(u_b); p = p_v2, abstol = 1.0e-9)
        s_vrec = solve!(c_vrec)
        @test SciMLBase.successful_retcode(s_vrec)
        @test s_vrec.u ≈ [3.0] atol = 1.0e-8
        @test p_v1 == [SweepRates(3.0)] && p_v2 == [SweepRates(8.0)]
    end
end

# Widened state from an initial OOP corrector (Float32 start -> Float64 corrected guess)
# must keep independent `u` and `u_prev` secant history across fresh solves, repeated
# cache solves, and keyword restarts on both secant sweep drivers.
let
    first_target_u = Ref(NaN)
    function h_wide(u, p, λ)
        if λ == 1 && isnan(first_target_u[])
            first_target_u[] = Float64(u[1])
        end
        d = u[1] - (1.0f0 + 4.0f0 * λ)
        return [d * (1.0f0 + λ^3 * d / 2.0f0)]
    end
    guard_wide(u, v, p, c) = isnothing(c) ? max.(u, 0.0) : u
    u0_f32 = Float32[1]
    prob_wide = HomotopyProblem(h_wide, u0_f32; λspan = (0.0f0, 1.0f0))
    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), adaptive = false, nsteps = 2),
            KantorovichHomotopy(;
                inner = NewtonRaphson(), nsteps = 2, strict = false, predictor = :secant
            ),
        )
        first_target_u[] = NaN
        s_fresh = solve(prob_wide, alg; postcondition = guard_wide, abstol = 1.0e-10)
        @test SciMLBase.successful_retcode(s_fresh)
        @test first_target_u[] ≈ 5.0 atol = 1.0e-6
        @test s_fresh.u ≈ [5.0] atol = 1.0e-6
        @test u0_f32 == Float32[1]

        c_wide = init(prob_wide, alg; postcondition = guard_wide, abstol = 1.0e-10)
        for _ in 1:2
            first_target_u[] = NaN
            s_rep = solve!(c_wide)
            @test SciMLBase.successful_retcode(s_rep)
            @test first_target_u[] ≈ 5.0 atol = 1.0e-6
            @test s_rep.u ≈ [5.0] atol = 1.0e-6
        end
        reinit!(c_wide, u0_f32; abstol = 1.0e-9)
        first_target_u[] = NaN
        s_re = solve!(c_wide)
        @test SciMLBase.successful_retcode(s_re)
        @test first_target_u[] ≈ 5.0 atol = 1.0e-6
        @test s_re.u ≈ [5.0] atol = 1.0e-6
        @test u0_f32 == Float32[1]

        # Nonrepresentable root detects Float32 truncation in accepted-state storage
        h_sqrt(u, p, λ) = [u[1]^2 - (1.0f0 + λ)]
        u0_sqrt = Float32[1]
        c_sqrt = init(
            HomotopyProblem(h_sqrt, u0_sqrt; λspan = (0.0f0, 1.0f0)), alg;
            postcondition = guard_wide, abstol = 1.0e-10,
        )
        @test c_sqrt.u !== c_sqrt.u_prev
        for _ in 1:2
            s_sq = solve!(c_sqrt)
            @test SciMLBase.successful_retcode(s_sq)
            @test eltype(s_sq.u) === Float64
            @test c_sqrt.u !== c_sqrt.u_prev
            @test abs(only(s_sq.u)^2 - 2.0) <= 1.0e-10
        end
        reinit!(c_sqrt, u0_sqrt; abstol = 1.0e-10)
        s_sq_re = solve!(c_sqrt)
        @test SciMLBase.successful_retcode(s_sq_re)
        @test eltype(s_sq_re.u) === Float64
        @test c_sqrt.u !== c_sqrt.u_prev
        @test abs(only(s_sq_re.u)^2 - 2.0) <= 1.0e-10
        @test u0_sqrt == Float32[1]
    end
end

# Shared nested parameter dictionaries must not expand exponentially during anchor
# snapshotting on `init` or keyword `reinit!`, and mutating a shared leaf before `solve!`
# must still refresh the guarded branch.
let
    f_dag(u, p, λ) = [u[1]^2 - p[:leaf][:rate]^2 - λ]
    guard_dag(u, v, p, c) =
        isnothing(c) && u[1] > 2.9 ? [1.5 * sign(p[:leaf][:rate])] : u
    function make_dag(n, rate)
        leaf = Dict{Symbol, Any}(:rate => rate, :coeffs => ones(8192))
        d = Dict{Symbol, Any}(:rate => rate, :leaf => leaf)
        for _ in 1:n
            d = Dict{Symbol, Any}(:rate => rate, :leaf => leaf, :left => d, :right => d)
        end
        return d, leaf
    end
    alg_dag = HomotopySweep(; inner = NewtonRaphson(), nsteps = 2)
    alias_p = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = false, alias_p = true)

    # Warm up and verify bounded snapshot size & allocations at depth 10 on init and reinit!
    p2, _ = make_dag(2, 1.0)
    c_warm = init(
        HomotopyProblem(f_dag, [3.0], p2), alg_dag;
        alias = alias_p, postcondition = guard_dag, abstol = 1.0e-10,
    )
    solve!(c_warm)
    reinit!(c_warm, [3.0]; p = p2, abstol = 1.0e-9)
    solve!(c_warm)

    p10, leaf10 = make_dag(10, -1.0)
    t_init = @timed init(
        HomotopyProblem(f_dag, [3.0], p10), alg_dag;
        alias = alias_p, postcondition = guard_dag, abstol = 1.0e-10,
    )
    c10 = t_init.value
    @test t_init.bytes < 5_000_000
    @test Base.summarysize(c10.anchor_p) < 1024
    # Mutating the shared leaf before first solve must invalidate and match a fresh solve
    leaf10[:rate] = 1.0
    s10 = solve!(c10)
    s10_fresh = solve(
        HomotopyProblem(f_dag, [3.0], p10), alg_dag;
        postcondition = guard_dag, abstol = 1.0e-10,
    )
    @test SciMLBase.successful_retcode(s10)
    @test s10.u ≈ [sqrt(2.0)] atol = 1.0e-8
    @test s10.u ≈ s10_fresh.u atol = 1.0e-8

    p10_b, leaf10_b = make_dag(10, -1.0)
    b_reinit = @allocated reinit!(c10, [3.0]; p = p10_b, abstol = 1.0e-9)
    @test b_reinit < 5_000_000
    leaf10_b[:rate] = 1.0
    s10_b = solve!(c10)
    @test SciMLBase.successful_retcode(s10_b)
    @test s10_b.u ≈ [sqrt(2.0)] atol = 1.0e-8
end

# Replaying an initial corrector that widens Float32 -> Float64 must keep calling the
# initial guard with the original Float32 concrete input precision across opaque-dict
# replays, repeated solves, bare/keyword restarts, and strictly Float32-typed guards.
let
    h_rep_dict(u, p, λ) = [(u[1] + 2.0e-4)^2 - p[:load][1] - λ]
    h_rep_scal(u, p, λ) = [(u[1] + 2.0e-4)^2 - p - λ]
    seen_init_T = DataType[]
    function guard_rep(u, v, p, c)
        isnothing(c) || return u
        push!(seen_init_T, eltype(u))
        abs(u[1]) < 0.01 || return Float64.(u)
        return [u[1] < -sqrt(eps(eltype(u))) ? -1.0 : 1.0]
    end
    strict_f32_guard(u::Vector{Float32}, v::Vector{Float32}, p, ::Nothing) = max.(u, 0.0)
    strict_f32_guard(u, v, p, c) = u

    expected_root = sqrt(2.0) - 2.0e-4
    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), adaptive = false, nsteps = 2),
            KantorovichHomotopy(;
                inner = NewtonRaphson(), strict = false, nsteps = 2, predictor = :secant
            ),
        )
        # Opaque vector-valued dict (triggers immediate replay on first solve!) and scalar control
        for (h_fn, p_val) in (
                (h_rep_dict, Dict(:load => [1.0])),
                (h_rep_scal, 1.0),
            )
            u0_f32 = Float32[-1.0e-4]
            prob_rep = HomotopyProblem(h_fn, u0_f32, p_val; λspan = (0.0f0, 1.0f0))

            empty!(seen_init_T)
            s_fresh = solve(
                prob_rep, alg; postcondition = guard_rep, abstol = 1.0e-9, maxiters = 80
            )
            @test SciMLBase.successful_retcode(s_fresh)
            @test s_fresh.u ≈ [expected_root] atol = 1.0e-6
            @test !isempty(seen_init_T) && all(==(Float32), seen_init_T)
            @test u0_f32 == Float32[-1.0e-4]

            empty!(seen_init_T)
            c_rep = init(
                prob_rep, alg; postcondition = guard_rep, abstol = 1.0e-9, maxiters = 80
            )
            for _ in 1:2
                s_c = solve!(c_rep)
                @test SciMLBase.successful_retcode(s_c)
                @test s_c.u ≈ [expected_root] atol = 1.0e-6
            end
            reinit!(c_rep, u0_f32)
            @test solve!(c_rep).u ≈ [expected_root] atol = 1.0e-6
            reinit!(c_rep, u0_f32; abstol = 1.0e-8)
            @test solve!(c_rep).u ≈ [expected_root] atol = 1.0e-6
            @test !isempty(seen_init_T) && all(==(Float32), seen_init_T)
            @test u0_f32 == Float32[-1.0e-4]
        end

        # Strictly Float32-dispatched initial method across fresh, repeated, and keyword restart
        u0_s = Float32[-1.0e-4]
        c_strict = init(
            HomotopyProblem(h_rep_scal, u0_s, 1.0; λspan = (0.0f0, 1.0f0)), alg;
            postcondition = strict_f32_guard, abstol = 1.0e-9, maxiters = 80,
        )
        @test solve!(c_strict).u ≈ [expected_root] atol = 1.0e-6
        @test solve!(c_strict).u ≈ [expected_root] atol = 1.0e-6
        reinit!(c_strict, u0_s; abstol = 1.0e-8)
        @test solve!(c_strict).u ≈ [expected_root] atol = 1.0e-6
        @test u0_s == Float32[-1.0e-4]
    end
end

# Read-only AbstractDict parameters implementing SII.remake_buffer must restart cleanly
# without calling `empty!` / `setindex!`, and rejecting a restart with a looser candidate
# tolerance must leave both outer and inner tolerances intact across subsequent solves.
struct ReadOnlySweepRates <: AbstractDict{Symbol, Float64}
    data::Dict{Symbol, Float64}
end
Base.length(r::ReadOnlySweepRates) = length(r.data)
Base.iterate(r::ReadOnlySweepRates, s...) = iterate(r.data, s...)
Base.getindex(r::ReadOnlySweepRates, k) = r.data[k]
Base.get(r::ReadOnlySweepRates, k, d) = get(r.data, k, d)
Base.copy(r::ReadOnlySweepRates) = ReadOnlySweepRates(copy(r.data))
SII.remake_buffer(sys, r::ReadOnlySweepRates, ks, vs) =
    ReadOnlySweepRates(merge(r.data, Dict(zip(ks, vs))))

let
    h_ro(u, p, λ) = [u[1]^2 - p[:rate] - 2 * λ]
    id_ro(u, v, p, c) = u
    reject_neg_rate(u, v, p, c) = (p[:rate] < 0 && throw(DomainError(p[:rate], "bad rate")); u)

    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), nsteps = 2),
            KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 2, strict = false),
        )
        r1 = ReadOnlySweepRates(Dict(:rate => 3.0))
        r2 = ReadOnlySweepRates(Dict(:rate => 8.0))
        c_ro = init(
            HomotopyProblem(h_ro, [1.5], r1), alg;
            postcondition = id_ro, abstol = 1.0e-10, reltol = 1.0e-12,
        )
        s1 = solve!(c_ro)
        @test SciMLBase.successful_retcode(s1)
        @test s1.u ≈ [sqrt(5.0)] atol = 1.0e-10

        @test reinit!(c_ro, [2.5]; p = r2, abstol = 1.0e-3) === c_ro
        s2 = solve!(c_ro)
        @test SciMLBase.successful_retcode(s2)
        @test s2.prob.p[:rate] == 8.0
        @test abs(only(h_ro(s2.u, s2.prob.p, 1.0))) <= 1.0e-3
        @test r1[:rate] == 3.0 && r2[:rate] == 8.0

        # Rejected candidate with looser tolerance must keep both outer and inner abstol=1e-10
        c_rej = init(
            HomotopyProblem(h_ro, [1.5], ReadOnlySweepRates(Dict(:rate => 3.0))), alg;
            postcondition = reject_neg_rate, abstol = 1.0e-10, reltol = 1.0e-12,
        )
        @test SciMLBase.successful_retcode(solve!(c_rej))
        @test_throws DomainError reinit!(
            c_rej, [2.5]; p = ReadOnlySweepRates(Dict(:rate => -1.0)), abstol = 1.0e-3,
        )
        @test c_rej.kwargs.abstol == 1.0e-10
        @test NonlinearSolveBase.get_abstol(c_rej.inner_cache) == 1.0e-10
        for _ in 1:2
            s_rec = solve!(c_rej)
            @test SciMLBase.successful_retcode(s_rec)
            @test c_rej.kwargs.abstol == 1.0e-10
            @test NonlinearSolveBase.get_abstol(c_rej.inner_cache) == 1.0e-10
            @test s_rec.prob.p[:rate] == 3.0
            @test abs(only(h_ro(s_rec.u, s_rec.prob.p, 1.0))) <= 1.0e-10
        end

        # Also check inner-cache rejection (e.g. residual DomainError with looser abstol)
        h_dom(u, p, λ) = [u[1]^2 - sqrt(p[:rate]) - 2 * λ]
        c_dom = init(
            HomotopyProblem(h_dom, [1.5], ReadOnlySweepRates(Dict(:rate => 9.0))), alg;
            postcondition = id_ro, abstol = 1.0e-10, reltol = 1.0e-12,
        )
        @test SciMLBase.successful_retcode(solve!(c_dom))
        @test_throws DomainError reinit!(
            c_dom, [2.5]; p = ReadOnlySweepRates(Dict(:rate => -1.0)), abstol = 1.0e-3,
        )
        @test c_dom.kwargs.abstol == 1.0e-10
        @test NonlinearSolveBase.get_abstol(c_dom.inner_cache) == 1.0e-10
        for _ in 1:2
            s_dom = solve!(c_dom)
            @test SciMLBase.successful_retcode(s_dom)
            @test c_dom.kwargs.abstol == 1.0e-10
            @test NonlinearSolveBase.get_abstol(c_dom.inner_cache) == 1.0e-10
            @test s_dom.prob.p[:rate] == 9.0
            @test abs(only(h_dom(s_dom.u, s_dom.prob.p, 1.0))) <= 1.0e-10
        end
    end
end

# When inner-cache reinit! throws after mutating options (e.g. a custom termination norm
# throwing after maxiters/tolerances were written), both an intervening valid keyword
# restart and a tracking_abstol-enabled exempt-anchor solve must restore all retained
# options rather than leaking the rejected option.
let
    h_opt(u, p, λ) = [only(u)^2 - (1 + 8λ)]
    function make_opt_cache(alg; kwargs...)
        reject = Ref(false)
        checknorm(u) = reject[] ? throw(DomainError(only(u), "rejected restart")) : abs(only(u))
        cache = init(
            HomotopyProblem(h_opt, [1.0]), alg;
            termination_condition = AbsNormSafeTerminationMode(checknorm),
            maxiters = 60, kwargs...,
        )
        return cache, reject
    end
    function reject_opt_restart(f, reject)
        reject[] = true
        try
            f()
            return false
        catch e
            e isa DomainError || rethrow()
            return true
        finally
            reject[] = false
        end
    end

    for alg in (
            HomotopySweep(; inner = NewtonRaphson(), nsteps = 2, adaptive = false),
            KantorovichHomotopy(;
                inner = NewtonRaphson(), nsteps = 2, strict = false
            ),
        )
        for intervening_restart in (false, true)
            c, reject = make_opt_cache(alg; abstol = 1.0e-10, reltol = 1.0e-12)
            @test SciMLBase.successful_retcode(solve!(c))
            @test reject_opt_restart(reject) do
                reinit!(c, [1.0]; abstol = 0.1)
            end
            if intervening_restart
                reinit!(c, [1.0]; reltol = 1.0e-13)
            end
            s = solve!(c)
            @test SciMLBase.successful_retcode(s)
            @test c.kwargs.abstol == 1.0e-10
            @test NonlinearSolveBase.get_abstol(c.inner_cache) == 1.0e-10
            @test abs(only(h_opt(s.u, nothing, 1.0))) <= 1.0e-10
            @test only(s.u) ≈ 3.0 atol = 1.0e-10
        end
    end

    for tracking_alg in (
            HomotopySweep(;
                inner = NewtonRaphson(), nsteps = 2, adaptive = false,
                tracking_abstol = 1.0e-4,
            ),
            KantorovichHomotopy(;
                inner = NewtonRaphson(), nsteps = 2, strict = false,
                tracking_abstol = 1.0e-4,
            ),
        )
        for intervening_restart in (false, true)
            c, reject = make_opt_cache(tracking_alg; maxtime = 30.0)
            @test SciMLBase.successful_retcode(solve!(c))
            @test reject_opt_restart(reject) do
                reinit!(c, [1.0]; maxiters = 1)
            end
            if intervening_restart
                reinit!(c, [1.0]; maxtime = 20.0)
            end
            s = solve!(c)
            @test SciMLBase.successful_retcode(s)
            @test c.kwargs.maxiters == 60
            @test c.inner_cache.maxiters == 60
            @test NonlinearSolveBase.get_abstol(c.inner_cache) == 1.0e-4
            @test only(s.u) ≈ 3.0 atol = 1.0e-8
        end
    end
end

# Composable inner solvers are only required to support `init`/`reinit!`/`solve!`, not to
# accept init-only keywords (such as `verbose`) inside `reinit!`. Dirty-cache recovery must
# rebuild through `init` so both immediate `solve!` and intervening valid restarts succeed
# without forwarding init-only options to `reinit!`.
struct StrictReinitNewton <: NonlinearSolveBase.AbstractNonlinearSolveAlgorithm end
struct StrictReinitCache{C} <: NonlinearSolveBase.AbstractNonlinearSolveCache
    inner::C
end

function SciMLBase.__init(
        prob::SciMLBase.AbstractNonlinearProblem, ::StrictReinitNewton, args...; kw...
    )
    return StrictReinitCache(SciMLBase.__init(prob, NewtonRaphson(), args...; kw...))
end

function CommonSolve.solve(
        prob::SciMLBase.AbstractNonlinearProblem, ::StrictReinitNewton, args...; kw...
    )
    return CommonSolve.solve(prob, NewtonRaphson(), args...; kw...)
end

CommonSolve.solve!(c::StrictReinitCache) = CommonSolve.solve!(c.inner)

function SciMLBase.reinit!(
        c::StrictReinitCache, u0; p,
        maxiters = c.inner.maxiters, maxtime = c.inner.maxtime,
        abstol = NonlinearSolveBase.get_abstol(c.inner),
        reltol = NonlinearSolveBase.get_reltol(c.inner),
    )
    maxiters > 0 || throw(ArgumentError("nonpositive Newton budget"))
    SciMLBase.reinit!(c.inner, u0; p, maxiters, maxtime, abstol, reltol)
    return c
end

let
    h_strict(u, p, λ) = [only(u)^2 - (1 + 8λ)]
    for alg in (
            HomotopySweep(; inner = StrictReinitNewton(), nsteps = 2, adaptive = false),
            HomotopySweep(;
                inner = StrictReinitNewton(), nsteps = 2, adaptive = false,
                tracking_abstol = 1.0e-4,
            ),
            KantorovichHomotopy(;
                inner = StrictReinitNewton(), nsteps = 2, strict = false,
                tracking_abstol = 1.0e-4,
            ),
        )
        for prob_verbose in (false, true), intervening_restart in (false, true)
            prob_kw = prob_verbose ? (; verbose = false) : (;)
            init_kw = prob_verbose ? (;) : (; verbose = false)
            c = init(
                HomotopyProblem(h_strict, [1.0]; prob_kw...), alg;
                maxiters = 60, maxtime = 30.0, init_kw...,
            )
            @test SciMLBase.successful_retcode(solve!(c))
            @test_throws ArgumentError reinit!(c, [1.0]; maxiters = 0)
            @test c.inner_cache.inner.maxiters == 60
            if intervening_restart
                reinit!(c, [1.0]; maxtime = 20.0)
                @test c.inner_cache.inner.maxtime == 20.0
                @test c.inner_cache.inner.maxiters == 60
            end
            s = solve!(c)
            @test SciMLBase.successful_retcode(s)
            @test c.inner_cache.inner.maxiters == 60
            @test only(s.u) ≈ 3.0 atol = 1.0e-8
        end
    end

    # The inner solver's `reinit!` validation applies to every keyword restart: an identical
    # retry of a rejected restart is rejected again, and replacing the `postcondition`
    # (which rebuilds the inner cache) does not bypass it on a clean or a dirty cache.
    h_retry(u, p, λ) = [only(u)^2 - (p + 8λ)]
    for tracking_abstol in (nothing, 1.0e-4), replace_post in (false, true)
        calls = (Ref(0), Ref(0))
        make_post(n) = (u, u_prev, p, cache) -> (calls[n][] += 1; u)
        post_a, post_b = make_post(1), make_post(2)
        alg = HomotopySweep(;
            inner = StrictReinitNewton(), nsteps = 2, adaptive = false, tracking_abstol,
        )
        c = init(
            HomotopyProblem(h_retry, [1.0], 1.0), alg;
            postcondition = post_a, maxiters = 60, maxtime = 30.0, verbose = false,
        )
        @test SciMLBase.successful_retcode(solve!(c))
        post_kw = (; postcondition = replace_post ? post_b : post_a)
        for _ in 1:3
            @test_throws ArgumentError reinit!(c, [2.0]; p = 4.0, maxiters = 0, post_kw...)
            @test c.prob.p == 1.0
            @test c.kwargs.maxiters == c.inner_cache.inner.maxiters == 60
            @test c.kwargs.postcondition === post_a
        end
        calls[1][] = calls[2][] = 0
        s = solve!(c)
        @test SciMLBase.successful_retcode(s)
        @test only(s.u) ≈ 3.0 atol = 1.0e-8
        @test calls[1][] > 0 && calls[2][] == 0

        # A valid restart after the rejections commits, and later rejections roll back to it.
        @test_throws ArgumentError reinit!(c, [2.0]; p = 4.0, maxiters = 0, post_kw...)
        reinit!(c, [2.0]; p = 4.0, maxiters = 50, post_kw...)
        @test c.kwargs.maxiters == c.inner_cache.inner.maxiters == 50
        @test_throws ArgumentError reinit!(c, [1.0]; p = 1.0, maxiters = 0)
        calls[1][] = calls[2][] = 0
        s = solve!(c)
        @test SciMLBase.successful_retcode(s)
        @test only(s.u) ≈ sqrt(12.0) atol = 1.0e-8
        @test c.inner_cache.inner.maxiters == 50
        @test (calls[1][] > 0, calls[2][] > 0) == (!replace_post, replace_post)
    end

    # Recovery prepares the retained start once (`cache === nothing`), and an immediate
    # `solve!` reuses it. An intervening restart then prepares its own start as usual.
    for intervening_restart in (false, true)
        init_post_calls = Ref(0)
        reject = Ref(false)
        checknorm(u) = reject[] ? throw(DomainError(only(u), "rejected restart")) : abs(only(u))
        counting_post(u, u_prev, p, cache) = (cache === nothing && (init_post_calls[] += 1); u)

        alg = HomotopySweep(; inner = NewtonRaphson(), nsteps = 2, adaptive = false)
        c = init(
            HomotopyProblem(h_strict, [1.0]), alg;
            termination_condition = AbsNormSafeTerminationMode(checknorm),
            postcondition = counting_post, abstol = 1.0e-10, reltol = 1.0e-12,
            verbose = false,
        )
        @test init_post_calls[] == 1
        @test SciMLBase.successful_retcode(solve!(c))
        @test init_post_calls[] == 1

        init_post_calls[] = 0
        reject[] = true
        @test_throws DomainError reinit!(c, [1.0]; abstol = 0.1)
        reject[] = false
        @test init_post_calls[] == 1

        init_post_calls[] = 0
        if intervening_restart
            reinit!(c, [1.0]; reltol = 1.0e-13)
            @test init_post_calls[] == 2
        end
        s = solve!(c)
        @test SciMLBase.successful_retcode(s)
        @test init_post_calls[] == (intervening_restart ? 2 : 1)
        @test c.kwargs.abstol == 1.0e-10
        @test NonlinearSolveBase.get_abstol(c.inner_cache) == 1.0e-10
        @test only(s.u) ≈ 3.0 atol = 1.0e-10
    end
end

# A restart after a rejected one must behave as it would on a clean cache: the inner cache is
# recovered from the accepted problem and options together, so a valid joint `(p, option)`
# update succeeds and a limit fixed by the accepted `init` (`capacity`) still applies.
struct ParamBudgetNewton <: NonlinearSolveBase.AbstractNonlinearSolveAlgorithm end
struct ParamBudgetCache{C} <: NonlinearSolveBase.AbstractNonlinearSolveCache
    inner::C
    capacity::Int
end

function _check_param_budget(p, maxiters)
    maxiters >= p.min_budget ||
        throw(ArgumentError("maxiters=$maxiters does not meet the minimum $(p.min_budget)"))
    return nothing
end

function SciMLBase.__init(
        prob::SciMLBase.AbstractNonlinearProblem, ::ParamBudgetNewton, args...;
        maxiters = 1000, kwargs...,
    )
    _check_param_budget(prob.p, maxiters)
    return ParamBudgetCache(
        SciMLBase.__init(prob, NewtonRaphson(), args...; maxiters, kwargs...),
        maxiters + 40
    )
end

function CommonSolve.solve(
        prob::SciMLBase.AbstractNonlinearProblem, alg::ParamBudgetNewton, args...; kwargs...,
    )
    return CommonSolve.solve!(CommonSolve.init(prob, alg, args...; kwargs...))
end

CommonSolve.solve!(c::ParamBudgetCache) = CommonSolve.solve!(c.inner)

function SciMLBase.reinit!(c::ParamBudgetCache, u0; p, maxiters = c.inner.maxiters)
    _check_param_budget(p, maxiters)
    maxiters <= c.capacity ||
        throw(ArgumentError("maxiters=$maxiters exceeds the capacity $(c.capacity)"))
    SciMLBase.reinit!(c.inner, u0; p, maxiters)
    return c
end

let
    h_pb(u, p, λ) = [only(u)^2 - (p.rate + 8λ)]
    accepted = (; rate = 1.0, min_budget = 1)
    candidate = (; rate = 4.0, min_budget = 70)
    for alg in (
            HomotopySweep(; inner = ParamBudgetNewton(), nsteps = 2, adaptive = false),
            HomotopySweep(;
                inner = ParamBudgetNewton(), nsteps = 2, adaptive = false,
                tracking_abstol = 1.0e-4,
            ),
            KantorovichHomotopy(;
                inner = ParamBudgetNewton(), nsteps = 2, strict = false,
                tracking_abstol = 1.0e-4,
            ),
        )
        for dirty in (false, true)
            c = init(
                HomotopyProblem(h_pb, [1.0], accepted), alg;
                maxiters = 60, verbose = false,
            )
            @test SciMLBase.successful_retcode(solve!(c))
            if dirty
                for maxiters in (0, 0, 120, 120)
                    @test_throws ArgumentError reinit!(c, [2.0]; p = candidate, maxiters)
                    @test c.prob.p == accepted
                    @test c.kwargs.maxiters == c.inner_cache.inner.maxiters == 60
                end
            end
            @test reinit!(c, [2.0]; p = candidate, maxiters = 80) === c
            @test c.prob.p == candidate
            @test c.kwargs.maxiters == c.inner_cache.inner.maxiters == 80
            s = solve!(c)
            @test SciMLBase.successful_retcode(s)
            @test only(s.u) ≈ sqrt(12.0) atol = 1.0e-8
        end
    end
end

# Parameter structs with legally undefined `String`/`Symbol` fields must be treated as
# opaque anchor snapshots (never crashing with `UndefRefError` or failing to convert on
# undef <-> defined transitions across `reinit!`).
mutable struct MutUndefSweepParam
    a::Float64
    label::String
    tag::Symbol
    MutUndefSweepParam(a::Float64) = (x = new(); x.a = a; x)
    MutUndefSweepParam(a::Float64, label::String, tag::Symbol) = new(a, label, tag)
end

struct ImmUndefSweepParam
    a::Float64
    label::String
    ImmUndefSweepParam(a::Float64) = new(a)
    ImmUndefSweepParam(a::Float64, label::String) = new(a, label)
end

@testset "HomotopySweep undefined-field parameter structs" begin
    h_struct(u, p, λ) = [u[1]^2 - (1.0 + (p.a - 1.0) * λ)]
    h_tup(u, p, λ) = [u[1]^2 - (1.0 + (p[1].a - 1.0) * λ)]
    post_id(u, up, p, c) = u
    alg = HomotopySweep(; inner = NewtonRaphson(), nsteps = 2)

    s_mut = solve(
        HomotopyProblem(h_struct, [1.0], MutUndefSweepParam(4.0)), alg;
        postcondition = post_id,
    )
    @test SciMLBase.successful_retcode(s_mut)
    @test s_mut.u ≈ [2.0] atol = 1.0e-8

    s_imm = solve(
        HomotopyProblem(h_struct, [1.0], ImmUndefSweepParam(4.0)), alg;
        postcondition = post_id,
    )
    @test SciMLBase.successful_retcode(s_imm)
    @test s_imm.u ≈ [2.0] atol = 1.0e-8

    s_tup = solve(
        HomotopyProblem(h_tup, [1.0], (MutUndefSweepParam(4.0), 1.0)), alg;
        postcondition = post_id,
    )
    @test SciMLBase.successful_retcode(s_tup)
    @test s_tup.u ≈ [2.0] atol = 1.0e-8

    # Transitions: undef at init -> defined at reinit! -> undef at reinit!
    c = init(
        HomotopyProblem(h_struct, [1.0], MutUndefSweepParam(4.0)), alg;
        postcondition = post_id, abstol = 1.0e-8,
    )
    @test solve!(c).u ≈ [2.0] atol = 1.0e-8
    reinit!(c, [1.0]; p = MutUndefSweepParam(9.0, "ok", :ok), abstol = 1.0e-9)
    @test solve!(c).u ≈ [3.0] atol = 1.0e-8
    reinit!(c, [1.0]; p = MutUndefSweepParam(16.0), abstol = 1.0e-10)
    @test solve!(c).u ≈ [4.0] atol = 1.0e-8

    # Same transition nested in a tuple
    c_tup = init(
        HomotopyProblem(h_tup, [1.0], (MutUndefSweepParam(4.0), 1.0)), alg;
        postcondition = post_id, abstol = 1.0e-8,
    )
    @test solve!(c_tup).u ≈ [2.0] atol = 1.0e-8
    reinit!(c_tup, [1.0]; p = (MutUndefSweepParam(9.0, "ok", :ok), 1.0), abstol = 1.0e-9)
    @test solve!(c_tup).u ≈ [3.0] atol = 1.0e-8
end
