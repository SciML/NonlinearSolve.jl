import CommonSolve
using LinearAlgebra, LinearSolve, NonlinearSolveFirstOrder, SciMLBase
using NonlinearSolveBase: AbsNormTerminationMode
using NonlinearSolveFirstOrder: JACOBIAN_REUSE_AUTO, JACOBIAN_REUSE_SIZE_CUTOFF,
    is_automatic, resolve_jacobian_reuse, reuses_jacobian

# The default policy only reuses while the residual contracts hard, which the quadratically
# converging problems below do only at the very end. Tests that assert a step-by-step reuse
# pattern ask for the permissive policy instead.
const REUSE_WHILE_IMPROVING = JacobianReuse(max_age = 10, max_residual_ratio = 1)

struct FailAfterFirstLineSearch end

mutable struct FailAfterFirstLineSearchCache
    calls::Int
end

function CommonSolve.init(
        prob::SciMLBase.AbstractNonlinearProblem, ::FailAfterFirstLineSearch, fu, u;
        kwargs...
    )
    return FailAfterFirstLineSearchCache(0)
end

function CommonSolve.solve!(cache::FailAfterFirstLineSearchCache, u, δu)
    cache.calls += 1
    return (;
        retcode = cache.calls == 1 ? ReturnCode.Success : ReturnCode.Failure,
        step_size = cache.calls == 1 ? 1.0 : 0.0,
    )
end

function counted_problem(jacobian_calls)
    f(u, p) = u .* u .- p
    function jac(u, p)
        jacobian_calls[] += 1
        return Matrix(Diagonal(2 .* u))
    end
    return NonlinearProblem(NonlinearFunction(f; jac), ones(2), 2.0)
end

@testset "configuration" begin
    default_policy = JacobianReuse()
    @test default_policy.max_age == 10
    @test 0 < default_policy.max_residual_ratio < 1
    @test reuses_jacobian(default_policy)
    @test !reuses_jacobian(JacobianReuse(max_age = 0))
    @test !reuses_jacobian(JacobianReuse(max_age = 1))
    # `nothing` defers to `length(u0)`; everything else fixes the policy at construction.
    @test is_automatic(NewtonRaphson().jacobian_reuse)
    @test NewtonRaphson(jacobian_reuse = false).jacobian_reuse == JacobianReuse(max_age = 0)
    @test NewtonRaphson(jacobian_reuse = true).jacobian_reuse == default_policy
    @test NewtonRaphson(jacobian_reuse = default_policy).jacobian_reuse === default_policy

    for alg in (
            TrustRegion(jacobian_reuse = true),
            GaussNewton(jacobian_reuse = true),
            LevenbergMarquardt(jacobian_reuse = true),
            PseudoTransient(jacobian_reuse = true),
        )
        @test alg.jacobian_reuse isa JacobianReuse
    end
    @test all(
        alg -> alg.jacobian_reuse isa JacobianReuse,
        RobustMultiNewton(jacobian_reuse = true).algs
    )
    @test all(
        alg -> alg.jacobian_reuse isa JacobianReuse,
        FastShortcutNLLSPolyalg(jacobian_reuse = true).algs
    )

    @test_throws ArgumentError JacobianReuse(max_age = JACOBIAN_REUSE_AUTO - 1)
    @test_throws ArgumentError JacobianReuse(max_residual_ratio = -1)
    @test_throws ArgumentError JacobianReuse(max_residual_ratio = NaN)
    @test_throws ArgumentError JacobianReuse(-2, 1)
    @test_throws ArgumentError JacobianReuse(1, NaN)
    @test_throws ArgumentError NewtonRaphson(jacobian_reuse = :invalid)
end

@testset "Newton refresh policy" begin
    jacobian_calls = Ref(0)
    prob = counted_problem(jacobian_calls)

    exact_sol = solve(prob, NewtonRaphson(); abstol = 1.0e-10, reltol = 1.0e-10)
    exact_jacobian_calls = jacobian_calls[]
    jacobian_calls[] = 0
    reuse_sol = solve(
        prob, NewtonRaphson(jacobian_reuse = REUSE_WHILE_IMPROVING);
        abstol = 1.0e-10, reltol = 1.0e-10
    )

    @test SciMLBase.successful_retcode(exact_sol)
    @test SciMLBase.successful_retcode(reuse_sol)
    @test maximum(abs, reuse_sol.resid) ≤ 1.0e-10
    @test jacobian_calls[] < exact_jacobian_calls
    @test reuse_sol.stats.njacs < exact_sol.stats.njacs
    @test reuse_sol.stats.nfactors < exact_sol.stats.nfactors

    jacobian_calls[] = 0
    cache = init(
        prob,
        NewtonRaphson(
            jacobian_reuse = JacobianReuse(max_age = 2, max_residual_ratio = 1)
        );
        abstol = 1.0e-14, reltol = 1.0e-14
    )
    step!(cache)
    @test jacobian_calls[] == 1
    @test !cache.make_new_jacobian
    step!(cache)
    @test jacobian_calls[] == 1
    @test cache.make_new_jacobian
    step!(cache)
    @test jacobian_calls[] == 2

    jacobian_calls[] = 0
    progress_guard_cache = init(
        prob,
        NewtonRaphson(
            jacobian_reuse = JacobianReuse(max_age = 10, max_residual_ratio = 0)
        );
        abstol = 1.0e-14, reltol = 1.0e-14
    )
    step!(progress_guard_cache)
    @test progress_guard_cache.make_new_jacobian
    step!(progress_guard_cache)
    @test jacobian_calls[] == 2

    divergent_prob = NonlinearProblem(
        NonlinearFunction((u, p) -> u^3 - p; jac = (u, p) -> 3u^2), 0.5, 2.0
    )
    divergent_cache = init(
        divergent_prob, NewtonRaphson(jacobian_reuse = REUSE_WHILE_IMPROVING);
        abstol = 1.0e-14, reltol = 1.0e-14
    )
    initial_residual = abs(divergent_cache.fu)
    step!(divergent_cache)
    @test abs(divergent_cache.fu) > initial_residual
    @test divergent_cache.make_new_jacobian
end

@testset "Line search stale-Jacobian retry" begin
    jacobian_calls = Ref(0)
    prob = counted_problem(jacobian_calls)
    cache = init(
        prob,
        NewtonRaphson(
            linesearch = FailAfterFirstLineSearch(),
            jacobian_reuse = REUSE_WHILE_IMPROVING
        );
        abstol = 1.0e-14,
        reltol = 1.0e-14,
        verbose = false,
        # `dense` is accepted by SciMLBase and must not be forwarded to `step!` on retry.
        alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = false), dense = false
    )

    step!(cache)
    @test !cache.make_new_jacobian
    @test jacobian_calls[] == 1

    step!(cache)
    @test cache.linesearch_cache.calls == 3
    @test jacobian_calls[] == 2
    @test cache.retcode == ReturnCode.InternalLineSearchFailed
    @test cache.force_stop
end

@testset "deferred residual still drives the policy" begin
    jacobian_calls = Ref(0)
    prob = counted_problem(jacobian_calls)
    cache = init(
        prob,
        NewtonRaphson(
            jacobian_reuse = JacobianReuse(max_age = 2, max_residual_ratio = 1)
        );
        abstol = 1.0e-14, termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs))
    )
    step!(cache; evaluate_residual = false)
    @test cache.fu_deferred
    @test jacobian_calls[] == 1
    step!(cache; evaluate_residual = false)
    @test jacobian_calls[] == 1
    step!(cache)
    @test jacobian_calls[] == 2
end

@testset "matrix-free Jacobians keep the preconditioner between refreshes" begin
    n = JACOBIAN_REUSE_SIZE_CUTOFF
    precs_calls = Ref(0)
    function counting_precs(A, p)
        precs_calls[] += 1
        return Diagonal(ones(n)), I
    end
    prob = NonlinearProblem((u, p) -> u .* u .- p, fill(1.5, n), 2.0)
    linsolve = KrylovJL_GMRES(precs = counting_precs)
    function precs_calls_of(alg)
        precs_calls[] = 0
        sol = solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol)
        @test maximum(abs, sol.resid) ≤ 1.0e-10
        return precs_calls[], sol
    end

    # The size-based default has no preconditioner to keep for a matrix-free operator.
    auto_cache = init(prob, NewtonRaphson(; linsolve); abstol = 1.0e-10)
    @test !reuses_jacobian(auto_cache.jacobian_reuse_cache.policy)
    exact_calls, exact_sol = precs_calls_of(NewtonRaphson(; linsolve))
    off_calls, _ = precs_calls_of(NewtonRaphson(; linsolve, jacobian_reuse = false))
    @test exact_calls == off_calls

    # Without a preconditioner builder there is nothing to retain, so even an explicit
    # policy leaves a matrix-free solve as it was.
    bare_cache = init(
        prob,
        NewtonRaphson(; linsolve = KrylovJL_GMRES(), jacobian_reuse = REUSE_WHILE_IMPROVING);
        abstol = 1.0e-10
    )
    @test !reuses_jacobian(bare_cache.jacobian_reuse_cache.policy)

    # An explicit policy rebinds the operator to the current iterate on every step (the
    # steps stay exact Newton steps) but rebuilds the preconditioner only on a refresh.
    cache = init(
        prob, NewtonRaphson(; linsolve, jacobian_reuse = REUSE_WHILE_IMPROVING);
        abstol = 1.0e-10
    )
    @test reuses_jacobian(cache.jacobian_reuse_cache.policy)
    reuse_calls, reuse_sol = precs_calls_of(
        NewtonRaphson(; linsolve, jacobian_reuse = REUSE_WHILE_IMPROVING)
    )
    @test reuse_calls < exact_calls
    @test reuse_sol.u ≈ exact_sol.u rtol = 1.0e-8
    @test reuse_sol.stats.nsteps == exact_sol.stats.nsteps

    # A line search that fails on a retained preconditioner is retried with a fresh one.
    precs_calls[] = 0
    retry_cache = init(
        prob,
        NewtonRaphson(;
            linsolve, linesearch = FailAfterFirstLineSearch(),
            jacobian_reuse = REUSE_WHILE_IMPROVING
        );
        abstol = 1.0e-14, reltol = 1.0e-14, verbose = false
    )
    step!(retry_cache)
    calls_after_first_step = precs_calls[]
    step!(retry_cache)
    @test retry_cache.linesearch_cache.calls == 3
    @test precs_calls[] == calls_after_first_step + 1
    @test retry_cache.retcode == ReturnCode.InternalLineSearchFailed
end

@testset "a manual Jacobian override rebuilds the matrix-free preconditioner" begin
    # Right of 1 the residual is steep, left of it the slope is 1. A preconditioner built
    # on the steep side shrinks the linear residual of the next step below its tolerance.
    h(x) = x > 1 ? 1.0e9 * (x - 1) + 0.5 : x - 0.5
    derivatives = Float64[]
    function slope_precs(A, p)
        slope = abs((A * [1.0, 0.0])[1])
        push!(derivatives, slope)
        return Diagonal(fill(slope, 2)), I
    end
    cache = init(
        NonlinearProblem((u, p) -> h.(u), fill(1.75, 2)),
        NewtonRaphson(; linsolve = KrylovJL_GMRES(; precs = slope_precs));
        abstol = 1.0e-10, reltol = 1.0e-14, linsolve_kwargs = (; abstol = 1.0e-8)
    )
    step!(cache)
    @test last(derivatives) == 1.0e9
    builds_before_pin = length(derivatives)
    step!(cache; recompute_jacobian = false)
    @test length(derivatives) > builds_before_pin
    @test last(derivatives) == 1.0
    @test cache.u ≈ fill(0.5, 2) atol = 1.0e-10
    @test maximum(abs, cache.fu) ≤ 1.0e-10
end

@testset "deferred accepted steps count against a carried Jacobian" begin
    jacobian_calls = Ref(0)
    prob = counted_problem(jacobian_calls)
    cache = init(
        prob,
        NewtonRaphson(
            jacobian_reuse = JacobianReuse(max_age = 2, max_residual_ratio = Inf)
        );
        abstol = 1.0e-14, termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs))
    )
    step!(cache)
    step!(cache; evaluate_residual = false)
    @test cache.fu_deferred
    @test jacobian_calls[] == 1
    reinit!(cache, copy(cache.u); reuse_jacobian = true)
    step!(cache)
    @test jacobian_calls[] == 2
end

@testset "manual override and reinit" begin
    jacobian_calls = Ref(0)
    prob = counted_problem(jacobian_calls)
    cache = init(
        prob, NewtonRaphson(jacobian_reuse = REUSE_WHILE_IMPROVING);
        abstol = 1.0e-14, reltol = 1.0e-14
    )

    step!(cache)
    @test jacobian_calls[] == 1
    @test !cache.make_new_jacobian
    step!(cache; recompute_jacobian = true)
    @test jacobian_calls[] == 2
    step!(cache; recompute_jacobian = false)
    @test jacobian_calls[] == 2

    reinit!(cache, ones(2))
    @test cache.make_new_jacobian
    @test cache.stats.njacs == 0
    step!(cache)
    @test jacobian_calls[] == 3
    @test cache.stats.njacs == 1

    jacobian_calls[] = 0
    exact_cache = init(
        prob, NewtonRaphson(); abstol = 1.0e-14, reltol = 1.0e-14
    )
    step!(exact_cache)
    @test exact_cache.make_new_jacobian
    step!(exact_cache; recompute_jacobian = false)
    @test jacobian_calls[] == 1
    @test exact_cache.make_new_jacobian
end

@testset "reuse_jacobian carries the Jacobian across reinit!" begin
    jacobian_calls = Ref(0)
    prob = counted_problem(jacobian_calls)
    policy = JacobianReuse(max_age = 4, max_residual_ratio = 1)
    cache = init(
        prob, NewtonRaphson(jacobian_reuse = policy); abstol = 1.0e-14, reltol = 1.0e-14
    )
    step!(cache)
    step!(cache)
    @test jacobian_calls[] == 1
    @test cache.jacobian_reuse_cache.age == 2

    # The Jacobian from `ones(2)` serves the new problem: the step is the stale Newton step.
    u0 = [1.2, 1.3]
    reinit!(cache, u0; reuse_jacobian = true)
    @test !cache.make_new_jacobian
    @test cache.jacobian_reuse_cache.age == 2
    step!(cache)
    @test jacobian_calls[] == 1
    @test cache.stats.njacs == 0
    @test cache.stats.nfactors == 0
    @test cache.u ≈ u0 .- (u0 .^ 2 .- 2) ./ 2

    # The age keeps counting across the reinit, so `max_age` bounds the total.
    @test !cache.make_new_jacobian
    step!(cache)
    @test cache.make_new_jacobian
    step!(cache)
    @test jacobian_calls[] == 2

    # Without the keyword the Jacobian is dropped, as before.
    reinit!(cache, u0)
    @test cache.make_new_jacobian
    @test cache.jacobian_reuse_cache.age == 0
    step!(cache)
    @test jacobian_calls[] == 3

    # A cache that never formed a Jacobian has nothing to carry.
    fresh = init(prob, NewtonRaphson(jacobian_reuse = policy); abstol = 1.0e-14)
    reinit!(fresh, u0; reuse_jacobian = true)
    @test fresh.make_new_jacobian

    # Exact Newton has no Jacobian to carry either.
    exact = init(prob, NewtonRaphson(jacobian_reuse = false); abstol = 1.0e-14)
    step!(exact)
    reinit!(exact, u0; reuse_jacobian = true)
    @test exact.make_new_jacobian
end

@testset "a carried Jacobian is retried when the line search fails on it" begin
    jacobian_calls = Ref(0)
    prob = counted_problem(jacobian_calls)
    cache = init(
        prob,
        NewtonRaphson(linesearch = FailAfterFirstLineSearch(), jacobian_reuse = REUSE_WHILE_IMPROVING);
        abstol = 1.0e-14, reltol = 1.0e-14, verbose = false
    )
    step!(cache)
    @test cache.linesearch_cache.calls == 1
    reinit!(cache, [1.5, 1.5]; reuse_jacobian = true)
    step!(cache)
    @test cache.linesearch_cache.calls == 3
    @test jacobian_calls[] == 2
    @test cache.retcode == ReturnCode.InternalLineSearchFailed
end

@testset "reuse_jacobian across a sequence of solves" begin
    n = JACOBIAN_REUSE_SIZE_CUTOFF + 4
    prob = NonlinearProblem((u, p) -> u .* u .- p, fill(1.5, n), 2.0)
    for alg in (NewtonRaphson, TrustRegion)
        carried = init(
            prob, alg(jacobian_reuse = JacobianReuse(max_age = 50, max_residual_ratio = 1));
            abstol = 1.0e-10, reltol = 1.0e-10
        )
        dropped = init(
            prob, alg(jacobian_reuse = JacobianReuse(max_age = 50, max_residual_ratio = 1));
            abstol = 1.0e-10, reltol = 1.0e-10
        )
        carried_njacs = dropped_njacs = 0
        solve!(carried)
        solve!(dropped)
        for p in (2.1, 2.2, 2.3)
            reinit!(carried, fill(1.5, n); p, reuse_jacobian = true)
            reinit!(dropped, fill(1.5, n); p)
            carried_sol = solve!(carried)
            dropped_sol = solve!(dropped)
            @test SciMLBase.successful_retcode(carried_sol)
            @test maximum(abs, carried_sol.u .^ 2 .- p) ≤ 1.0e-10
            @test carried_sol.u ≈ dropped_sol.u rtol = 1.0e-8
            carried_njacs += carried_sol.stats.njacs
            dropped_njacs += dropped_sol.stats.njacs
        end
        @test carried_njacs < dropped_njacs
    end

    # Polyalgorithms forward the keyword to every subcache.
    cache = init(prob, RobustMultiNewton(jacobian_reuse = REUSE_WHILE_IMPROVING); abstol = 1.0e-10)
    solve!(cache)
    reinit!(cache, fill(1.5, n); p = 2.1, reuse_jacobian = true)
    @test !cache.caches[cache.current].make_new_jacobian
    @test SciMLBase.successful_retcode(solve!(cache))
end

@testset "a carried Jacobian from a rejected step is refreshed by the next solve" begin
    # Dogleg rejects the first step from (0.1, 0.1) at (s, a) = (1, 1), which keeps the
    # Jacobian at the unchanged iterate with no accepted step counted against it. The next
    # solve flips the sign of the residual, so that Jacobian steers the model the wrong way.
    f(u, p) = p[1] .* (u .^ 2 .- p[2])
    for jacobian_reuse in (true, false)
        alg = TrustRegion(;
            subproblem = TrustRegionSubproblem.Dogleg, initial_trust_radius = 2.0,
            max_trust_radius = 10.0, max_shrink_times = 8, jacobian_reuse
        )
        cache = init(
            NonlinearProblem(f, [0.1, 0.1], (1.0, 1.0)), alg; abstol = 1.0e-10, reltol = 1.0e-10
        )
        step!(cache)
        @test cache.u == [0.1, 0.1]
        @test !cache.make_new_jacobian

        reinit!(cache, [1.0, 1.0]; p = (-1.0, 2.0), reuse_jacobian = true)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test maximum(abs, sol.resid) ≤ 1.0e-8
        @test sol.u ≈ fill(sqrt(2.0), 2) atol = 1.0e-8
        @test cache.stats.njacs ≥ 1
    end
end

@testset "TrustRegion reuse" begin
    jacobian_calls = Ref(0)
    prob = counted_problem(jacobian_calls)
    sol = solve(
        prob, TrustRegion(jacobian_reuse = REUSE_WHILE_IMPROVING);
        abstol = 1.0e-10, reltol = 1.0e-10
    )

    @test SciMLBase.successful_retcode(sol)
    @test maximum(abs, sol.resid) ≤ 1.0e-10
    @test jacobian_calls[] < sol.stats.nsteps

    rejection_prob = NonlinearProblem(
        NonlinearFunction((u, p) -> u^3 - p; jac = (u, p) -> 3u^2), 0.5, 2.0
    )
    # pinned to the Dogleg subproblem: the step-by-step assertions below encode its
    # accept/accept/reject trajectory (under the Moré default the second step is
    # already rejected, shifting the whole sequence by one iteration)
    rejection_cache = init(
        rejection_prob,
        TrustRegion(;
            subproblem = TrustRegionSubproblem.Dogleg,
            jacobian_reuse = REUSE_WHILE_IMPROVING
        );
        abstol = 1.0e-14, reltol = 1.0e-14
    )
    step!(rejection_cache)
    step!(rejection_cache)
    @test !rejection_cache.make_new_jacobian
    state_before_rejection = rejection_cache.u
    step!(rejection_cache)
    @test rejection_cache.u == state_before_rejection
    @test rejection_cache.make_new_jacobian
    @test rejection_cache.stats.njacs == 1
    step!(rejection_cache)
    @test rejection_cache.stats.njacs == 2

    for alg in (
            TrustRegion(step_threshold = 2),
            TrustRegion(step_threshold = 2, jacobian_reuse = REUSE_WHILE_IMPROVING),
        )
        repeated_rejection_cache = init(
            rejection_prob, alg; abstol = 1.0e-14, reltol = 1.0e-14
        )
        initial_state = repeated_rejection_cache.u
        step!(repeated_rejection_cache)
        step!(repeated_rejection_cache)
        @test repeated_rejection_cache.u == initial_state
        @test !repeated_rejection_cache.make_new_jacobian
        @test repeated_rejection_cache.stats.njacs == 1
    end
end

sized_problem(n) = NonlinearProblem((u, p) -> u .* u .- p, fill(1.5, n), 2.0)

@testset "max_age = 0 reproduces exact Newton" begin
    for n in (1, JACOBIAN_REUSE_SIZE_CUTOFF - 1, JACOBIAN_REUSE_SIZE_CUTOFF)
        prob = sized_problem(n)
        for alg in (NewtonRaphson, TrustRegion)
            off = solve(
                prob, alg(jacobian_reuse = false); abstol = 1.0e-10, reltol = 1.0e-10
            )
            aged = solve(
                prob, alg(jacobian_reuse = JacobianReuse(max_age = 0));
                abstol = 1.0e-10, reltol = 1.0e-10
            )
            @test off.stats.njacs == aged.stats.njacs
            @test off.stats.nfactors == aged.stats.nfactors
            @test off.stats.nsteps == aged.stats.nsteps
            @test off.u == aged.u
        end
    end
end

@testset "the policy is a value, not a type" begin
    # Every spelling of the keyword lands on the same concrete policy type, which is what
    # lets the size-based default pick a policy without splitting the solver cache into two
    # specializations.
    for alg in (NewtonRaphson, TrustRegion)
        @test typeof(alg()) === typeof(alg(jacobian_reuse = false)) ===
            typeof(alg(jacobian_reuse = true)) === typeof(alg(jacobian_reuse = JacobianReuse()))
    end
    small = sized_problem(JACOBIAN_REUSE_SIZE_CUTOFF - 1)
    large = sized_problem(JACOBIAN_REUSE_SIZE_CUTOFF)
    for alg in (NewtonRaphson, TrustRegion)
        @test typeof(alg(jacobian_reuse = false)) === typeof(alg(jacobian_reuse = true))
        @test typeof(init(small, alg(); abstol = 1.0e-10)) ===
            typeof(init(large, alg(); abstol = 1.0e-10))
        @test typeof(@inferred solve(small, alg(); abstol = 1.0e-10, reltol = 1.0e-10)) ===
            typeof(@inferred solve(large, alg(); abstol = 1.0e-10, reltol = 1.0e-10))
    end
end

@testset "size-based default" begin
    below = sized_problem(JACOBIAN_REUSE_SIZE_CUTOFF - 1)
    atcut = sized_problem(JACOBIAN_REUSE_SIZE_CUTOFF)

    auto = NewtonRaphson().jacobian_reuse
    @test !reuses_jacobian(resolve_jacobian_reuse(auto, below.u0))
    @test reuses_jacobian(resolve_jacobian_reuse(auto, atcut.u0))
    # An explicit policy ignores the size entirely.
    @test reuses_jacobian(resolve_jacobian_reuse(JacobianReuse(), below.u0))
    @test !reuses_jacobian(resolve_jacobian_reuse(JacobianReuse(max_age = 0), atcut.u0))

    for alg in (NewtonRaphson, TrustRegion, GaussNewton, PseudoTransient)
        cache = init(below, alg(); abstol = 1.0e-10, reltol = 1.0e-10)
        @test !reuses_jacobian(cache.jacobian_reuse_cache.policy)
        cache = init(atcut, alg(); abstol = 1.0e-10, reltol = 1.0e-10)
        @test reuses_jacobian(cache.jacobian_reuse_cache.policy)
    end
end

@testset "a pinned Jacobian is never retried" begin
    # The retry recovers from the policy's own decision to reuse. A caller that pinned the
    # Jacobian owns that decision, whether or not the policy would also have reused, so
    # driving `step!` by hand keeps its behavior now that the default turns reuse on.
    for policy in (false, REUSE_WHILE_IMPROVING)
        jacobian_calls = Ref(0)
        prob = counted_problem(jacobian_calls)
        cache = init(
            prob,
            NewtonRaphson(
                linesearch = FailAfterFirstLineSearch(), jacobian_reuse = policy
            );
            abstol = 1.0e-14, reltol = 1.0e-14, verbose = false
        )

        step!(cache; recompute_jacobian = true)
        @test jacobian_calls[] == 1
        step!(cache; recompute_jacobian = false)
        @test jacobian_calls[] == 1
        @test cache.retcode == ReturnCode.InternalLineSearchFailed
        @test cache.force_stop
    end
end
