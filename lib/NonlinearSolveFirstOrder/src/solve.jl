"""
    GeneralizedFirstOrderAlgorithm(;
        descent, linesearch = missing,
        trustregion = missing, autodiff = nothing, vjp_autodiff = nothing,
        jvp_autodiff = nothing, max_shrink_times::Int = typemax(Int),
        concrete_jac = Val(false), jacobian_reuse = nothing, name::Symbol = :unknown
    )

This is a Generalization of First-Order (uses Jacobian) Nonlinear Solve Algorithms. The most
common example of this is Newton-Raphson Method.

First Order here refers to the order of differentiation, and should not be confused with the
order of convergence.

### Keyword Arguments

  - `trustregion`: Globalization using a Trust Region Method. This needs to follow the
    [`NonlinearSolveBase.AbstractTrustRegionMethod`](@ref) interface.
  - `descent`: The descent method to use to compute the step. This needs to follow the
    [`NonlinearSolveBase.AbstractDescentDirection`](@ref) interface.
  - `max_shrink_times`: The maximum number of times the trust region radius can be shrunk
    before the algorithm terminates.
  - `jacobian_reuse`: a [`JacobianReuse`](@ref) policy for reusing the Jacobian across
    accepted steps. `true` forces the default policy on and `false` forces it off. Defaults
    to `nothing`, which resolves against `length(u0)` when the cache is built.
"""
@concrete struct GeneralizedFirstOrderAlgorithm <: AbstractNonlinearSolveAlgorithm
    linesearch
    trustregion
    descent
    forcing
    jacobian_reuse
    max_shrink_times::Int

    autodiff
    vjp_autodiff
    jvp_autodiff

    concrete_jac <: Union{Val{false}, Val{true}}
    name::Symbol
end

function GeneralizedFirstOrderAlgorithm(;
        descent, linesearch = missing, trustregion = missing, autodiff = nothing,
        vjp_autodiff = nothing, jvp_autodiff = nothing, max_shrink_times::Int = typemax(Int),
        concrete_jac = Val(false), forcing = nothing, jacobian_reuse = nothing,
        name::Symbol = :unknown
    )
    concrete_jac = concrete_jac isa Bool ? Val(concrete_jac) :
        (concrete_jac isa Val ? concrete_jac : Val(concrete_jac !== nothing))
    jacobian_reuse = normalize_jacobian_reuse(jacobian_reuse)
    return GeneralizedFirstOrderAlgorithm(
        linesearch, trustregion, descent, forcing, jacobian_reuse, max_shrink_times,
        autodiff, vjp_autodiff, jvp_autodiff,
        concrete_jac, name
    )
end

@concrete mutable struct GeneralizedFirstOrderAlgorithmCache <: AbstractNonlinearSolveCache
    # Basic Requirements
    fu
    u
    u_cache
    p
    alg <: GeneralizedFirstOrderAlgorithm
    prob <: AbstractNonlinearProblem
    globalization <: Union{Val{:LineSearch}, Val{:TrustRegion}, Val{:None}}

    # Internal Caches
    jac_cache
    descent_cache
    forcing_cache
    jacobian_reuse_cache
    linesearch_cache
    trustregion_cache

    # Counters
    stats::NLStats
    nsteps
    maxiters::Int
    maxtime
    max_shrink_times::Int

    # Timer
    timer
    total_time::Float64

    # State Affect
    make_new_jacobian::Bool
    # Whether `jac_cache` still holds the Jacobian it evaluated during construction, which
    # is valid at the construction state and parameters until the first step or `reinit!`.
    initial_jacobian_valid::Bool
    # Whether `fu` still belongs to the iterate before the last step, because that step was
    # taken with `evaluate_residual = false`.
    fu_deferred::Bool

    # Termination & Tracking
    termination_cache
    trace
    retcode
    force_stop
    kwargs

    initializealg

    verbose
end

NonlinearSolveBase.supports_postcondition(::GeneralizedFirstOrderAlgorithm) = true

_trust_region_retcode!(cache, J, fu, u) = ReturnCode.Default

function _validate_native_bounds(prob, alg, u)
    SciMLBase.allowsbounds(alg) || return nothing
    lb = hasproperty(prob, :lb) ? prob.lb : nothing
    ub = hasproperty(prob, :ub) ? prob.ub : nothing
    if lb !== nothing && !all(u .>= lb)
        throw(ArgumentError("The initial guess must satisfy the lower bounds."))
    end
    if ub !== nothing && !all(u .<= ub)
        throw(ArgumentError("The initial guess must satisfy the upper bounds."))
    end
    if lb !== nothing && ub !== nothing && !all(lb .<= ub)
        throw(ArgumentError("Each lower bound must be less than or equal to its upper bound."))
    end
    return nothing
end

function SciMLBase.get_du(cache::GeneralizedFirstOrderAlgorithmCache)
    return SciMLBase.get_du(cache.descent_cache)
end
function NonlinearSolveBase.set_du!(cache::GeneralizedFirstOrderAlgorithmCache, δu)
    return NonlinearSolveBase.set_du!(cache.descent_cache, δu)
end

function InternalAPI.reinit_self!(
        cache::GeneralizedFirstOrderAlgorithmCache, args...; p = cache.p, u0 = cache.u,
        alias_u0::Bool = hasproperty(cache, :alias_u0) ? cache.alias_u0 : false,
        maxiters = hasproperty(cache, :maxiters) ? cache.maxiters : 1000,
        maxtime = hasproperty(cache, :maxtime) ? cache.maxtime : nothing, kwargs...
    )
    _validate_native_bounds(cache.prob, cache.alg, u0)
    Utils.reinit_common!(cache, u0, p, alias_u0)

    InternalAPI.reinit!(cache.stats)
    cache.nsteps = NonlinearSolveBase.maybe_traced(0)
    cache.maxiters = maxiters
    cache.maxtime = maxtime
    cache.total_time = 0.0
    cache.force_stop = NonlinearSolveBase.maybe_traced(false)
    cache.retcode = NonlinearSolveBase.maybe_traced(ReturnCode.Default)
    cache.make_new_jacobian = true
    cache.initial_jacobian_valid = false
    cache.fu_deferred = false
    reset_jacobian_reuse!(cache.jacobian_reuse_cache, cache.fu)

    NonlinearSolveBase.reset!(cache.trace)
    SciMLBase.reinit!(
        cache.termination_cache, NonlinearSolveBase.get_fu(cache),
        NonlinearSolveBase.get_u(cache); kwargs...
    )
    NonlinearSolveBase.reset_timer!(cache.timer)
    return
end

NonlinearSolveBase.@internal_caches(
    GeneralizedFirstOrderAlgorithmCache,
    :jac_cache, :descent_cache, :linesearch_cache, :trustregion_cache, :forcing_cache
)

function SciMLBase.__init(
        prob::AbstractNonlinearProblem, alg::GeneralizedFirstOrderAlgorithm, args...;
        stats = NLStats(0, 0, 0, 0, 0), alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = false), maxiters = 1000,
        abstol = nothing, reltol = nothing, maxtime = nothing,
        termination_condition = nothing, internalnorm::IN = L2_NORM, verbose = NonlinearVerbosity(),
        linsolve_kwargs = (;), initializealg = NonlinearSolveBase.NonlinearSolveDefaultInit(), kwargs...
    ) where {IN}
    if haskey(kwargs, :alias_u0)
        alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = kwargs[:alias_u0])
    end
    alias_u0 = alias.alias_u0
    @set! alg.autodiff = NonlinearSolveBase.select_jacobian_autodiff(prob, alg.autodiff)
    provided_jvp_autodiff = alg.jvp_autodiff !== nothing
    @set! alg.jvp_autodiff = if !provided_jvp_autodiff && alg.autodiff !== nothing &&
            (
            ADTypes.mode(alg.autodiff) isa ADTypes.ForwardMode ||
                ADTypes.mode(alg.autodiff) isa
                ADTypes.ForwardOrReverseMode
        )
        NonlinearSolveBase.select_forward_mode_autodiff(prob, alg.autodiff)
    else
        NonlinearSolveBase.select_forward_mode_autodiff(prob, alg.jvp_autodiff)
    end
    provided_vjp_autodiff = alg.vjp_autodiff !== nothing
    @set! alg.vjp_autodiff = if !provided_vjp_autodiff && alg.autodiff !== nothing &&
            (
            (SciMLBase.allowsbounds(alg) && _box_dense_ad(alg.autodiff) isa ADTypes.AutoFiniteDiff) ||
                ADTypes.mode(alg.autodiff) isa ADTypes.ReverseMode ||
                ADTypes.mode(alg.autodiff) isa
                ADTypes.ForwardOrReverseMode
        )
        NonlinearSolveBase.select_reverse_mode_autodiff(prob, alg.autodiff)
    else
        NonlinearSolveBase.select_reverse_mode_autodiff(prob, alg.vjp_autodiff)
    end

    if verbose isa Bool
        if verbose
            verbose = NonlinearVerbosity()
        else
            verbose = NonlinearVerbosity(None())
        end
    elseif verbose isa AbstractVerbosityPreset
        verbose = NonlinearVerbosity(verbose)
    end

    # Enzyme cannot differentiate through FunctionWrappers' llvmcall.
    # Create unwrapped prob for all AD-related constructions when using Enzyme.
    _ad_prob = NonlinearSolveBase.maybe_unwrap_prob_for_enzyme(
        prob, alg.autodiff, alg.jvp_autodiff, alg.vjp_autodiff
    )

    timer = get_timer_output()
    @static_timeit timer "cache construction" begin
        u = Utils.maybe_unaliased(prob.u0, alias_u0)
        _validate_native_bounds(prob, alg, u)
        fu = Utils.evaluate_f(prob, u)
        @bb u_cache = copy(u)

        linsolve = NonlinearSolveBase.get_linear_solver(alg.descent)

        abstol, reltol,
            termination_cache = NonlinearSolveBase.init_termination_cache(
            prob, abstol, reltol, fu, u, termination_condition, Val(:regular)
        )
        linsolve_kwargs = merge((; verbose = verbose.linear_verbosity, abstol, reltol), linsolve_kwargs)

        difference_cache = if SciMLBase.allowsbounds(alg) &&
                _box_concrete_jacobian(alg, linsolve) &&
                _box_dense_ad(alg.autodiff) isa ADTypes.AutoFiniteDiff &&
                !SciMLBase.has_jac(_ad_prob.f) &&
                !(_ad_prob.f.jac_prototype isa SciMLOperators.AbstractSciMLOperator)
            lb, ub = _box_bounds(prob, u)
            _box_difference_cache(_ad_prob, fu, u, lb, ub, stats)
        else
            if SciMLBase.allowsbounds(alg) && !_box_concrete_jacobian(alg, linsolve) &&
                    _box_needs_difference_products(_ad_prob, alg)
                lb, ub = _box_bounds(prob, u)
                _ad_prob = _box_product_problem(_ad_prob, alg, fu, lb, ub, stats)
            end
            nothing
        end
        jac_cache = if difference_cache === nothing
            NonlinearSolveBase.construct_jacobian_cache(
                _ad_prob, alg, _ad_prob.f, fu, u, _ad_prob.p;
                stats, alg.autodiff, linsolve, alg.jvp_autodiff, alg.vjp_autodiff
            )
        else
            difference_cache
        end
        J = reused_jacobian(jac_cache, u)

        descent_cache = InternalAPI.init(
            prob, alg.descent, J, fu, u; stats, abstol, reltol, internalnorm,
            linsolve_kwargs, timer
        )
        du = SciMLBase.get_du(descent_cache)

        has_linesearch = alg.linesearch !== missing && alg.linesearch !== nothing
        has_trustregion = alg.trustregion !== missing && alg.trustregion !== nothing
        has_forcing = alg.forcing !== missing && alg.forcing !== nothing && !(u isa Number) && !(J isa Diagonal)

        if has_trustregion && has_linesearch
            error("TrustRegion and LineSearch methods are algorithmically incompatible.")
        end

        globalization = Val(:None)
        linesearch_cache = nothing
        trustregion_cache = nothing
        forcing_cache = nothing

        if has_trustregion
            NonlinearSolveBase.supports_trust_region(alg.descent) ||
                error("Trust Region not supported by $(alg.descent).")
            # Standardize AD tags so VecJac/JacVec operators use NonlinearSolveTag
            # when the function is wrapped by AutoSpecialize.
            _tr_vjp_ad = NonlinearSolveBase.standardize_forwarddiff_tag(
                alg.vjp_autodiff, _ad_prob
            )
            _tr_jvp_ad = NonlinearSolveBase.standardize_forwarddiff_tag(
                alg.jvp_autodiff, _ad_prob
            )
            trustregion_cache = InternalAPI.init(
                _ad_prob, alg.trustregion, _ad_prob.f, fu, u, _ad_prob.p;
                vjp_autodiff = _tr_vjp_ad, jvp_autodiff = _tr_jvp_ad,
                stats, internalnorm, abstol, reltol, kwargs...
            )
            globalization = Val(:TrustRegion)
        end

        if has_linesearch
            NonlinearSolveBase.supports_line_search(alg.descent) ||
                error("Line Search not supported by $(alg.descent).")
            # The line search only needs the directional derivative
            # ϕ'(α) = ⟨fu, J⋅δu⟩, a single JVP. Honor explicit derivative
            # backends first, then reuse an analytic Jacobian before falling back
            # to forward mode. Loading a reverse-mode AD package must not change
            # the behavior of an explicitly configured solver.
            ls_ad = if provided_jvp_autodiff
                alg.jvp_autodiff
            elseif provided_vjp_autodiff ||
                    ADTypes.mode(alg.autodiff) isa ADTypes.ReverseMode
                alg.vjp_autodiff
            elseif SciMLBase.has_jac(_ad_prob.f)
                nothing
            else
                alg.jvp_autodiff
            end
            _ls_ad = NonlinearSolveBase.standardize_forwarddiff_tag(ls_ad, _ad_prob)
            linesearch_cache = CommonSolve.init(
                _ad_prob, alg.linesearch, fu, u; stats, internalnorm,
                autodiff = _ls_ad, kwargs...
            )
            globalization = Val(:LineSearch)
        end

        if has_forcing
            forcing_cache = InternalAPI.init(
                _ad_prob, alg.forcing, _ad_prob.f, fu, u, _ad_prob.p; stats, internalnorm,
                autodiff = ifelse(
                    provided_jvp_autodiff, alg.jvp_autodiff, alg.vjp_autodiff
                ),
                verbose,
                kwargs...
            )
        end

        jacobian_reuse = resolve_jacobian_reuse(alg.jacobian_reuse, u)
        if ReactantCore.within_compile() && reuses_jacobian(jacobian_reuse)
            throw(ArgumentError("Reactant compilation requires jacobian_reuse = false when the Jacobian reuse policy is active."))
        end
        jacobian_reuse_cache = init_jacobian_reuse_cache(jacobian_reuse, J, fu, internalnorm)

        trace = NonlinearSolveBase.init_nonlinearsolve_trace(
            prob, alg, u, fu, J, du; kwargs...
        )

        cache = GeneralizedFirstOrderAlgorithmCache(
            fu, u, u_cache, prob.p, alg, prob, globalization,
            jac_cache, descent_cache, forcing_cache, jacobian_reuse_cache,
            linesearch_cache, trustregion_cache,
            stats, NonlinearSolveBase.maybe_traced(0), maxiters, maxtime,
            alg.max_shrink_times, timer, 0.0, true,
            jacobian_computed_at_construction(jac_cache), false, termination_cache, trace,
            NonlinearSolveBase.maybe_traced(ReturnCode.Default),
            NonlinearSolveBase.maybe_traced(false), kwargs,
            initializealg, verbose
        )
        NonlinearSolveBase.run_initialization!(cache)
    end

    return cache
end

function NonlinearSolveBase.supports_deferred_residual(
        cache::GeneralizedFirstOrderAlgorithmCache
    )
    # Only the unglobalized step ends on a residual evaluation whose sole purpose is to
    # prime the next step; a line search or trust region consumes the residual as it goes.
    cache.globalization isa Val{:None} || return false
    # A deferred step reports no displacement and reaches the termination check only when
    # the driver asks for the residual, so only a residual-only mode keeps its meaning.
    NonlinearSolveBase.residual_only_termination_mode(cache.termination_cache.mode) ||
        return false
    # The trace records the residual at the iterate the step landed on.
    return !NonlinearSolveBase.trace_is_active(cache.trace)
end

function _active_forcing_cache(cache, J)
    fc = cache.forcing_cache
    if fc === nothing || fc === missing || cache.u isa Number || J isa Diagonal
        return nothing
    end
    return fc
end

function NonlinearSolveBase.refresh_residual!(cache::GeneralizedFirstOrderAlgorithmCache)
    cache.fu_deferred || return nothing
    cache.fu_deferred = false
    Utils.evaluate_f!(cache, cache.u, cache.p)
    schedule_next_jacobian!(cache)
    fc = _active_forcing_cache(cache, nothing)
    fc !== nothing && post_step_forcing!(fc, nothing, cache.u, cache.fu, nothing, cache.nsteps)
    NonlinearSolveBase.check_and_update!(cache, cache.fu, cache.u, cache.u_cache)
    return nothing
end

# Called once the residual at a newly accepted iterate is available.
function schedule_next_jacobian!(cache::GeneralizedFirstOrderAlgorithmCache)
    ReactantCore.within_compile() && return nothing
    cache.make_new_jacobian = prepare_next_jacobian!(cache.jacobian_reuse_cache, cache.fu)
    return nothing
end

function InternalAPI.step!(
        cache::GeneralizedFirstOrderAlgorithmCache;
        recompute_jacobian::Union{Nothing, Bool} = nothing,
        evaluate_residual::Bool = true
    )
    # The descent has to be taken from the residual at the iterate it starts from, so an
    # outstanding deferral is settled here rather than left for the driver to remember.
    NonlinearSolveBase.refresh_residual!(cache)
    # `evaluate_residual` is a hint, not an instruction: a cache that cannot defer without
    # the deferral becoming observable ignores it.
    defer_residual = !evaluate_residual &&
        NonlinearSolveBase.supports_deferred_residual(cache)
    # A caller that pins the Jacobian owns that decision, so only a Jacobian the reuse
    # policy chose to retain is a candidate for the stale-Jacobian retry below.
    policy_driven = recompute_jacobian === nothing
    @static_timeit cache.timer "jacobian" begin
        new_jacobian = policy_driven ? cache.make_new_jacobian : recompute_jacobian
        # `u_cache` is compared because a polyalgorithm with `alias_u0 = true` shares `u`
        # between its subcaches, so an earlier subalgorithm may have moved it.
        reuse_initial = policy_driven && !ReactantCore.within_compile() &&
            cache.initial_jacobian_valid &&
            all(isequal.(cache.u, cache.u_cache)) &&
            jacobian_computed_at_construction(cache.jac_cache, cache.p)
        if new_jacobian && !reuse_initial
            J = cache.jac_cache(cache.u)
        else
            J = reused_jacobian(cache.jac_cache, cache.u)
        end
        cache.initial_jacobian_valid = false
    end
    new_jacobian && reset_jacobian_reuse!(cache.jacobian_reuse_cache, cache.fu)

    trust_region_retcode = _trust_region_retcode!(
        cache.trustregion_cache, J, cache.fu, cache.u
    )
    if trust_region_retcode != ReturnCode.Default
        cache.retcode = trust_region_retcode
        cache.force_stop = true
        return
    end

    forcing_cache = _active_forcing_cache(cache, J)
    has_forcing = forcing_cache !== nothing

    if has_forcing
        pre_step_forcing!(forcing_cache, cache.descent_cache, J, cache.u, cache.fu, cache.nsteps)
    end

    @static_timeit cache.timer "descent" begin
        if cache.trustregion_cache !== nothing &&
                hasfield(typeof(cache.trustregion_cache), :trust_region)
            descent_result = InternalAPI.solve!(
                cache.descent_cache, J, cache.fu, cache.u;
                new_jacobian, cache.trustregion_cache.trust_region, cache.kwargs...
            )
        else
            descent_result = InternalAPI.solve!(
                cache.descent_cache, J, cache.fu, cache.u; new_jacobian, cache.kwargs...
            )
        end
    end

    if ReactantCore.within_compile()
        cache.retcode = ifelse(descent_result.linsolve_success, cache.retcode, ReturnCode.InternalLinearSolveFailed)
        cache.force_stop = cache.force_stop | !descent_result.linsolve_success
    elseif !descent_result.linsolve_success
        if new_jacobian
            # Jacobian Information is current and linear solve failed terminate the solve
            cache.retcode = if hasfield(typeof(descent_result), :linsolve_retcode) &&
                    descent_result.linsolve_retcode === SINGULAR_RETCODE
                descent_result.linsolve_retcode
            else
                ReturnCode.InternalLinearSolveFailed
            end
            cache.force_stop = true
            return
        else
            # Jacobian Information is not current and linear solve failed, recompute it
            @SciMLMessage("Linear Solve Failed but Jacobian information is not current. Retrying with updated Jacobian. \
                Retrying with updated Jacobian.", cache.verbose, :linsolve_failed_noncurrent)
            # In the 2nd call the `new_jacobian` is guaranteed to be `true`.
            cache.make_new_jacobian = true
            InternalAPI.step!(cache; recompute_jacobian = true, evaluate_residual)
            return
        end
    end

    δu, descent_intermediates = descent_result.δu, descent_result.extras

    # `@trace if` expands to closures that box locals; keep it off the host path so
    # Trim/JET see ordinary branching. Under compile, success is a traced Bool.
    α = if ReactantCore.within_compile()
        _step_after_descent_traced!(
            cache, J, δu, descent_intermediates, descent_result.success,
            has_forcing, defer_residual, policy_driven
        )
    elseif descent_result.success
        _perform_first_order_step!(
            cache, J, δu, descent_intermediates, has_forcing, defer_residual, policy_driven
        )
    else
        _reject_first_order_descent!(cache)
        false
    end
    # The line search asked for a retry on a fresh Jacobian; that step already finished.
    α === nothing && return

    update_trace!(cache, α)
    @bb copyto!(cache.u_cache, cache.u)

    if ReactantCore.within_compile()
        # The termination check inside the step runs after the linear solve and can
        # overwrite its return code; the host returns before that check, so the
        # linear-solve failure keeps its return code here too.
        cache.retcode = ifelse(
            descent_result.linsolve_success, cache.retcode,
            ReturnCode.InternalLinearSolveFailed
        )
    end

    NonlinearSolveBase.callback_into_cache!(cache)

    return nothing
end

function _step_after_descent_traced!(
        cache, J, δu, descent_intermediates, success,
        has_forcing, defer_residual, policy_driven
    )
    α = NonlinearSolveBase.maybe_traced(false)
    ReactantCore.@trace track_numbers = false if success
        α = _perform_first_order_step!(
            cache, J, δu, descent_intermediates, has_forcing, defer_residual, policy_driven
        )
    else
        _reject_first_order_descent!(cache)
    end
    return α
end

function _reject_first_order_descent!(cache)
    ReactantCore.within_compile() && return nothing
    cache.make_new_jacobian = jacobian_is_stale(cache.jacobian_reuse_cache)
    return nothing
end

function _apply_accepted_trial_traced!(cache, u_new, accepted)
    ReactantCore.@trace track_numbers = false if accepted
        @bb copyto!(cache.u, u_new)
        cache.u = NonlinearSolveBase.apply_postcondition!!(cache.u, cache.u_cache, cache)
        Utils.evaluate_f!(cache, cache.u, cache.p)
    end
    return nothing
end

_trial_iterate!!(dest::Number, u, δu) = u + δu
function _trial_iterate!!(dest, u, δu)
    @bb @. dest = u + δu
    return dest
end

_accept_trial!!(old::Number, trial, accepted) = ifelse(accepted, trial, old)
function _accept_trial!!(old, trial, accepted)
    @bb @. old = ifelse(accepted, trial, old)
    return old
end

function _perform_first_order_step!(
        cache, J, δu, descent_intermediates, has_forcing, defer_residual, policy_driven
    )
    # Under Reactant acceptance is traced and cannot be branched on, so every step counts
    # as accepted for the Jacobian policy (which is switched off there anyway).
    accepted_step = false
    if cache.globalization isa Val{:LineSearch}
        @static_timeit cache.timer "linesearch" begin
            linesearch_sol = CommonSolve.solve!(cache.linesearch_cache, cache.u, δu)
            linesearch_failed = !SciMLBase.successful_retcode(linesearch_sol.retcode)
            α = linesearch_sol.step_size
        end
        if linesearch_failed && policy_driven &&
                jacobian_is_stale(cache.jacobian_reuse_cache)
            @SciMLMessage("Line Search Failed with stale Jacobian information. Retrying with updated Jacobian.", cache.verbose, :linsolve_failed_noncurrent)
            cache.make_new_jacobian = true
            InternalAPI.step!(cache; recompute_jacobian = true)
            return nothing
        elseif linesearch_failed
            cache.retcode = ReturnCode.InternalLineSearchFailed
            cache.force_stop = true
        end
        @static_timeit cache.timer "step" begin
            @bb axpy!(α, δu, cache.u)
            cache.u = NonlinearSolveBase.apply_postcondition!!(
                cache.u, cache.u_cache, cache
            )
            Utils.evaluate_f!(cache, cache.u, cache.p)
        end
        accepted_step = !linesearch_failed
    elseif cache.globalization isa Val{:TrustRegion}
        @static_timeit cache.timer "trustregion" begin
            tr_accepted, u_new,
                fu_new = InternalAPI.solve!(
                cache.trustregion_cache, J, cache.fu, cache.u, δu, descent_intermediates
            )
            if ReactantCore.within_compile()
                if NonlinearSolveBase.get_postcondition(cache) === nothing
                    cache.u = _accept_trial!!(cache.u, u_new, tr_accepted)
                    cache.fu = _accept_trial!!(cache.fu, fu_new, tr_accepted)
                else
                    _apply_accepted_trial_traced!(cache, u_new, tr_accepted)
                end
                α = tr_accepted
                # Jacobian reuse is disabled under compile; treat the step as accepted.
                accepted_step = true
                if hasfield(typeof(cache.trustregion_cache), :shrink_counter) &&
                        cache.max_shrink_times < typemax(Int)
                    exceeded = cache.trustregion_cache.shrink_counter > cache.max_shrink_times
                    cache.retcode = ifelse(
                        exceeded, ReturnCode.ShrinkThresholdExceeded, cache.retcode
                    )
                    cache.force_stop = exceeded | cache.force_stop
                end
            elseif tr_accepted
                @bb copyto!(cache.u, u_new)
                if NonlinearSolveBase.get_postcondition(cache) === nothing
                    @bb copyto!(cache.fu, fu_new)
                else
                    cache.u = NonlinearSolveBase.apply_postcondition!!(
                        cache.u, cache.u_cache, cache
                    )
                    Utils.evaluate_f!(cache, cache.u, cache.p)
                end
                α = true
                accepted_step = true
            else
                α = false
                cache.make_new_jacobian = jacobian_is_stale(cache.jacobian_reuse_cache)
            end
            if !ReactantCore.within_compile() &&
                    hasfield(typeof(cache.trustregion_cache), :shrink_counter) &&
                    cache.trustregion_cache.shrink_counter > cache.max_shrink_times
                cache.retcode = ReturnCode.ShrinkThresholdExceeded
                cache.force_stop = true
            end
        end
    elseif cache.globalization isa Val{:None}
        @static_timeit cache.timer "step" begin
            if cache.u isa Number
                cache.u += δu
            else
                @bb axpy!(1, δu, cache.u)
            end
            cache.u = NonlinearSolveBase.apply_postcondition!!(
                cache.u, cache.u_cache, cache
            )
            defer_residual || Utils.evaluate_f!(cache, cache.u, cache.p)
        end
        α = true
        accepted_step = true
    else
        error("Unknown Globalization Strategy: $(cache.globalization). Allowed values \
               are (:LineSearch, :TrustRegion, :None)")
    end
    if defer_residual
        cache.fu_deferred = true
    else
        accepted_step && schedule_next_jacobian!(cache)
        if has_forcing && (accepted_step || cache.globalization isa Val{:LineSearch})
            post_step_forcing!(
                cache.forcing_cache, J, cache.u, cache.fu, δu, cache.nsteps
            )
        end
        NonlinearSolveBase.check_and_update!(cache, cache.fu, cache.u, cache.u_cache)
    end
    return α
end

function _default_bounded_alg(prob, kwargs)
    return SobolMultistart(
        FastShortcutBoundedPolyalg(;
            must_support_postcondition = NonlinearSolveBase.get_postcondition(prob, kwargs) !== nothing
        )
    )
end

function SciMLBase.__init(prob::NonlinearLeastSquaresProblem, ::Nothing, args...; kwargs...)
    if prob.lb !== nothing || prob.ub !== nothing
        return SciMLBase.__init(
            prob, _default_bounded_alg(prob, kwargs), Val(:bounded_default), args...; kwargs...
        )
    end
    return SciMLBase.__init(
        prob, FastShortcutNLLSPolyalg(eltype(prob.u0)), args...; kwargs...
    )
end

function SciMLBase.__solve(
        prob::NonlinearLeastSquaresProblem, ::Nothing, args...; kwargs...
    )
    if prob.lb !== nothing || prob.ub !== nothing
        return SciMLBase.__solve(
            prob, _default_bounded_alg(prob, kwargs), Val(:bounded_default), args...; kwargs...
        )
    end
    return SciMLBase.__solve(
        prob, FastShortcutNLLSPolyalg(eltype(prob.u0)), args...; kwargs...
    )
end

function NonlinearSolveBase.initialization_alg(prob::NonlinearLeastSquaresProblem, autodiff)
    if prob.lb !== nothing || prob.ub !== nothing
        return SobolMultistart(
            FastShortcutBoundedPolyalg(;
                autodiff,
                must_support_postcondition = NonlinearSolveBase.get_postcondition(prob, (;)) !== nothing
            )
        )
    end
    return FastShortcutNLLSPolyalg(; autodiff)
end
