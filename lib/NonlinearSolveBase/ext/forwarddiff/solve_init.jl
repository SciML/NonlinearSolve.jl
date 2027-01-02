function _validate_reinit_dual_compat(
        cache_dual::Dual, in_d::Dual, kind::String, in_type
    )
    d_c = cache_dual
    d_in = in_d
    while d_in isa Dual
        while d_c isa Dual && !_same_tag(d_c, d_in)
            d_c = ForwardDiff.value(d_c)
        end
        if !(d_c isa Dual)
            throw(
                ArgumentError(
                    lazy"cannot reinitialize a cache with Dual tag $(typeof(cache_dual)) using $kind of type $(in_type)"
                )
            )
        end
        ni = _dual_npartials(d_in)
        nc = _dual_npartials(d_c)
        if ni != 0 && ni != nc
            throw(
                ArgumentError(
                    lazy"cannot reinitialize a cache with Dual tag $(typeof(cache_dual)) ($nc partials) using $kind of type $(in_type) ($ni partials)"
                )
            )
        end
        d_c = ForwardDiff.value(d_c)
        d_in = ForwardDiff.value(d_in)
    end
    return nothing
end

function InternalAPI.reinit!(
        cache::NonlinearSolveForwardDiffCache, args...;
        p = cache.p, u0 = nothing, u = nothing, abstol = nothing, reltol = nothing, kwargs...
    )
    p_d = _dual_zero(p)
    p_d isa _UnorderableDual && throw(
        ArgumentError(lazy"cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
    )
    p_d isa Dual && _validate_reinit_dual_compat(cache.dual, p_d, "parameters", typeof(p))
    has_p_tag = _has_tag_in_container(cache.dual, p)
    raw_values_p = has_p_tag ? _strip_duals(p) : p
    if has_p_tag
        _is_stripped(p, raw_values_p) || throw(
            ArgumentError(lazy"cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
        )
    end
    if has_p_tag && !cache.p_has_dual && !(p isa typeof(cache.p))
        throw(
            ArgumentError(
                lazy"cannot reinitialize a cache initialized with primal parameters of type $(typeof(cache.p)) using Dual-valued parameters of type $(typeof(p))"
            )
        )
    end
    # A Dual-free `p` lifts to the Dual container type with zero partials before stripping
    # so nested AD caches preserve the inner-Dual type of `cache.values_p`.
    dual_p = _lift_to_dual_p(cache.p, p)
    values_p = if dual_p === p && has_p_tag
        raw_values_p
    elseif !has_p_tag && !_has_tag_in_container(cache.dual, cache.values_p)
        _lift_to_dual_p(cache.values_p, raw_values_p)
    else
        d_p = _dual_zero(dual_p)
        d_strip = (d_p isa Dual && _same_tag(d_p, cache.dual)) ? d_p :
            _combine_dual(cache.dual, d_p)
        d_strip isa _UnorderableDual && throw(
            ArgumentError(lazy"cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
        )
        d_strip isa Dual ?
            (GC.@preserve dual_p _map_duals(StripDual{typeof(d_strip)}(), dual_p)) :
            dual_p
    end
    if typeof(values_p) !== typeof(cache.values_p)
        values_p = _lift_to_dual_p(cache.values_p, values_p)
    end
    if !(cache.cache isa NonlinearSolveForwardDiffCache) &&
            !(_dual_zero(cache.values_p) isa Dual) &&
            _dual_zero(values_p) isa Dual
        throw(
            ArgumentError(
                lazy"cannot reinitialize a cache with Dual tag $(typeof(cache.dual)) using parameters of type $(typeof(p))"
            )
        )
    end
    u0_state = u0 === nothing ? NonlinearSolveBase.get_u(cache.cache) : u0
    u0_d = _dual_zero(u0_state)
    u0_d isa _UnorderableDual && throw(
        ArgumentError(lazy"cannot strip ForwardDiff Duals from u0 of type $(typeof(u0_state))")
    )
    u0_d isa Dual && _validate_reinit_dual_compat(cache.dual, u0_d, "u0", typeof(u0_state))
    a = _primal_tol(abstol)
    r = _primal_tol(reltol)
    if cache.native isa Val{true}
        if u0_d isa Dual && !_same_tag(u0_d, cache.dual) &&
                _safe_promote_dual(typeof(cache.dual), typeof(u0_d)) !== typeof(cache.dual)
            throw(
                ArgumentError(
                    lazy"cannot reinitialize a cache with Dual tag $(typeof(cache.dual)) using u0 of type $(typeof(u0_state))"
                )
            )
        end
        state = _coerce_prob_u0(NonlinearSolveBase.get_u(cache.cache), u0_state)
        _invoke_with_tols(SciMLBase.reinit!, a, r, cache.cache, state; p = dual_p, kwargs...)
    elseif u0 === nothing && cache.cache isa NonlinearSolveForwardDiffCache
        _invoke_with_tols(SciMLBase.reinit!, a, r, cache.cache; p = values_p, kwargs...)
    else
        has_u0_tag = _has_tag_in_container(cache.dual, u0_state)
        if !has_u0_tag
            u0_d = _dual_zero(u0_state)
            if u0_d isa Dual &&
                    _safe_promote_dual(typeof(cache.dual), typeof(u0_d)) !== typeof(cache.dual)
                throw(
                    ArgumentError(
                        lazy"cannot reinitialize a cache with Dual tag $(typeof(cache.dual)) using u0 of type $(typeof(u0_state))"
                    )
                )
            end
        end
        u0_stripped = has_u0_tag ? _strip_duals(u0_state) : u0_state
        if has_u0_tag
            _is_stripped(u0_state, u0_stripped) || throw(
                ArgumentError(lazy"cannot strip ForwardDiff Duals from u0 of type $(typeof(u0_state))")
            )
        end
        u0_inner = u0_stripped
        if !(cache.cache isa NonlinearSolveForwardDiffCache) &&
                u0 !== nothing && !(cache.prob isa IntervalNonlinearProblem)
            inner_u = NonlinearSolveBase.get_u(cache.cache)
            if !(u0_stripped isa typeof(inner_u)) && (
                    (inner_u isa Number && u0_stripped isa Number) ||
                        (
                        inner_u isa AbstractArray && u0_stripped isa AbstractArray &&
                            typeof(inner_u).name.wrapper === typeof(u0_stripped).name.wrapper
                    )
                )
                u0_inner = _coerce_prob_u0(inner_u, u0_stripped)
            end
        end
        _invoke_with_tols(SciMLBase.reinit!, a, r, cache.cache, u0_inner; p = values_p, kwargs...)
    end
    cache.p = dual_p
    cache.values_p = values_p
    if !(cache.prob isa IntervalNonlinearProblem)
        prob_p = typeof(cache.prob.p) === typeof(dual_p) ? dual_p :
            (typeof(cache.prob.p) === typeof(values_p) ? values_p : cache.prob.p)
        prob_u0 = u0 === nothing ? cache.prob.u0 : _coerce_prob_u0(cache.prob.u0, u0)
        cache.prob = _replace_u0_p(cache.prob, prob_u0, prob_p)
        if u0 !== nothing
            u0_dual = _coerce_prob_u0(cache.u0_dual, u0)
            cache.u0_dual = cache.alias_u0 && u0_dual isa AbstractArray &&
                ArrayInterface.can_setindex(u0_dual) ? copy(u0_dual) : u0_dual
        end
    end
    return cache
end

function _valid_post_cache(c)
    c === nothing && return nothing
    c isa NonlinearSolveForwardDiffCache && return _valid_post_cache(c.cache)
    c isa NonlinearSolveBase.NonlinearSolveNoInitCache && return nothing
    if c isa NonlinearSolveBase.NonlinearSolvePolyAlgorithmCache
        if 1 <= c.current <= length(c.caches)
            return _valid_post_cache(c.caches[c.current])
        elseif 1 <= c.best <= length(c.caches)
            return _valid_post_cache(c.caches[c.best])
        end
        return nothing
    end
    return c
end

function CommonSolve.solve!(cache::NonlinearSolveForwardDiffCache)
    sol = solve!(cache.cache)
    u = cache.native isa Val{true} ? _strip_duals(sol.u) : sol.u
    post_cache = if cache.native isa Val{true}
        vc = _valid_post_cache(cache.cache)
        if vc === nothing
            nothing
        else
            _PostconditionSolutionCache(
                u, _strip_duals(NonlinearSolveBase.get_fu(vc)),
                NonlinearSolveBase.get_nsteps(vc),
                _primal_tol(NonlinearSolveBase.get_abstol(vc)),
                _primal_tol(NonlinearSolveBase.get_reltol(vc)),
            )
        end
    else
        _valid_post_cache(cache.cache)
    end
    return _build_dual_solution(
        cache.prob, cache.alg, sol, cache.p, cache.values_p, cache.dual, u;
        alias_u0 = cache.alias_u0, postcondition = cache.postcondition,
        post_cache, u0_ad = cache.u0_dual
    )
end

# Interception hooks called with the problem as the user passed it, along with any `u0`/`p`
# overrides. They return `nothing` for problems without Duals, and for Duals in objects
# that cannot be rebuilt. `primal` solves or initializes the problem once it is Dual-free.
const InterceptedProblem = Union{
    NonlinearProblem, ImmutableNonlinearProblem, NonlinearLeastSquaresProblem,
}

# The problem with its conditioned residual (for sensitivities) and its primal counterpart,
# or `nothing` if the Duals of `d` cannot be separated. `initialization_data` can compute
# `u0` and `p` from the Dual `p`, so it runs first and is then dropped. The solver conditions
# the primal problem itself.
struct _FallbackInitialized{P}
    prob::P
end

function _refresh_dual(d, ad_prob)
    d_out = _problem_outer_dual(ad_prob, d)
    return d_out isa Dual ? d_out : d
end

@inline function _is_symbolic_p_override(p, prob_p)
    return (p isa AbstractDict || p isa AbstractArray{<:Pair} || p isa Tuple{Vararg{Pair}}) &&
        !(prob_p isa AbstractDict)
end

@inline function _candidate_dual(prob, p)
    d = _dual_zero(p)
    d isa Dual && return d
    if p !== prob.p && _is_symbolic_p_override(p, prob.p)
        d = _dual_zero(prob.p)
        d isa Dual && return d
    end
    return _dual_zero_bounds(prob)
end

function _function_has_duals(f)
    raw_f = is_fw_wrapped(f.f) ? NonlinearSolveBase.get_raw_f(f.f) : f.f
    _has_duals(raw_f) && return true
    T = typeof(f)
    if hasfield(T, :jac) && (jac = getfield(f, :jac)) !== nothing && _has_duals(jac)
        return true
    end
    if hasfield(T, :jvp) && (jvp = getfield(f, :jvp)) !== nothing && _has_duals(jvp)
        return true
    end
    if hasfield(T, :vjp) && (vjp = getfield(f, :vjp)) !== nothing && _has_duals(vjp)
        return true
    end
    if hasfield(T, :hess) && (hess = getfield(f, :hess)) !== nothing && _has_duals(hess)
        return true
    end
    return false
end

function _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    u0 !== nothing && d isa Dual || return nothing
    if u0 === prob.u0
        ForwardDiff.can_dual(eltype(u0)) || return nothing
    end
    if u0 !== prob.u0 || p !== prob.p
        prob = _replace_u0_p(prob, u0, p)
        ForwardDiff.can_dual(eltype(prob.u0)) || return nothing
        (_dual_zero(prob.p) isa Dual || _dual_zero_bounds(prob) isa Dual) || return nothing
    end
    _function_has_duals(prob.f) && return nothing
    precond = get(
        kwargs, :precondition,
        has_kwargs(prob) ? get(prob.kwargs, :precondition, nothing) : nothing
    )
    precond !== nothing && _has_duals(precond) && return nothing
    post = NonlinearSolveBase.get_postcondition(prob, kwargs)
    post !== nothing && _has_duals(post) && return nothing
    did_init = false
    if SciMLBase.has_initialization_data(prob.f)
        abstol = get(kwargs, :abstol, nothing)
        reltol = get(kwargs, :reltol, nothing)
        prob, success = NonlinearSolveBase.run_initialization!(
            prob, initializealg, prob; abstol, reltol
        )
        prob = _without_initialization(prob)
        did_init = true
        success || return NonlinearSolveBase.transform_conditioned_problem(prob, kwargs), nothing
    end
    ad_prob = NonlinearSolveBase.transform_conditioned_problem(prob, kwargs)
    if _function_has_duals(ad_prob.f)
        return did_init ? _FallbackInitialized(prob) : nothing
    end
    newprob = _primal_problem(prob, d)
    if newprob === nothing || !ForwardDiff.can_dual(eltype(newprob.u0))
        return did_init ? _FallbackInitialized(prob) : nothing
    end
    return ad_prob, newprob
end

# `remake` would restore the data from the original problem.
_without_initialization(prob) = @set prob.f.initialization_data = nothing
function _without_initialization(prob::ImmutableNonlinearProblem)
    f = prob.f
    return ImmutableNonlinearProblem{SciMLBase.isinplace(prob)}(
        (@set f.initialization_data = nothing), prob.u0, prob.p, prob.problem_type;
        prob.kwargs...
    )
end

@inline _can_dual_type(::Type{T}) where {T} =
    isconcretetype(T) ? ForwardDiff.can_dual(T) : true
@inline _can_dual_type(::Type{Dual{T, V, N}}) where {T, V, N} = _can_dual_type(V)
@inline _can_dual_state(u::Number) = _can_dual_type(typeof(u))
@inline _can_dual_state(u::AbstractArray) = _can_dual_type(eltype(u))
@inline _can_dual_state(::Any) = true

function InternalAPI.forwarddiff_solve(
        prob::InterceptedProblem, args...; primal::F = solve, u0 = prob.u0, p = prob.p,
        initializealg = get(prob.kwargs, :initializealg, NonlinearSolveBase.NonlinearSolveDefaultInit()),
        kwargs...
    ) where {F}
    d = _candidate_dual(prob, p)
    probs = _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    probs === nothing && return nothing
    probs isa _FallbackInitialized &&
        return _call_primal_tols(
        primal, probs.prob, args...; initializealg = SciMLBase.NoInit(), kwargs...
    )
    ad_prob, newprob = probs
    d = _refresh_dual(d, ad_prob)
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    if newprob === nothing
        failed_primal = _primal_problem(ad_prob)
        eval_prob = failed_primal === nothing ? ad_prob : failed_primal
        while _has_duals(eval_prob.p) || _has_duals(eval_prob.u0)
            next_prob = _primal_problem(eval_prob)
            next_prob === nothing && break
            eval_prob = next_prob
        end
        resid = if SciMLBase.isinplace(eval_prob)
            proto = eval_prob.f.resid_prototype === nothing ? eval_prob.u0 :
                eval_prob.f.resid_prototype
            d_ep = _dual_zero(eval_prob.p)
            E_pr = eltype(proto)
            E_u = eltype(eval_prob.u0)
            T_fu = _safe_promote_type_or_unord(E_pr, E_u)
            if d_ep isa Dual && T_fu !== _UnorderableDual
                T_fu = _safe_promote_type_or_unord(T_fu, typeof(d_ep))
            end
            T_fu === _UnorderableDual && (T_fu = Any)
            fu = _is_concrete_num_type(T_fu) ? Utils.safe_similar(proto, T_fu) : similar(proto, T_fu)
            eval_prob.f(fu, eval_prob.u0, eval_prob.p)
            fu
        else
            eval_prob.f(eval_prob.u0, eval_prob.p)
        end
        u_out = failed_primal === nothing ? ad_prob.u0 : _lift_u0_to_dual(ad_prob.u0, d)
        return SciMLBase.build_solution(
            ad_prob, alg_in, u_out, resid;
            retcode = SciMLBase.ReturnCode.InitialFailure
        )
    end
    sol = _run_primal(primal, solve, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    if !_can_dual_state(sol.u)
        SciMLBase.has_initialization_data(prob.f) || return nothing
        kw_no_pre = haskey(kwargs, :precondition) ? (; kwargs..., precondition = nothing) : kwargs
        return _call_primal_tols(
            primal, ad_prob, args...;
            initializealg = SciMLBase.NoInit(), kw_no_pre...
        )
    end
    alg = alg_in === nothing ? sol.alg : alg_in
    return _build_dual_solution(
        ad_prob, alg, sol, ad_prob.p, newprob.p, d;
        alias_u0 = _alias_u0(prob, kwargs),
        postcondition = NonlinearSolveBase.get_postcondition(prob, kwargs),
        abstol = _primal_tol(get(kwargs, :abstol, nothing)),
        reltol = _primal_tol(get(kwargs, :reltol, nothing))
    )
end

function InternalAPI.forwarddiff_solve(
        prob::SciMLBase.SteadyStateProblem, args...; primal::F = solve,
        u0 = prob.u0, p = prob.p, kwargs...
    ) where {F}
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    (alg_in === nothing || alg_in isa SciMLBase.AbstractNonlinearAlgorithm) || return nothing
    d = _candidate_dual(prob, p)
    d isa Dual || return nothing
    nlprob = NonlinearProblem(prob)
    return InternalAPI.forwarddiff_solve(
        nlprob, args...; primal, u0 = u0 === prob.u0 ? nlprob.u0 : u0,
        p = p === prob.p ? nlprob.p : p, kwargs...
    )
end


# `init` requires a `u0`, so `IntervalNonlinearProblem` only supports `solve`. Duals only in
# `u0` keep the native cache, whose iterates `step!` exposes. Non-quasi-Newton solvers with
# ordered tuple or `NamedTuple` parameter tags also retain native Dual stepping.
function _set_initial_failure!(cache)
    c = cache
    while c isa NonlinearSolveForwardDiffCache
        c = c.cache
    end
    isdefined(c, :retcode) && (c.retcode = SciMLBase.ReturnCode.InitialFailure)
    return cache
end

function InternalAPI.forwarddiff_init(
        prob::InterceptedProblem, args...; primal::F = init, u0 = prob.u0, p = prob.p,
        initializealg = get(prob.kwargs, :initializealg, NonlinearSolveBase.NonlinearSolveDefaultInit()),
        kwargs...
    ) where {F}
    d = _candidate_dual(prob, p)
    probs = _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    probs === nothing && return nothing
    probs isa _FallbackInitialized &&
        return _call_primal_tols(
        primal, probs.prob, args...; initializealg = SciMLBase.NoInit(), kwargs...
    )
    ad_prob, newprob = probs
    d = _refresh_dual(d, ad_prob)
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    alias_u0 = _alias_u0(prob, kwargs)
    postcondition = NonlinearSolveBase.get_postcondition(prob, kwargs)
    u0_dual = _lift_u0_to_dual(ad_prob.u0, d, alias_u0)
    p_has_dual = _has_tag_in_container(d, ad_prob.p)
    if newprob === nothing
        failed_primal = _primal_problem(ad_prob)
        if failed_primal === nothing
            cache = _call_primal_tols(
                primal, ad_prob, args...; initializealg = SciMLBase.NoInit(), kwargs...
            )
            return _set_initial_failure!(cache)
        end
        cache = _run_primal(
            primal, init, failed_primal, args...;
            initializealg = SciMLBase.NoInit(), kwargs...
        )
        _set_initial_failure!(cache)
        alg = alg_in === nothing ? cache.alg : alg_in
        return NonlinearSolveForwardDiffCache(
            cache, ad_prob, alg, ad_prob.p, failed_primal.p, nothing, d,
            Val(false), alias_u0, postcondition, u0_dual, p_has_dual
        )
    end
    unbounded = !hasproperty(ad_prob, :lb) || (ad_prob.lb === nothing && ad_prob.ub === nothing)
    supports_native = _supports_native_dual_stepping(alg_in)
    has_custom_linsolve = supports_native && _has_custom_linsolve(alg_in)
    has_custom_ad_tag = supports_native && _has_custom_ad_tag(alg_in)
    E_u0 = eltype(newprob.u0)
    target_dual = _safe_promote_type_or_unord(E_u0, typeof(d))
    has_incompatible_jac_prototype = hasfield(typeof(ad_prob.f), :jac_prototype) &&
        ad_prob.f.jac_prototype !== nothing &&
        eltype(ad_prob.f.jac_prototype) !== target_dual
    has_incompatible_resid_prototype = hasfield(typeof(ad_prob.f), :resid_prototype) &&
        ad_prob.f.resid_prototype !== nothing &&
        eltype(ad_prob.f.resid_prototype) !== target_dual
    native = primal !== init && prob isa NonlinearProblem &&
        target_dual !== _UnorderableDual &&
        unbounded && !has_custom_linsolve && !has_custom_ad_tag &&
        !has_incompatible_jac_prototype && !has_incompatible_resid_prototype &&
        ad_prob.p isa Union{NamedTuple, Tuple} &&
        _static_dual_type(ad_prob.p) === typeof(d) &&
        !_has_step_range(ad_prob.p) &&
        (eltype(ad_prob.u0) === target_dual || eltype(SciMLBase.promote_u0(ad_prob.u0, ad_prob.p, nothing)) === target_dual) &&
        _native_parameter_tag(d) &&
        typeof(ForwardDiff.value(d)) === eltype(newprob.u0) &&
        supports_native
    if native
        # Prime `T_param` before `T_jac` so `tagcount` orders `T_param ≺ T_jac`.
        T_param = _dual_tag(d)
        T_jac = ForwardDiff.Tag{typeof(ad_prob.f), target_dual}
        native = _tag_precedes(T_param, T_jac)
    end
    if native
        inner_prob = alias_u0 && ad_prob.u0 isa AbstractArray &&
            ArrayInterface.can_setindex(ad_prob.u0) ?
            _replace_u0_p(ad_prob, copy(ad_prob.u0), ad_prob.p) : ad_prob
        cache = _call_primal_tols(
            primal, inner_prob, args...; initializealg = SciMLBase.NoInit(), kwargs...
        )
        if cache isa NonlinearSolveBase.NonlinearSolveNoInitCache
            primal_cache = _run_primal(
                primal, init, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...
            )
            alg = alg_in === nothing ? primal_cache.alg : alg_in
            return NonlinearSolveForwardDiffCache(
                primal_cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
                Val(false), alias_u0, postcondition, u0_dual, p_has_dual
            )
        end
        alg = alg_in === nothing ? cache.alg : alg_in
        return NonlinearSolveForwardDiffCache(
            cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
            Val(true), alias_u0, postcondition, u0_dual, p_has_dual
        )
    end
    cache = _run_primal(
        primal, init, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...
    )
    alg = alg_in === nothing ? cache.alg : alg_in
    return NonlinearSolveForwardDiffCache(
        cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
        Val(false), alias_u0, postcondition, u0_dual, p_has_dual
    )
end

function InternalAPI.forwarddiff_init(
        prob::SciMLBase.SteadyStateProblem, args...; primal::F = init,
        u0 = prob.u0, p = prob.p, kwargs...
    ) where {F}
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    (alg_in === nothing || alg_in isa SciMLBase.AbstractNonlinearAlgorithm) || return nothing
    d = _candidate_dual(prob, p)
    d isa Dual || return nothing
    nlprob = NonlinearProblem(prob)
    return InternalAPI.forwarddiff_init(
        nlprob, args...; primal, u0 = u0 === prob.u0 ? nlprob.u0 : u0,
        p = p === prob.p ? nlprob.p : p, kwargs...
    )
end

@inline NonlinearSolveBase.pickchunksize(x) = pickchunksize(length(x))
@inline NonlinearSolveBase.pickchunksize(x::Int) = ForwardDiff.pickchunksize(x)

# Precompile common Dual number operations to reduce first-solve latency.
# Nonlinear solvers compute Jacobians via ForwardDiff, triggering compilation of
# Dual arithmetic, broadcast, and SubArray patterns at runtime. Exercising these
# patterns here moves that overhead to precompile time.
# NonlinearSolveTag and dualT are already defined at the top of this extension.

import PrecompileTools
PrecompileTools.@compile_workload begin
    # Scalar operations on Dual numbers (arithmetic, math functions, comparisons)
    d1 = dualT(1.0, ForwardDiff.Partials((0.5,)))
    d2 = dualT(2.0, ForwardDiff.Partials((1.0,)))
    s = 3.14

    # Arithmetic: Dual-Dual and Dual-scalar
    d1 + d2
    d1 - d2
    d1 * d2
    d1 / d2
    d1 + s
    s + d1
    d1 - s
    s - d1
    d1 * s
    s * d1
    d1 / s
    s / d1
    -d1
    abs(d1)

    # Powers and roots
    d1^2
    d1^3
    d2^0.5
    sqrt(d2)
    cbrt(d2)

    # Transcendental functions
    exp(d1)
    log(d2)
    sin(d1)
    cos(d1)
    tan(d1)
    asin(dualT(0.5, ForwardDiff.Partials((1.0,))))
    acos(dualT(0.5, ForwardDiff.Partials((1.0,))))
    atan(d1)
    atan(d1, d2)
    sinh(d1)
    cosh(d1)
    tanh(d1)

    # Comparisons and predicates
    d1 < d2
    d1 > d2
    d1 <= d2
    d1 >= d2
    d1 == d2
    isnan(d1)
    isinf(d1)
    isfinite(d1)

    # min/max (used in convergence checks, damping)
    min(d1, d2)
    max(d1, d2)
    min(d1, s)
    max(d1, s)

    # Conversion and promotion
    zero(dualT)
    one(dualT)
    float(d1)
    ForwardDiff.value(d1)
    ForwardDiff.partials(d1)

    # Array operations on Vector{dualT}
    v1 = [d1, d2, dualT(0.0, ForwardDiff.Partials((0.0,)))]
    v2 = [d2, d1, dualT(1.0, ForwardDiff.Partials((0.1,)))]

    # Basic array ops
    v1 + v2
    v1 - v2
    v1 .* v2
    v1 ./ v2
    s .* v1
    v1 .+ s
    v1 .- s
    v1 .^ 2
    v1 .^ 0.5

    # In-place array operations
    out = similar(v1)
    out .= v1 .+ v2
    out .= v1 .- v2
    out .= v1 .* v2
    out .= s .* v1
    out .= v1 .* s .+ v2
    out .= v1 .* s .- v2 .* s

    # Reductions (used in norm calculations, convergence checks)
    sum(v1)
    sum(abs2, v1)
    maximum(abs, v1)

    # LinearAlgebra operations
    dot(v1, v2)
    norm(v1)
    norm(v1, Inf)
    norm(v1, 1)

    # copy / fill
    copy(v1)
    fill!(out, zero(dualT))

    # SubArray broadcast operations for Float64 and Dual types.
    # Nonlinear functions that use @view with broadcast (e.g. residual computations
    # on subsets of state) trigger compilation of deeply-nested Broadcasted types
    # for SubArray at runtime. Exercising common patterns here moves that
    # compilation from first-solve to precompile time.
    for T in (Float64, dualT)
        x = zeros(T, 6)
        dx = zeros(T, 6)
        sv1 = @view x[1:2]
        sv2 = @view x[3:4]
        sv3 = @view x[5:6]
        dsv1 = @view dx[1:2]
        dsv2 = @view dx[3:4]
        dsv3 = @view dx[5:6]
        k = 0.04

        # Common broadcast patterns from nonlinear residual functions
        # Pattern 1a: dst .= -k .* src1 .+ k .* src2 .* src3
        dsv1 .= .-k .* sv1 .+ k .* sv2 .* sv3
        # Pattern 1b: dst .= k .* src1 .+ k .* src2 .* src3
        dsv1 .= k .* sv1 .+ k .* sv2 .* sv3
        # Pattern 2: dst .= k .* src1 .- k .* src2 .^ 2 .- k .* src2 .* src3
        dsv2 .= k .* sv1 .- k .* sv2 .^ 2 .- k .* sv2 .* sv3
        # Pattern 3: dst .= k .* src .^ 2
        dsv3 .= k .* sv2 .^ 2

        # Additional SubArray patterns
        # Simple assignment and scaling
        dsv1 .= sv1
        dsv1 .= k .* sv1
        dsv1 .= sv1 .+ sv2
        dsv1 .= sv1 .- sv2
        dsv1 .= sv1 .* sv2
        # Negation patterns
        dsv1 .= .-sv1
        dsv1 .= .-sv1 .+ sv2
    end
end
