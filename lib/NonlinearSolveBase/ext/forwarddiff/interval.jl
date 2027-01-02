_strip_all_duals(x::Dual) = _strip_all_duals(ForwardDiff.value(x))
_strip_all_duals(x::Complex) = Complex(_strip_all_duals(real(x)), _strip_all_duals(imag(x)))
_strip_all_duals(x) = x

function _unwrap_interval_source(f, p)
    raw = f isa SciMLBase.AbstractSciMLFunction ? f.f : f
    while raw isa _StrippedIntervalF
        p = raw.p
        raw = raw.f
        raw isa SciMLBase.AbstractSciMLFunction && (raw = raw.f)
    end
    return raw, p
end

function _strip_tspan_only_duals(u::Dual, d_p, d_f)
    T = _dual_tag(u)
    (_has_dual_tag(T, typeof(d_p)) || _has_dual_tag(T, typeof(d_f))) && return u
    return _strip_tspan_only_duals(ForwardDiff.value(u), d_p, d_f)
end
_strip_tspan_only_duals(u, _, _) = u

_strip_tag(::Dual{T}, x::Dual{T}) where {T} = ForwardDiff.value(x)
_strip_tag(::Dual{T}, x) where {T} = x

_same_tag(::Dual{T}, ::Dual{T}) where {T} = true
_same_tag(_, _) = false

@inline _interval_endpoints(tspan::Tuple{Any, Any}) = tspan

function _interval_endpoints(tspan)
    it = iterate(tspan)
    it === nothing && return nothing
    t1, st = it
    it = iterate(tspan, st)
    it === nothing && return nothing
    t2, st = it
    iterate(tspan, st) === nothing || return nothing
    return t1, t2
end

function _refine_interval_slope(slope_at::F, h0::U, tol::U) where {F, U <: AbstractFloat}
    h = h0
    prev = nothing
    best_slope = nothing
    best_rel = U(Inf)
    for _ in 1:24
        slope = slope_at(h)
        slope === nothing && break
        if isfinite(slope)
            if prev !== nothing
                scale = max(abs(slope), abs(prev))
                rel = iszero(scale) ? zero(U) :
                    U(_strip_all_duals(abs(slope - prev) / scale))
                if rel ≤ tol
                    return slope, rel, true
                end
                if rel < best_rel
                    best_rel = rel
                    best_slope = slope
                elseif best_rel < U(0.1) && rel > 2 * best_rel
                    return best_slope, best_rel, false
                end
            else
                best_slope = slope
            end
            prev = slope
        end
        h_next = h / 2
        h_next ≤ zero(U) && break
        h = h_next
    end
    return best_slope, best_rel, false
end

# Finite-difference ∂f/∂t at a root, using only samples inside `[t_lo, t_hi]` when the root
# lies within the bracket. The first step follows the local root scale, then shrinks until
# consecutive slopes agree or relative disagreement starts growing from cancellation. Time
# arguments stay free of the active AD tag so interpolants keep their floating-point buffers
# while nested outer Dual tags still propagate through `u`.
@inline function _needs_outer_t_wrap(
        ::Type{D_outer}, ::Type{Dt}
    ) where {D_outer <: Dual, Dt <: Dual}
    T = D_outer.parameters[1]
    Dt.parameters[1] === T && return true
    P = _safe_promote_dual(D_outer, Dt)
    return P === _UnorderableDual || P.parameters[1] !== T
end

@inline _wrap_interval_t(::Dual{T, V, N}, t) where {T, V, N} =
    Dual{T}(t, _zero_partials_val(t, Val(N)))

@inline function _all_finite_number(x::Dual)
    return _all_finite_number(ForwardDiff.value(x)) &&
        all(_all_finite_number, ForwardDiff.partials(x))
end
@inline function _all_finite_number(x::Complex)
    return _all_finite_number(real(x)) && _all_finite_number(imag(x))
end
@inline _all_finite_number(x::Real) = isfinite(x)

function _interval_time_derivative(f_orig, p, u, f_at_root, t_lo, t_hi)
    u_val = float(_strip_all_duals(u))
    U = typeof(u_val)
    uu = float(u)
    lo_val = U(_strip_all_duals(t_lo))
    hi_val = U(_strip_all_duals(t_hi))
    scale = max(abs(u_val), one(U))
    tol = sqrt(eps(U))
    wrap_t = u isa Dual && _needs_outer_t_wrap(typeof(f_at_root), typeof(u))
    eval_f(t) = _strip_tag(
        f_at_root,
        f_orig(wrap_t ? _wrap_interval_t(f_at_root, t) : t, p),
    )

    # Unbracketed solvers (e.g. `Muller`) can converge outside `[lo_val, hi_val]`.
    if u_val < lo_val || u_val > hi_val
        h0 = cbrt(eps(U)) * scale
        slope, _, _ = _refine_interval_slope(h0, tol) do h
            (u_val - h == u_val || u_val + h == u_val) && return nothing
            t_m = uu - h
            t_p = uu + h
            return (eval_f(t_p) - eval_f(t_m)) / (t_p - t_m)
        end
        return slope === nothing ? zero(U) : slope
    end

    room_lo = u_val - lo_val
    room_hi = hi_val - u_val
    c_slope = nothing
    c_rel = U(Inf)
    if room_lo > zero(U) && room_hi > zero(U)
        h0 = min(cbrt(eps(U)) * scale, room_lo, room_hi)
        c_slope, c_rel, converged = _refine_interval_slope(h0, tol) do h
            (
                u_val - h == u_val || u_val + h == u_val ||
                    u_val - h < lo_val || u_val + h > hi_val
            ) && return nothing
            t_m = uu - h
            t_p = uu + h
            return (eval_f(t_p) - eval_f(t_m)) / (t_p - t_m)
        end
        if converged && c_slope !== nothing && !iszero(c_slope) && isfinite(c_slope)
            return c_slope
        end
    end

    inward_room = max(room_lo, room_hi)
    f0 = _strip_tag(f_at_root, f_at_root)
    best = (c_slope !== nothing && !iszero(c_slope) && isfinite(c_slope)) ? c_slope : nothing
    if inward_room > zero(U)
        direction = room_hi ≥ room_lo ? one(U) : -one(U)
        h0 = min(sqrt(eps(U)) * scale, inward_room)
        o_slope, o_rel, converged = _refine_interval_slope(h0, tol) do h
            t_val = u_val + direction * h
            (t_val == u_val || t_val < lo_val || t_val > hi_val) && return nothing
            t_step = uu + direction * h
            return (eval_f(t_step) - f0) / (t_step - uu)
        end
        if o_slope !== nothing && !iszero(o_slope) && isfinite(o_slope)
            (converged || best === nothing || o_rel < c_rel) && return o_slope
        end
    end
    best !== nothing && return best

    # Zero-width degenerate bracket (`t_lo == t_hi`) or adjacent-float bracket where all
    # in-bracket samples rounded to zero: fall back to a one-sided backward secant step.
    delta = sqrt(eps(U)) * scale
    t_other = uu - delta
    f_other = try
        eval_f(t_other)
    catch e
        e isa DomainError || rethrow()
        t_other = uu + delta
        eval_f(t_other)
    end
    return (f_other - f0) / (t_other - uu)
end

@inline function _run_primal_with_alg(
        primal::F, newprob, alg_fd, rest_args...; alg = nothing, kwargs...
    ) where {F}
    return _run_primal(primal, solve, newprob, alg_fd, rest_args...; kwargs...)
end

@noinline function _interval_secant_solve_nested(
        primal::F, @nospecialize(newprob::IntervalNonlinearProblem),
        @nospecialize(d_val::Dual), st1, st2, @nospecialize(input_d_inner), args...;
        kwargs...
    ) where {F}
    return Base.invokelatest(
        _interval_secant_solve, primal, newprob, d_val, st1, st2, input_d_inner, args...;
        kwargs...
    )
end

@inline function _interval_div_partials(u, f_at_root::Dual{T, V, N}, dfdt) where {T, V, N}
    if isconcretetype(V) && isconcretetype(typeof(dfdt))
        return -ForwardDiff.partials(f_at_root) / dfdt
    end
    return _make_partials(
        typeof(u), map(p -> -p / dfdt, Tuple(ForwardDiff.partials(f_at_root)))
    )
end

function _interval_secant_solve(
        primal::F, prob::IntervalNonlinearProblem, d::Dual{T, V, N}, t1, t2, input_d, args...;
        kwargs...
    ) where {F, T, V, N}
    f_orig = prob.f
    # Unwrap `IntervalNonlinearFunction` so `newprob` avoids nested function wrappers,
    # keeping Julia 1.10 inference and zero-allocation fast paths intact.
    raw_f = f_orig isa SciMLBase.AbstractSciMLFunction ? f_orig.f : f_orig
    # `p` may hold Duals, so it is captured instead of passed as a parameter.
    f_stripped = _StrippedIntervalF{T, N}(raw_f, prob.p)
    jac_stripped = SciMLBase.has_jac(f_orig) ?
        _StrippedIntervalF{T, N}(f_orig.jac, prob.p) : nothing
    st1, st2 = _strip_tag(d, t1), _strip_tag(d, t2)
    t_lo, t_hi = minmax(st1, st2)
    newprob = IntervalNonlinearProblem{false}(
        IntervalNonlinearFunction{false}(f_stripped; jac = jac_stripped), (st1, st2);
        prob.kwargs...
    )
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    # NewtonBracket carries both `autodiff` and `alg`: without `jac` and with default
    # `autodiff === nothing`, use `AutoFiniteDiff()` so Newton steps stay active without
    # sending a foreign Dual tag into a closure that captures Duals or requires real `t`.
    is_newton_bracket = alg_in !== nothing && hasfield(typeof(alg_in), :autodiff) &&
        hasfield(typeof(alg_in), :alg)
    d_val = ForwardDiff.value(d)
    sol = if !(isconcretetype(V) && !(V <: Dual)) && d_val isa Dual
        input_d_inner = input_d isa Dual ? _strip_tag(d, input_d) : false
        _interval_secant_solve_nested(
            primal, newprob, d_val, st1, st2, input_d_inner, args...; kwargs...
        )
    elseif is_newton_bracket && jac_stripped === nothing && alg_in.autodiff === nothing
        alg_fd = @set alg_in.autodiff = ADTypes.AutoFiniteDiff()
        rest_args = length(args) > 1 ? Base.tail(args) : ()
        _run_primal_with_alg(primal, newprob, alg_fd, rest_args...; kwargs...)
    else
        _run_primal(primal, solve, newprob, args...; kwargs...)
    end
    (sol === nothing || !_can_dual_state(sol.u)) && return nothing
    u = sol.u
    u_stripped = u
    u_eval = u
    has_T_in_src = true
    if u isa Dual
        src_f, src_p = _unwrap_interval_source(_unwrap_f(prob).f, prob.p)
        d_src_p = _dual_zero(src_p)
        d_src_f = _dual_zero(src_f)
        has_T_in_src = _has_dual_tag(T, typeof(d_src_p)) ||
            _has_dual_tag(T, typeof(d_src_f))
        u_stripped = _strip_tspan_only_duals(u, d_src_p, d_src_f)
        u_eval = u_stripped isa Dual && _needs_outer_t_wrap(typeof(d), typeof(u_stripped)) ?
            Dual{T}(u_stripped, _zero_partials_val(u_stripped, Val(N))) : u_stripped
    end
    f_at_root = if !has_T_in_src && u_eval isa Dual
        f_probe = f_orig(_strip_all_duals(u_stripped), prob.p)
        _same_tag(d, f_probe) ? f_orig(u_eval, prob.p) : f_probe
    else
        f_orig(u_eval, prob.p)
    end
    alg = alg_in === nothing ? sol.alg : alg_in
    if _same_tag(d, f_at_root)
        partials = if sol.retcode == SciMLBase.ReturnCode.InitialFailure ||
                _dual_npartials(f_at_root) == 0
            _zero_partials(u, f_at_root)
        else
            # Non-NewtonBracket bracketing methods ignore `jac` by contract.
            dfdt = (is_newton_bracket && jac_stripped !== nothing) ?
                _strip_tag(f_at_root, f_orig.jac(u_eval, prob.p)) :
                _interval_time_derivative(f_orig, prob.p, u_stripped, f_at_root, t_lo, t_hi)
            (!iszero(_strip_all_duals(dfdt)) && _all_finite_number(dfdt)) ?
                _interval_div_partials(u, f_at_root, dfdt) : _zero_partials(u, f_at_root)
        end
        return SciMLBase.build_solution(
            prob, alg, _dual_or_nothing(u, partials, f_at_root), sol.resid;
            sol.retcode, sol.stats, sol.original, sol.trace,
            left = _dual_or_nothing(sol.left, partials, f_at_root),
            right = _dual_or_nothing(sol.right, partials, f_at_root)
        )
    elseif input_d isa Dual && _same_tag(d, input_d)
        partials = _zero_partials(u, d)
        return SciMLBase.build_solution(
            prob, alg, _dual_or_nothing(u, partials, d), sol.resid;
            sol.retcode, sol.stats, sol.original, sol.trace,
            left = _dual_or_nothing(sol.left, partials, d),
            right = _dual_or_nothing(sol.right, partials, d)
        )
    end
    return SciMLBase.build_solution(
        prob, alg, u, sol.resid; sol.retcode, sol.stats, sol.original, sol.trace,
        left = sol.left, right = sol.right
    )
end

function InternalAPI.forwarddiff_solve(
        prob::IntervalNonlinearProblem, args...; primal::F = solve, kwargs...
    ) where {F}
    endpoints = _interval_endpoints(prob.tspan)
    endpoints === nothing && return nothing
    t1, t2 = endpoints
    if !ForwardDiff.can_dual(typeof(_strip_all_duals(t1))) ||
            !ForwardDiff.can_dual(typeof(_strip_all_duals(t2)))
        return nothing
    end
    alg_in_early = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    if alg_in_early !== nothing && hasfield(typeof(alg_in_early), :middle)
        mid = getfield(alg_in_early, :middle)
        if mid !== nothing && (
                !ForwardDiff.can_dual(typeof(_strip_all_duals(mid))) || _has_duals(mid)
            )
            return nothing
        end
    end
    d_p = _dual_zero(prob.p)
    d_t = _combine_dual(_dual_zero(t1), _dual_zero(t2))
    d_f = _dual_zero(_unwrap_f(prob).f.f)
    is_newton_bracket = alg_in_early !== nothing &&
        hasfield(typeof(alg_in_early), :autodiff) && hasfield(typeof(alg_in_early), :alg)
    if is_newton_bracket && SciMLBase.has_jac(prob.f)
        d_f = _combine_dual(d_f, _dual_zero(prob.f.jac))
    end
    input_d = _combine_dual(d_p, d_t)
    d = _combine_dual(input_d, d_f)
    if d isa _UnorderableDual && (d_t isa Dual || d_t isa _UnorderableDual) &&
            !(d_p isa _UnorderableDual)
        st1, st2 = _strip_all_duals(t1), _strip_all_duals(t2)
        d_pf = _combine_dual(d_p, d_f)
        d_pf isa _UnorderableDual && return nothing
        if d_pf isa Dual
            if !(d_f isa Dual) && d_p isa Dual && _same_tag(d_pf, d_p)
                prob_st = IntervalNonlinearProblem(prob.f, (st1, st2), prob.p; prob.kwargs...)
                newprob = _primal_problem(prob_st)
                if newprob !== nothing
                    sol = _run_primal(primal, solve, newprob, args...; kwargs...)
                    _can_dual_state(sol.u) || return nothing
                    alg_in = extract_alg(
                        args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs
                    )
                    alg = alg_in === nothing ? sol.alg : alg_in
                    return _build_dual_solution(prob, alg, sol, prob.p, newprob.p, d_pf)
                end
            end
            sol_pf = _interval_secant_solve(
                primal, prob, d_pf, st1, st2, d_p, args...; kwargs...
            )
            sol_pf === nothing && return nothing
            if d_t isa Dual && !(sol_pf.u isa Dual)
                partials = _zero_partials(sol_pf.u, d_t)
                return SciMLBase.build_solution(
                    prob, sol_pf.alg, _dual_or_nothing(sol_pf.u, partials, d_t), sol_pf.resid;
                    sol_pf.retcode, sol_pf.stats, sol_pf.original, sol_pf.trace,
                    left = _dual_or_nothing(sol_pf.left, partials, d_t),
                    right = _dual_or_nothing(sol_pf.right, partials, d_t)
                )
            end
            return sol_pf
        end
        if d_t isa Dual
            return _interval_secant_solve(primal, prob, d_t, t1, t2, d_t, args...; kwargs...)
        end
        prob_st = IntervalNonlinearProblem(prob.f, (st1, st2), prob.p; prob.kwargs...)
        sol = _run_primal(primal, solve, prob_st, args...; kwargs...)
        alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
        alg = alg_in === nothing ? sol.alg : alg_in
        return SciMLBase.build_solution(
            prob, alg, sol.u, sol.resid;
            sol.retcode, sol.stats, sol.original, sol.trace,
            left = sol.left, right = sol.right
        )
    end
    d isa Dual || return nothing
    if d_f isa Dual || !(d_p isa Dual) || !_same_tag(d, d_p) ||
            (d_t isa Dual && !_same_tag(d, d_t))
        return _interval_secant_solve(primal, prob, d, t1, t2, input_d, args...; kwargs...)
    end
    newprob = _primal_problem(prob)
    newprob === nothing &&
        return _interval_secant_solve(primal, prob, d, t1, t2, input_d, args...; kwargs...)
    sol = _run_primal(primal, solve, newprob, args...; kwargs...)
    _can_dual_state(sol.u) || return nothing
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    alg = alg_in === nothing ? sol.alg : alg_in
    return _build_dual_solution(prob, alg, sol, prob.p, newprob.p, d)
end

_native_parameter_tag(::Dual) = false
_native_parameter_tag(::Dual{ForwardDiff.Tag{F, V}, V}) where {F, V <: AbstractFloat} = F isa Type

_supports_native_dual_stepping(::Nothing) = false
_supports_native_dual_stepping(::NonlinearSolvePolyAlgorithm) = false
@generated _supports_native_dual_stepping(alg) = !hasfield(alg, :update_rule)

_has_custom_linsolve(::Nothing) = false
@generated function _has_custom_linsolve(alg)
    checks = Expr[]
    hasfield(alg, :linsolve) && push!(checks, :(getfield(alg, :linsolve) !== nothing))
    for fname in (:descent, :newton_descent, :alg)
        hasfield(alg, fname) &&
            push!(checks, :(_has_custom_linsolve(getfield(alg, $(QuoteNode(fname))))))
    end
    return isempty(checks) ? false : foldr((a, b) -> :($a || $b), checks)
end

_has_custom_ad_tag(::Nothing) = false
@generated function _has_custom_ad_tag(alg)
    checks = Expr[]
    hasfield(alg, :autodiff) && push!(
        checks,
        :(
            let ad = getfield(alg, :autodiff)
                ad isa AutoForwardDiff && ad.tag !== nothing
            end
        ),
    )
    for fname in (:descent, :newton_descent, :alg)
        hasfield(alg, fname) &&
            push!(checks, :(_has_custom_ad_tag(getfield(alg, $(QuoteNode(fname))))))
    end
    return isempty(checks) ? false : foldr((a, b) -> :($a || $b), checks)
end
