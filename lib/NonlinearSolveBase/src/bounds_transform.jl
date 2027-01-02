# Element-wise scalar transforms between bounded and unbounded spaces.
# Each function handles 4 cases based on finiteness of lb/ub.

function _to_unbounded(u, lb, ub)
    has_lb = isfinite(lb)
    has_ub = isfinite(ub)
    if has_lb && has_ub
        lb == ub && return zero(float(promote_type(typeof(u), typeof(lb), typeof(ub))))
        return logit((u - lb) / (ub - lb))
    elseif has_lb
        return log(u - lb)
    elseif has_ub
        return log(ub - u)
    else
        return u
    end
end

function _from_unbounded(t, lb, ub)
    has_lb = isfinite(lb)
    has_ub = isfinite(ub)
    if has_lb && has_ub
        lb == ub && return oftype(lb + zero(t), lb)
        return lb + (ub - lb) * logistic(t)
    elseif has_lb
        return lb + exp(t)
    elseif has_ub
        return ub - exp(t)
    else
        return t
    end
end

function _from_unbounded_derivative(t, lb, ub)
    if isfinite(lb) && isfinite(ub)
        lb == ub && return zero(float(promote_type(typeof(t), typeof(lb), typeof(ub))))
        return (ub - lb) * logistic(t) * logistic(-t)
    elseif isfinite(lb)
        return exp(t)
    elseif isfinite(ub)
        return -exp(t)
    else
        return one(t)
    end
end

# Clamp a value into the strict interior of [lb, ub] so that _to_unbounded (logit)
# doesn't receive 0 or 1, which would give ±Inf. Only applied once to u0 before
# the initial transform — it's a no-op if u0 is already in the interval.
#
# We use eps^(3/4) (~1.8e-12 for Float64) as the relative nudge factor. Plain eps
# (~2.2e-16) is so small that nudged values can round back to the boundary, while
# eps^(3/4) gives comfortable room without meaningfully changing the starting point.
function _clamp_to_bounds(u, lb, ub)
    has_lb = isfinite(lb)
    has_ub = isfinite(ub)

    # Note that this a Rational rather than `3 / 4` so that Float32 doesn't
    # promote to Float64.
    eps_frac = eps(typeof(u))^(3 // 4)
    if has_lb && has_ub
        # Margin scales with interval width
        margin = (ub - lb) * eps_frac
        return clamp(u, lb + margin, ub - margin)
    elseif has_lb
        # max(abs(lb), 1) provides a scale factor so the nudge isn't zero when lb == 0
        return max(u, lb + eps_frac * max(abs(lb), one(lb)))
    elseif has_ub
        return min(u, ub - eps_frac * max(abs(ub), one(ub)))
    else
        return u
    end
end

# Normalize bounds: convert nothing to ±Inf vectors, broadcast scalars to match u0.
function _normalize_bound(bound, fill_value, u0)
    T = eltype(u0)

    return if isnothing(bound)
        fill(T(fill_value), size(u0))
    elseif bound isa Number
        fill(T(bound), size(u0))
    else
        T.(bound)
    end
end

function _normalize_bound(bound, fill_value, u0::Number)
    return convert(typeof(u0), isnothing(bound) ? fill_value : bound)
end

function _normalize_bounds(lb, ub, u0)
    new_lb = _normalize_bound(lb, -Inf, u0)
    new_ub = _normalize_bound(ub, Inf, u0)
    return new_lb, new_ub
end

# Wrapper that contains the bounds and caches for mapped-back iterates.
# `u_cache` is the residual-evaluation temporary (and the postcondition `u` buffer);
# `u_prev_cache` is a second temporary so the original-space postcondition path can map
# both the proposed and previous iterates without allocating.
@concrete struct BoundedWrapper{isinplace}
    f
    lb
    ub
    u_cache
    u_prev_cache
end

@inline _bounds_tmp(::Nothing, u) = similar(u)
@inline function _bounds_tmp(cache, u)
    return cache isa FixedSizeDiffCache ? get_tmp(cache, u) : cache
end

function _transform_u(w::BoundedWrapper, u)
    tmp = _bounds_tmp(w.u_cache, u)
    @. tmp = _from_unbounded(u, w.lb, w.ub)
    return tmp
end

function _transform_u(w::BoundedWrapper, u::Number)
    return _from_unbounded(u, w.lb, w.ub)
end

@concrete struct BoundedDerivative{kind}
    f
    wrapper
end

function _transform_derivative(w, u)
    return _from_unbounded_derivative.(u, w.lb, w.ub)
end

function (d::BoundedDerivative{:jac})(u, p)
    J = d.f(_transform_u(d.wrapper, u), p)
    scale = _transform_derivative(d.wrapper, u)
    return scale isa Number ? J * scale : J * Diagonal(vec(scale))
end

function (d::BoundedDerivative{:jac})(J, u, p)
    d.f(J, _transform_u(d.wrapper, u), p)
    scale = _transform_derivative(d.wrapper, u)
    # Preserve structural zeros when the transform derivative vanishes.
    LinearAlgebra.rmul!(J, Diagonal(vec(scale)))
    return J
end

function (d::BoundedDerivative{:jvp})(v, u, p)
    scale = _transform_derivative(d.wrapper, u)
    return d.f(scale .* v, _transform_u(d.wrapper, u), p)
end

function (d::BoundedDerivative{:jvp})(Jv, v, u, p)
    scale = _transform_derivative(d.wrapper, u)
    d.f(Jv, scale .* v, _transform_u(d.wrapper, u), p)
    return Jv
end

function (d::BoundedDerivative{:vjp})(v, u, p)
    Jv = d.f(v, _transform_u(d.wrapper, u), p)
    return _transform_derivative(d.wrapper, u) .* Jv
end

function (d::BoundedDerivative{:vjp})(Jv, v, u, p)
    d.f(Jv, v, _transform_u(d.wrapper, u), p)
    Jv .*= _transform_derivative(d.wrapper, u)
    return Jv
end

function (w::BoundedWrapper{false})(u, p)
    transformed_u = _transform_u(w, u)
    return w.f(transformed_u, p)
end

function (w::BoundedWrapper{true})(resid, u, p)
    transformed_u = _transform_u(w, u)
    w.f(resid, transformed_u, p)
    return resid
end

SciMLBase.isinplace(w::BoundedWrapper{iip}) where {iip} = iip

# The `BoundedWrapper` a cache's problem function was wrapped in, or `nothing` when the
# solve is not running in transformed coordinates. Every check is on types, so the whole
# lookup constant-folds away for problems without bounds.
@inline function bounded_wrapper(cache)
    wrapped = hasfield(typeof(cache.prob), :f) && hasfield(typeof(cache.prob.f), :f) &&
        cache.prob.f.f isa BoundedWrapper
    return wrapped ? cache.prob.f.f : nothing
end

# Map a `u0` passed to `reinit!` into the unconstrained coordinates the cache iterates in,
# like `transform_bounded_problem` does for the initial `u0`. `u0 = nothing` keeps `current`,
# the cache's restart point in transformed coordinates. New bounds are written into the
# `BoundedWrapper` in place because all subcaches of a polyalgorithm share it.
function bounded_reinit_u0(cache, u0, lb, ub, current)
    new_bounds = !isnothing(lb) || !isnothing(ub)
    bw = bounded_wrapper(cache)
    if isnothing(bw)
        if new_bounds
            throw(
                ArgumentError(
                    "`reinit!` can only change `lb`/`ub` of a bounded problem solved by an " *
                        "algorithm without native bounds support."
                )
            )
        end
        return u0
    end
    if isnothing(u0)
        u0 = _from_unbounded.(current, bw.lb, bw.ub)
    end
    if new_bounds
        if bw.lb isa Number
            throw(ArgumentError("`reinit!` cannot change `lb`/`ub` of a scalar problem."))
        end
        if !isnothing(lb)
            bw.lb .= lb
        end
        if !isnothing(ub)
            bw.ub .= ub
        end
    end
    return _to_unbounded.(_clamp_to_bounds.(u0, bw.lb, bw.ub), bw.lb, bw.ub)
end

function has_box_bounds(prob)
    return prob isa Union{SciMLBase.NonlinearProblem, SciMLBase.NonlinearLeastSquaresProblem} &&
        (prob.lb !== nothing || prob.ub !== nothing)
end

function prepare_default_bounds(prob, alg)
    (alg === nothing && has_box_bounds(prob)) || return prob
    lb = prob.lb === nothing ? -Inf : prob.lb
    ub = prob.ub === nothing ? Inf : prob.ub
    u0 = oftype(prob.u0, clamp.(prob.u0, lb, ub))
    return u0 == prob.u0 ? prob : remake(prob; u0)
end

# Default algorithm selection needs the original bounds before choosing a transform.
function needs_bounds_transform(prob, alg)
    return has_box_bounds(prob) && alg !== nothing && !SciMLBase.allowsbounds(alg)
end

# Wrap a problem function with bounds into a BoundedWrapper with no bounds. In a
# nutshell, we transform a parameter `p` with bounds `lb` and `ub` into an
# unbounded parameter `t` using the logistic function to map all values of `t`
# into the interval (lb, ub).
function transform_bounded_problem(prob, alg)
    # `initialization_data` (e.g. from ModelingToolkit) is defined in the original,
    # bounded coordinates. It must run *before* the transform so the resulting `u0`/`p`
    # are consistent; running it on the transformed problem would interpret the unbounded
    # iterate `t` as a bounded state and corrupt the solution. We run it here and strip it
    # from the transformed function below so it isn't re-run in `t`-space.
    prob = run_bounded_initialization(prob, alg)

    lb, ub = _normalize_bounds(prob.lb, prob.ub, prob.u0)

    # Clamp u0 into the interior of the bounds so that _to_unbounded doesn't hit log(0)
    # or log(negative). We nudge by a small fraction of the interval width.
    u0_clamped = _clamp_to_bounds.(prob.u0, lb, ub)
    u0_transformed = _to_unbounded.(u0_clamped, lb, ub)

    # PreallocationTools is only supported by ForwardDiff so we only use
    # FixedSizeDiffCache if we're using ForwardDiff. Not every algorithm has an
    # `autodiff` field (e.g. `QuasiNewtonAlgorithm`), so guard the access.
    # Enzyme gets no cache: the residual closure is Const, so writes into a captured buffer are invisible to Enzyme.
    alg_ad = alg !== nothing && hasproperty(alg, :autodiff) ? alg.autodiff : nothing
    make_u_cache = if prob.u0 isa Number
        () -> prob.u0
    elseif _uses_enzyme_ad(alg_ad)
        () -> nothing
    elseif alg_ad === nothing || alg_ad isa AutoForwardDiff
        () -> FixedSizeDiffCache(prob.u0)
    else
        () -> similar(prob.u0)
    end
    u_cache = make_u_cache()
    u_prev_cache = make_u_cache()

    orig_f = prob.f
    # Unwrap AutoSpecializeCallable before wrapping in BoundedWrapper.
    # BoundedWrapper transforms arguments, so the FunctionWrapper signatures won't match.
    unwrapped_orig_f = if is_fw_wrapped(orig_f.f)
        @set orig_f.f = get_raw_f(orig_f.f)
    else
        orig_f
    end
    wrapped = BoundedWrapper{SciMLBase.isinplace(prob)}(
        unwrapped_orig_f, lb, ub, u_cache, u_prev_cache
    )

    new_f = if orig_f isa NonlinearFunction
        nf = @set orig_f.f = wrapped
        if SciMLBase.has_jac(orig_f)
            nf = @set nf.jac = BoundedDerivative{:jac}(orig_f.jac, wrapped)
        end
        if SciMLBase.has_jvp(orig_f)
            nf = @set nf.jvp = BoundedDerivative{:jvp}(orig_f.jvp, wrapped)
        end
        if SciMLBase.has_vjp(orig_f)
            nf = @set nf.vjp = BoundedDerivative{:vjp}(orig_f.vjp, wrapped)
        end
        if SciMLBase.has_paramjac(orig_f)
            nf = @set nf.paramjac = BoundedWrapper{SciMLBase.isinplace(prob)}(
                orig_f.paramjac, lb, ub, u_cache, u_prev_cache
            )
        end
        nf
    else
        wrapped
    end

    transformed_prob = remake(
        prob; f = new_f, u0 = u0_transformed, lb = nothing, ub = nothing,
        build_initializeprob = Val{false}
    )

    return transformed_prob
end

# Run problem initialization (if any) in the original bounded coordinates so that the
# resulting `u0`/`p` are consistent before the bounds transform is applied. Returns the
# problem unchanged when there is no `OverrideInitData` to run.
function run_bounded_initialization(prob, alg)
    SciMLBase.has_initialization_data(prob.f) || return prob
    prob.f.initialization_data isa SciMLBase.OverrideInitData || return prob
    iip = SciMLBase.isinplace(prob)
    u0, p, _ = SciMLBase.get_initial_values(
        prob, prob, prob.f, SciMLBase.OverrideInit(), Val(iip);
        nlsolve_alg = alg, abstol = get_abstol(prob), reltol = get_reltol(prob)
    )
    return remake(prob; u0, p, build_initializeprob = Val{false})
end
