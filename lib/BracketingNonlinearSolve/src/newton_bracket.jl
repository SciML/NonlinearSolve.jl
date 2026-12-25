"""
    NewtonBracket(alg = Bisection(); autodiff = nothing)

Newton's method safeguarded by any bracketing algorithm `alg`, for `IntervalNonlinearProblem`s:

```julia
f(u, p) = u^2 - p
df(u, p) = 2u
prob = IntervalNonlinearProblem(IntervalNonlinearFunction(f; jac = df), (1.0, 2.0), 2.0)
sol = solve(prob, NewtonBracket(ModAB()))
```

When `prob.f` provides `jac`, each iteration evaluates `f` once and then its derivative at
the same point, so the two can share work, for example through a cache of the last point.
When `jac` is omitted, the derivative is computed automatically according to `autodiff`:

  - `autodiff = nothing` (default): uses single-pass `AutoForwardDiff()` through
    `DifferentiationInterface.value_and_derivative` if `ForwardDiff.jl` is loaded, and
    falls back to bracket-safe `AutoFiniteDiff()` via `FiniteDiff.jl` otherwise.
  - `autodiff = AutoForwardDiff(...)`: requires `ForwardDiff.jl` to be loaded.
  - `autodiff = AutoFiniteDiff(...)`: uses `FiniteDiff.jl`, reusing `f(x)` and keeping
    perturbations inside the current bracket.
  - Any other `ADTypes.AbstractADType`: evaluated via
    `DifferentiationInterface.value_and_derivative`.

Both `f` and its derivative are evaluated at points of the floating-point type of the
bracket ends. It takes the Newton step from the last point, and falls back to one step of
`alg` when that step leaves the bracket or is not shorter than half the step before the
previous one, as `rtsafe` of Numerical Recipes does. Once the Newton step is within the
tolerance, the next point is placed just beyond the Newton point, on the other side of the
root, so that both ends of the bracket converge.

It returns the end of the bracket with the smaller residual, with `ReturnCode.Success` once
the bracket is narrower than `abstol`, so that `sol.u` is within `abstol` of the root, or
with `ReturnCode.FloatingPointLimit` once the ends are adjacent floats.

Near a simple root the convergence is quadratic, and the method usually needs fewer
evaluations of `f` than the derivative-free methods. It evaluates the derivative about as
often as `f`, though, so it is faster only when the derivative costs a small fraction of
`f`: for example when `f` is an integral and the derivative its integrand, or when both
reuse the same expensive computation. Without an analytic `jac`, `ModAB()` is usually faster.

If `f` evaluates to `NaN`, at an end of the bracket or inside it, the solver stops and
returns `ReturnCode.Failure` with that point and the current bracket. A derivative that is
zero, infinite or `NaN` only makes the method fall back to `alg`.

Supported fallback algorithms are `Alefeld`, `Bisection`, `Brent`, `Falsi`, `ITP`, `ModAB`,
and `Ridder`.
"""
struct NewtonBracket{A <: AbstractBracketingAlgorithm, AD} <: AbstractBracketingAlgorithm
    alg::A
    autodiff::AD
    function NewtonBracket(alg::A, autodiff::AD) where {A <: AbstractBracketingAlgorithm, AD}
        alg isa Muller && throw(
            ArgumentError("`NewtonBracket` requires a bracketing algorithm, not `Muller`.")
        )
        alg isa NewtonBracket && throw(
            ArgumentError("`NewtonBracket` cannot wrap another `NewtonBracket`.")
        )
        if autodiff !== nothing && !(autodiff isa AbstractADType)
            throw(
                ArgumentError(
                    "`autodiff` must be `nothing` or an `ADTypes.AbstractADType`, got `$(typeof(autodiff))`."
                )
            )
        end
        return new{A, AD}(alg, autodiff)
    end
end

function NewtonBracket(alg::AbstractBracketingAlgorithm = Bisection(); autodiff = nothing)
    return NewtonBracket(alg, autodiff)
end

"""
    NewtonBisection(; autodiff = nothing)

Newton's method safeguarded by bisection, equivalent to `NewtonBracket(Bisection(); autodiff)`.
See [`NewtonBracket`](@ref) for details.
"""
const NewtonBisection{AD} = NewtonBracket{Bisection, AD}
NewtonBracket{Bisection}(; autodiff = nothing) = NewtonBracket(Bisection(); autodiff)
NewtonBracket{Bisection, Nothing}() = NewtonBracket(Bisection(), nothing)

struct FiniteDiffBracketDeriv{AD <: AutoFiniteDiff}
    ad::AD
end

struct GenericADBracketDeriv{AD <: AbstractADType}
    ad::AD
end

@inline _wrap_autodiff(ad::AutoFiniteDiff) = FiniteDiffBracketDeriv(ad)
@inline function _wrap_autodiff(ad::AutoForwardDiff)
    DifferentiationInterface.check_available(ad) || _throw_forwarddiff_missing()
    return GenericADBracketDeriv(ad)
end
@inline _wrap_autodiff(ad::AbstractADType) = GenericADBracketDeriv(ad)

@noinline function _throw_forwarddiff_missing()
    throw(
        ArgumentError(
            "`AutoForwardDiff()` requires `ForwardDiff.jl` to be loaded. \
            Load `ForwardDiff`, pass `autodiff = AutoFiniteDiff()`, or provide `jac` \
            via `IntervalNonlinearFunction(f; jac)`."
        )
    )
end

@inline _is_single_pass_deriv(::Any) = false
@inline _is_single_pass_deriv(::GenericADBracketDeriv) = true

@inline _eval_deriv(df, f::F, x, fx, left, right) where {F} = df(x)

@inline function _eval_val_and_deriv(df::GenericADBracketDeriv, f::F, x) where {F}
    return DifferentiationInterface.value_and_derivative(f, df.ad, x)
end

@inline function _eval_deriv(df::GenericADBracketDeriv, f::F, x, fx, left, right) where {F}
    return DifferentiationInterface.derivative(f, df.ad, x)
end

@inline function _eval_deriv(df::FiniteDiffBracketDeriv, f::F, x, fx, left, right) where {F}
    ad = df.ad
    fdtype = ad.fdtype isa Type ? ad.fdtype() : ad.fdtype
    T = typeof(x)
    RT = promote_type(typeof(fx), T)
    if fdtype isa Val{:complex} && fx isa Real
        rel = ad.relstep === nothing ? eps(T) : convert(T, ad.relstep)
        abs_s = ad.absstep === nothing ? rel : convert(T, ad.absstep)
        h = max(rel * abs(x), abs_s)
        return FiniteDiff.finite_difference_derivative(
            f, x, Val(:complex), RT, fx; relstep = zero(T), absstep = h
        )
    end
    default_rel = fdtype isa Val{:central} ? cbrt(eps(T)) : sqrt(eps(T))
    rel = ad.relstep === nothing ? default_rel : convert(T, ad.relstep)
    abs_s = ad.absstep === nothing ? rel : convert(T, ad.absstep)
    h = max(rel * abs(x), abs_s)
    if fdtype isa Val{:central} && h > zero(T) && x - h >= left && x + h <= right
        return FiniteDiff.finite_difference_derivative(
            f, x, Val(:central), RT, fx; relstep = zero(T), absstep = h
        )
    end
    dir = x == right ? -one(T) : one(T)
    room = dir > zero(T) ? (right - x) : (x - left)
    h = min(h, room)
    if dir > zero(T)
        while x + h > right && h > zero(T)
            h /= 2
        end
    else
        while x - h < left && h > zero(T)
            h /= 2
        end
    end
    h > zero(T) || return zero(RT) / one(T)
    return FiniteDiff.finite_difference_derivative(
        f, x, Val(:forward), RT, fx; relstep = zero(T), absstep = h, dir = dir
    )
end

@inline function prepare_derivative(alg::NewtonBracket, prob)
    if SciMLBase.has_jac(prob.f)
        return Base.Fix2(prob.f.jac, prob.p)
    end
    if alg.autodiff === nothing
        return DifferentiationInterface.check_available(AutoForwardDiff()) ?
            GenericADBracketDeriv(AutoForwardDiff()) : FiniteDiffBracketDeriv(AutoFiniteDiff())
    end
    return _wrap_autodiff(alg.autodiff)
end

@inline function prepare_endpoints(::NewtonBracket, left, right)
    T = float(typeof(left))
    return convert(T, left), convert(T, right)
end

@inline function init_bracketing_state(
        alg::NewtonBracket, left, right, fl, fr, abstol, df, dfl, dfr
    )
    inner = init_bracketing_state(alg.alg, left, right, fl, fr, abstol)
    # Newton steps start from the end with the shorter step. The last point `x` is always
    # an end of the bracket.
    x, fx, dfx = abs(fl / dfl) <= abs(fr / dfr) ? (left, fl, dfl) : (right, fr, dfr)
    T = typeof(left)
    return (; inner, df, x, fx, dfx, last_step = T(Inf), older_step = T(Inf), k = one(T), has_dfx = true)
end

@inline function _fallback_step(::Alefeld, f::F, left, right, fl, fr, state, abstol) where {F}
    return _alefeld_step(f, left, right, fl, fr, state, abstol)
end
@inline function _fallback_step(alg, f::F, left, right, fl, fr, state, abstol) where {F}
    return bracketing_step(alg, f, left, right, fl, fr, state, abstol)
end

# `MaxIters` as long as the bracket can still shrink
@inline function newton_bracket_retcode(left, right, abstol)
    nextfloat(left) == right && return ReturnCode.FloatingPointLimit
    return right - left < abstol ? ReturnCode.Success : ReturnCode.MaxIters
end

@inline function pre_step_check(::NewtonBracket, f, left, right, fl, fr, state, abstol)
    retcode = newton_bracket_retcode(left, right, abstol)
    if retcode != ReturnCode.MaxIters
        u, fu = abs(fl) <= abs(fr) ? (left, fl) : (right, fr)
        return true, u, fu, retcode
    end
    return false, left, fl, ReturnCode.Default
end

@inline function bracketing_step(alg::NewtonBracket, f::F, left, right, fl, fr, state, abstol) where {F}
    (; inner, df, x, fx, dfx, last_step, older_step, k, has_dfx) = state
    has_dfx || (dfx = _eval_deriv(df, f, x, fx, left, right))

    tol = abstol / 2   # so that the bracket closed by Newton is narrower than `abstol`
    newton = x - fx / dfx
    δ = abs(newton - x)
    # A short step means convergence only if it is finite and points into the bracket.
    local t, ft, next_has_dfx
    if isfinite(dfx) && sign(dfx) == sign(fr) && δ <= max(tol, 16 * eps(x))
        # `x` is at the root up to the tolerance: close the other end of the bracket,
        # doubling the distance until the sign of `f` changes.
        δx = k * max(tol, eps(x))
        t = clamp_interior(x == left ? newton + δx : newton - δx, left, right)
        k *= 2
        if _is_single_pass_deriv(df)
            ft, dfx = _eval_val_and_deriv(df, f, t)
            next_has_dfx = true
        else
            ft = f(t)
            next_has_dfx = false
        end
        iszero(ft) && return t, t, ft, ft, t, ft, state, ReturnCode.Success
        isnan(ft) && return left, right, fl, fr, t, ft, state, ReturnCode.Failure
        left, right, fl, fr, inner = on_external_step(alg.alg, left, right, fl, fr, t, ft, inner)
    elseif left < newton < right && 2δ <= older_step
        t = clamp_interior(newton, left, right)
        if _is_single_pass_deriv(df)
            ft, dfx = _eval_val_and_deriv(df, f, t)
            next_has_dfx = true
        else
            ft = f(t)
            next_has_dfx = false
        end
        iszero(ft) && return t, t, ft, ft, t, ft, state, ReturnCode.Success
        isnan(ft) && return left, right, fl, fr, t, ft, state, ReturnCode.Failure
        left, right, fl, fr, inner = on_external_step(alg.alg, left, right, fl, fr, t, ft, inner)
    else
        left, right, fl, fr, t, ft, inner, status = _fallback_step(
            alg.alg, f, left, right, fl, fr, inner, abstol
        )
        next_has_dfx = false
        if status != ReturnCode.Default
            new_state = (; inner, df, x, fx, dfx, last_step, older_step, k, has_dfx = false)
            return left, right, fl, fr, t, ft, new_state, status
        end
    end
    older_step, last_step = last_step, abs(t - x)
    sign(ft) == sign(fx) || (k = one(k))
    new_state = (; inner, df, x = t, fx = ft, dfx, last_step, older_step, k, has_dfx = next_has_dfx)
    return left, right, fl, fr, t, ft, new_state, ReturnCode.Default
end

@inline function post_step_check(
        ::NewtonBracket, old_left, old_right, left, right, fl, fr, t, ft, state, abstol
    )
    return false, t, ft, left, right, ReturnCode.Default
end

@inline function final_solution(::NewtonBracket, left, right, fl, fr, state, abstol)
    # The end of the bracket with the smaller residual is the approximate root.
    u, fu = abs(fl) <= abs(fr) ? (left, fl) : (right, fr)
    return u, fu, newton_bracket_retcode(left, right, abstol)
end
