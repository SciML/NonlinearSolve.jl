"""
    NewtonBracket(alg = Bisection())

Newton's method safeguarded by any bracketing algorithm `alg`, for problems that give the
derivative of `f` as the `jac` of their `IntervalNonlinearFunction`:

```julia
f(u, p) = u^2 - p
df(u, p) = 2u
prob = IntervalNonlinearProblem(IntervalNonlinearFunction(f; jac = df), (1.0, 2.0), 2.0)
sol = solve(prob, NewtonBracket(ModAB()))
```

Each iteration evaluates `f` once and then its derivative at the same point, so the two
can share work, for example through a cache of the last point. Both are evaluated at
points of the floating-point type of the bracket ends. It takes the Newton step from the
last point, and falls back to one step of `alg` when that step leaves the bracket or is
not shorter than half the step before the previous one, as `rtsafe` of Numerical Recipes
does. Once the Newton step is within the tolerance, the next point is placed just beyond
the Newton point, on the other side of the root, so that both ends of the bracket
converge.

It returns the end of the bracket with the smaller residual, with `ReturnCode.Success` once
the bracket is narrower than `abstol`, so that `sol.u` is within `abstol` of the root, or
with `ReturnCode.FloatingPointLimit` once the ends are adjacent floats.

Near a simple root the convergence is quadratic, and the method usually needs fewer
evaluations of `f` than the derivative-free methods. It evaluates the derivative about as
often as `f`, though, so it is faster only when the derivative costs a small fraction of
`f`: for example when `f` is an integral and the derivative its integrand, or when both
reuse the same expensive computation.

If `f` evaluates to `NaN`, at an end of the bracket or inside it, the solver stops and
returns `ReturnCode.Failure` with that point and the current bracket. A derivative that is
zero, infinite or `NaN` only makes the method fall back to `alg`.

Supported fallback algorithms are `Alefeld`, `Bisection`, `Brent`, `Falsi`, `ITP`, `ModAB`,
and `Ridder`.
"""
struct NewtonBracket{A <: AbstractBracketingAlgorithm} <: AbstractBracketingAlgorithm
    alg::A
    function NewtonBracket(alg::A) where {A <: AbstractBracketingAlgorithm}
        alg isa Muller && throw(
            ArgumentError("`NewtonBracket` requires a bracketing algorithm, not `Muller`.")
        )
        alg isa NewtonBracket && throw(
            ArgumentError("`NewtonBracket` cannot wrap another `NewtonBracket`.")
        )
        return new{A}(alg)
    end
end
NewtonBracket() = NewtonBracket(Bisection())

"""
    NewtonBisection()

Newton's method safeguarded by bisection, equivalent to `NewtonBracket(Bisection())`.
See [`NewtonBracket`](@ref) for details.
"""
const NewtonBisection = NewtonBracket{Bisection}
NewtonBracket{Bisection}() = NewtonBracket(Bisection())

function prepare_derivative(::NewtonBracket, prob)
    SciMLBase.has_jac(prob.f) || throw(
        ArgumentError(
            "`NewtonBracket` needs the derivative of `f`, given as \
            `IntervalNonlinearFunction(f; jac)`."
        )
    )
    return Base.Fix2(prob.f.jac, prob.p)
end

@inline function prepare_endpoints(::NewtonBracket, left, right)
    T = float(typeof(left))
    return convert(T, left), convert(T, right)
end

function init_bracketing_state(
        alg::NewtonBracket, left, right, fl, fr, abstol, df, dfl, dfr
    )
    inner = init_bracketing_state(alg.alg, left, right, fl, fr, abstol)
    # Newton steps start from the end with the shorter step. The last point `x` is always
    # an end of the bracket.
    x, fx, dfx = abs(fl / dfl) <= abs(fr / dfr) ? (left, fl, dfl) : (right, fr, dfr)
    T = typeof(left)
    return (; inner, df, x, fx, dfx, last_step = T(Inf), older_step = T(Inf), k = one(T), first = true)
end

@inline function _fallback_step(alg::Alefeld, f::F, left, right, fl, fr, state, abstol) where {F}
    return bracketing_step(alg, f, left, right, fl, fr, state, abstol; stop_width = abstol)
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

function bracketing_step(alg::NewtonBracket, f::F, left, right, fl, fr, state, abstol) where {F}
    (; inner, df, x, fx, dfx, last_step, older_step, k, first) = state
    first || (dfx = df(x))   # only here, as no step uses it at the last point

    tol = abstol / 2   # so that the bracket closed by Newton is narrower than `abstol`
    newton = x - fx / dfx
    δ = abs(newton - x)
    # A short step means convergence only if it is finite and points into the bracket.
    local t, ft
    if isfinite(dfx) && sign(dfx) == sign(fr) && δ <= max(tol, 16 * eps(x))
        # `x` is at the root up to the tolerance: close the other end of the bracket,
        # doubling the distance until the sign of `f` changes.
        δx = k * max(tol, eps(x))
        t = clamp_interior(x == left ? newton + δx : newton - δx, left, right)
        k *= 2
        ft = f(t)
        iszero(ft) && return t, t, ft, ft, t, ft, state, ReturnCode.Success
        isnan(ft) && return left, right, fl, fr, t, ft, state, ReturnCode.Failure
        left, right, fl, fr, inner = on_external_step(alg.alg, left, right, fl, fr, t, ft, inner)
    elseif left < newton < right && 2δ <= older_step
        t = clamp_interior(newton, left, right)
        ft = f(t)
        iszero(ft) && return t, t, ft, ft, t, ft, state, ReturnCode.Success
        isnan(ft) && return left, right, fl, fr, t, ft, state, ReturnCode.Failure
        left, right, fl, fr, inner = on_external_step(alg.alg, left, right, fl, fr, t, ft, inner)
    else
        left, right, fl, fr, t, ft, inner, status = _fallback_step(
            alg.alg, f, left, right, fl, fr, inner, abstol
        )
        if status != ReturnCode.Default
            new_state = (; inner, df, x, fx, dfx, last_step, older_step, k, first = false)
            return left, right, fl, fr, t, ft, new_state, status
        end
    end
    older_step, last_step = last_step, abs(t - x)
    sign(ft) == sign(fx) || (k = one(k))
    new_state = (; inner, df, x = t, fx = ft, dfx, last_step, older_step, k, first = false)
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
