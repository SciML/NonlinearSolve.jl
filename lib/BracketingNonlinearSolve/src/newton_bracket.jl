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

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::NewtonBracket, args...;
        maxiters = 1000, abstol = nothing, verbose::NonlinearVerbosity = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`NewtonBracket` only supports out-of-place problems."
    SciMLBase.has_jac(prob.f) || throw(
        ArgumentError(
            "`NewtonBracket` needs the derivative of `f`, given as \
            `IntervalNonlinearFunction(f; jac)`."
        )
    )

    f = Base.Fix2(prob.f, prob.p)
    df = Base.Fix2(prob.f.jac, prob.p)
    a, b, exact_left, exact_right = ordered_bracket_endpoints(prob.tspan)
    T = float(typeof(a))
    left, right = convert(T, a), convert(T, b)
    abstol = NonlinearSolveBase.get_tolerance(left, abstol, T)

    # The derivative is always evaluated right after `f`, with the same argument.
    # A `NaN` residual has no sign, so it can't tell on which side of the root it lies.
    fl = f(left)
    iszero(fl) && return build_exact_solution(prob, alg, left, fl, exact_left)
    isnan(fl) && return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.Failure)
    dfl = df(left)

    fr = f(right)
    iszero(fr) && return build_exact_solution(prob, alg, right, fr, exact_right)
    isnan(fr) && return build_bracketing_solution(prob, alg, right, fr, left, right, ReturnCode.Failure)
    dfr = df(right)

    if sign(fl) == sign(fr)
        @SciMLMessage(
            "The interval is not an enclosing interval, opposite signs at the \
        boundaries are required.",
            verbose, :non_enclosing_interval
        )
        return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.InitialFailure)
    end

    state = init_bracketing_state(alg.alg, left, right, fl, fr, abstol)

    # Newton steps start from the end with the shorter step. The last point `x` is always
    # an end of the bracket.
    x, fx, dfx = abs(fl / dfl) <= abs(fr / dfr) ? (left, fl, dfl) : (right, fr, dfr)
    last_step = older_step = T(Inf)
    tol = abstol / 2   # so that the bracket closed by Newton is narrower than `abstol`
    k = one(T)   # distance beyond the Newton point, in tolerances, once Newton has converged
    for i in 1:maxiters
        newton_bracket_retcode(left, right, abstol) == ReturnCode.MaxIters || break
        i == 1 || (dfx = df(x))   # only here, as no step uses it at the last point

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
            iszero(ft) && return build_exact_solution(prob, alg, t, ft, ReturnCode.Success)
            isnan(ft) && return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.Failure)
            left, right, fl, fr, state = on_external_step(alg.alg, left, right, fl, fr, t, ft, state)
        elseif left < newton < right && 2δ <= older_step
            t = clamp_interior(newton, left, right)
            ft = f(t)
            iszero(ft) && return build_exact_solution(prob, alg, t, ft, ReturnCode.Success)
            isnan(ft) && return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.Failure)
            left, right, fl, fr, state = on_external_step(alg.alg, left, right, fl, fr, t, ft, state)
        else
            left, right, fl, fr, t, ft, state, status = bracketing_step(
                alg.alg, f, left, right, fl, fr, state, abstol
            )
            if status == ReturnCode.Success
                return build_exact_solution(prob, alg, t, ft, ReturnCode.Success)
            elseif status == ReturnCode.Failure
                return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.Failure)
            elseif status == ReturnCode.FloatingPointLimit
                break
            end
        end
        older_step, last_step = last_step, abs(t - x)
        sign(ft) == sign(fx) || (k = one(k))
        x, fx = t, ft
    end

    # The end of the bracket with the smaller residual is the approximate root.
    u, fu = abs(fl) <= abs(fr) ? (left, fl) : (right, fr)
    retcode = newton_bracket_retcode(left, right, abstol)
    return build_bracketing_solution(prob, alg, u, fu, left, right, retcode)
end

# `MaxIters` as long as the bracket can still shrink
function newton_bracket_retcode(left, right, abstol)
    nextfloat(left) == right && return ReturnCode.FloatingPointLimit
    return right - left < abstol ? ReturnCode.Success : ReturnCode.MaxIters
end
