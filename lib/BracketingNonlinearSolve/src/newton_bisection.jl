"""
    NewtonBisection()

Newton's method safeguarded by bisection, for problems that give the derivative of `f` as
the `jac` of their `IntervalNonlinearFunction`:

```julia
f(u, p) = u^2 - p
df(u, p) = 2u
prob = IntervalNonlinearProblem(IntervalNonlinearFunction(f; jac = df), (1.0, 2.0), 2.0)
sol = solve(prob, NewtonBisection())
```

Each iteration evaluates `f` once and then its derivative at the same point, so the two
can share work, for example through a cache of the last point. It takes the Newton step
from the last point, and bisects the bracket instead when that step leaves the bracket or
is not shorter than half the step before the previous one, as `rtsafe` of Numerical
Recipes does. Once the Newton step is within the tolerance, the next point is placed just
beyond the Newton point, on the other side of the root, so that both ends of the bracket
converge.

It returns the end of the bracket with the smaller residual, with `ReturnCode.Success` once
the bracket is narrower than `abstol`, so that `sol.u` is within `abstol` of the root, or
with `ReturnCode.FloatingPointLimit` when the working floating-point type has no value
strictly between the bracket ends.

Near a simple root the convergence is quadratic, and the method usually needs fewer
evaluations of `f` than the derivative-free methods. It evaluates the derivative about as
often as `f`, though, so it is faster only when the derivative costs a small fraction of
`f`: for example when `f` is an integral and the derivative its integrand, or when both
reuse the same expensive computation.

If `f` evaluates to `NaN`, at an end of the bracket or inside it, the solver stops and
returns `ReturnCode.Failure` with that point and the current bracket. During the primal
solve, a zero or nonfinite derivative makes the method bisect.

ForwardDiff sensitivities use the given derivative at the solved point. A zero derivative
there yields `ReturnCode.Failure` and `NaN` partials. So does a nonfinite one when `f`
captures the dual numbers. When they are in the parameters, ForwardDiff differentiates `f`
with respect to `u` instead. If `f` has no method for a dual `u`, or the bracket is a single
point, the result is the solved root with `ReturnCode.Failure` and `NaN` partials.
"""
struct NewtonBisection <: AbstractBracketingAlgorithm end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::NewtonBisection, args...;
        maxiters = 1000, abstol = nothing, verbose::NonlinearVerbosity = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`NewtonBisection` only supports out-of-place problems."
    SciMLBase.has_jac(prob.f) || throw(
        ArgumentError(
            "`NewtonBisection` needs the derivative of `f`, given as \
            `IntervalNonlinearFunction(f; jac)`."
        )
    )

    f = Base.Fix2(prob.f, prob.p)
    df = Base.Fix2(prob.f.jac, prob.p)
    a, b = bracket_entries(prob.tspan)
    ascending = issorted((a, b))
    ascending || ((a, b) = (b, a))

    if abstol === nothing
        abstol = NonlinearSolveBase.get_tolerance(
            a, nothing, float(promote_type(eltype(a), eltype(b)))
        )
    end

    # The exact-solution codes follow the order of `tspan`, not of the sorted bracket.
    exact = (ReturnCode.ExactSolutionLeft, ReturnCode.ExactSolutionRight)
    exact_left, exact_right = ascending ? exact : reverse(exact)

    # Callbacks typed for the promoted endpoint type also accept the first evaluation.
    seed = newton_bisection_endpoint(a, convert(promote_type(typeof(a), typeof(b)), a))
    fseed = f(seed)
    T = float(promote_type(typeof(a), typeof(b), typeof(fseed)))
    a_float, b_float = convert(T, a), convert(T, b)
    left = newton_bisection_endpoint(a, a_float)
    right = newton_bisection_endpoint(b, b_float)

    # The derivative is always evaluated right after `f`, with the same argument.
    # A `NaN` residual has no sign, so it can't tell on which side of the root it lies.
    fl = left === seed ? fseed : f(left)
    if iszero(fl)
        return build_exact_solution(prob, alg, left, fl, exact_left)
    end
    isnan(fl) && return newton_bisection_solution(prob, alg, left, fl, left, right, ascending, ReturnCode.Failure)
    dfl = df(left)

    fr = f(right)
    if iszero(fr)
        return build_exact_solution(prob, alg, right, fr, exact_right)
    end
    isnan(fr) && return newton_bisection_solution(prob, alg, right, fr, left, right, ascending, ReturnCode.Failure)
    dfr = df(right)

    if sign(fl) == sign(fr)
        @SciMLMessage(
            "The interval is not an enclosing interval, opposite signs at the \
        boundaries are required.",
            verbose, :non_enclosing_interval
        )
        return newton_bisection_solution(prob, alg, left, fl, left, right, ascending, ReturnCode.InitialFailure)
    end

    first_trial = newton_bisection_inner_float(left, a_float, >, nextfloat, prevfloat)
    last_trial = newton_bisection_inner_float(right, b_float, <, prevfloat, nextfloat)

    # Newton steps start from the end with the shorter step. The last point `x` is always
    # an end of the bracket.
    x, fx, dfx = abs(newton_bisection_step(fl, dfl)) <= abs(newton_bisection_step(fr, dfr)) ?
        (left, fl, dfl) : (right, fr, dfr)
    last_step = older_step = T(Inf)
    tol = abstol / 2   # so that the bracket closed by Newton is narrower than `abstol`
    k = one(T)   # distance beyond the Newton point, in tolerances, once Newton has converged
    for i in 1:maxiters
        newton_bisection_retcode(first_trial, last_trial, abstol) == ReturnCode.MaxIters || break
        i == 1 || (dfx = df(x))   # only here, as no step uses it at the last point

        newton = x - newton_bisection_step(fx, dfx)
        δ = abs(newton - x)
        spacing = eps(convert(T, x))
        # A short step means convergence only if it is finite and points into the bracket.
        if isfinite(dfx) && sign(dfx) == sign(fr) && δ <= max(tol, 16 * spacing)
            # `x` is at the root up to the tolerance: close the other end of the bracket,
            # doubling the distance until the sign of `f` changes.
            δx = k * max(tol, spacing)
            t = x == left ? newton + δx : newton - δx
            k *= 2
        elseif left < newton < right && 2δ <= older_step
            t = newton
        else
            t = safe_midpoint(convert(T, left), convert(T, right))
        end
        t = clamp(convert(T, t), first_trial, last_trial)
        older_step, last_step = last_step, abs(t - x)

        ft = f(t)
        iszero(ft) && return build_exact_solution(prob, alg, t, ft, ReturnCode.Success)
        isnan(ft) && return newton_bisection_solution(prob, alg, t, ft, left, right, ascending, ReturnCode.Failure)
        sign(ft) == sign(fx) || (k = one(k))
        if sign(ft) == sign(fl)
            left, fl = t, ft
            first_trial = nextfloat(t)
        else
            right, fr = t, ft
            last_trial = prevfloat(t)
        end
        x, fx = t, ft
    end

    # The end of the bracket with the smaller residual is the approximate root.
    u, fu = abs(fl) <= abs(fr) ? (left, fl) : (right, fr)
    retcode = newton_bisection_retcode(first_trial, last_trial, abstol)
    return newton_bisection_solution(prob, alg, u, fu, left, right, ascending, retcode)
end

# A `Rational` quotient can overflow its integer type.
newton_bisection_step(f, df) = float(f) / float(df)

newton_bisection_endpoint(x, y) = x == y ? y : x
newton_bisection_endpoint(::Float16, y::Float32) = y
newton_bisection_endpoint(::Union{Float16, Float32}, y::Float64) = y

function newton_bisection_inner_float(endpoint, rounded, inside, inward, outward)
    rounded == endpoint && return inward(rounded)

    # Rounding the numerator and denominator of a rational can move the quotient by more than one ulp.
    while !inside(rounded, endpoint)
        trial = inward(rounded)
        trial == rounded && return trial
        rounded = trial
    end
    trial = outward(rounded)
    while trial != rounded && inside(trial, endpoint)
        rounded = trial
        trial = outward(rounded)
    end
    return rounded
end

function newton_bisection_retcode(first_trial, last_trial, abstol)
    first_trial > last_trial && return ReturnCode.FloatingPointLimit
    # The neighboring floats bound the width even when an endpoint is not representable.
    lo, hi, _ = promote(prevfloat(first_trial), nextfloat(last_trial), abstol)
    # `hi - lo` can round down, past an `abstol` that lies between two floats.
    return nextfloat(hi - lo) <= abstol ? ReturnCode.Success : ReturnCode.MaxIters
end

function newton_bisection_solution(prob, alg, u, resid, left, right, ascending, retcode)
    left, right = ascending ? (left, right) : (right, left)
    if typeof(left) === typeof(right)
        return SciMLBase.build_solution(prob, alg, u, resid; retcode, left, right)
    end
    bounds = Union{typeof(left), typeof(right)}
    return SciMLBase.NonlinearSolution{
        eltype(u), ndims(u), typeof(u), typeof(resid), typeof(prob), typeof(alg),
        Nothing, bounds, Nothing, Nothing,
    }(u, resid, prob, alg, retcode, nothing, left, right, nothing, nothing)
end
