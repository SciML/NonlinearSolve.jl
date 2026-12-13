@inline same_signs(x, y) = (x < zero(x) && y < zero(y)) || (x > zero(x) && y > zero(y))

@inline safe_midpoint(x1, x2) = x1 / 2 + x2 / 2

# `a / b` for two residuals. ForwardDiff before 1.4.7 differentiates `a / b` through
# `a / b^2`, which underflows for |b| < 1e-154 and turns the partials into NaN, so the
# ForwardDiff extension divides a `Dual` `b` by its plain value first.
@inline residual_ratio(a, b) = a / b

# The root `x` to return. When `f` captures ForwardDiff Duals, `x` is a Dual too, and the
# partials carried through the iterations depend on the path: for a residual with a kink at
# the root they do not converge to the sensitivity of the root. The ForwardDiff extension
# replaces them with the sensitivity from the implicit function theorem at `x`. Other
# numbers pass through.
@inline root_tangent(f, x) = x

@inline function safe_secant(x1, y1, x2, y2)
    a, b = abs(y1), abs(y2)
    den = a + b
    if isinf(den) # fast path
        (isinf(a) || isinf(b)) && return safe_midpoint(x1, x2)
        a /= 2
        b /= 2
        den = a + b
    end
    # May round outside [x1, x2]; the caller handles that
    return residual_ratio(b, den) * x1 + residual_ratio(a, den) * x2
end

@inline function get_ab_factor(y3, y)
    m = 1 - residual_ratio(y3, y)
    return m > 0 ? m : inv(2one(m))
end

# Root of the linear-fractional model  f(x) = (x - r) / (p*x + q)  through the bracket
# (x1, y1), (x2, y2) and a third point (x3, f3) outside it. The bracket ordinates are the
# A&B-corrected residuals and f3 is the true residual of the dropped endpoint. The model fits
# both nearly-quadratic shapes and functions with a pole; for a straight line it gives the
# secant point. With w = x2 - x1, u = x3 - x1 and the residuals relative to y2,
# q1 = y1/y2 and q3 = f3/y2 (so the step does not depend on the scale or the units of f),
# and c = 1 - q1 > 1, the root is
#     r = x1 + t,   t = w*u*q1*(q3 - 1) / (w*(q3 - q1) - u*q3*c).
# The A&B secant point is xs = x1 - w*q1/c and
# its distance to the nearer endpoint is d = w*min(|q1|, 1)/c. The step is kept within
# 0.7*d of xs (on a plateau the model degenerates towards a step function), so it stays
# at least 0.3*d inside the bracket. Multiplied by c, the test reads
#     |t*c + w*q1| <= 0.7*w*min(|q1|, 1),
# with no division. A step outside it is clamped to xs +- 0.7*d on the side the model
# points to. The factor is written as 7/10 so that it keeps the type of the bracket
# (e.g. Float32).
# A non-finite q1 or q3 (a zero y2, or one far smaller than y1 or f3) or a non-finite t
# (overflow in its terms) falls back to the A&B secant. A step that rounds onto x2 returns
# x2. Its residual is already stored, so the caller reuses it instead of evaluating f; the
# closing step may first move the point to x2 - ϵ.
@inline function rational_step(x1, y1, x2, y2, x3, f3)
    q1, q3 = residual_ratio(y1, y2), residual_ratio(f3, y2)
    (isfinite(q1) && isfinite(q3)) || return safe_secant(x1, y1, x2, y2)
    c = 1 - q1
    w, u = x2 - x1, x3 - x1
    t = w * u * q1 * (q3 - 1) / (w * (q3 - q1) - u * q3 * c)
    isfinite(t) || return safe_secant(x1, y1, x2, y2)
    a = abs(q1)
    lim = (a < one(a) ? w * a : w) * 7 / 10 # c * 0.7 * d
    dev = t * c + w * q1                    # c * (x - xs)
    if abs(dev) > lim # Clamp: t = ts +- 0.7*d
        t = ((dev < zero(dev) ? -lim : lim) - w * q1) / c
    end
    x = x1 + t
    # Rounding can put x on x2 when the bracket is a few ulps wide.
    return x < x2 ? x : x2
end

# Root of the model  f(x) = (x - r) / (p*x^2 + q*x + s)  through the bracket (x1, y1), (x2, y2)
# and the endpoints dropped on each side, (xl, fl) left of it and (xr, fr) right of it. The
# bracket ordinates are the A&B-corrected residuals and fl, fr are true residuals, as in
# rational_step. The model contains the 3-point one (p = 0) and the secant, so it is exact
# for them too. Through the four latest iterates such a model has order 1.928
# (t^4 = t^3 + t^2 + t + 1) against 1.839 for three; here the dropped endpoints can be older.
# With h = 1/f, the condition that (x - r)*h is a quadratic gives
#     r = x1 + h[x2, xl, xr] / h[x1, x2, xl, xr].
# The root does not change when all h are multiplied by one factor. With the residuals
# relative to y2 as in rational_step (q1 = y1/y2, ql = fl/y2, qr = fr/y2, c = 1 - q1) and h
# multiplied by q1*ql*qr, every h becomes a product of q's and needs no division. With the
# distances u = (x1 - xl)/w and v = (xr - x2)/w in units of w = x2 - x1, this is r = x1 + t,
#     A = qr*(ql*c*u + ql - q1),   B = ql*(q1*(1 - qr) + qr*c*v),
#     C = q1*(ql*(1 - qr)*(1 + u) + qr*(1 - ql)*v),
#     t = w*C*u*(1 + v) / (B*u*(1 + u) + A*v*(1 + v)),
# where -A and B are the left and right second divided differences of h, scaled. The
# distances are taken in units of w so that the products of up to four of them do not
# underflow or overflow for brackets far from 1 in size (with w itself, the step broke when
# x was scaled by 2^+-300). u, v and the q's are unitless, so the step also works with units
# of x and f. The step is clamped as in rational_step, within 0.7 of the distance from the
# A&B secant point to the nearer endpoint.
# On the 101 benchmark problems: 1844 evaluations against 1870 with three points; on
# 200,000 random functions -0.76 %, with no failures, and on random sub-brackets -1.2 %.
# A non-finite ratio or t (a zero y2, or one far smaller than the other residuals, or
# overflow) falls back to the A&B secant.
# The dropped endpoints can lie from 1e-16 to 1e15 bracket widths away (u, v). A point very
# close to the bracket makes the divided difference sensitive to errors in f, but the 3-point
# step has the same exposure through the same point, and the clamp bounds the damage; a very
# distant point fixes only the model's far-field behaviour (p -> 0 as xr -> infinity while
# f(xr) stays away from 0), so the step tends to the 3-point one through the other dropped
# endpoint. Guards that skip such points were neutral or worse on the benchmark, on random
# brackets and functions, and with noise of 1e-14 to 1e-8 added to f.
@inline function rational_step4(x1, y1, x2, y2, xl, fl, xr, fr)
    q1, ql, qr = residual_ratio(y1, y2), residual_ratio(fl, y2), residual_ratio(fr, y2)
    (isfinite(q1) && isfinite(ql) && isfinite(qr)) || return safe_secant(x1, y1, x2, y2)
    c = 1 - q1
    w = x2 - x1
    s = inv(w)
    u, v = (x1 - xl) * s, (xr - x2) * s
    A = qr * (ql * c * u + (ql - q1))
    qr1, u1, v1 = 1 - qr, 1 + u, 1 + v
    B = ql * (q1 * qr1 + qr * c * v)
    C = q1 * (ql * qr1 * u1 + qr * (1 - ql) * v)
    t = w * C * u * v1 / (B * u * u1 + A * v * v1)
    isfinite(t) || return safe_secant(x1, y1, x2, y2)
    a = abs(q1)
    lim = (a < one(a) ? w * a : w) * 7 / 10 # c * 0.7 * d, see rational_step
    dev = t * c + w * q1                    # c * (x - xs)
    if abs(dev) > lim
        t = ((dev < zero(dev) ? -lim : lim) - w * q1) / c
    end
    x = x1 + t
    return x < x2 ? x : x2
end

# True if the second divided differences on the left (xl, x1, x2) and on the right
# (x1, x2, xr) have opposite signs: an inflection within the bracket, where a model with
# one-signed curvature does worse than the secant. Scaled by positive factors, they are
#     pl = (f2 - f1)*(x1 - xl) - (f1 - fl)*(x2 - x1),
#     pr = (fr - f2)*(x2 - x1) - (f2 - f1)*(xr - x2),
# so only their signs are compared, with no division or product of the two.
@inline function curvature_changes_sign(xl, fl, x1, f1, x2, f2, xr, fr)
    df, w = f2 - f1, x2 - x1
    pl = df * (x1 - xl) - (f1 - fl) * w
    pr = (fr - f2) * w - df * (xr - x2)
    return (pl < zero(pl) && pr > zero(pr)) || (pl > zero(pl) && pr < zero(pr))
end

"""
    ModAB()

ModAB (Modified Anderson-Bjork)

Use the [ModAB method](https://iopscience.iop.org/article/10.1088/1757-899X/1276/1/012010/) to find a root of a bracketed
function, with a convergence rate between 1.618 and 1.870.

The method was introduced in the paper "Modified Anderson-Bjork's method for solving non-linear equations
in structural mechanics" (https://doi.org/10.1088/1757-899X/1276/1/012010) by
N Ganchovski and A Traykov.

This implementation includes the latest improvements made in 2026 by the following paper:
Ganchovski, N.; Smith, O.; Rackauckas, C.; Tomov, L.; Traykov, A.
Improvements to the Modified Anderson–Björck (modAB) Root-Finding Algorithm. Algorithms 2026, 19, 332.
(https://doi.org/10.3390/a19050332) and additional fixes by L.Tomov

The Anderson-Björck phase adds three changes:
1. Rational correction: the A&B secant is corrected for curvature by a 4-point rational model
   through the A&B-corrected bracket and the endpoints last dropped on each side (3 points, with
   the endpoint most recently dropped, while one side has none yet), with the step kept within
   0.7 of the distance from the A&B secant point to the nearer endpoint. The plain A&B secant
   is used when the curvature changes sign within the bracket.
2. Closing step: an A&B point is kept at least half the x-tolerance away from the endpoint
   that was just evaluated, so that one-sided convergence still closes the bracket.
3. Fallback: the phase returns to bisection when the bracket shrinks more slowly than by
   bisection, unless the residual shrinks fast or the endpoint that keeps moving moves at most
   half as far as at the step before (one-sided convergence to a flat root). Each return halves
   the margin of the test that switches from bisection to Anderson-Björck.

If `f` evaluates to `NaN` at an iterate, the solver stops and returns
`ReturnCode.Failure` with that iterate and the current bracket.

When `f` captures a ForwardDiff `Dual` `θ`, the partials of the returned root are the
sensitivity given by the implicit function theorem at the root, `-(∂f/∂θ) / (∂f/∂x)`,
rather than the partials carried through the iterations.
"""
struct ModAB <: AbstractBracketingAlgorithm
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::ModAB, args...;
        maxiters = 1000, abstol = nothing, verbose::NonlinearVerbosity = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`ModAB` only supports out-of-place problems."

    f = Base.Fix2(prob.f, prob.p)
    x1, x2 = bracket_endpoints(prob.tspan)
    y1, y2 = f(x1), f(x2)

    abstol = NonlinearSolveBase.get_tolerance(
        x1, abstol, promote_type(eltype(x1), eltype(x2))
    )

    # The secant step mixes abscissae with residual ratios, so promote the bracket to that
    # type once (e.g. Float32 tspan with Float64 residuals, or Dual residuals from a
    # closure-captured Dual) to keep x1 and x2 the same type throughout the iterations.
    T = typeof(abs(y1) / (abs(y1) + abs(y2)) * x1)
    x1, x2 = convert(T, x1), convert(T, x2)

    if iszero(y1)
        return build_exact_solution(prob, alg, x1, y1, ReturnCode.ExactSolutionLeft)
    end

    if iszero(y2)
        return build_exact_solution(prob, alg, x2, y2, ReturnCode.ExactSolutionRight)
    end

    if same_signs(y1, y2)
        @SciMLMessage(
            "The interval is not an enclosing interval, opposite signs at the \
        boundaries are required.",
            verbose, :non_enclosing_interval
        )
        return build_bracketing_solution(prob, alg, x1, y1, x1, x2, ReturnCode.InitialFailure)
    end

    bisecting = true
    side = 0 # tracks the side that has moved at the previous iteration
    # Give ϵ the type of the bracket width; a zero tolerance also takes its units (e.g. a
    # plain `abstol = 0.0` with a DynamicQuantities bracket)
    ϵ = iszero(abstol) ? zero(x2 - x1) : oftype(x2 - x1, abstol)
    i = 1
    threshold = x2 - x1  # Threshold to fall back to bisection if AB fails to shrink the interval enough
    C = 2 # Safety factor for threshold corresponding to 2 iterations (2^2 * 0.5)
    f1, f2 = y1, y2 # The unmodified function values for correct calculation of symmetry factor after bisection fallback
    # A switching bisection whose midpoint reduces the residual of the replaced endpoint by less
    # than 1 % lies on a plateau; the first A&B step is then not rescaled.
    plateau_ratio = 0.99
    # Each return from A&B to bisection halves the margin of the switching test, so that
    # borderline switches are rejected after unsuccessful A&B phases
    margin = one(abs(y1) / (abs(y1) + abs(y2)))
    MaxResidualSteps = 3 # Max consecutive AB steps kept by a 4x residual reduction alone
    residualSteps = 0
    last = 0 # Endpoint set by the last evaluation: 1 = x1, -1 = x2, 0 = none
    # Move of the endpoint set by the previous A&B step, and that endpoint (0 = none)
    prevStep, prevLast = zero(x2 - x1), 0
    # Last endpoints dropped on the left and on the right, valid once has_l / has_r are set
    xl, fl, xr, fr = x1, f1, x2, f2
    has_l = has_r = false
    while i < maxiters
        local x3, y3
        switching = false # This bisection switches to A&B
        dx = x2 - x1 # Bracket width
        if bisecting # Bisection method is used
            x3 = safe_midpoint(x1, x2) # Avoids possible overflow in x1 + x2
            y3 = f(x3) # Function value at midpoint
        else # Anderson-Bjork method is used
            # Rational correction through both dropped endpoints (4 points), or through the
            # one dropped by the last update while the other side has none yet (3 points), or
            # the A&B secant when the curvature changes sign within the bracket. has_l and has_r
            # tell which dropped endpoints exist; the curvature test needs both. The 4-point
            # model can follow an inflection, but using it across one helped atan/tanh/cubic
            # by 1-2 % and cost more on sign(x)|x|^q roots and on random sub-brackets.
            if has_l && has_r && curvature_changes_sign(xl, fl, x1, f1, x2, f2, xr, fr)
                x3 = safe_secant(x1, y1, x2, y2)
            elseif has_l && has_r
                x3 = rational_step4(x1, y1, x2, y2, xl, fl, xr, fr)
            elseif last == 1 && has_l
                x3 = rational_step(x1, y1, x2, y2, xl, fl)
            elseif last == -1 && has_r
                x3 = rational_step(x1, y1, x2, y2, xr, fr)
            else
                x3 = safe_secant(x1, y1, x2, y2)
            end
            # Closing step: when A&B converges from one side, its next point lands within half
            # the x-tolerance (2ϵ) of the endpoint just evaluated and the bracket does not shrink.
            # A step of ϵ towards the far side then crosses the root and closes the bracket.
            if last == 1
                x3 - x1 < ϵ && x1 + ϵ < x2 && (x3 = x1 + ϵ)
            elseif x2 - x3 < ϵ && x2 - ϵ > x1
                x3 = x2 - ϵ
            end
            if x3 <= x1 # Rounded onto or past an endpoint: reuse its true residual
                x3, y3 = x1, f1
            elseif x3 >= x2
                x3, y3 = x2, f2
            else
                y3 = f(x3)
            end
        end
        if iszero(y3)
            return build_exact_solution(prob, alg, root_tangent(f, x3), y3, ReturnCode.Success)
        elseif isnan(y3)
            return build_bracketing_solution(prob, alg, x3, y3, x1, x2, ReturnCode.Failure)
        elseif dx < 2ϵ
            return build_bracketing_solution(
                prob, alg, root_tangent(f, x3), y3, x1, x2, ReturnCode.Success
            )
        end
        if bisecting
            dy = f2 - f1
            if isfinite(dy)
                ym = (f1 + f2) / 2 # Ordinate of chord at midpoint
                r = 1 - abs(residual_ratio(ym, dy)) # Symmetry factor
                k = r * r # Deviation factor
                # Check if the function is close enough to linear
                if abs(ym - y3) < (k * abs(y3) + k * abs(ym)) * margin
                    bisecting = false
                    switching = true
                    threshold = C * dx # Initialize the bisection fallback threshold
                    y1, y2 = f1, f2  # A&B starts from the true residuals
                end
            end
        end
        if bisecting
            if same_signs(f1, y3)
                xl, fl, has_l = x1, f1, true
                x1, f1, last = x3, y3, 1
            else
                xr, fr, has_r = x2, f2, true
                x2, f2, last = x3, y3, -1
            end
        else # Anderson-Bjork method is used, including the step that switched to it
            yl, yr = f1, f2 # True residuals of the bracket before the update
            x1old, x2old = x1, x2
            if same_signs(f1, y3)
                if side == 1  # Apply Anderson-Bjork correction on the right side
                    y2 *= get_ab_factor(y3, y1)
                elseif !switching || abs(y3) <= plateau_ratio * abs(yl)
                    side = 1 # A switching bisection on a plateau starts the A&B phase afresh
                end
                x3 != x1 && ((xl, fl, has_l) = (x1, f1, true))
                x1, y1, f1, last = x3, y3, y3, 1
            else
                if side == -1  # Apply Anderson-Bjork correction on the left side
                    y1 *= get_ab_factor(y3, y2)
                elseif !switching || abs(y3) <= plateau_ratio * abs(yr)
                    side = -1 # A switching bisection on a plateau starts the A&B phase afresh
                end
                x3 != x2 && ((xr, fr, has_r) = (x2, f2, true))
                x2, y2, f2, last = x3, y3, y3, -1
            end
            # A step that moves the same endpoint as the previous one by at most half as far
            # converges at least as fast as bisection (one-sided convergence to a flat root)
            step = last == 1 ? x1 - x1old : x2 - x2old
            halving = last == prevLast && !iszero(step) && 2abs(step) <= abs(prevStep)
            prevStep, prevLast = step, last
            # Fallback if AB fails to reduce the bracket width, unless the step halved as above, or
            # it still shrinks the residual more than 42 times (2^(1074/200) = 41.4: at this rate
            # the residual underflows within 200 steps from |y| = 1), or shrinks it more than 4
            # times for no more than MaxResidualSteps consecutive steps
            if x2 - x1 > threshold
                yMin = min(abs(yl), abs(yr)) # Best true residual of the bracket
                a3 = abs(y3)
                if halving || 42a3 < yMin
                    # Fast progress in x or in the residual: needs no cap
                elseif residualSteps < MaxResidualSteps && 4a3 < yMin
                    residualSteps += 1
                else
                    bisecting = true   # reset to bisection
                    side = 0
                    margin /= 2
                    residualSteps = 0
                    prevLast = 0
                end
            else
                residualSteps = 0
            end
            threshold /= 2
        end
        if nextfloat(x1) == x2
            return build_bracketing_solution(
                prob, alg, root_tangent(f, x2), f2, x1, x2, ReturnCode.FloatingPointLimit
            )
        end
        i += 1
    end
    return build_bracketing_solution(prob, alg, x1, f1, x1, x2, ReturnCode.MaxIters)
end
