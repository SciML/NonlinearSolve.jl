"""
    Brent()

Left non-allocating Brent method.

Brent's method as Brent (1973, *Algorithms for Minimization without Derivatives*,
ch. 4) and Numerical Recipes' `zbrent` give it: inverse quadratic interpolation or a
secant step when either shrinks the bracket fast enough, bisection otherwise, and a
minimum step -- when an interpolated step would move the estimate by less than
`tol1 = 2 eps(b) + abstol`, it moves by `tol1` towards the other end of the bracket
instead, so that the far end is replaced even when every interpolated iterate lands
on the same side of the root. Each iteration evaluates `f` once.
"""
struct Brent <: AbstractBracketingAlgorithm end

@inline function _brent_normalize(a, fa, b, fb, c, fc, d, e)
    # keep the root between b and c
    if signbit(fb) == signbit(fc)
        c, fc = a, fa
        d = e = b - a
    end
    # keep b the better of the two
    if abs(fc) < abs(fb)
        a, b, c = b, c, b
        fa, fb, fc = fb, fc, fb
    end
    return (; a, fa, b, fb, c, fc, d, e)
end

function init_bracketing_state(::Brent, left, right, fl, fr, abstol)
    return _brent_normalize(left, fl, right, fr, right, fr, right - left, right - left)
end

function propose_step(::Brent, left, right, fl, fr, state, abstol)
    (; a, fa, b, fb, c, fc, d, e) = state
    xm = (c - b) / 2
    tol1 = 2 * eps(b) + abstol
    if abs(xm) <= tol1
        # The bracket is already at the resolution of the minimum step, which
        # only happens with an `abstol` below a few ulps: bisect down to
        # adjacent floats.
        d = xm
        e = d
    elseif abs(e) ≥ tol1 && abs(fa) > abs(fb)
        # interpolate: secant with two distinct points, else inverse quadratic
        s = fb / fa
        if a == c
            p = 2 * xm * s
            q = 1 - s
        else
            q = fa / fc
            r = fb / fc
            p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1))
            q = (q - 1) * (r - 1) * (s - 1)
        end
        p > 0 && (q = -q)
        p = abs(p)
        # accept it only if it stays inside the bracket and shrinks faster than
        # the step before last
        if 2 * p < min(3 * xm * q - abs(tol1 * q), abs(e * q))
            e = d
            d = p / q
        else
            d = xm
            e = d
        end
    else
        d = xm
        e = d
    end

    # The minimum step: never move by less than tol1, and when the step would be
    # smaller, move by tol1 towards the contrapoint. Without it, once every
    # interpolated iterate lands on the same side of the root, the far end of the
    # bracket is only ever replaced by bisection. The minimum step is taken only
    # when `abs(xm) > tol1`, so the new point stays strictly inside the bracket.
    t = b + ((abs(d) > tol1 || abs(xm) <= tol1) ? d : copysign(tol1, xm))
    return t, (; d, e)
end

function accept_step(::Brent, left, right, fl, fr, t, ft, state, meta)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    new_state = _brent_normalize(
        state.b, state.fb, t, ft, state.c, state.fc, meta.d, meta.e
    )
    return left, right, fl, fr, new_state
end

function on_external_step(::Brent, left, right, fl, fr, t, ft, state)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    new_state = _brent_normalize(
        state.b, state.fb, t, ft, state.c, state.fc, t - state.b, state.d
    )
    return left, right, fl, fr, new_state
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::Brent, args...;
        maxiters = 1000, abstol = nothing, verbose = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`Brent` only supports out-of-place problems."
    verbose = normalize_verbose(verbose)

    f = Base.Fix2(prob.f, prob.p)
    left, right, exact_left, exact_right = ordered_bracket_endpoints(prob.tspan)
    fl, fr = f(left), f(right)

    abstol = NonlinearSolveBase.get_tolerance(
        left, abstol, promote_type(eltype(left), eltype(right))
    )

    init_sol = check_initial_bracket(
        prob, alg, left, right, fl, fr, verbose; exact_left, exact_right
    )
    init_sol === nothing || return init_sol

    state = init_bracketing_state(alg, left, right, fl, fr, abstol)
    for _ in 1:maxiters
        if abs((state.c - state.b) / 2) < abstol
            return build_bracketing_solution(
                prob, alg, state.b, state.fb, state.b, state.c, ReturnCode.Success
            )
        end
        if nextfloat(left) == right
            return build_bracketing_solution(
                prob, alg, state.b, state.fb, state.b, state.c, ReturnCode.FloatingPointLimit
            )
        end
        left, right, fl, fr, t, ft, state, status = bracketing_step(
            alg, f, left, right, fl, fr, state, abstol
        )
        if status == ReturnCode.Success
            return build_exact_solution(prob, alg, t, ft, ReturnCode.Success)
        elseif status == ReturnCode.FloatingPointLimit
            return build_bracketing_solution(
                prob, alg, state.b, state.fb, state.b, state.c, ReturnCode.FloatingPointLimit
            )
        elseif status == ReturnCode.Failure
            return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.Failure)
        end
    end

    return build_bracketing_solution(
        prob, alg, state.b, state.fb, state.b, state.c, ReturnCode.MaxIters
    )
end
