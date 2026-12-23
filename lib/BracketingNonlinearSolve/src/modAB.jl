@inline function get_ab_factor(y3, y)
    m = 1 - y3 / y
    return m > 0 ? m : inv(2 * one(m))
end

"""
    ModAB()

ModAB (Modified Anderson-Bjork)

Use the [ModAB method](https://iopscience.iop.org/article/10.1088/1757-899X/1276/1/012010/) to find a root of a bracketed
function, with a convergence rate between 1.7 and 1.8.

The method was introduced in the paper "Modified Anderson-Bjork's method for solving non-linear equations
in structural mechanics" (https://doi.org/10.1088/1757-899X/1276/1/012010) by
N Ganchovski and A Traykov.

This implementation includes the latest improvements made in 2026 by the following paper:
Ganchovski, N.; Smith, O.; Rackauckas, C.; Tomov, L.; Traykov, A.
Improvements to the Modified Anderson–Björck (modAB) Root-Finding Algorithm. Algorithms 2026, 19, 332.
(https://doi.org/10.3390/a19050332) and additional fixes by L.Tomov

If `f` evaluates to `NaN` at an iterate, the solver stops and returns
`ReturnCode.Failure` with that iterate and the current bracket.
"""
struct ModAB <: AbstractBracketingAlgorithm end

function init_bracketing_state(::ModAB, left, right, fl, fr, abstol)
    return (;
        bisecting = true,
        side = 0, # tracks the side that has moved at the previous iteration
        threshold = right - left, # fallback threshold if AB fails to shrink enough
        y1 = fl,
        y2 = fr,
        yMin = zero(fl), # smallest unmodified residual at the previous AB step
    )
end

function propose_step(::ModAB, left, right, fl, fr, state, abstol)
    t = state.bisecting ? safe_midpoint(left, right) : safe_secant(left, state.y1, right, state.y2)
    return t, nothing
end

function accept_step(::ModAB, left, right, fl, fr, t, ft, state, _)
    (; bisecting, side, threshold, y1, y2, yMin) = state
    C = 2 # Safety factor for threshold corresponding to 2 iterations (2^2 * 0.5)
    if bisecting
        if isfinite(fr - fl)
            ym = (fl + fr) / 2 # Ordinate of chord at midpoint
            r = 1 - abs(ym / (fr - fl)) # Symmetry factor
            k = r * r # Deviation factor
            if abs(ym - ft) < k * abs(ft) + k * abs(ym) # Check if close enough to linear
                bisecting = false
                threshold = C * (right - left) # Initialize the bisection fallback threshold
                y1, y2 = fl, fr # A&B starts from the true residuals
            end
        end
    else
        threshold /= 2
        yMin = min(abs(fl), abs(fr))
    end
    if bisecting
        if same_signs(fl, ft)
            left, fl = t, ft
        else
            right, fr = t, ft
        end
    else
        if same_signs(fl, ft)
            if side == 1 # Apply Anderson-Bjork correction on the right side
                y2 *= get_ab_factor(ft, y1)
            end
            left, y1, fl, side = t, ft, ft, 1
        else
            if side == -1 # Apply Anderson-Bjork correction on the left side
                y1 *= get_ab_factor(ft, y2)
            end
            right, y2, fr, side = t, ft, ft, -1
        end
        if right - left > threshold && abs(ft) > yMin / 2
            bisecting = true # reset to bisection
            side = 0
        end
    end
    return left, right, fl, fr, (; bisecting, side, threshold, y1, y2, yMin)
end

function on_external_step(::ModAB, left, right, fl, fr, t, ft, state)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    new_state = (;
        state.bisecting,
        side = 0,
        threshold = 2 * (right - left),
        y1 = fl,
        y2 = fr,
        yMin = min(abs(fl), abs(fr)),
    )
    return left, right, fl, fr, new_state
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::ModAB, args...;
        maxiters = 1000, abstol = nothing, verbose::NonlinearVerbosity = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`ModAB` only supports out-of-place problems."

    f = Base.Fix2(prob.f, prob.p)
    x1, x2, exact_left, exact_right = ordered_bracket_endpoints(prob.tspan)
    y1, y2 = f(x1), f(x2)

    abstol = NonlinearSolveBase.get_tolerance(
        x1, abstol, promote_type(eltype(x1), eltype(x2))
    )

    # The secant step mixes abscissae with residual ratios, so promote the bracket to that
    # type once (e.g. Float32 tspan with Float64 residuals, or Dual residuals from a
    # closure-captured Dual) to keep x1 and x2 the same type throughout the iterations.
    T = typeof(abs(y1) / (abs(y1) + abs(y2)) * x1)
    x1, x2 = convert(T, x1), convert(T, x2)

    init_sol = check_initial_bracket(
        prob, alg, x1, x2, y1, y2, verbose; exact_left, exact_right
    )
    init_sol === nothing || return init_sol

    state = init_bracketing_state(alg, x1, x2, y1, y2, abstol)
    i = 1
    while i < maxiters
        t, _ = propose_step(alg, x1, x2, y1, y2, state, abstol)
        y3 = t == x1 ? y1 : t == x2 ? y2 : f(t)
        if iszero(y3)
            return build_exact_solution(prob, alg, t, y3, ReturnCode.Success)
        elseif isnan(y3)
            return build_bracketing_solution(prob, alg, t, y3, x1, x2, ReturnCode.Failure)
        elseif (x2 - x1) < 2 * abstol
            return build_bracketing_solution(prob, alg, t, y3, x1, x2, ReturnCode.Success)
        end
        x1, x2, y1, y2, state = accept_step(alg, x1, x2, y1, y2, t, y3, state, nothing)
        if nextfloat(x1) == x2
            return build_bracketing_solution(prob, alg, x2, f(x2), x1, x2, ReturnCode.FloatingPointLimit)
        end
        i += 1
    end
    return build_bracketing_solution(prob, alg, x1, y1, x1, x2, ReturnCode.MaxIters)
end
