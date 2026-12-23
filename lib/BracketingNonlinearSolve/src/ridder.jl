"""
    Ridder()

A non-allocating ridder method.
"""
struct Ridder <: AbstractBracketingAlgorithm end

function bracketing_step(::Ridder, f::F, left, right, fl, fr, ::Nothing, abstol) where {F}
    mid = safe_midpoint(left, right)
    if mid == left || mid == right
        return left, right, fl, fr, left, fl, nothing, ReturnCode.FloatingPointLimit
    end

    fm = f(mid)
    iszero(fm) && return mid, mid, fm, fm, mid, fm, nothing, ReturnCode.Success
    isnan(fm) && return left, right, fl, fr, mid, fm, nothing, ReturnCode.Failure

    scale = max(abs(fl), abs(fm), abs(fr))
    s = scale * sqrt((fm / scale)^2 - (fl / scale) * (fr / scale))
    if iszero(s) || isnan(s)
        return left, right, fl, fr, mid, fm, nothing, ReturnCode.Failure
    end

    x = mid + (mid - left) * sign(fl - fm) * fm / s
    x = clamp_interior(x, left, right)
    fx = f(x)
    iszero(fx) && return x, x, fx, fx, x, fx, nothing, ReturnCode.Success
    isnan(fx) && return left, right, fl, fr, x, fx, nothing, ReturnCode.Failure

    if !same_signs(fx, fm)
        if x < mid
            left, fl, right, fr = x, fx, mid, fm
        else
            left, fl, right, fr = mid, fm, x, fx
        end
    elseif !same_signs(fx, fl)
        right, fr = x, fx
    else
        left, fl = x, fx
    end

    return left, right, fl, fr, x, fx, nothing, ReturnCode.Default
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::Ridder, args...;
        maxiters = 1000, abstol = nothing, verbose::NonlinearVerbosity = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`Ridder` only supports out-of-place problems."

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
        old_left, old_right = left, right
        left, right, fl, fr, t, ft, state, status = bracketing_step(
            alg, f, left, right, fl, fr, state, abstol
        )
        if status == ReturnCode.Success
            return build_exact_solution(prob, alg, t, ft, ReturnCode.Success)
        elseif status == ReturnCode.FloatingPointLimit
            return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.FloatingPointLimit)
        elseif status == ReturnCode.Failure
            return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.Failure)
        end
        if abs((old_right - old_left) / 2) < abstol
            return build_bracketing_solution(prob, alg, t, ft, old_left, old_right, ReturnCode.Success)
        end
    end

    return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.MaxIters)
end
