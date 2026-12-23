"""
    Falsi()

A non-allocating regula falsi method.
"""
struct Falsi <: AbstractBracketingAlgorithm end

init_bracketing_state(::Falsi, left, right, fl, fr, abstol) = false

function propose_step(::Falsi, left, right, fl, fr, bisecting::Bool, abstol)
    bisecting && return safe_midpoint(left, right), true
    mid = (fr * left - fl * right) / (fr - fl)
    for _ in 1:10
        mid = max(left, prevfloat(mid))
    end
    if mid <= left || mid >= right
        return safe_midpoint(left, right), true
    end
    return mid, false
end

function accept_step(::Falsi, left, right, fl, fr, t, ft, _, bisecting::Bool)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    return left, right, fl, fr, bisecting
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::Falsi, args...;
        maxiters = 1000, abstol = nothing, verbose = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`Falsi` only supports out-of-place problems."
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
        if abs(ft) < abstol
            state = true
        end
    end

    return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.MaxIters)
end
