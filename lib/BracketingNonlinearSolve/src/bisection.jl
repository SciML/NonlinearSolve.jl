"""
    Bisection(; exact_left = false, exact_right = false)

A common bisection method.

### Keyword Arguments

  - `exact_left`: whether to enforce whether the left side of the interval must be exactly
    zero for the returned result. Defaults to false.
  - `exact_right`: whether to enforce whether the right side of the interval must be exactly
    zero for the returned result. Defaults to false.

!!! danger "Keyword Arguments"

    Currently, the keyword arguments are not implemented.
"""
@kwdef struct Bisection <: AbstractBracketingAlgorithm
    exact_left::Bool = false
    exact_right::Bool = false
end

propose_step(::Bisection, left, right, fl, fr, ::Nothing, abstol) = (safe_midpoint(left, right), nothing)

function accept_step(::Bisection, left, right, fl, fr, t, ft, ::Nothing, ::Nothing)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    return left, right, fl, fr, nothing
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::Bisection, args...;
        maxiters = 1000, abstol = nothing, verbose::NonlinearVerbosity = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`Bisection` only supports out-of-place problems."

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
