"""
    ModABNewton(; autodiff = nothing)

[`ModAB`](@ref)'s bisection phase followed by [`NewtonBisection`](@ref)'s Newton steps.

The method bisects, without derivatives, until `f` looks linear on the bracket by ModAB's
test, then switches to Newton's method safeguarded by bisection. The derivative is the `jac`
of the `IntervalNonlinearFunction` when it has one, otherwise it comes from automatic
differentiation with the `autodiff` backend, for example `AutoForwardDiff()` after
`using ADTypes: AutoForwardDiff` and `using ForwardDiff`. Without either it is an error.
As in `NewtonBisection`, automatic differentiation is only applied inside the bracket.

Delaying Newton steps can reduce derivative evaluations compared with `NewtonBisection`.
The evaluation counts depend on the function and initial bracket.
"""
@concrete struct ModABNewton <: AbstractBracketingAlgorithm
    autodiff
end

function ModABNewton(; autodiff::Union{Nothing, ADTypes.AbstractADType} = nothing)
    return ModABNewton(autodiff)
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::ModABNewton, args...;
        maxiters = 1000, abstol = nothing, verbose::NonlinearVerbosity = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`ModABNewton` only supports out-of-place problems."

    left, right = floating_bracket(prob.tspan)
    bounds = (left, right)
    fun = interval_derivative(prob, alg, newton_bisection_midpoint(left, right))
    fl, fr = value(fun, left), value(fun, right)
    isnan(fl) && return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.Failure)
    isnan(fr) && return build_bracketing_solution(prob, alg, right, fr, left, right, ReturnCode.Failure)

    abstol = NonlinearSolveBase.get_tolerance(
        left, abstol, promote_type(eltype(left), eltype(right))
    )

    if iszero(fl)
        return build_exact_solution(prob, alg, left, fl, ReturnCode.ExactSolutionLeft)
    end

    if iszero(fr)
        return build_exact_solution(prob, alg, right, fr, ReturnCode.ExactSolutionRight)
    end

    if sign(fl) == sign(fr)
        @SciMLMessage(
            "The interval is not an enclosing interval, opposite signs at the \
        boundaries are required.",
            verbose, :non_enclosing_interval
        )
        return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.InitialFailure)
    end

    for iter in 0:maxiters
        if newton_bisection_done(left, right, abstol)
            retcode = nextfloat(left) == right ? ReturnCode.FloatingPointLimit : ReturnCode.Success
            return newton_bisection_solution(prob, alg, left, right, fl, fr, retcode)
        end

        iter == maxiters && break

        mid = newton_bisection_midpoint(left, right)
        fm = value(fun, mid)
        isnan(fm) && return build_bracketing_solution(prob, alg, mid, fm, left, right, ReturnCode.Failure)
        iszero(fm) && return build_exact_solution(prob, alg, mid, fm, ReturnCode.Success)
        # ModAB's test: f at the midpoint is close to the chord
        chord = (fl + fr) / 2
        r = 1 - abs(chord / (fr - fl))
        linear = abs(chord - fm) < r * r * (abs(chord) + abs(fm))
        if sign(fm) == sign(fl)
            left, fl = mid, fm
        else
            right, fr = mid, fm
        end
        remaining = maxiters - iter - 1
        if linear && remaining > 0 && !newton_bisection_done(left, right, abstol)
            x, fx = abs(fl) <= abs(fr) ? (left, fl) : (right, fr)
            # A user Jacobian may reuse work from the preceding residual evaluation.
            if fun isa UserDerivative && x != mid
                value(fun, x)
            end
            dfx = x in bounds ? endpoint_derivative(fun, x, fx) : derivative(fun, x)
            return newton_bisection_steps(
                prob, alg, fun, left, right, fl, fr, x, fx, dfx, abstol, remaining
            )
        end
    end

    return newton_bisection_solution(prob, alg, left, right, fl, fr, ReturnCode.MaxIters)
end
