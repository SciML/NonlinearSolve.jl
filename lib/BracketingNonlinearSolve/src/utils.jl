"""
Builder for exact bracketing problems solution.
"""
function build_exact_solution(prob, alg, u, resid, retcode)
    return SciMLBase.build_solution(
        prob, alg, u, resid; retcode, left = u, right = u
    )
end

"""
Builder for bracketing problems solution.
Ensure that left/right are in the same order as tspan for consistency.
"""
function build_bracketing_solution(prob, alg, u, resid, bound1, bound2, retcode)
    return if xor(bound1 < bound2, prob.tspan[1] < prob.tspan[2])
        SciMLBase.build_solution(
            prob, alg, u, resid; retcode, left = bound2, right = bound1
        )
    else
        SciMLBase.build_solution(
            prob, alg, u, resid; retcode, left = bound1, right = bound2
        )
    end
end

@inline same_signs(x, y) = (x < 0 && y < 0) || (x > 0 && y > 0)

@inline safe_midpoint(x1, x2) = x1 / 2 + x2 / 2

@inline function safe_secant(x1, y1, x2, y2)
    a, b = abs(y1), abs(y2)
    den = a + b
    if isinf(den) # fast path
        (isinf(a) || isinf(b)) && return safe_midpoint(x1, x2)
        a /= 2
        b /= 2
        den = a + b
    end
    return clamp((b / den) * x1 + (a / den) * x2, x1, x2)
end

@inline function update_bracket(left, right, fl, fr, t, ft)
    return same_signs(fl, ft) ? (t, right, ft, fr) : (left, t, fl, ft)
end

@inline function clamp_interior(t, left, right)
    tT = convert(typeof(left), t)
    isnan(tT) && return safe_midpoint(left, right)
    return clamp(tT, nextfloat(left), prevfloat(right))
end

@inline normalize_verbose(verbose::NonlinearVerbosity) = verbose
@inline normalize_verbose(verbose::AbstractVerbosityPreset) = NonlinearVerbosity(verbose)
@inline function normalize_verbose(verbose::Bool)
    return verbose ? NonlinearVerbosity() : NonlinearVerbosity(None())
end

"""
    ordered_bracket_endpoints(tspan)

The two entries of `tspan`, promoted to one type and ordered as `(left, right)`, together
with the exact-solution return codes `(exact_left, exact_right)` matching the original
order of `tspan`. Any iterable with exactly two entries works; a third entry is an error,
raised before the residual is evaluated.
"""
function ordered_bracket_endpoints(tspan)
    next1 = iterate(tspan)
    next1 === nothing && throw(bracket_arity_error())
    next2 = iterate(tspan, next1[2])
    next2 === nothing && throw(bracket_arity_error())
    iterate(tspan, next2[2]) === nothing || throw(bracket_arity_error())
    a, b = promote(next1[1], next2[1])
    exact = (ReturnCode.ExactSolutionLeft, ReturnCode.ExactSolutionRight)
    exact_left, exact_right = a <= b ? exact : reverse(exact)
    # Mooncake has rules for `min` and `max` but not for `minmax`, which on aarch64 is an
    # `llvmcall` in Julia 1.10 and 1.11: https://github.com/chalk-lab/Mooncake.jl/issues/1517
    return min(a, b), max(a, b), exact_left, exact_right
end

"""
    bracket_endpoints(tspan)

The two entries of `tspan`, promoted to one type and ordered. Any iterable with exactly two
entries works; a third entry is an error, raised before the residual is evaluated.
"""
function bracket_endpoints(tspan)
    a, b, _, _ = ordered_bracket_endpoints(tspan)
    return a, b
end

bracket_arity_error() = ArgumentError("an interval bracket has exactly two entries")

"""
    check_initial_bracket(prob, alg, left, right, fl, fr, verbose; exact_left, exact_right)

Return a terminal solution if either endpoint is an exact root or if the interval does not
enclose a sign change; otherwise return `nothing`.
"""
function check_initial_bracket(
        prob, alg, left, right, fl, fr, verbose;
        exact_left = ReturnCode.ExactSolutionLeft,
        exact_right = ReturnCode.ExactSolutionRight,
    )
    iszero(fl) && return build_exact_solution(prob, alg, left, fl, exact_left)
    iszero(fr) && return build_exact_solution(prob, alg, right, fr, exact_right)
    if same_signs(fl, fr) || sign(fl) == sign(fr)
        @SciMLMessage(
            "The interval is not an enclosing interval, opposite signs at the \
        boundaries are required.",
            verbose, :non_enclosing_interval
        )
        return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.InitialFailure)
    end
    return nothing
end
