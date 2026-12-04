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

"""
    bracket_endpoints(tspan; promote_endpoints = true)

The two ordered entries of `tspan`, promoted to one type if `promote_endpoints` is true.
Any iterable with exactly two entries works.
"""
function bracket_endpoints(tspan; promote_endpoints = true)
    next1 = iterate(tspan)
    next1 === nothing && throw(bracket_arity_error())
    next2 = iterate(tspan, next1[2])
    next2 === nothing && throw(bracket_arity_error())
    iterate(tspan, next2[2]) === nothing || throw(bracket_arity_error())
    a, b = next1[1], next2[1]
    if promote_endpoints
        a, b = promote(a, b)
        # Mooncake has rules for `min` and `max` but not for `minmax`, which on aarch64 is an
        # `llvmcall` in Julia 1.10 and 1.11: https://github.com/chalk-lab/Mooncake.jl/issues/1517
        return min(a, b), max(a, b)
    end
    return isless(b, a) ? (b, a) : (a, b)
end

bracket_arity_error() = ArgumentError("an interval bracket has exactly two entries")
