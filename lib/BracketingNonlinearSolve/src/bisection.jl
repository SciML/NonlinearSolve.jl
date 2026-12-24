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

@inline propose_step(::Bisection, left, right, fl, fr, ::Nothing, abstol) = (safe_midpoint(left, right), nothing)

@inline function accept_step(::Bisection, left, right, fl, fr, t, ft, ::Nothing, ::Nothing)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    return left, right, fl, fr, nothing
end
