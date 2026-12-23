"""
    Falsi()

A non-allocating regula falsi method.
"""
struct Falsi <: AbstractBracketingAlgorithm end

@inline init_bracketing_state(::Falsi, left, right, fl, fr, abstol) = false

@inline function propose_step(::Falsi, left, right, fl, fr, bisecting::Bool, abstol)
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

@inline function accept_step(::Falsi, left, right, fl, fr, t, ft, _, bisecting::Bool, abstol)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    return left, right, fl, fr, bisecting || abs(ft) < abstol
end
