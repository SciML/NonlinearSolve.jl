"""
    Ridder()

A non-allocating ridder method.
"""
struct Ridder <: AbstractBracketingAlgorithm end

@inline function bracketing_step(::Ridder, f::F, left, right, fl, fr, ::Nothing, abstol) where {F}
    mid = safe_midpoint(left, right)
    if mid == left || mid == right
        return left, right, fl, fr, left, fl, nothing, ReturnCode.FloatingPointLimit
    end

    fm = f(mid)
    iszero(fm) && return mid, mid, fm, fm, mid, fm, nothing, ReturnCode.Success
    isnan(fm) && return left, right, fl, fr, mid, fm, nothing, ReturnCode.Failure

    d = fm * fm - fl * fr
    if isfinite(d) && !iszero(d)
        s = sqrt(d)
    else
        scale = max(abs(fl), abs(fm), abs(fr))
        s = scale * sqrt((fm / scale)^2 - (fl / scale) * (fr / scale))
    end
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

@inline function post_step_check(
        ::Ridder, old_left, old_right, left, right, fl, fr, t, ft, state, abstol
    )
    if right - left < abstol
        return true, t, ft, left, right, ReturnCode.Success
    elseif abs((old_right - old_left) / 2) < abstol
        return true, t, ft, old_left, old_right, ReturnCode.Success
    end
    return false, t, ft, left, right, ReturnCode.Default
end
