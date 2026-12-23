module Impl

    using ..BracketingNonlinearSolve: same_signs

    prevfloat_tdir(x, x0, x1) = ifelse(x1 > x0, prevfloat(x), nextfloat(x))
    nextfloat_tdir(x, x0, x1) = ifelse(x1 > x0, nextfloat(x), prevfloat(x))
    max_tdir(a, b, x0, x1) = ifelse(x1 > x0, max(a, b), min(a, b))

    @inline function bracket(a, fa, b, fb, c, fc)
        if iszero(fc)
            return a, fa, b, fb, c, fc
        elseif same_signs(fa, fc)
            return c, fc, b, fb, a, fa
        else
            return a, fa, c, fc, b, fb
        end
    end

    function bracket(f::F, a, b, c) where {F}
        fa, fb, fc = f(a), f(b), f(c)
        ā, _, b̄, _, d, _ = bracket(a, fa, b, fb, c, fc)
        return ā, b̄, d
    end

    function newton_quadratic(a, fa, b, fb, d, fd, k)
        A = ((fd - fb) / (d - b) - (fb - fa) / (b - a)) / (d - a)
        B = (fb - fa) / (b - a)

        if iszero(A)
            return a - (1 / B) * fa
        elseif same_signs(A, fa)
            rᵢ₋₁ = a
        else
            rᵢ₋₁ = b
        end

        for _ in 1:k
            rᵢ = rᵢ₋₁ -
                (fa + B * (rᵢ₋₁ - a) + A * (rᵢ₋₁ - a) * (rᵢ₋₁ - b)) /
                (B + A * (2 * rᵢ₋₁ - a - b))
            rᵢ₋₁ = rᵢ
        end

        return rᵢ₋₁
    end

    function newton_quadratic(f::F, a, b, d, k) where {F}
        return newton_quadratic(a, f(a), b, f(b), d, f(d), k)
    end

    function ipzero(a, fa, b, fb, c, fc, d, fd)
        Q₁₁ = (c - d) * fc / (fd - fc)
        Q₂₁ = (b - c) * fb / (fc - fb)
        Q₃₁ = (a - b) * fa / (fb - fa)
        D₂₁ = (b - c) * fc / (fc - fb)
        D₃₁ = (a - b) * fb / (fb - fa)
        Q₂₂ = (D₂₁ - Q₁₁) * fb / (fd - fb)
        Q₃₂ = (D₃₁ - Q₂₁) * fa / (fc - fa)
        D₃₂ = (D₃₁ - Q₂₁) * fc / (fc - fa)
        Q₃₃ = (D₃₂ - Q₂₂) * fa / (fd - fa)

        return a + Q₃₁ + Q₃₂ + Q₃₃
    end

    function ipzero(f::F, a, b, c, d) where {F}
        return ipzero(a, f(a), b, f(b), c, f(c), d, f(d))
    end

end

# Internal bracketing step protocol shared by all true bracketing algorithms and
# `NewtonBracket`. Each algorithm implements:
#   - `init_bracketing_state(alg, left, right, fl, fr, abstol)` -> immutable concrete state
#   - Either `propose_step` + `accept_step` (single evaluation per step) or
#     `bracketing_step` directly (multi-evaluation steps: `Ridder`, `Alefeld`)
#   - Optionally `on_external_step(alg, left, right, fl, fr, t, ft, state)` when an
#     external step (such as a Newton step) updates the bracket.
init_bracketing_state(alg, left, right, fl, fr, abstol) = nothing

function bracketing_step(alg, f::F, left, right, fl, fr, state, abstol) where {F}
    nextfloat(left) == right && return left, right, fl, fr, left, fl, state, ReturnCode.FloatingPointLimit
    t, meta = propose_step(alg, left, right, fl, fr, state, abstol)
    t = clamp_interior(t, left, right)
    ft = f(t)
    iszero(ft) && return t, t, ft, ft, t, ft, state, ReturnCode.Success
    isnan(ft) && return left, right, fl, fr, t, ft, state, ReturnCode.Failure
    left, right, fl, fr, state = accept_step(alg, left, right, fl, fr, t, ft, state, meta)
    return left, right, fl, fr, t, ft, state, ReturnCode.Default
end

function on_external_step(alg, left, right, fl, fr, t, ft, state)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    return left, right, fl, fr, state
end
