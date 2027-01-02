"""
    ITP(; scaled_k1::Union{Real, Nothing} = nothing, k2::Real = 2, n0::Int = 10)

ITP (Interpolate Truncate & Project)

Use the [ITP method](https://en.wikipedia.org/wiki/ITP_method) to find a root of a bracketed
function, with a convergence rate between 1 and 1.62.

This method was introduced in the paper "An Enhancement of the Bisection Method Average
Performance Preserving Minmax Optimality" (https://doi.org/10.1145/3423597) by
I. F. D. Oliveira and R. H. C. Takahashi.

### Tuning Parameters

The following keyword parameters are accepted.

  - `n₀::Int = 10`, the 'slack'. Must not be negative. When n₀ = 0 the worst-case is
    identical to that of bisection, but increasing n₀ provides greater opportunity for
    superlinearity.
  - `scaled_k1 = nothing`. The default uses `0.2f0` for Float32 brackets and `0.2` otherwise.
    An explicitly supplied value must not be negative.
    Lower values produce tighter asymptotic behaviour, while higher values improve the
    steady-state behaviour when truncation is not helpful.
  - `κ₂::Real = 2`. Must lie in [1, 1+ϕ ≈ 2.62). Higher values allow for a greater
    convergence rate, but also make the method more succeptable to worst-case performance.
    In practice, κ₂=1, 2 seems to work well due to the computational simplicity, as κ₂ is
    used as an exponent in the method.

### Computation of κ₁

In the current implementation, we compute κ₁ = scaled_κ₁·|Δx₀|^(1 - κ₂); this allows κ₁ to
adapt to the length of the interval and keep the proposed steps proportional to Δx.

### Worst Case Performance

n½ + `n₀` iterations, where n½ is the number of iterations using bisection
(n½ = ⌈log2(Δx)/2`tol`⌉).

### Asymptotic Performance

If `f` is twice differentiable and the root is simple, then with `n₀` > 0 the convergence
rate is √`κ₂`.
"""
@concrete struct ITP <: AbstractBracketingAlgorithm
    scaled_k1
    k2
    n0::Int
end

function ITP(; scaled_k1::Union{Real, Nothing} = nothing, k2::Real = 2, n0::Int = 10)
    scaled_k1 !== nothing && scaled_k1 < 0 && error("Hyper-parameter κ₁ should not be negative")
    n0 < 0 && error("Hyper-parameter n₀ should not be negative")
    if !(1 <= k2 <= 1.5 + sqrt(5) / 2)
        throw(ArgumentError("Hyper-parameter κ₂ should be between 1 and 1 + ϕ where \
                             ϕ ≈ 1.618... is the golden ratio"))
    end
    return ITP(scaled_k1, k2, n0)
end

@inline function init_bracketing_state(alg::ITP, left, right, fl, fr, abstol)
    span = right - left
    k2 = alg.k2
    scaled_k1 = something(alg.scaled_k1, span isa Float32 ? 0.2f0 : 0.2)
    k1 = scaled_k1 * span^(1 - k2) # k1 > 0
    n0 = alg.n0
    if iszero(abstol) || span / 2 > abstol * floatmax(typeof(span))
        # Workaround for when span / (2 * abstol) == Inf
        ϵ_s = span / 2 * exp2(n0)
    else
        n_h = exponent(span / (2 * abstol))
        ϵ_s = abstol * exp2(n_h) * exp2(n0)
    end
    return (; k1, k2, ϵ_s)
end

@inline function propose_step(::ITP, left, right, fl, fr, state, abstol)
    span = right - left
    mid = safe_midpoint(left, right)
    r = max(zero(span), state.ϵ_s - span / 2)
    den = fl - fr
    x_f = isfinite(den) ? left + span * (fl / den) : safe_secant(left, fl, right, fr) # Interpolation Step
    δ = max(state.k1 * span^state.k2, eps(x_f))
    diff = mid - x_f
    xt = ifelse(δ ≤ abs(diff), x_f + copysign(δ, diff), mid) # Truncation Step
    xp = ifelse(abs(xt - mid) ≤ r, xt, mid - copysign(r, diff)) # Projection Step
    return (xt isa Float32 ? Float32(xp) : xp), xt
end

@inline function accept_step(::ITP, left, right, fl, fr, t, ft, state, _)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    return left, right, fl, fr, (; state.k1, state.k2, ϵ_s = state.ϵ_s / 2)
end

@inline function on_external_step(::ITP, left, right, fl, fr, t, ft, state)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    return left, right, fl, fr, (; state.k1, state.k2, ϵ_s = state.ϵ_s / 2)
end

@inline function pre_step_check(alg::ITP, f::F, left, right, fl, fr, state, abstol) where {F}
    if right - left < 2 * abstol
        _, xt = propose_step(alg, left, right, fl, fr, state, abstol)
        return true, xt, f(xt), ReturnCode.Success
    end
    return false, left, fl, ReturnCode.Default
end

@inline function post_step_check(
        ::ITP, old_left, old_right, left, right, fl, fr, t, ft, state, abstol
    )
    if nextfloat(left) == right
        return true, right, fr, left, right, ReturnCode.FloatingPointLimit
    end
    return false, t, ft, left, right, ReturnCode.Default
end
