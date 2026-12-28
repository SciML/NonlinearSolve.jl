"""
    LimitedMemoryBroyden(;
        max_resets::Int = 3, linesearch = nothing, threshold = Val(10),
        reset_tolerance = nothing, alpha = nothing,
        reduction_method = Val(:simple), to_retain = nothing
    )

An implementation of `LimitedMemoryBroyden` [ziani2008autoadaptative](@cite) with resetting
and line search.

### Keyword Arguments

  - `max_resets`: the maximum number of resets to perform. Defaults to `3`.
  - `reset_tolerance`: the tolerance for the reset check. Defaults to
    `sqrt(eps(real(eltype(u))))`.
  - `threshold`: maximum number of rank-one corrections. Defaults to `Val(10)`.
    The `Val(:restart)` and `Val(:svd)` methods require a positive `Int` or its `Val`.
    Scalar problems use standard Broyden without storing or reducing corrections.
  - `reduction_method`: how to make room for a new correction when storage is full.
    This preserves the initial scaling and does not count against `max_resets`.

      + `Val(:simple)` (default): overwrite the oldest correction with the new one.
      + `Val(:restart)`: discard all corrections before computing the new one.
      + `Val(:svd)`: keep only the leading singular components of the accumulated
        correction before computing the new one. Requires QR and SVD support for
        the array and element types.
  - `to_retain`: number of components to keep for `Val(:svd)`, from zero to
    `threshold - 1`. Defaults to `max(threshold - 2, 0)`. The number retained is
    capped at the state dimension and one less than the effective storage capacity.
  - `alpha`: The initial Jacobian inverse is set to be `(αI)⁻¹`. Defaults to `nothing`
    which implies `α = max(norm(u), 1) / (2 * norm(fu))`.
"""
function LimitedMemoryBroyden(;
        max_resets::Int = 3, linesearch = nothing, threshold::Union{Val, Int} = Val(10),
        reset_tolerance = nothing, alpha = nothing,
        reduction_method::Val = Val(:simple), to_retain::Union{Nothing, Int} = nothing
    )
    threshold isa Int && (threshold = Val(threshold))
    reduction = broyden_reduction(threshold, reduction_method, to_retain)
    return QuasiNewtonAlgorithm(;
        linesearch,
        descent = NewtonDescent(),
        update_rule = GoodBroydenUpdateRule(reduction),
        max_resets,
        initialization = BroydenLowRankInitialization(alpha, threshold),
        reinit_rule = NoChangeInStateReset(; reset_tolerance),
        name = :LimitedMemoryBroyden,
        concrete_jac = Val(false)
    )
end

function broyden_reduction(::Val{m}, method, to_retain) where {m}
    if method isa Union{Val{:restart}, Val{:svd}} && !(m isa Int && m > 0)
        throw(ArgumentError(lazy"`threshold` must be a positive Int"))
    end
    if method isa Val{:svd}
        r = something(to_retain, max(m - 2, 0))
        0 ≤ r < m || throw(ArgumentError(lazy"`to_retain` must be in 0:$(m - 1)"))
        return r
    end
    if to_retain !== nothing
        throw(ArgumentError(lazy"`to_retain` requires `reduction_method = Val(:svd)`"))
    end
    method isa Union{Val{:simple}, Val{:restart}} && return method
    throw(ArgumentError(lazy"Unknown reduction method: $method"))
end

# The default circular buffer overwrites the oldest column in mul! after the update.
reduce_rank!(::BroydenLowRankJacobian, ::Val{:simple}) = nothing

function reduce_rank!(J::BroydenLowRankJacobian, ::Val{:restart})
    J.idx ≥ size(J.U, 2) && (J.idx = 0)
    return
end

function reduce_rank!(J::BroydenLowRankJacobian, to_retain::Int)
    J.idx < size(J.U, 2) && return
    r = min(to_retain, size(J.U, 2) - 1, size(J)...)
    if r > 0
        # U * Vᵀ = (U * Rᵀ) * Qᵀ. Only factor the tall, narrow correction, never
        # the full inverse. The stored right factor is transposed, not conjugated.
        Q, R = LinearAlgebra.qr(J.Vᵀ)
        F = LinearAlgebra.svd(J.U * transpose(R))
        # On Julia 1.10, AbstractQ pads a transposed view using scalar indexing.
        # Materialize it on the same backend before updating either cached factor.
        rhs = similar(F.U, size(F.Vt, 2), r)
        @views rhs .= transpose(F.Vt[1:r, :])
        right = Q * rhs
        @views J.U[:, 1:r] .= F.U[:, 1:r] .* transpose(F.S[1:r])
        @views J.Vᵀ[:, 1:r] .= right
    end
    J.idx = r
    return
end
