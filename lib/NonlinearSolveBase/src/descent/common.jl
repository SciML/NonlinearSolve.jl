"""
    DescentResult(;
        δu = missing, u = missing, success = true, linsolve_success = true,
        extras = (;), linsolve_retcode = nothing
    )

Construct a `DescentResult` object.

### Keyword Arguments

  - `δu`: The descent direction.
  - `u`: The new iterate. This is provided only for multi-step methods currently.
  - `success`: Certain Descent Algorithms can reject a descent direction for example
    [`GeodesicAcceleration`](@ref).
  - `linsolve_success`: Whether the linear solve succeeded.
  - `extras`: A named tuple containing intermediates computed during the solve.
    For example, [`GeodesicAcceleration`](@ref) returns `NamedTuple{(:v, :a)}` containing
    the "velocity" and "acceleration" terms.
  - `linsolve_retcode`: Return code of an unsuccessful linear solve, when available. Defaults
    to `ReturnCode.Failure` if the linear solve failed and `ReturnCode.Success` otherwise.
"""
@concrete struct DescentResult
    δu
    u
    success::Bool
    linsolve_success::Bool
    extras
    linsolve_retcode::ReturnCode.T
end

struct TracedDescentResult{DU, U, Success, LinearSuccess, Extras, Retcode}
    δu::DU
    u::U
    success::Success
    linsolve_success::LinearSuccess
    extras::Extras
    linsolve_retcode::Retcode
end

_linsolve_retcode(success::Bool) = success ? ReturnCode.Success : ReturnCode.Failure
_linsolve_retcode(success) = ReturnCode.Failure

function DescentResult(δu, u, success::Bool, linsolve_success::Bool, extras)
    return DescentResult(
        δu, u, success, linsolve_success, extras,
        linsolve_success ? ReturnCode.Success : ReturnCode.Failure
    )
end

function DescentResult(δu, u, success, linsolve_success, extras)
    return TracedDescentResult(
        δu, u, success, linsolve_success, extras, _linsolve_retcode(linsolve_success)
    )
end

function DescentResult(;
        δu = missing, u = missing, success = true, linsolve_success = true,
        extras = (;), linsolve_retcode = _linsolve_retcode(linsolve_success)
    )
    @assert δu !== missing || u !== missing
    if success isa Bool && linsolve_success isa Bool && linsolve_retcode isa ReturnCode.T
        return DescentResult(δu, u, success, linsolve_success, extras, linsolve_retcode)
    end
    return TracedDescentResult(
        δu, u, success, linsolve_success, extras, linsolve_retcode
    )
end

"""
    TrustRegionSubproblem

Choice of trust-region subproblem solver, selected with
`TrustRegion(subproblem = ...)`:

  - `TrustRegionSubproblem.More`: solve `min ‖J δu + fu‖` subject to `‖D δu‖ ≤ Δ`
    nearly exactly via Moré's safeguarded iteration on the damping parameter
    (MINPACK `lmpar`), through [`MoreTrustRegionDescent`](@ref).
  - `TrustRegionSubproblem.Dogleg`: the classical two-piece polygonal dogleg
    approximation to the subproblem solution curve, through [`Dogleg`](@ref).

A custom [`AbstractDescentDirection`](@ref) can also be passed directly to use a
user-defined subproblem solver.
"""
EnumX.@enumx TrustRegionSubproblem begin
    Dogleg
    More
end

"""
    TrustRegionScaling

Choice of the diagonal scaling `D` in the trust-region subproblem
`min ‖J δu + fu‖` subject to `‖D δu‖ ≤ Δ`, selected with
`MoreTrustRegionDescent(scaling = ...)`:

  - `TrustRegionScaling.None`: `D = I`.
  - `TrustRegionScaling.Jacobian`: Moré's scaling `Dᵢᵢ = max(Dᵢᵢ, ‖J[:, i]‖)`,
    which never decreases across iterations and makes the trust region
    scale-covariant. Requires a concrete Jacobian.
  - `TrustRegionScaling.Auto`: engages `Jacobian` scaling only when the problem
    needs it — the decision is taken once per solve from the first Jacobian and
    a matrix-free Jacobian never engages.
"""
EnumX.@enumx TrustRegionScaling begin
    None
    Jacobian
    Auto
end

_more_scaling(s::TrustRegionScaling.T) = s
function _more_scaling(s)
    return throw(
        ArgumentError("`scaling` must be a `TrustRegionScaling` (`None`, `Jacobian`, \
                       or `Auto`), got `$(s)`.")
    )
end

@inline function _map_step!!(f::F, dest, args::Vararg{Any, N}) where {F, N}
    @bb dest .= f.(args...)
    return dest
end
_map_step!!(f, dest::Number, args...) = f(args...)

"""
    normal_form_workspace(J)

Return a workspace that lets [`normal_form_jacobian!!`](@ref) overwrite an existing `JᵀJ`
with `transpose(J) * J` without allocating, or `nothing` when `J`'s type has no specialized
in-place kernel. Descent caches build it once at `init` from the initial Jacobian.

`SparseMatrixCSC` Jacobians get a workspace from the SparseArrays extension. A new Jacobian
type opts in by adding a method of this function together with the matching
`normal_form_jacobian!!(JᵀJ, J, workspace)` method.
"""
normal_form_workspace(::Any) = nothing

"""
    normal_form_jacobian!!(JᵀJ, J, workspace)

Return `transpose(J) * J`, writing it into `JᵀJ` when `JᵀJ` is mutable, and returning a
new array otherwise. The destination must not share storage with `J`.

`workspace` is the result of [`normal_form_workspace`](@ref) on a Jacobian of the same
type as `J`. Callers must use the returned value: a specialized method falls back to the
allocating product when `J`'s sparsity pattern no longer matches `JᵀJ`.
"""
function normal_form_jacobian!!(JᵀJ, J, ::Any)
    @bb JᵀJ = transpose(J) × J
    return JᵀJ
end
