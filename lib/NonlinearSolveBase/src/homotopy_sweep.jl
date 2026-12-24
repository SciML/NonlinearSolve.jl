"""
    HomotopySweep(;
        inner = nothing, nsteps = nothing, adaptive = true,
        initial_step_factor = 0.1, min_dλ = nothing, max_step_factor = 1.0,
        expand_factor = 2.0, expand_threshold = 2, expand_quality = 0.25,
        predictor = :secant, tracking_maxiters = 10, tracking_abstol = nothing,
        maxsteps = 10000, store_original = Val(false)
    )

Natural-parameter continuation solver for `SciMLBase.HomotopyProblem`. The
scalar continuation parameter ``λ`` is swept across the problem's `λspan`. The sweep
first solves the system at `λspan[1]` (for the canonical `(0, 1)` span, the
`simplified` system — the form the homotopy is designed to make solvable from a cold
start) starting from `u0`; each subsequent step fixes ``λ``, predicts a warm start by
extrapolating along the solution path, and corrects it by solving the resulting
standard nonlinear system with `inner`.

The inner solver is initialized once and re-driven each step through the
`init`/`reinit!`/`solve!` cache interface, so the continuation loop reuses the inner
solver's workspace (Jacobian buffers, linear-solver storage) instead of reconstructing
the solver every step; the sweep's own per-step state lives in a fixed set of
preallocated buffers. The complete sweep also supports the standard
`init`/`reinit!`/`solve!` interface: initialize once, optionally update `u0` and `p`
with `reinit!`, and call `solve!` repeatedly to reuse both the continuation buffers
and the inner nonlinear-solver cache across homotopy problems of the same type. Solver
options such as `abstol` can also be updated when the option was supplied to `init`
and its type is unchanged. If `reinit!` throws (for example, when a `postcondition`
rejects a new start or parameter), the previous problem and solver options remain
installed and the prepared anchor guess is invalidated so a subsequent `solve!`
rebuilds the anchor from the retained problem.

When the inner solver is a polyalgorithm (as the default is),
the warm-started tracking steps additionally arm best-subalgorithm retention on that
cache (see [`NonlinearSolvePolyAlgorithm`](@ref)): each step resumes from the
subalgorithm that produced the previous step's success instead of re-running the
polyalgorithm ladder from its start, escalating (and eventually wrapping around) only
when the retained subalgorithm fails. The cold anchor solve at `λspan[1]` always runs
the full ladder — that is where the winning subalgorithm is discovered.

Optional derivative fields of the problem's `NonlinearFunction` (which
`SciMLBase.HomotopyProblem` requires to follow the same λ-extended argument
convention as the residual) are consumed by this solver: an analytic `jac(u, p, λ)` /
`jac(J, u, p, λ)` is λ-fixed exactly like the residual and handed to the inner solver
as a standard 2/3-argument Jacobian (so e.g. the default polyalgorithm selects its
Jacobian-based members), and `jac_prototype`, `sparsity`, and `colorvec` are forwarded
unchanged, enabling sparse Jacobian handling in every inner solve. The prototype is
not eltype-promoted with λ: supply a prototype whose eltype matches the promoted
residual eltype if λ's precision differs from `u0`'s.

The step size is governed by the classic success/failure heuristic of
predictor-corrector path tracking (see e.g. Timme, *Mixed precision path tracking for
polynomial homotopy continuation*, Advances in Computational Mathematics 47, 2021): a
failed corrector halves the λ increment and retries from the last accepted point, while
`expand_threshold` consecutive accepted steps grow the increment by `expand_factor`,
capped at `max_step_factor` of the span width. Expansion is additionally gated on the
quality of the secant prediction (a Deuflhard-style local error estimate): the step
only grows when the corrector's correction was small relative to how far the solution
moved, so the increment does not balloon right before a sharp turn in the path — where
an oversized step would be rejected only after the inner solver exhausts its iterations.
On success the growth multiplier is additionally scaled by the corrector's iteration
count (the AUTO-07p `ADPTDS` bands): a near-free corrector earns the full
`expand_factor`, moderate effort earns milder growth, effort past a quarter of the
iteration budget holds the increment, and a success that nearly exhausted the budget
proactively halves it — the corrector working that hard on an *accepted* step is the
earliest warning that the next full-size step will be rejected. This lets the sweep
crawl through ill-conditioned regions of the path and accelerate back out of them
while keeping trial-and-error rejections cheap.

Keyword arguments:

  - `inner`: the inner nonlinear algorithm; `nothing` selects NonlinearSolve's default
    polyalgorithm (NOT a hardcoded Newton).
  - `nsteps`: when given, the initial λ increment is the span width divided by `nsteps`
    instead of `initial_step_factor`. Required when `adaptive = false` (the steps are
    then fixed-size).
  - `adaptive`: when `true` (default), a step whose inner solve fails to converge halves
    the λ increment and retries, down to a floor of `min_dλ`, and consecutive successes
    expand the increment as described above.
  - `initial_step_factor`: the initial λ increment as a fraction of the `λspan` width;
    used when `nsteps` is not given.
  - `min_dλ`: the smallest λ increment bisection may reach; `nothing` (default) resolves
    to `sqrt(eps(typeof(λ)))` at solve time, so the floor scales with precision.
  - `max_step_factor`: the largest λ increment, as a fraction of the `λspan` width, that
    success expansion may reach. Must be in `(0, 1]`. Smaller values bound how far any
    single step can move along the path, which reduces the risk of the corrector
    converging to a different solution branch ("path jumping") on multi-branch problems.
  - `expand_factor`: the multiplier applied to the λ increment after `expand_threshold`
    consecutive successful steps. Must be ≥ 1; `1` disables expansion.
  - `expand_threshold`: the number of consecutive successful steps required before the
    increment is expanded. Must be ≥ 1. Larger values make regrowth more cautious after
    a bisection, avoiding repeated fail-shrink-regrow churn inside a hard region.
  - `expand_quality`: expansion additionally requires the secant prediction's error
    `‖u - u_predicted‖` to be at most `expand_quality` times the scale of the recent
    solution movement. The error is measured against the prediction the secant *would*
    have made regardless of the `predictor` setting, so the gate is active for both
    predictors. A step whose corrector reports convergence within 2 iterations passes
    the gate outright — the warm start was deep inside the convergence basin, which is
    the strongest evidence that a larger step is affordable (and the relative error
    measure is uninformative on stretches where the path barely moves). Must be
    positive; `Inf` disables the gate, leaving the unconditional success/failure
    heuristic.
  - `predictor`: `:secant` (default) extrapolates the initial guess for the next step
    linearly through the last two accepted points, so the corrector starts on the path
    tangent rather than at the previous solution; `:constant` warm-starts from the
    previous solution unchanged. The secant is trust-monitored: whenever its measured
    prediction error is no better than half that of the trivial constant prediction
    (as happens right after a sharp turn in the path, where the stale tangent points
    away from the path), or a step is rejected outright, subsequent steps fall back to
    the constant warm start until two consecutive accepted steps measure good secant
    quality again.
  - `tracking_maxiters`: iteration cap for the inner solver on interior tracking
    steps (default 10, in the range used by MatCont,
    HomotopyContinuation.jl, and OpenModelica; `nothing` disables). A rejected step retries at half the
    increment from a warm start, so failing fast is far cheaper than exhausting the
    inner solver's full budget. Never applied to the `λspan[1]` anchor solve or the
    final step landing on `λspan[2]`; an explicit user-passed `maxiters` always wins.
  - `tracking_abstol`: loose absolute tolerance for the inner corrector on interior
    tracking steps (default `nothing` = disabled: every step solves to the full
    tolerance). Interior iterates only serve as warm starts and secant-predictor
    history for the next step, so they need just enough accuracy to stay inside the
    next corrector's convergence basin — the reference trackers exploit exactly this
    (Bertini tracks at 1e-5/1e-6 and only the endgame runs tight;
    HomotopyContinuation.jl accepts on Newton contraction and polishes the endpoint).
    Values around `1e-4`–`1e-6` are good starting points when opting in. Never applied
    to the `λspan[1]` anchor solve (the one cold start, and the returned solution for a
    zero-width span) or to the final step landing on `λspan[2]`, so the returned
    solution always satisfies the full tolerances: the landing runs on the loose cache
    first and is then re-polished at the full tolerance from that warm start (~1–2
    extra corrector iterations). An explicit user-passed `abstol` or `reltol` (solve
    kwarg or problem kwarg) disables the loosening entirely. The looser interior
    iterates slightly degrade the secant/quality signals the step controller reads,
    which is why the default stays tight (opt-in loose, per the discussion in
    SciML/NonlinearSolve.jl#1020).
  - `maxsteps`: a hard cap on the total number of predictor-corrector attempts
    (accepted steps plus bisection retries). Exceeding it returns a
    `ReturnCode.MaxIters` failure carrying the last converged iterate. Must be ≥ 1.
  - `store_original`: whether to store the failing inner solve in the `original` field
    of the returned solution. Default `Val(false)` to keep the returned solution type
    concrete: the inner solve is a fresh `solve(inner_prob, inner)` whose return type
    inference gives up (its residual is a `FixLambda` wrapper), so storing it would pin
    the driver's returned solution's `original` type-slot to `Any`, forcing dynamic
    dispatch on every downstream field read of that solution. Set to `Val(true)` to keep
    the payload for debugging (the returned type is then no longer concrete). Mirrors
    [`NonlinearSolvePolyAlgorithm`](@ref)'s option of the same name.

When the sweep cannot reach the end of `λspan`, the returned solution carries a failure
retcode: its `u` is the last converged iterate (at some ``λ`` short of `λspan[2]`, or
`u0` itself if the initial `λspan[1]` anchor solve failed), while `resid` comes from the
most recent inner solve. On the `ReturnCode.Stalled` and `ReturnCode.MaxIters` paths no
new failed corrector is available, so the residual is from the last accepted point.

This is the embedding-homotopy / continuation analogue used to robustly initialize
systems whose target form is hard to solve cold; it is unrelated to the polynomial
`HomotopyContinuationJL`.
"""
@concrete struct HomotopySweep <: AbstractNonlinearSolveAlgorithm
    inner
    nsteps
    adaptive::Bool
    initial_step_factor
    min_dλ
    max_step_factor
    expand_factor
    expand_threshold::Int
    expand_quality
    predictor::Symbol
    tracking_maxiters
    tracking_abstol
    maxsteps::Int
    store_original <: Val
end

function HomotopySweep(;
        inner = nothing, nsteps = nothing, adaptive = true,
        initial_step_factor = 0.1, min_dλ = nothing, max_step_factor = 1.0,
        expand_factor = 2.0, expand_threshold = 2, expand_quality = 0.25,
        predictor = :secant, tracking_maxiters = 10, tracking_abstol = nothing,
        maxsteps = 10000, store_original::Val = Val(false)
    )
    if nsteps !== nothing && nsteps < 1
        throw(ArgumentError("HomotopySweep `nsteps` must be ≥ 1, got $nsteps"))
    end
    if !adaptive && nsteps === nothing
        throw(
            ArgumentError(
                "HomotopySweep with `adaptive = false` takes fixed-size λ steps, so an " *
                    "explicit `nsteps` is required."
            )
        )
    end
    if !(0 < initial_step_factor <= 1)
        throw(
            ArgumentError(
                "HomotopySweep `initial_step_factor` must be in (0, 1], got $initial_step_factor"
            )
        )
    end
    if min_dλ !== nothing && min_dλ <= 0
        # min_dλ = 0 would make the bisection guard always true → dλ halves forever
        throw(ArgumentError("HomotopySweep `min_dλ` must be positive, got $min_dλ"))
    end
    if !(0 < max_step_factor <= 1)
        throw(
            ArgumentError(
                "HomotopySweep `max_step_factor` must be in (0, 1], got $max_step_factor"
            )
        )
    end
    if expand_factor < 1
        throw(
            ArgumentError(
                "HomotopySweep `expand_factor` must be ≥ 1 (1 disables expansion), " *
                    "got $expand_factor"
            )
        )
    end
    if expand_threshold < 1
        throw(
            ArgumentError(
                "HomotopySweep `expand_threshold` must be ≥ 1, got $expand_threshold"
            )
        )
    end
    if !(expand_quality > 0)
        throw(
            ArgumentError(
                "HomotopySweep `expand_quality` must be positive (Inf disables the " *
                    "gate), got $expand_quality"
            )
        )
    end
    if predictor !== :secant && predictor !== :constant
        throw(
            ArgumentError(
                "HomotopySweep `predictor` must be :secant or :constant, got :$predictor"
            )
        )
    end
    if tracking_maxiters !== nothing && tracking_maxiters < 1
        throw(
            ArgumentError(
                "HomotopySweep `tracking_maxiters` must be ≥ 1 (nothing disables the " *
                    "cap), got $tracking_maxiters"
            )
        )
    end
    if tracking_abstol !== nothing && !(tracking_abstol > 0)
        throw(
            ArgumentError(
                "HomotopySweep `tracking_abstol` must be positive (nothing disables " *
                    "the loose tracking tolerance), got $tracking_abstol"
            )
        )
    end
    if maxsteps < 1
        throw(ArgumentError("HomotopySweep `maxsteps` must be ≥ 1, got $maxsteps"))
    end
    return HomotopySweep(
        inner, nsteps, adaptive, initial_step_factor, min_dλ,
        max_step_factor, expand_factor, expand_threshold, expand_quality, predictor,
        tracking_maxiters, tracking_abstol, maxsteps, store_original
    )
end

# Fixes λ as the trailing argument, exposing the standard nonlinear calling convention
# `(u, p)` / `(du, u, p)` to the inner solver. `λ` is mutable so the SAME function (and
# the SAME inner-solver cache built around it) is reused across every continuation
# step — advancing λ is a field write, not a new function/problem/solver allocation.
mutable struct FixLambda{F, T}
    const f::F
    λ::T
end
(fl::FixLambda)(args...) = fl.f(args..., fl.λ)

# Carries a live typed reference to `FixLambda` alongside the user's `postcondition`
# so `get_homotopy_lambda(cache)` stays concretely inferred even when the residual is
# wrapped by `AutoSpecializeCallable`.
struct FixedLambdaPostcondition{F, FL <: FixLambda}
    post::F
    fixλ::FL
end
(fp::FixedLambdaPostcondition)(u, u_prev, p, cache) = fp.post(u, u_prev, p, cache)

function _fixed_postcondition_override(prob, kwargs, fixλ)
    post = get_postcondition(prob, kwargs)
    return post === nothing ? (;) : (; postcondition = FixedLambdaPostcondition(post, fixλ))
end

# Apply the initial-guess `postcondition` without letting an OOP corrector alias caller
# inputs (such as `p` or `u0`) into the sweep's writable `guess` buffer.
function _sweep_apply_initial_post!(dst, u0, p, post, ::Val{iip}) where {iip}
    if iip
        guess = _sweep_warmstart!(dst, u0)
        return _apply_postcondition!!(post, guess, u0, p, nothing, Val(true))
    else
        corrected = _apply_postcondition!!(post, u0, u0, p, nothing, Val(false))
        if Utils.can_setindex(dst) &&
                promote_type(eltype(dst), eltype(corrected)) <: eltype(dst)
            copyto!(dst, corrected)
            return dst
        end
        return Utils.can_setindex(corrected) ? Utils.recursivecopy(corrected) : corrected
    end
end

const MAX_ANCHOR_DICT_ENTRIES = 128

struct _OpaqueAnchor end

struct _RecordSnapshot{T, F <: Tuple}
    fields::F
end

struct _DictSnapshot{D <: Dict}
    entries::D
    valid::Bool
end

function _is_immutable_anchor_type(T)
    return _is_parameter_value_type(T) || T === Symbol || T === String ||
        T === Nothing || T === Missing || T === SciMLBase.NullParameters
end

function _is_plain_value_record_type(T)
    return isstructtype(T) && !isabstracttype(T) && !(T <: Tuple) && !(T <: NamedTuple) &&
        !(T <: AbstractArray) && !(T <: AbstractDict) && !(T <: Ptr) &&
        all(_is_immutable_anchor_type, fieldtypes(T))
end

@generated function _is_immutable_anchor_value(::Type{T}) where {T}
    return _is_immutable_anchor_type(T)
end

@generated function _is_plain_value_record(::Type{T}) where {T}
    return _is_plain_value_record_type(T)
end

@generated function _is_flat_anchor_tuple(::Type{T}) where {T}
    ok = (T <: Tuple || T <: NamedTuple) && all(
        F -> _is_immutable_anchor_type(F) || _is_plain_value_record_type(F) ||
            (F <: AbstractArray && _is_immutable_anchor_type(eltype(F))),
        fieldtypes(T),
    )
    return ok
end

function _anchor_snapshot(x::T) where {T}
    _is_immutable_anchor_value(T) && return x
    if x isa AbstractArray && _is_immutable_anchor_value(eltype(T))
        return copy(x)
    end
    if _is_flat_anchor_tuple(T)
        return map(_anchor_snapshot, x)
    end
    if x isa Dict
        if _is_immutable_anchor_value(keytype(T)) && _is_immutable_anchor_value(valtype(T))
            return length(x) <= MAX_ANCHOR_DICT_ENTRIES ?
                _DictSnapshot(copy(x), true) :
                _DictSnapshot(empty(x), false)
        end
        return _OpaqueAnchor()
    end
    if _is_plain_value_record(T)
        fields = ntuple(i -> getfield(x, i), Val(fieldcount(T)))
        return _RecordSnapshot{T, typeof(fields)}(fields)
    end
    return _OpaqueAnchor()
end

function _anchor_snapshot!(dst::A, src::A) where {A <: AbstractArray}
    if _is_immutable_anchor_value(eltype(A)) && Utils.can_setindex(dst) &&
            dst !== src && axes(dst) == axes(src)
        copyto!(dst, src)
        return dst
    end
    return _anchor_snapshot(src)
end
function _anchor_snapshot!(dst::_DictSnapshot{D}, src::D) where {D <: Dict}
    if _is_immutable_anchor_value(keytype(D)) && _is_immutable_anchor_value(valtype(D)) &&
            dst.entries !== src
        empty!(dst.entries)
        if length(src) > MAX_ANCHOR_DICT_ENTRIES
            return _DictSnapshot(dst.entries, false)
        end
        for (k, v) in pairs(src)
            dst.entries[k] = v
        end
        return dst.valid ? dst : _DictSnapshot(dst.entries, true)
    end
    return _anchor_snapshot(src)
end
_anchor_snapshot!(dst, src) = _anchor_snapshot(src)

_invalidate_anchor_snapshot(snap::_DictSnapshot) = _DictSnapshot(snap.entries, false)
_invalidate_anchor_snapshot(snap) = snap

_anchor_matches(::_OpaqueAnchor, live) = false
_anchor_matches(::Nothing, live) = live === nothing
function _anchor_matches(snap::AbstractArray, live::AbstractArray)
    return axes(snap) == axes(live) && isequal(snap, live)
end
function _anchor_matches(snap::Tuple, live::Tuple)
    length(snap) == length(live) || return false
    return all(i -> _anchor_matches(snap[i], live[i]), eachindex(snap))
end
function _anchor_matches(snap::NamedTuple{K}, live::NamedTuple{K}) where {K}
    return _anchor_matches(values(snap), values(live))
end
function _anchor_matches(snap::_DictSnapshot, live::Dict)
    snap.valid || return false
    entries = snap.entries
    length(entries) == length(live) || return false
    for (k, sv) in pairs(entries)
        haskey(live, k) || return false
        _anchor_matches(sv, live[k]) || return false
    end
    return true
end
_anchor_matches(::_DictSnapshot, live) = false
function _anchor_matches(snap::_RecordSnapshot{T}, live::T) where {T}
    return isequal(snap.fields, ntuple(i -> getfield(live, i), Val(fieldcount(T))))
end
_anchor_matches(snap, live) = isequal(snap, live)

@concrete mutable struct HomotopySweepCache
    prob <: SciMLBase.HomotopyProblem
    alg
    args <: Tuple
    kwargs <: NamedTuple
    fixλ <: FixLambda
    inner_cache
    u0_buf
    u
    u_prev
    guess
    virtual
    budget::Int
    cap_active::Bool
    tol_active::Bool
    anchor_guess_ready::Bool
    inner_options_dirty::Bool
    anchor_u0
    anchor_p
end

# λ-fixing wrapper for the user's analytic Jacobian `jac(u, p, λ)` / `jac(J, u, p, λ)`,
# exposing the standard 2/3-argument form to the inner solver. It reads λ from the
# residual's own mutable `FixLambda` rather than carrying a copy, so advancing the
# sweep remains a single field write and the Jacobian can never be evaluated at a
# different λ than the residual.
struct FixLambdaJac{FL <: FixLambda}
    fl::FL
end
(fj::FixLambdaJac)(args...) = fj.fl.f.jac(args..., fj.fl.λ)

# Builds the inner solver's NonlinearFunction around the λ-fixing wrapper, forwarding
# the derivative fields of the problem's NonlinearFunction (`jac` λ-fixed through the
# shared `FixLambda`; `jac_prototype`/`sparsity`/`colorvec` unchanged — the prototype
# is NOT eltype-promoted with λ, so its eltype should match the promoted residual
# eltype when λ's precision differs from `u0`'s). When no derivative field is present
# the construction is exactly the bare positional one (the branch is decided by the
# problem's type, so the unused arm is compiled away).
#
# The default `AutoSpecialize` is kept: it wraps the `FixLambda` residual in a
# `FunctionWrappersWrapper` whose fixed chunksize-1 `NonlinearSolveTag` dual signatures let
# `init(inner_prob, inner)` infer to a concrete cache, so the driver's reused inner cache and
# every per-step `solve!` are allocation-free (the `FunctionWrappersWrapper` is built through
# the type-parameter-bound `_make_fww_iip` in the ForwardDiff extension — the naive
# convenience constructor would have widened a functor residual's wrapper to `Any`).
function _sweep_nonlinear_function(::Val{iip}, f, fixλ::FixLambda) where {iip}
    if f.jac === nothing && f.jac_prototype === nothing && f.sparsity === nothing &&
            f.colorvec === nothing
        return SciMLBase.NonlinearFunction{iip}(fixλ)
    end
    jac = f.jac === nothing ? nothing : FixLambdaJac(fixλ)
    return SciMLBase.NonlinearFunction{iip}(
        fixλ; jac, f.jac_prototype, f.sparsity, f.colorvec
    )
end

# Secant/constant predictor `u + s*(u - u_prev)`, written into the reused `dst` buffer
# for mutable arrays (no allocation) or returned fresh for immutable/StaticArray/scalar
# `u` (stack, no heap). `Utils.can_setindex` is a compile-time trait, so the branch is
# elided.
function _sweep_extrapolate!(dst, u, u_prev, s)
    if Utils.can_setindex(u)
        @. dst = u + s * (u - u_prev)
        return dst
    else
        return @. u + s * (u - u_prev)
    end
end

# Constant warm start: a copy of `u` into the reused `dst` buffer (mutable) or `u`
# converted to the prepared state type `typeof(dst)` when non-narrowing (immutable —
# the inner solver cannot mutate it in place, so aliasing is harmless, and converting
# preserves e.g. Float64 concrete state when `prob.u0` is an integer StaticArray). When
# a wider mutable `u` cannot fit into `dst`, copy into independent storage so `u` and
# `u_prev` never alias each other.
function _sweep_warmstart!(dst, u)
    if Utils.can_setindex(dst) && promote_type(eltype(dst), eltype(u)) <: eltype(dst)
        dst === u || copyto!(dst, u)
        return dst
    end
    if promote_type(eltype(dst), eltype(u)) <: eltype(dst)
        return oftype(dst, u)
    end
    return Utils.can_setindex(u) ? Utils.recursivecopy(u) : u
end

# Accept `sol_u` as the new current iterate, shifting the old current into `u_prev`. For
# mutable arrays this swaps the two buffers and copies in place (no allocation); for
# immutable `u` it reassigns (stack). Returns the new `(u, u_prev)`.
function _sweep_accept!(u, u_prev, sol_u)
    if Utils.can_setindex(u)
        u, u_prev = u_prev, u
        copyto!(u, sol_u)
        return u, u_prev
    else
        return sol_u, u
    end
end

# Resolve the iteration budget the inner corrector runs under for interior tracking
# steps, returning `(budget, cap_active)`. An explicit user `maxiters` always wins
# (solve kwargs shadow problem kwargs, matching the splat order of the inner solves),
# so the tracking cap is only active when the user passed none and `tracking_maxiters`
# is set. The 1000 fallback is the inner solvers' own `maxiters` default.
function _tracking_budget(tracking_maxiters, prob_kwargs, kwargs)
    haskey(kwargs, :maxiters) && return Int(kwargs[:maxiters]), false
    haskey(prob_kwargs, :maxiters) && return Int(prob_kwargs[:maxiters]), false
    tracking_maxiters === nothing && return 1000, false
    return Int(tracking_maxiters), true
end

# Resolve the loose tolerance interior tracking steps run under, returning
# `(tracking_abstol, tol_active)`. Explicit user tolerances always win (mirroring
# `_tracking_budget`): any user-passed `abstol` OR `reltol` (solve kwargs shadow
# problem kwargs) disables the loosening entirely — splicing a loose `abstol` next to
# a user `reltol` would let the loose criterion fire first in the default OR-combined
# termination modes, silently overriding the user's intent.
function _tracking_tolerance(tracking_abstol, prob_kwargs, kwargs)
    tracking_abstol === nothing && return nothing, false
    (haskey(kwargs, :abstol) || haskey(kwargs, :reltol)) && return nothing, false
    (haskey(prob_kwargs, :abstol) || haskey(prob_kwargs, :reltol)) &&
        return nothing, false
    return tracking_abstol, true
end

# AUTO-07p ADPTDS-style effort bands, scaling the growth multiplier by the accepted
# step's corrector iteration count `nit` relative to its iteration budget: a near-free
# corrector earns the full `expand_factor`, moderate effort earns milder growth, and
# effort past a quarter of the budget holds the step — growing that close to the
# struggle zone mostly buys the next rejection. `nit < 0` encodes "no stats available"
# and keeps the classic unscaled behavior. The absolute floors keep the bands
# meaningful when the budget is hand-tuned small (`tracking_maxiters` of 10–20).
function _effort_growth_factor(nit::Int, budget::Int, expand_factor::T) where {T}
    nit < 0 && return expand_factor
    nit <= max(3, budget ÷ 20) && return expand_factor
    nit <= max(6, budget ÷ 4) && return one(T) + (expand_factor - one(T)) / 2
    return one(T)
end

# A success whose corrector consumed at least 3/4 of its iteration budget is the
# earliest warning that the next step will be rejected (AUTO's NIT ≥ ITNW band): the
# caller shrinks the step proactively instead of paying for a full-cost failure. The
# signal is only trusted when `nit ≤ budget`: a polyalgorithm inner reports `nsteps`
# aggregated across ALL its ladder members, so an over-budget count means an early
# member burned its budget before a later one succeeded cheaply — not that the
# successful corrector was struggling. Misreading that as struggle collapses the
# increment on every accepted step (measured: a 400× blowup on an n = 50 system), so
# an untrustworthy count may withhold growth but never shrink.
function _effort_wants_shrink(nit::Int, budget::Int)
    return nit >= 0 && nit <= budget && 4 * nit >= 3 * budget
end

function _homotopy_corrector!(cache, ::HomotopySweep, ::Type{T}) where {T}
    sol = _solve_without_solution!(cache)
    return sol, zero(T), zero(T), false, false
end

function _homotopy_corrector!(
        cache::NonlinearSolvePolyAlgorithmCache, ::KantorovichHomotopy, ::Type{T}
    ) where {T}
    sol = _solve_without_solution!(cache)
    return sol, zero(T), zero(T), false, false
end

function _homotopy_corrector!(
        cache, alg::KantorovichHomotopy, ::Type{T}
    ) where {T}
    # No-init algorithms do not expose intermediate residuals or a step interface.
    if !hasfield(typeof(cache), :fu) || cache.retcode == ReturnCode.InitialFailure
        sol = CommonSolve.solve!(cache)
        return sol, zero(T), zero(T), false, false
    end

    residualnormprev = L2_NORM(get_fu(cache))
    first_Θ = zero(T)
    rejected_Θ = zero(T)
    has_Θ = false
    contraction_rejected = false
    Θreject = T(alg.Θreject)

    while not_terminated(cache)
        CommonSolve.step!(cache)
        residualnorm = L2_NORM(get_fu(cache))
        Θ = iszero(residualnormprev) ? zero(T) : T(residualnorm / residualnormprev)
        if !has_Θ
            first_Θ = Θ
            has_Θ = true
        end
        if !contraction_rejected && !(Θ <= Θreject)
            rejected_Θ = Θ
            contraction_rejected = true
        end
        residualnormprev = residualnorm
    end

    sol = _solve_without_solution!(cache)
    return sol, first_Θ, rejected_Θ, has_Θ, contraction_rejected
end


function _kantorovich_step_factor(
        alg::KantorovichHomotopy, Θ, has_Θ::Bool, ::Type{T}
    ) where {T}
    has_Θ && (!isfinite(Θ) || Θ < 0) && return T(alg.qmin)
    Θeff = has_Θ ? max(T(Θ), T(alg.Θmin)) : T(alg.Θmin)
    g(x) = sqrt(one(T) + 4 * x) - one(T)
    q = T(alg.γ) * (g(T(alg.Θbar)) / g(Θeff))^(inv(T(alg.predictor_order)))
    return clamp(q, T(alg.qmin), T(alg.qmax))
end

function _accepted_step_size(
        alg::HomotopySweep, dλ, streak::Int, θ, nit::Int, budget::Int,
        min_dλ, max_dλ, expand_factor, ::Type{T}, first_Θ, has_Θ
    ) where {T}
    alg.adaptive || return dλ, streak
    if _effort_wants_shrink(nit, budget)
        abs(dλ) / 2 >= min_dλ && (dλ = dλ / 2)
        return dλ, 0
    end

    streak += 1
    corrector_cheap = nit >= 0 && nit <= 2
    if streak >= alg.expand_threshold &&
            (θ === nothing || θ <= T(alg.expand_quality) || corrector_cheap)
        growth = _effort_growth_factor(nit, budget, expand_factor)
        if growth > 1
            grown = growth * dλ
            dλ = abs(grown) > abs(max_dλ) ? max_dλ : grown
            streak = 0
        end
    end
    return dλ, streak
end

function _accepted_step_size(
        alg::KantorovichHomotopy, dλ, streak::Int, θ, nit::Int, budget::Int,
        min_dλ, max_dλ, expand_factor, ::Type{T}, first_Θ, has_Θ
    ) where {T}
    q = _kantorovich_step_factor(alg, first_Θ, has_Θ, T)
    corrector_cheap = nit >= 0 && nit <= 2
    if q > 1 && !(θ === nothing || θ <= T(alg.expand_quality) || corrector_cheap)
        q = one(T)
    end
    proposed = q * dλ
    if abs(proposed) > abs(max_dλ)
        proposed = max_dλ
    elseif abs(proposed) < min_dλ
        proposed = sign(dλ) * min_dλ
    end
    return proposed, 0
end

function _rejected_step_size(
        alg::HomotopySweep, dλ, attempted_dλ, min_dλ,
        first_Θ, rejected_Θ, has_Θ, contraction_rejected, inner_success,
        ::Type{T}
    ) where {T}
    alg.adaptive || return dλ, false
    proposed = dλ / 2
    return proposed, abs(proposed) >= min_dλ
end

function _rejected_step_size(
        alg::KantorovichHomotopy, dλ, attempted_dλ, min_dλ,
        first_Θ, rejected_Θ, has_Θ, contraction_rejected, inner_success,
        ::Type{T}
    ) where {T}
    q = if inner_success && contraction_rejected && isfinite(rejected_Θ) && rejected_Θ >= 0
        _kantorovich_step_factor(alg, rejected_Θ, true, T)
    else
        T(alg.qmin)
    end
    proposed = q * attempted_dλ
    return proposed, abs(proposed) >= min_dλ && !iszero(proposed)
end

_strict_contraction_rejection(::HomotopySweep, contraction_rejected) = false
function _strict_contraction_rejection(
        alg::KantorovichHomotopy, contraction_rejected
    )
    return alg.strict && contraction_rejected
end

# Solve at a fixed λ with full tolerances and iteration budget for a direct target,
# anchor, retry, or landing. Forwards the problem's derivative fields exactly like the
# tracking cache, so an analytic/sparse Jacobian keeps working on these solves.
function _sweep_exempt_solve(
        prob::SciMLBase.HomotopyProblem{uType, iip}, inner, uguess, λfix,
        args...; kwargs...
    ) where {uType, iip}
    fixλ = FixLambda(prob.f, λfix)
    fλ = _sweep_nonlinear_function(Val(iip), prob.f, fixλ)
    inner_prob = NonlinearProblem{iip}(fλ, copy(uguess), prob.p)
    post = get_postcondition(prob, kwargs)
    if post !== nothing
        _check_nonlinear_kwargs(prob, kwargs)
        _check_postcondition_support(inner, prob, kwargs)
        inner_prob, u0_concrete, p_concrete = _prepare_concrete_state(inner_prob, kwargs)
        u0_exempt = _sweep_apply_initial_post!(
            copy(u0_concrete), u0_concrete,
            SciMLBase.unwrap_parameters(p_concrete), post, Val(iip)
        )
        inner_prob = remake(inner_prob; u0 = u0_exempt, p = p_concrete)
    end
    overrides = _fixed_postcondition_override(prob, kwargs, fixλ)
    return solve(inner_prob, inner, args...; prob.kwargs..., kwargs..., overrides...)
end

function _remake_homotopy_overrides(prob::SciMLBase.HomotopyProblem, u0, p)
    _u0 = u0 === nothing ? prob.u0 : u0
    _p = p === nothing ? prob.p : p
    return _u0 === prob.u0 && _p === prob.p ? prob :
        SciMLBase.remake(prob; u0 = _u0, p = _p)
end

_as_namedtuple(kw::NamedTuple) = kw
_as_namedtuple(kw) = values(kw)::NamedTuple

function _sweep_inner_kwargs(prob, alg, kwargs, fixλ, budget, cap_active, tol_active)
    prob_kw = isempty(prob.kwargs) ? (;) : _as_namedtuple(prob.kwargs)
    overrides = merge(
        _fixed_postcondition_override(prob, kwargs, fixλ),
        cap_active ? (; maxiters = budget) : (;),
        tol_active ? (; abstol = alg.tracking_abstol) : (;),
    )
    return merge(prob_kw, _as_namedtuple(kwargs), overrides)
end

function _init_sweep_inner_cache(
        prob::SciMLBase.HomotopyProblem{uType, iip},
        alg::Union{HomotopySweep, KantorovichHomotopy}, args, kwargs,
        fixλ, guess, budget, cap_active, tol_active,
        fλ = _sweep_nonlinear_function(Val(iip), prob.f, fixλ)
    ) where {uType, iip}
    inner_prob = NonlinearProblem{iip}(fλ, guess, prob.p)
    inner_kw = _sweep_inner_kwargs(
        prob, alg, kwargs, fixλ, budget, cap_active, tol_active
    )
    return init(inner_prob, alg.inner, args...; inner_kw...)
end

# Restart updates forwarded to the inner `reinit!`. The inner cache holds the λ-aware
# `FixedLambdaPostcondition`, so the user's bare `postcondition` is never forwarded: an
# unchanged callback is already installed and a new one is installed through `init`.
_sweep_inner_updates(; postcondition = nothing, kwargs...) = kwargs

# Pass the requested updates through a freshly built inner cache's own `reinit!`, so a
# restart that needs a rebuild is validated exactly like one that reuses the cache.
function _validate_staged_inner_cache!(inner_cache, guess, p, updates)
    SciMLBase.reinit!(inner_cache, guess; p, updates...)
    return inner_cache
end

@noinline function _restore_dirty_inner_cache!(sweep_cache::HomotopySweepCache, guess)
    (; prob, alg, args, kwargs, fixλ, budget, cap_active, tol_active) = sweep_cache
    new_inner_cache = _init_sweep_inner_cache(
        prob, alg, args, kwargs, fixλ, guess, budget, cap_active, tol_active
    )
    sweep_cache.inner_cache = new_inner_cache
    sweep_cache.inner_options_dirty = false
    return sweep_cache.inner_cache
end

function _build_sweep_inner_cache(
        prob::SciMLBase.HomotopyProblem{uType, iip},
        alg::Union{HomotopySweep, KantorovichHomotopy}, args, kwargs,
        fixλ, guess, u0_buf, budget, cap_active, tol_active,
        fλ = _sweep_nonlinear_function(Val(iip), prob.f, fixλ)
    ) where {uType, iip}
    post = get_postcondition(prob, kwargs)
    if post !== nothing
        _check_nonlinear_kwargs(prob, kwargs)
        _check_postcondition_support(alg.inner, prob, kwargs)
        guess = _sweep_apply_initial_post!(
            guess, u0_buf, SciMLBase.unwrap_parameters(prob.p), post, Val(iip)
        )
    end
    inner_cache = _init_sweep_inner_cache(
        prob, alg, args, kwargs, fixλ, guess, budget, cap_active, tol_active, fλ
    )
    return inner_cache, guess
end

function CommonSolve.solve(
        prob::SciMLBase.HomotopyProblem,
        alg::Union{HomotopySweep, KantorovichHomotopy}, args...; kwargs...
    )
    return CommonSolve.solve!(SciMLBase.init(prob, alg, args...; kwargs...))
end

function _homotopy_sweep_init(
        prob::SciMLBase.HomotopyProblem{uType, iip},
        alg::Union{HomotopySweep, KantorovichHomotopy}, args...; kwargs...
    ) where {uType, iip}
    λ = float(first(prob.λspan))
    budget, cap_active = _tracking_budget(alg.tracking_maxiters, prob.kwargs, kwargs)
    _, tol_active = _tracking_tolerance(alg.tracking_abstol, prob.kwargs, kwargs)

    fixλ = FixLambda(prob.f, λ)
    fλ = _sweep_nonlinear_function(Val(iip), prob.f, fixλ)
    _, u0_concrete, _ = _prepare_concrete_state(
        NonlinearProblem{iip}(fλ, prob.u0, prob.p), kwargs
    )
    u0_buf = copy(u0_concrete)
    u = copy(u0_concrete)
    u_prev = copy(u)
    guess = copy(u)
    virtual = Utils.safe_similar(u)
    inner_cache, guess = _build_sweep_inner_cache(
        prob, alg, args, kwargs, fixλ, guess, u0_buf, budget, cap_active, tol_active, fλ
    )
    if typeof(guess) !== typeof(u) &&
            promote_type(eltype(u), eltype(guess)) <: eltype(guess)
        u = if Utils.can_setindex(guess)
            u_wide = similar(guess)
            copyto!(u_wide, u0_concrete)
            u_wide
        else
            oftype(guess, u0_concrete)
        end
        u_prev = copy(u)
        virtual = Utils.safe_similar(u)
    end
    has_post = get_postcondition(prob, kwargs) !== nothing
    anchor_u0 = has_post ? _anchor_snapshot(prob.u0) : _OpaqueAnchor()
    anchor_p = has_post ? _anchor_snapshot(prob.p) : _OpaqueAnchor()

    return HomotopySweepCache(
        prob, alg, args, (; kwargs...), fixλ, inner_cache,
        u0_buf, u, u_prev, guess, virtual, budget, cap_active, tol_active,
        has_post, false, anchor_u0, anchor_p
    )
end

function SciMLBase.init(
        prob::SciMLBase.HomotopyProblem,
        alg::Union{HomotopySweep, KantorovichHomotopy}, args...;
        sensealg = nothing, u0 = nothing, p = nothing, kwargs...
    )
    return _homotopy_sweep_init(
        _remake_homotopy_overrides(prob, u0, p), alg, args...; kwargs...
    )
end

function SciMLBase.reinit!(
        cache::HomotopySweepCache, u0 = cache.prob.u0; p = cache.prob.p, kwargs...
    )
    prob = SciMLBase.remake(cache.prob; u0, p)
    if !isempty(kwargs)
        merged_kwargs = merge(cache.kwargs, (; kwargs...))
        typeof(merged_kwargs) === typeof(cache.kwargs) || throw(
            ArgumentError(
                "`reinit!` can update existing homotopy solver options without " *
                    "changing their types; pass every option that will be updated to `init`."
            )
        )
        old_post = get_postcondition(cache.prob, cache.kwargs)
        new_post = get_postcondition(prob, merged_kwargs)
        new_budget = first(
            _tracking_budget(cache.alg.tracking_maxiters, prob.kwargs, merged_kwargs)
        )
        old_λ = cache.fixλ.λ
        cache.fixλ.λ = float(first(prob.λspan))
        inner_reinit_started = false
        inner_updates = _sweep_inner_updates(; kwargs...)
        try
            # Stage candidate starts in private `cache.u0_buf` (which retains the
            # pre-correction concrete start type and never aliases `cache.u` /
            # `cache.prob.u0` or widened tracking buffers) so initial callback replay
            # preserves input precision and a rejected restart cannot corrupt retained
            # state.
            u_buf = _sweep_warmstart!(cache.u0_buf, u0)
            if new_post !== old_post
                guess = _sweep_warmstart!(copy(cache.guess), u_buf)
                new_inner_cache, new_guess = _build_sweep_inner_cache(
                    prob, cache.alg, cache.args, merged_kwargs, cache.fixλ,
                    guess, u_buf, new_budget, cache.cap_active, cache.tol_active
                )
                _validate_staged_inner_cache!(new_inner_cache, new_guess, p, inner_updates)
                new_anchor_u0 = new_post === nothing ? cache.anchor_u0 :
                    _anchor_snapshot!(cache.anchor_u0, u0)
                new_anchor_p = new_post === nothing ? cache.anchor_p :
                    _anchor_snapshot!(cache.anchor_p, p)
                cache.inner_cache = new_inner_cache
                cache.guess = new_guess
                cache.anchor_u0 = new_anchor_u0
                cache.anchor_p = new_anchor_p
            else
                guess_dst = cache.inner_options_dirty ? copy(cache.guess) : cache.guess
                guess = if new_post === nothing
                    _sweep_warmstart!(guess_dst, u_buf)
                else
                    _check_nonlinear_kwargs(prob, merged_kwargs)
                    _sweep_apply_initial_post!(
                        guess_dst, u_buf, SciMLBase.unwrap_parameters(p), new_post,
                        Val(SciMLBase.isinplace(prob))
                    )
                end
                # Stage potentially throwing snapshot work before mutating the active
                # inner solver options so a failed snapshot never leaks candidate
                # tolerances or budgets into subsequent solves.
                new_anchor_u0 = new_post === nothing ? cache.anchor_u0 :
                    _anchor_snapshot!(cache.anchor_u0, u0)
                new_anchor_p = new_post === nothing ? cache.anchor_p :
                    _anchor_snapshot!(cache.anchor_p, p)
                if cache.inner_options_dirty
                    # Rebuild from the consistent candidate `(prob, guess, merged_kwargs)`
                    # (never mixing candidate parameters with stale accepted options), then
                    # run the caller's restart updates through the staged cache's `reinit!`
                    # so restart-only validation still rejects invalid retries and init-only
                    # options stay out of `reinit!`. Publish only once both steps succeed.
                    new_inner_cache = _init_sweep_inner_cache(
                        prob, cache.alg, cache.args, merged_kwargs, cache.fixλ,
                        guess, new_budget, cache.cap_active, cache.tol_active
                    )
                    _validate_staged_inner_cache!(new_inner_cache, guess, p, inner_updates)
                    cache.inner_cache = new_inner_cache
                else
                    inner_reinit_started = true
                    SciMLBase.reinit!(cache.inner_cache, guess; p, inner_updates...)
                end
                cache.guess = guess
                cache.anchor_u0 = new_anchor_u0
                cache.anchor_p = new_anchor_p
            end
        catch
            cache.fixλ.λ = old_λ
            cache.anchor_u0 = _invalidate_anchor_snapshot(cache.anchor_u0)
            cache.anchor_p = _invalidate_anchor_snapshot(cache.anchor_p)
            cache.anchor_guess_ready = false
            if inner_reinit_started
                cache.inner_options_dirty = true
            end
            rethrow()
        end
        cache.kwargs = merged_kwargs
        cache.budget = new_budget
        cache.anchor_guess_ready = new_post !== nothing
        cache.inner_options_dirty = false
    else
        cache.anchor_guess_ready = false
    end
    cache.prob = prob
    return cache
end

function CommonSolve.solve!(cache::HomotopySweepCache)
    return _homotopy_sweep_solve!(cache, Val(false))
end

function _store_sweep_state!(cache::HomotopySweepCache, u, u_prev, guess, virtual)
    cache.u = u
    cache.u_prev = u_prev
    cache.guess = guess
    cache.virtual = virtual
    return nothing
end

_sweep_original(result, ::Val{false}) = nothing
_sweep_original(result, ::Val{true}) = _solve_result_original(result)
_sweep_return(sol, λ, ::Val{false}) = sol
_sweep_return(sol, λ, ::Val{true}) = (sol, λ)

# Internal driver returning `(sol, λ_last)`. `λ_last` is the λ of the sweep's last
# ACCEPTED point when the sweep fails past the anchor (so `sol.u` is a converged
# on-path solution at exactly `λ_last`), and `nothing` on success or when the anchor
# itself failed (no accepted point exists). `HomotopyPolyAlgorithm` uses it to
# warm-hand the remaining stretch to the next stage instead of restarting the
# fallback cold at `λspan[1]`.
function _homotopy_sweep_solve(
        prob::SciMLBase.HomotopyProblem{uType, iip},
        alg::Union{HomotopySweep, KantorovichHomotopy}, args...; kwargs...
    ) where {uType, iip}
    return _homotopy_sweep_solve!(SciMLBase.init(prob, alg, args...; kwargs...), Val(true))
end

function _homotopy_sweep_solve!(sweep_cache::HomotopySweepCache, return_λ::Val)
    (; prob, alg, args, kwargs, fixλ, inner_cache, budget, cap_active, tol_active) =
        sweep_cache
    λ0, λ1 = prob.λspan
    λ = float(λ0)
    λT = typeof(λ)
    λend = λT(λ1)
    span = λend - λ
    dλ = alg.nsteps === nothing ? λT(alg.initial_step_factor) * span : span / alg.nsteps
    min_dλ = alg.min_dλ === nothing ? sqrt(eps(λT)) : λT(alg.min_dλ)
    max_dλ = λT(alg.max_step_factor) * span     # carries span's sign, like dλ
    expand_factor = alg isa HomotopySweep ? λT(alg.expand_factor) : one(λT)
    abs(dλ) > abs(max_dλ) && (dλ = max_dλ)
    u0_start = _sweep_warmstart!(sweep_cache.u0_buf, prob.u0)
    u = _sweep_warmstart!(sweep_cache.u, u0_start)
    u_prev = _sweep_warmstart!(sweep_cache.u_prev, u0_start)
    virtual = sweep_cache.virtual
    fixλ.λ = λ
    post = get_postcondition(prob, kwargs)
    guess_ready = sweep_cache.anchor_guess_ready && post !== nothing &&
        _anchor_matches(sweep_cache.anchor_u0, prob.u0) &&
        _anchor_matches(sweep_cache.anchor_p, prob.p)
    sweep_cache.anchor_guess_ready = false
    guess = if guess_ready
        sweep_cache.guess
    elseif post === nothing
        _sweep_warmstart!(sweep_cache.guess, u0_start)
    else
        _sweep_apply_initial_post!(
            sweep_cache.guess, u0_start, SciMLBase.unwrap_parameters(prob.p), post,
            Val(SciMLBase.isinplace(prob))
        )
    end
    if !tol_active
        if sweep_cache.inner_options_dirty
            inner_cache = _restore_dirty_inner_cache!(sweep_cache, guess)
        else
            SciMLBase.reinit!(inner_cache, guess; prob.p)
        end
    end

    # Anchor: solve the system at λ = λspan[1] from u0 BEFORE stepping. For the
    # canonical (0, 1) span this is the pure `simplified` system — the one the
    # homotopy contract is designed to make solvable from a cold start (OMC's
    # reference implementation also solves λ = 0 first). Without this anchor the
    # first inner solve runs at λ0 + dλ warm-started from u0, so a poor u0 can
    # converge onto the wrong branch and the sweep then tracks that branch all
    # the way to a wrong root with a success retcode.
    last_sol = if tol_active
        # The anchor is exempt from the loose tracking tolerance — it is the one
        # cold-start solve (and the returned solution when the span is zero-width),
        # so it runs standalone at the user's full tolerances (and full budget, which
        # also covers the tracking-cap exemption). A one-time cost when opting in.
        _sweep_exempt_solve(prob, alg.inner, u0_start, λ, args...; kwargs...)
    else
        _solve_without_solution!(inner_cache)
    end
    if cap_active && !tol_active && !_solve_result_successful(last_sol)
        # The anchor is exempt from the tracking cap — it is the one cold-start solve
        # the homotopy contract is designed around, so it may legitimately need many
        # more iterations than a warm-started tracking step. Rerun it with the full
        # user budget before declaring the homotopy premise broken.
        last_sol = _sweep_exempt_solve(prob, alg.inner, u0_start, λ, args...; kwargs...)
    end
    if !_solve_result_successful(last_sol)
        # the λ = λspan[1] system itself failed from u0: the homotopy premise is
        # broken, so no continuation is possible. `u` stays u0. No accepted point
        # exists, so there is nothing to hand off.
        _store_sweep_state!(sweep_cache, u, u_prev, guess, virtual)
        sol = build_solution_less_specialize(
            prob, alg, u, _solve_result_resid(last_sol);
            retcode = _solve_result_retcode(last_sol),
            original = _sweep_original(last_sol, alg.store_original),
            store_original = alg.store_original
        )
        return _sweep_return(sol, nothing, return_λ)
    end
    u = _sweep_warmstart!(u, _solve_result_u(last_sol))
    # Zero-width λspan (λ0 == λend): the anchor IS the single target solve.
    if λ == λend
        _store_sweep_state!(sweep_cache, u, u_prev, guess, virtual)
        sol = SciMLBase.build_solution(
            prob, alg, u, _solve_result_resid(last_sol); retcode = ReturnCode.Success
        )
        return _sweep_return(sol, nothing, return_λ)
    end

    # Reused across every step: `u`/`u_prev` are the last two accepted iterates (their
    # buffers are swapped, never reallocated); `virtual` is scratch for the secant
    # quality gate. λ_prev == λ means there is no history yet and the predictor falls
    # back to a constant warm start.
    u_prev = _sweep_warmstart!(u_prev, u)
    λ_prev = λ
    streak = 0
    # Consecutive accepted steps whose measured secant quality was good. The secant is
    # only used while trust ≥ 2: requiring sustained evidence (hysteresis) keeps one
    # coincidentally good prediction inside a curved region from re-arming a stale
    # tangent. Initialized at 2 so the secant engages as soon as history exists.
    trust = 2
    disp_prev = zero(λT)
    attempts = 0

    while true
        attempts += 1
        if attempts > alg.maxsteps
            # Cap on total attempts (accepted steps plus bisection retries), mirroring
            # ArcLengthContinuation's guard: without it the loop is bounded only by
            # span/min_dλ ≈ 7×10⁷ accepted steps.
            _store_sweep_state!(sweep_cache, u, u_prev, guess, virtual)
            sol = SciMLBase.build_solution(
                prob, alg, u, _solve_result_resid(last_sol);
                retcode = ReturnCode.MaxIters
            )
            return _sweep_return(sol, λ, return_λ)
        end
        next_λ = abs(λend - λ) <= abs(dλ) ? λend : λ + dλ
        if next_λ == λ && next_λ != λend
            # dλ underflowed below eps(λ) mid-continuation: no further progress is
            # possible (the zero-width span is already handled by the anchor above).
            _store_sweep_state!(sweep_cache, u, u_prev, guess, virtual)
            sol = SciMLBase.build_solution(
                prob, alg, u, _solve_result_resid(last_sol);
                retcode = ReturnCode.Stalled
            )
            return _sweep_return(sol, λ, return_λ)
        end
        used_secant = alg.predictor === :secant && trust >= 2 && λ_prev != λ
        guess = if used_secant
            # Bisection shrinks `next_λ - λ` and with it the extrapolation length, so a
            # prediction that overshoots degrades gracefully toward the constant guess.
            s = (next_λ - λ) / (λ - λ_prev)
            _sweep_extrapolate!(guess, u, u_prev, s)
        else
            _sweep_warmstart!(guess, u)
        end
        fixλ.λ = next_λ
        if sweep_cache.inner_options_dirty
            inner_cache = _restore_dirty_inner_cache!(sweep_cache, guess)
        else
            # Retaining reinit!: a polyalgorithm inner resumes from the subalgorithm that
            # won the previous solve (the anchor's full-ladder run discovers the winner)
            # instead of re-failing the cheaper ladder members on every warm-started step.
            reinit_retaining!(inner_cache, guess, prob.p)
        end
        last_sol, first_Θ, rejected_Θ, has_Θ, contraction_rejected =
            _homotopy_corrector!(inner_cache, alg, λT)

        if next_λ == λend
            if cap_active && !_solve_result_successful(last_sol)
                # The final landing on λspan[2] is exempt from the tracking cap: give
                # it the full user budget before letting the failure feed the
                # bisection logic. The prediction is recomputed (never reuse `guess`:
                # the capped solve may have iterated in place in that buffer). The
                # exempt solve also runs at the full tolerances, so it covers the
                # loose-tolerance exemption when both are active.
                retry_guess = if used_secant
                    _sweep_extrapolate!(virtual, u, u_prev, (next_λ - λ) / (λ - λ_prev))
                else
                    u
                end
                last_sol = _sweep_exempt_solve(
                    prob, alg.inner, retry_guess, next_λ, args...; kwargs...
                )
                first_Θ = zero(λT)
                rejected_Θ = zero(λT)
                has_Θ = false
                contraction_rejected = false
            elseif tol_active && _solve_result_successful(last_sol)
                # The landing is exempt from the loose tracking tolerance: the loose
                # cache solve above did the bulk of the convergence, now re-polish at
                # the user's full tolerances warm-started from it (~1–2 corrector
                # iterations), so the returned solution's accuracy semantics are
                # unchanged. A failed polish feeds the ordinary bisection logic.
                last_sol = _sweep_exempt_solve(
                    prob, alg.inner, _solve_result_u(last_sol), next_λ, args...; kwargs...
                )
            end
        end

        inner_success = _solve_result_successful(last_sol)
        strict_rejection = _strict_contraction_rejection(alg, contraction_rejected)
        if inner_success && !strict_rejection
            # The secant prediction error θ (relative to the recent solution movement)
            # is a cheap local error estimate: it grows with the path's curvature times
            # dλ², so a large θ means the path is turning and a stale tangent would
            # land the next prediction far off the path, failing expensively. It is
            # measured against the prediction the secant WOULD have made even on steps
            # that warm-started constantly, so trust can be regained once two accepted
            # points lie past a sharp turn. The scale includes the previous step's
            # displacement and an absolute floor so that a flat stretch of the path
            # (where the displacement is rounding noise) doesn't read as distrust.
            θ = nothing
            if λ_prev != λ
                # recomputed from scratch (never reuse `guess`): the inner solver may
                # have iterated in place in the guess buffer when aliasing is forwarded
                sv = (next_λ - λ) / (λ - λ_prev)
                virtual = _sweep_extrapolate!(virtual, u, u_prev, sv)
                result_u = _solve_result_u(last_sol)
                correction = Utils.norm_op(L2_NORM, -, result_u, virtual)
                disp = Utils.norm_op(L2_NORM, -, result_u, u)
                scale = max(disp, disp_prev, sqrt(eps(λT)) * (1 + L2_NORM(result_u)))
                θ = correction / scale
                # the secant only earns its keep when it predicts at least twice as
                # well as the trivial constant prediction (whose θ is exactly 1)
                trust = θ < 1 / 2 ? trust + 1 : 0
                disp_prev = disp
            else
                disp_prev = Utils.norm_op(L2_NORM, -, _solve_result_u(last_sol), u)
            end
            # accept: swap `u`↔`u_prev` and copy the solution into `u` (no allocation).
            u, u_prev = _sweep_accept!(u, u_prev, _solve_result_u(last_sol))
            λ_prev = λ
            λ = next_λ
            λ == λend && break
            result_stats = _solve_result_stats(last_sol)
            nit = result_stats === nothing ? -1 : Int(result_stats.nsteps)
            dλ, streak = _accepted_step_size(
                alg, dλ, streak, θ, nit, budget, min_dλ, max_dλ,
                expand_factor, λT, first_Θ, has_Θ
            )
        else
            attempted_dλ = next_λ - λ
            proposed_dλ, can_retry = _rejected_step_size(
                alg, dλ, attempted_dλ, min_dλ, first_Θ, rejected_Θ,
                has_Θ, contraction_rejected, inner_success, λT
            )
            if can_retry
                dλ = proposed_dλ
                streak = 0
                # a rejected step is evidence against the tangent: bisection retries (and
                # the steps right after) warm-start constantly until quality re-accumulates
                trust = 0
            else
                # on failure: u is the last converged iterate (λ<λ1); resid is from the failed step (advisory)
                retcode = strict_rejection ? ReturnCode.ConvergenceFailure :
                    _solve_result_retcode(last_sol)
                _store_sweep_state!(sweep_cache, u, u_prev, guess, virtual)
                sol = build_solution_less_specialize(
                    prob, alg, u, _solve_result_resid(last_sol);
                    retcode, original = _sweep_original(last_sol, alg.store_original),
                    store_original = alg.store_original
                )
                return _sweep_return(sol, λ, return_λ)
            end
        end
    end

    _store_sweep_state!(sweep_cache, u, u_prev, guess, virtual)
    sol = SciMLBase.build_solution(
        prob, alg, u, _solve_result_resid(last_sol); retcode = ReturnCode.Success
    )
    return _sweep_return(sol, nothing, return_λ)
end

# A HomotopyProblem with no algorithm defaults to the staged polyalgorithm (sweep first,
# pseudo-arclength fallback). This lets the generic `solve(initprob, nothing)` path
# (e.g. SciMLBase OverrideInit with a default nlsolve) route a homotopy initialization
# problem to the most robust default automatically.
function CommonSolve.solve(prob::SciMLBase.HomotopyProblem, ::Nothing, args...; kwargs...)
    return solve(prob, HomotopyPolyAlgorithm(), args...; kwargs...)
end

# The zero-argument form `solve(prob)` must route the same way instead of falling into
# the generic concrete-problem machinery (which has no HomotopyProblem path).
function CommonSolve.solve(prob::SciMLBase.HomotopyProblem; kwargs...)
    return solve(prob, HomotopyPolyAlgorithm(); kwargs...)
end
