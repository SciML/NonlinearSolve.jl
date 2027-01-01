"""
    NonlinearSolveTag

Tag type used for ForwardDiff dual number tagging in the nonlinear solver norecompile
infrastructure. Analogous to `OrdinaryDiffEqTag` in DiffEqBase.
"""
struct NonlinearSolveTag end

const NORECOMPILE_ARGUMENT_MESSAGE = """
No-recompile mode (AutoSpecialize) for nonlinear solvers is only supported for state
arguments of type `Vector{Float64}`, and parameter arguments of type `Vector{Float64}`
or `SciMLBase.NullParameters`.
"""

struct NoRecompileArgumentError <: Exception
    args::Any
end

function Base.showerror(io::IO, e::NoRecompileArgumentError)
    println(io, NORECOMPILE_ARGUMENT_MESSAGE)
    print(io, "Attempted arguments: ")
    return print(io, e.args)
end

function unwrap_fw(fw::FunctionWrappers.FunctionWrapper)
    return fw.obj[]
end

"""
    AutoSpecializeCallable{FW}

Holds both the `FunctionWrappersWrapper` (for type-restricted dispatch through precompiled
wrappers) and the original callable function (type-erased as `Any` so all wrapped functions
share the same Julia type, enabling precompilation). The original is used as a fallback
for external packages that call with unsupported dual types (IIP path) and for nested
ForwardDiff differentiation in NLLS (via `get_raw_f`).
"""
struct AutoSpecializeCallable{FW}
    fw::FW
    orig::Any  # type-erased: all wrapped functions share the same Julia type
end

"""
    ParameterDespecializationWrapper(f)

Calls `f` with the same positional arguments, unwrapping a
`SciMLBase.DespecializedParameters` among them. All wrapped functions share this type, and
wrapping one again returns it unchanged.

[`get_concrete_problem`](@ref) wraps the callbacks of an `AutoDespecialize` problem, such as
`jac`, and usually its in-place residual. A package that builds many such problems can wrap
each residual before it makes the `NonlinearFunction`, so that a new residual type alone
doesn't make the constructors and `remake` compile again. A direct call is a dynamic
dispatch, can allocate and may need runtime activity in Enzyme's reverse mode.
"""
struct ParameterDespecializationWrapper
    f::Any
end

function (f::ParameterDespecializationWrapper)(args...)
    return SciMLBase.invoke_with_despecialized_parameters(f.f, args)
end

ParameterDespecializationWrapper(f::ParameterDespecializationWrapper) = f
SciMLBase.unwrapped_f(f::ParameterDespecializationWrapper) = SciMLBase.unwrapped_f(f.f)

# Both wrappers forward through a single `(args...)` method, which `SciMLBase.numargs`
# would report as arity 1. Reporting the wrapped function's arity keeps
# `SciMLBase.isinplace` on its arity fast path instead of the method-table introspection
# fallback, which Enzyme cannot differentiate through when a wrapped problem is `remake`d
# inside reverse-mode AD.
SciMLBase.numargs(f::ParameterDespecializationWrapper) = SciMLBase.numargs(f.f)
SciMLBase.numargs(f::AutoSpecializeCallable) = SciMLBase.numargs(f.orig)

_wrap_parameter_callback(::Nothing) = nothing
_wrap_parameter_callback(f) = ParameterDespecializationWrapper(f)

_unwrap_parameter_callback(f::ParameterDespecializationWrapper) = f.f
_unwrap_parameter_callback(f) = f

function _map_parameter_callbacks(
        transform, f, residual = f.f, specialize = SciMLBase.specialization(f)
    )
    return SciMLBase.NonlinearFunction{SciMLBase.isinplace(f), specialize}(
        residual;
        f.mass_matrix,
        analytic = transform(f.analytic),
        tgrad = transform(f.tgrad),
        jac = transform(f.jac),
        jvp = transform(f.jvp),
        vjp = transform(f.vjp),
        f.jac_prototype,
        f.sparsity,
        Wfact = transform(f.Wfact),
        Wfact_t = transform(f.Wfact_t),
        paramjac = transform(f.paramjac),
        observed = transform(f.observed),
        f.colorvec,
        f.sys,
        f.resid_prototype,
        f.initialization_data
    )
end

function _despecialize_parameters(prob)
    SciMLBase.specialization(prob.f) === SciMLBase.AutoDespecialize || return prob
    # Already despecialized and wrapped (e.g. concretized at construction): skip the `remake`.
    prob.p isa SciMLBase.DespecializedParameters && is_fw_wrapped(prob.f.f) && return prob
    f = _map_parameter_callbacks(_wrap_parameter_callback, prob.f)
    p = SciMLBase.DespecializedParameters(prob.p)
    return SciMLBase.remake(prob; f, p)
end

function _unwrap_despecialized_problem(prob)
    p = SciMLBase.unwrap_parameters(prob.p)
    residual = _unwrap_parameter_callback(get_raw_f(prob.f.f))
    # `FullSpecialize`: the adjoint and Enzyme paths need the raw callables and the
    # concrete parameters. When the sensitivity code concretizes this problem a second
    # time, neither `_despecialize_parameters` nor `maybe_wrap_nonlinear_f` may wrap
    # them again, which `AutoDespecialize` and `AutoSpecialize` would.
    f = _map_parameter_callbacks(
        _unwrap_parameter_callback, prob.f, residual, SciMLBase.FullSpecialize
    )
    return SciMLBase.remake(prob; f, p)
end

# Call through FunctionWrappersWrapper. All argument types that reach here have
# matching wrapper signatures (wrapping is only applied for supported types).
@inline (f::AutoSpecializeCallable)(args...) = f.fw(args...)

function SciMLBase.invoke_with_despecialized_parameters(
        f::AutoSpecializeCallable, args::Tuple; kwargs...
    )
    return isempty(kwargs) ? f(args...) : f(args...; kwargs...)
end

"""
    is_fw_wrapped(f) -> Bool

Return `true` if the function `f` has been wrapped by the AutoSpecialize infrastructure.
"""
is_fw_wrapped(f) = false
is_fw_wrapped(::AutoSpecializeCallable) = true

"""
    get_raw_f(f)

If `f` has been wrapped by AutoSpecialize, return the original unwrapped callable.
Otherwise return `f` unchanged.
"""
get_raw_f(f) = f
get_raw_f(f::AutoSpecializeCallable) = f.orig
SciMLBase.unwrapped_f(f::AutoSpecializeCallable) = f.orig

_wrapper_argtypes(::FunctionWrappers.FunctionWrapper{R, A}) where {R, A} = A

"""
    wrapper_accepts(f, args::Tuple) -> Bool

Return `true` if `f`, wrapped by the AutoSpecialize infrastructure, carries a precompiled
signature matching `args`. The wrapper is built for one state/parameter type at wrap time,
so a problem that was wrapped and later `remake`d with a different `u0` or `p` type
(another eltype, an outer-AD Dual, a different array type) has no matching signature.
"""
wrapper_accepts(f::AutoSpecializeCallable, args::Tuple) =
    any(fw -> args isa _wrapper_argtypes(fw), f.fw.fw)

"""
    _uses_enzyme_ad(ad) -> Bool

Return `true` if `ad` is an Enzyme-based AD backend (possibly wrapped in `AutoSparse`).
Enzyme cannot differentiate through FunctionWrappers' `llvmcall`, so
`AutoSpecializeCallable` must be unwrapped before passing to DI with Enzyme.
"""
_uses_enzyme_ad(::ADTypes.AutoEnzyme) = true
_uses_enzyme_ad(ad::AutoSparse) = _uses_enzyme_ad(ADTypes.dense_ad(ad))
_uses_enzyme_ad(_) = false

"""
    _uses_ad_sparsity_detector(ad) -> Bool

Return `true` if `ad` is an `AutoSparse` whose sparsity detector differentiates the
function (`DenseSparsityDetector`). Such detectors call the function with their own AD
tag, which `AutoSpecializeCallable`'s FunctionWrapper does not have an entry for, so the
raw user function must be used. Tracer-based detectors do not differentiate and are fine.
"""
_uses_ad_sparsity_detector(ad::AutoSparse) = ADTypes.sparsity_detector(ad) isa DI.DenseSparsityDetector
_uses_ad_sparsity_detector(_) = false

"""
    maybe_unwrap_prob_for_enzyme(prob, autodiffs...)

If the problem function is wrapped by AutoSpecialize and any of the given AD backends
use Enzyme, return a copy of `prob` with the unwrapped raw function. Otherwise return
`prob` unchanged.

This should be called early in `__init` so that all downstream AD-related constructions
(Jacobian cache, trust region operators, linesearch, forcing) receive the unwrapped problem.
"""
function maybe_unwrap_prob_for_enzyme(prob, autodiffs...)
    f = prob.f.f
    if prob.p isa SciMLBase.DespecializedParameters
        for ad in autodiffs
            _uses_enzyme_ad(ad) && return _unwrap_despecialized_problem(prob)
        end
        return prob
    end
    is_fw_wrapped(f) || return prob
    # For the opaque path, Enzyme cannot differentiate through the OpaqueParams
    # byte unpacking, so fully revert: raw residual + the concrete `p` unpacked
    # from the opaque container.
    if f isa AutoDePSpecializeCallable
        for ad in autodiffs
            if _uses_enzyme_ad(ad)
                P = _autodep_paramtype(f)
                rawp = RespecializeParams.unpack(prob.p, P)
                prob = @set prob.f.f = f.orig
                return @set prob.p = rawp
            end
        end
        return prob
    end
    for ad in autodiffs
        _uses_enzyme_ad(ad) && return @set prob.f.f = get_raw_f(f)
    end
    return prob
end

# Default dispatch assumes no ForwardDiff loaded.
# The ForwardDiff extension overrides these with dual-aware versions.

function wrapfun_iip(ff, inputs::Tuple)
    return FunctionWrappersWrappers.FunctionWrappersWrapper(
        SciMLBase.Void(ff), (typeof(inputs),), (Nothing,)
    )
end

"""
    standardize_forwarddiff_tag(ad, prob)

If the user function was wrapped via AutoSpecialize (`FunctionWrappersWrapper`),
stamp `ad` with `NonlinearSolveTag` so that the dual numbers generated during
Jacobian computation match the precompiled wrapper type signatures.

For all other AD backends, or for problems whose function was not wrapped
(FullSpecialize, OOP, or non-in-place), returns `ad` unchanged so
DifferentiationInterface generates a runtime tag from the function type.

The `AutoForwardDiff`-specific dispatch is provided by the ForwardDiff extension.
"""
standardize_forwarddiff_tag(ad, prob) = ad

_can_stamp_autospecialize_backend(::AutoForwardDiff{CS, Nothing}) where {CS} =
    CS === nothing || CS == 1
_can_stamp_autospecialize_backend(ad) = false

"""
    prepare_autospecialized_problem(prob, ad, wrap::Bool; jacobian_uses_ad = true)

Return the prepared problem and Jacobian backend as `(prob, ad)`. When `wrap` is
true, an untagged `AutoForwardDiff` backend with automatic or single-partial chunk
size is matched to the residual wrapper. Other backends, including explicitly tagged
`AutoForwardDiff`, are returned unchanged with the original residual.

Pass `jacobian_uses_ad = false` when the solver uses an analytic Jacobian and the
residual does not need to accept AD inputs. This allows wrapping without changing
the backend. When `wrap` is false, the original residual is restored if wrapped.
"""
function prepare_autospecialized_problem(prob, ad, wrap::Bool; jacobian_uses_ad = true)
    if wrap && (!jacobian_uses_ad || _can_stamp_autospecialize_backend(ad))
        prob = get_concrete_problem(prob)
        return prob, jacobian_uses_ad ? standardize_forwarddiff_tag(ad, prob) : ad
    end
    f = prob.f.f
    is_fw_wrapped(f) || return prob, ad
    raw_f = SciMLBase.unwrapped_f(prob.f, get_raw_f(f))
    prob = SciMLBase.remake(prob; f = raw_f)
    return prob, ad
end

"""
    maybe_wrap_nonlinear_f(prob::AbstractNonlinearProblem)

Attempt to wrap an in-place problem function with `FunctionWrappersWrapper` for the
norecompile (AutoSpecialize) pathway. Returns an `AutoSpecializeCallable` wrapping both
the `FunctionWrappersWrapper` and the original function if the problem is IIP with
array-typed state, non-dual eltype, and has opted in to `AutoSpecialize` or
`AutoDespecialize`; otherwise returns the original function unchanged.

OOP functions are not wrapped because guessing the return type is unreliable.
Non-array state (e.g. scalar `Number` u0) is not wrapped because the Dual-aware
`wrapfun_iip` signatures only cover array state. Dual-eltype state is not wrapped
because `promote_u0` upgrades `u0` to a `Dual`-eltype array whenever the user's
outer-AD pass injected duals into `p`; in that case the wrapper's signatures would
be keyed off the outer Dual tag and miss the inner value-typed dispatch that the
forward-diff extension builds via `Utils.value` / `nodual_value`.

A function that is already wrapped (e.g. a problem concretized at construction and later
`remake`d) is reused only if its signatures match the current `u0` and `p`
([`wrapper_accepts`](@ref)); otherwise it is unwrapped via [`get_raw_f`](@ref) and wrapped
again for the new types, or left raw when the new `u0` is Dual-typed.
"""
function maybe_wrap_nonlinear_f(prob::AbstractNonlinearProblem)
    u0 = prob.u0
    p = prob.p

    # Skip wrapping when called from inside Enzyme reverse-mode AD. The
    # FunctionWrappersWrapper construction emits ptrtoint/store patterns that
    # defeat Enzyme's static activity analysis (and `set_runtime_activity` is
    # not sufficient to recover correctness), so the wrapper must not be
    # constructed on the outer-AD path. The unwrapped function works fine.
    f = prob.f.f
    EnzymeCore.within_autodiff() && return f

    if is_fw_wrapped(f)
        u0 isa AbstractArray && _buffers_match_state(u0, prob.f.resid_prototype) &&
            wrapper_accepts(f, (u0, u0, p)) && return f
        f = get_raw_f(f)
    end

    # Only wrap IIP functions. OOP wrapping requires guessing the return type,
    # which doesn't always work (see DiffEqBase for precedent).
    SciMLBase.isinplace(prob) || return f

    # Only wrap array-typed state. The ForwardDiff-aware `wrapfun_iip` dispatches
    # on `AbstractArray` state and builds signatures over `similar(u0, ::DualT)`.
    u0 isa AbstractArray || return f

    # Skip wrapping when `u0` already carries a Dual eltype — `promote_u0` does
    # this whenever outer-AD injected duals into `p`. The wrapper's signatures
    # would then be keyed off the outer Dual tag and miss the inner value-typed
    # dispatch that the forward-diff extension builds via `Utils.value` /
    # `nodual_value`.
    SciMLBase.isdualtype(eltype(u0)) && return f

    # Signatures are built for `(u0, u0, p)`, but solvers call `f` on `similar`/`copy`
    # buffers (a view becomes an `Array`) and residuals allocated from `resid_prototype`.
    _buffers_match_state(u0, prob.f.resid_prototype) || return f

    # Only wrap when AutoSpecialize (the default), AutoDespecialize, or
    # AutoDePSpecialize is active.
    # FullSpecialize opts out of wrapping, keeping the exact function type.
    # (The opaque-`p` sub-case of AutoDePSpecialize is handled earlier in
    # `maybe_wrap_f` via `maybe_opaque_wrap`; reaching here under
    # AutoDePSpecialize means `p` was not opaque-ified, so wrap like
    # AutoSpecialize.)
    spec = SciMLBase.specialization(prob.f)
    (
        spec === SciMLBase.AutoSpecialize || spec === SciMLBase.AutoDespecialize ||
            spec === SciMLBase.AutoDePSpecialize
    ) ||
        return f

    orig = f
    if spec === SciMLBase.AutoDespecialize && !(orig isa ParameterDespecializationWrapper)
        orig = ParameterDespecializationWrapper(orig)
    end
    inputs = (u0, u0, p)
    return AutoSpecializeCallable(wrapfun_iip(orig, inputs), orig)
end

function _buffers_match_state(u0, resid_prototype)
    T = typeof(u0)
    typeof(similar(u0)) === T || return false
    return resid_prototype === nothing || typeof(similar(resid_prototype)) === T
end

# ---------------------------------------------------------------------------
# AutoDePSpecialize: de-specialize the parameter object.
#
# When `p` is an `isbits` non-`NullParameters` payload, pack it into a
# `RespecializeParams.OpaqueParams` container and wrap the residual so its
# `FunctionWrappersWrapper` signature carries `OpaqueParams` in the `p` slot
# (via `RespecializeParams.OpaqueVoid`). The concretized problem type — and the
# solver compilation — becomes independent of the user's parameter struct type,
# so one precompiled solve is shared across all such types, while the residual
# still runs fully specialized on `p` (recovered by a type-stable,
# allocation-free unpack). Mirrors DiffEqBase's AutoDePSpecialize path; the
# marker and the mechanism (`OpaqueVoid`, `wrap_void_opaque`) are shared with
# it via SciMLBase and RespecializeParams.
# ---------------------------------------------------------------------------

"""
    should_opaque_p(p) -> Bool

Policy for whether the AutoDePSpecialize path de-specializes `p`: `true` for any
payload except a `NullParameters` sentinel or an already-packed container.
`isbits` payloads pack into a `RespecializeParams.OpaqueParams` (byte copy),
everything else into a `RespecializeParams.OpaqueRef` (by reference). Defined
locally rather than taken from SciMLBase so this does not depend on an unreleased
SciMLBase symbol.

De-specializing makes the concretized `prob.p` an opaque container, so the level
is a forward-solve latency tool: reverse-mode AD of `p` and symbolic parameter
indexing read the concrete parameter and are not supported (reverse-mode support
is a planned follow-up). Recover the payload with
`RespecializeParams.unpack(sol.prob.p, typeof(p))`.

Problems carrying a symbolic system (e.g. ModelingToolkit) are declined in
[`maybe_opaque_wrap`] rather than here, since
that policy needs the function, not just `p`: their `p` must stay concrete for
initialization and symbolic indexing.
"""
@inline should_opaque_p(p) = !(p isa SciMLBase.NullParameters) &&
    !(p isa RespecializeParams.OpaqueParams) && !(p isa RespecializeParams.OpaqueRef)

"""
    AutoDePSpecializeCallable{FW}

Like [`AutoSpecializeCallable`](@ref) but for the AutoDePSpecialize path: `fw` is
a `FunctionWrappersWrapper` whose signatures carry `RespecializeParams.OpaqueParams`
in the parameter slot, `orig` is the raw user residual, and `ptype` records the
concrete parameter type so fallback paths can unpack the opaque container back to
it. Both `orig` and `ptype` are type-erased fields (not type parameters) so the
callable's Julia type is `FW` only — problems whose parameter struct types differ
share the same `AutoDePSpecializeCallable{FW}`, which is the whole point.
"""
struct AutoDePSpecializeCallable{FW}
    fw::FW
    orig::Any     # type-erased so all wrapped residuals share one Julia type
    ptype::DataType
end

@inline (f::AutoDePSpecializeCallable)(args...) = f.fw(args...)

is_fw_wrapped(::AutoDePSpecializeCallable) = true
wrapper_accepts(f::AutoDePSpecializeCallable, args::Tuple) =
    any(fw -> args isa _wrapper_argtypes(fw), f.fw.fw)

# A non-FunctionWrapper callable that still accepts the OpaqueParams `p`: it
# unpacks to the concrete `ptype` and forwards to the raw residual. Used by
# AD/DI fallbacks that need a differentiable callable rather than the wrapper.
get_raw_f(f::AutoDePSpecializeCallable) = RespecializeParams.OpaqueVoid(f.ptype, f.orig)

_autodep_paramtype(f::AutoDePSpecializeCallable) = f.ptype

@inline _has_symbolic_system(f) =
    hasfield(typeof(f), :sys) && getfield(f, :sys) !== nothing

"""
    maybe_opaque_wrap(prob) -> prob or nothing

If `prob` opts into `AutoDePSpecialize` and its `p` is opaque-able, return a copy
of `prob` with the residual wrapped through `OpaqueVoid` and `p` packed into an
`OpaqueParams`. Otherwise return `nothing` (the caller then falls back to the
plain [`maybe_wrap_nonlinear_f`](@ref) path).

Scoped to in-place `NonlinearProblem`/`ImmutableNonlinearProblem` with array,
non-dual state, outside Enzyme AD. `NonlinearLeastSquaresProblem` and the
Enzyme/dual paths keep the existing behavior; recovering the original `p` from a
solved problem's `sol.prob.p` is `RespecializeParams.unpack(sol.prob.p, P)`.
"""
function maybe_opaque_wrap(prob::AbstractNonlinearProblem)
    SciMLBase.specialization(prob.f) === SciMLBase.AutoDePSpecialize || return nothing
    EnzymeCore.within_autodiff() && return nothing
    is_fw_wrapped(prob.f.f) && return nothing
    SciMLBase.problem_type(prob) isa SciMLBase.StandardNonlinearProblem || return nothing
    SciMLBase.isinplace(prob) || return nothing

    u0 = prob.u0
    p = prob.p
    u0 isa AbstractArray || return nothing
    SciMLBase.isdualtype(eltype(u0)) && return nothing
    should_opaque_p(p) || return nothing
    # Symbolic-system problems (e.g. ModelingToolkit): decline. Their
    # `p` (MTKParameters) must stay concrete for the initialization pipeline and
    # symbolic parameter indexing; an opaque container breaks both. They gain
    # nothing (structured params are non-isbits and already type-uniform), so
    # falling back to the normal specialization is the correct no-op.
    _has_symbolic_system(prob.f) && return nothing

    P = typeof(p)
    orig = prob.f.f
    opaque_p = RespecializeParams.pack_auto(p)
    opaque_f = RespecializeParams.OpaqueVoid(P, orig)
    fw = wrapfun_iip(opaque_f, (u0, u0, opaque_p))
    newprob = @set prob.f.f = AutoDePSpecializeCallable{typeof(fw)}(fw, orig, P)
    @reset newprob.p = opaque_p
    return newprob
end
