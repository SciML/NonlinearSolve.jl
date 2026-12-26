module NonlinearSolveBaseForwardDiffExt

using ADTypes: ADTypes, AutoForwardDiff, AutoPolyesterForwardDiff
using ArrayInterface: ArrayInterface
using CommonSolve: CommonSolve, solve, solve!, init
using DifferentiationInterface: DifferentiationInterface
using FastClosures: @closure
using ForwardDiff: ForwardDiff, Dual, pickchunksize
using FunctionWrappers: FunctionWrappers
import FunctionWrappersWrappers
using SciMLBase: SciMLBase, AbstractNonlinearProblem, IntervalNonlinearFunction,
    IntervalNonlinearProblem, NonlinearProblem, NonlinearLeastSquaresProblem,
    ImmutableNonlinearProblem, remake, extract_alg, has_kwargs
using SciMLStructures: SciMLStructures
using Setfield: @set
using StaticArraysCore: StaticArray

using LinearAlgebra: LinearAlgebra, dot, norm
using NonlinearSolveBase: NonlinearSolveBase, Utils, InternalAPI,
    NonlinearSolvePolyAlgorithm, NonlinearSolveForwardDiffCache,
    NonlinearSolveTag, is_fw_wrapped

import NonlinearSolveBase: wrapfun_iip, standardize_forwarddiff_tag, jacobian_batch_width,
    prepare_forwarddiff_batch

const DI = DifferentiationInterface

function jacobian_batch_width(
        ::Union{AutoForwardDiff{nothing}, AutoPolyesterForwardDiff{nothing}}, n
    )
    return jacobian_batch_width(ForwardDiff.Chunk(max(1, n)))
end
jacobian_batch_width(::ForwardDiff.Chunk{N}) where {N} = Val(N)

struct ForwardDiffJacobianBatch{F, T, X, Y}
    f::F
    tag::Type{T}
    dual_u::X
    dual_fu::Y
end

function prepare_forwarddiff_batch(
        ::Val{B}, f, fu, autodiff::Union{AutoForwardDiff, AutoPolyesterForwardDiff}, u
    ) where {B}
    tag = isnothing(autodiff.tag) ? ForwardDiff.Tag(f, eltype(u)) : autodiff.tag
    T = typeof(tag)
    dual_u = similar(u, Dual{T, eltype(u), B})
    dual_fu = SciMLBase.isinplace(f) ? similar(fu, Dual{T, eltype(fu), B}) : nothing
    return ForwardDiffJacobianBatch(f, T, dual_u, dual_fu)
end

function (batch::ForwardDiffJacobianBatch{F, T})(
        dest, u, columns, directions, p
    ) where {F, T}
    (; f, dual_u, dual_fu) = batch
    if first(columns) == 1
        dual_u .= eltype(dual_u).(u)
    end
    u_vector, dual_vector = vec(u), vec(dual_u)
    values = view(u_vector, columns .+ (firstindex(u_vector) - 1))
    active = view(dual_vector, columns .+ (firstindex(dual_vector) - 1))
    seeds = length(columns) == length(directions) ? directions :
        map(direction -> view(direction, 1:length(columns)), directions)
    active .= Dual{T}.(values, seeds...)
    y = if dual_fu === nothing
        f(dual_u, p)
    else
        f(dual_fu, dual_u, p)
        dual_fu
    end
    partial_at(y, i) = ForwardDiff.partials(T, y, i)
    dest .= partial_at.(vec(y), transpose(1:size(dest, 2)))
    # All rows outside the next batch must have zero partials.
    active .= eltype(dual_u).(values)
    return dest
end

_cache_storage_type(
    ::FunctionWrappersWrappers.FunctionWrappersWrapper{FW, P, CS}
) where {FW, P, CS} = CS

# Derive the concrete storage type through the public cache-mode constructor.
const FWW_SINGLE_CACHE_STORAGE_TYPE = _cache_storage_type(
    FunctionWrappersWrappers.FunctionWrappersWrapper(
        identity, (Tuple{Float64},), (Float64,);
        cache = FunctionWrappersWrappers.SingleCache(),
        policy = FunctionWrappersWrappers.AllowNonIsBits(),
    )
)

# --- AutoSpecialize / norecompile infrastructure for ForwardDiff ---

const dualT = ForwardDiff.Dual{
    ForwardDiff.Tag{NonlinearSolveTag, Float64}, Float64, 1,
}
dualgen(::Type{T}) where {T} = ForwardDiff.Dual{
    ForwardDiff.Tag{NonlinearSolveTag, T}, T, 1,
}

# Helper: build the canonical AutoForwardDiff for wrapped functions
# (chunksize=1 + NonlinearSolveTag). The tag's `V` parameter takes the
# actual problem eltype rather than being hardcoded to `Float64`, so the
# stamped AD backend properly reflects the user's problem type.
function _wrapped_forwarddiff_ad(::Type{T}) where {T}
    tag = ForwardDiff.Tag(NonlinearSolveTag(), T)
    return AutoForwardDiff{1, typeof(tag)}(tag)
end

# Stamp AutoForwardDiff with NonlinearSolveTag so duals match the wrapped
# `FunctionWrappersWrapper` signatures. Only stamps when the user function was
# actually wrapped via AutoSpecialize — otherwise leaves `ad` untouched so
# DifferentiationInterface generates a fresh runtime tag from the function type.
# Substituting the canonical tag in the non-wrapped path would otherwise drag in
# a precompile-time `@generated tagcount` literal that can `≺`-reverse against
# tags created later for nested ForwardDiff over an inner solve.
function standardize_forwarddiff_tag(
        ad::AutoForwardDiff{CS, Nothing}, prob::AbstractNonlinearProblem
    ) where {CS}
    is_fw_wrapped(prob.f.f) || return ad
    return _wrapped_forwarddiff_ad(eltype(prob.u0))
end

# AutoPolyesterForwardDiff doesn't support custom tags. When the function is
# wrapped, replace it with AutoForwardDiff (chunksize=1, NonlinearSolveTag) so
# duals match wrappers. Otherwise leave it alone.
function standardize_forwarddiff_tag(
        ad::AutoPolyesterForwardDiff, prob::AbstractNonlinearProblem
    )
    is_fw_wrapped(prob.f.f) || return ad
    return _wrapped_forwarddiff_ad(eltype(prob.u0))
end

# Construct the `FunctionWrappersWrapper` bypassing the convenience constructor, mirroring
# DiffEqBase's `_make_fww` (ext/DiffEqBaseForwardDiffExt.jl). The convenience constructor
# builds its wrapper tuple with `map(argtypes, rettypes) do A, R; …; end`, whose closure
# leaves `A`/`R` inferred as the join of the heterogeneous `argtypes` tuple, so the wrapper
# type — and every cache built from the wrapped problem — widens to abstract whenever the
# wrapped callable is one inference cannot see through: a functor such as the homotopy
# drivers' `FixLambda` / `AugmentedHomotopy` / `HomotopyResidual` residuals (the same reason
# DiffEqBase hit this with many-parameter `ODEFunction`s). Binding each arglist as a
# `::Type{A}` type parameter makes `FunctionWrapper{Nothing, A}(vff)` fully inferable, so
# `typeof(fwt)` — and the wrapper — stays concrete. `vff` is `@nospecialize`d because it is
# already type-erased through `Void` (that is what makes the norecompile path precompile).
function _make_fww_iip(
        @nospecialize(vff), ::Type{A1}, ::Type{A2}, ::Type{A3}, ::Type{A4}
    ) where {A1, A2, A3, A4}
    FW = FunctionWrappers.FunctionWrapper
    FWT = Tuple{
        FW{Nothing, A1}, FW{Nothing, A2},
        FW{Nothing, A3}, FW{Nothing, A4},
    }
    return FunctionWrappersWrappers.FunctionWrappersWrapper{
        FWT, FunctionWrappersWrappers.AllowNonIsBits, FWW_SINGLE_CACHE_STORAGE_TYPE,
    }(vff)
end

# IIP wrapfun: wraps f(du, u, p) with dual-aware type combinations.
# Works for any `AbstractArray` state; the Dual-eltype array type `VdT` is
# derived via `typeof(similar(u0, dT))` so signatures follow the user's
# concrete array kind (plain `Vector{Float64}` → `Vector{Dual}`,
# `Array{Float64, 3}` → `Array{Dual, 3}`, `CuArray{Float32}` →
# `CuArray{Dual}`, etc.). The call allocates once at FWW-construction time
# (not on any hot path) and is broadly compatible with array kinds that do
# not implement `ArrayInterface.promote_eltype` — e.g. `CuArray` — which was
# breaking GPU tests when this derived `VdT` via `promote_eltype`.
@inline function wrapfun_iip(
        ff, inputs::Tuple{T1, T2, T3}
    ) where {T1 <: AbstractArray, T2 <: AbstractArray, T3}
    T = eltype(T1)
    dT = dualgen(T)
    VdT = typeof(similar(inputs[1], dT))
    return _make_fww_iip(
        SciMLBase.Void(ff),
        Tuple{T1, T2, T3},
        Tuple{VdT, VdT, T3},
        Tuple{VdT, VdT, VdT},
        Tuple{VdT, T2, VdT},
    )
end

const GENERAL_SOLVER_TYPES = [
    Nothing, NonlinearSolvePolyAlgorithm,
]

const DualNonlinearProblem = NonlinearProblem{
    <:Union{Number, <:AbstractArray}, iip,
    <:Union{<:Dual{T, V, P}, <:AbstractArray{<:Dual{T, V, P}}},
} where {iip, T, V, P}
const DualNonlinearLeastSquaresProblem = NonlinearLeastSquaresProblem{
    <:Union{Number, <:AbstractArray}, iip,
    <:Union{<:Dual{T, V, P}, <:AbstractArray{<:Dual{T, V, P}}},
} where {iip, T, V, P}
const DualAbstractNonlinearProblem = Union{
    DualNonlinearProblem, DualNonlinearLeastSquaresProblem,
}

function NonlinearSolveBase.additional_incompatible_backend_check(
        prob::AbstractNonlinearProblem, ::Union{AutoForwardDiff, AutoPolyesterForwardDiff}
    )
    return !ForwardDiff.can_dual(eltype(prob.u0))
end

Utils.value(::Type{Dual{T, V, N}}) where {T, V, N} = V
Utils.value(x::Dual) = ForwardDiff.value(x)
Utils.value(x::AbstractArray{<:Dual}) = Utils.value.(x)

# --------------------------------------------------------------------------
# Structured Dual handling
#
# Duals reach a problem as a `Dual` or `AbstractArray{<:Dual}` `p`, nested inside a
# structured `p`, or only in `u0`/`tspan`. Each case solves the primal problem and then
# applies the implicit function theorem. Evaluating `f(u, p)` at the primal root with the
# Dual `p` yields the directional derivatives `∂f/∂p * ṗ` directly, so the only operation
# needed on `p` is a leafwise map that keeps its structure, which inference can follow.

struct _UnorderableDual end

struct _StrippedIntervalF{T, F, P}
    f::F
    p::P
end
_StrippedIntervalF{T}(f::F, p::P) where {T, F, P} = _StrippedIntervalF{T, F, P}(f, p)

_strip_tag_type(::Val{T}, x::Dual{T}) where {T} = ForwardDiff.value(x)
function _strip_tag_type(v::Val{T}, x::Dual{S}) where {T, S}
    return Dual{S}(
        _strip_tag_type(v, ForwardDiff.value(x)),
        ForwardDiff.Partials(map(p -> _strip_tag_type(v, p), Tuple(ForwardDiff.partials(x))))
    )
end
_strip_tag_type(::Val{T}, x) where {T} = x

(s::_StrippedIntervalF{T})(t, _) where {T} = _strip_tag_type(Val(T), s.f(t, s.p))

function _safe_promote_dual(::Type{D1}, ::Type{D2}) where {D1 <: Dual, D2 <: Dual}
    D1 === D2 && return D1
    try
        return promote_type(D1, D2)
    catch
        return _UnorderableDual
    end
end

# Whether values of type `T` carry ForwardDiff Duals:
#   - `Nothing` if statically Dual-free
#   - `_UnorderableDual` if statically containing mutually unorderable Dual tags
#   - a concrete `Dual` subtype if every instance carries that promoted Dual type
#   - `Any` if untyped storage or a union hides the answer
function _dual_type(@nospecialize(T), memo = Base.IdDict{Any, Any}())
    # `Union{}`, the `eltype` of some empty arrays, is a subtype of `Dual`.
    T === Union{} && return Nothing
    T <: Dual && return isconcretetype(T) ? T : Any
    T <: Union{
        Type, Module, _StrippedIntervalF, ForwardDiff.AbstractConfig,
        ForwardDiff.DiffResults.DiffResult,
    } && return Nothing
    if T isa Union
        return _dual_type(T.a, memo) === Nothing && _dual_type(T.b, memo) === Nothing ?
            Nothing : Any
    end
    isconcretetype(T) || return Any
    haskey(memo, T) && return memo[T]
    memo[T] = Nothing
    fields = if T <: AbstractArray
        (eltype(T),)
    elseif T <: AbstractDict
        (valtype(T),)
    else
        fieldtypes(T)
    end
    acc = Nothing
    for S in fields
        D = _dual_type(S, memo)
        D === Nothing && continue
        if D === Any
            memo[T] = Any
            return Any
        end
        if D === _UnorderableDual
            memo[T] = _UnorderableDual
            return _UnorderableDual
        end
        acc = acc === Nothing ? D : _safe_promote_dual(acc, D)
        if acc === _UnorderableDual
            memo[T] = _UnorderableDual
            return _UnorderableDual
        end
    end
    memo[T] = acc
    return acc
end

# Answering in a generator keeps Dual discovery out of GPU kernels compiled with an overlay
# method table and avoids traversing concrete Dual-free containers such as `Dict{Symbol, Float64}`.
@generated _static_dual_type(x) = QuoteNode(_dual_type(x))

_combine_dual(::_UnorderableDual, ::_UnorderableDual) = _UnorderableDual()
_combine_dual(::_UnorderableDual, ::Dual) = _UnorderableDual()
_combine_dual(::Dual, ::_UnorderableDual) = _UnorderableDual()
_combine_dual(::_UnorderableDual, _) = _UnorderableDual()
_combine_dual(_, ::_UnorderableDual) = _UnorderableDual()
function _combine_dual(a::Dual, b::Dual)
    typeof(a) === typeof(b) && return a + b
    D = _safe_promote_dual(typeof(a), typeof(b))
    D === _UnorderableDual && return _UnorderableDual()
    return convert(D, a) + convert(D, b)
end
_combine_dual(a::Dual, _) = a
_combine_dual(_, b) = b

function _imm_key(slot::Ref{Any}, @nospecialize(v))
    T = typeof(v)
    # `StaticArray` wraps a single `data::Tuple` field and reboxes the wrapper when passed
    # as `Any`; its underlying `Tuple` has the stable heap address.
    u = v isa StaticArray ? getfield(v, :data) : v
    slot[] = u
    p = GC.@preserve slot unsafe_load(Ptr{UInt}(pointer_from_objref(slot)))
    slot[] = nothing
    return (T, p)
end

@inline function _dual_zero(x)
    D = _static_dual_type(x)
    D === Nothing && return false
    D === _UnorderableDual && return _UnorderableDual()
    D !== Any && return zero(D)
    return GC.@preserve x _dual_zero_runtime(
        x, Base.IdSet{Any}(), Set{Tuple{DataType, UInt}}(), Ref{Any}(nothing)
    )
end

function _dual_zero_runtime(x, seen, imm_seen, slot)
    D = _static_dual_type(x)
    D === Nothing && return false
    D === _UnorderableDual && return _UnorderableDual()
    D !== Any && return zero(D)
    if ismutable(x)
        x in seen && return false
        push!(seen, x)
    elseif !isbitstype(typeof(x))
        key = _imm_key(slot, x)
        key in imm_seen && return false
        push!(imm_seen, key)
    end
    acc = false
    if x isa AbstractArray
        for i in eachindex(x)
            isassigned(x, i) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(x[i], seen, imm_seen, slot))
            acc isa _UnorderableDual && return acc
        end
    elseif x isa AbstractDict
        for v in values(x)
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot))
            acc isa _UnorderableDual && return acc
        end
    else
        for i in 1:fieldcount(typeof(x))
            isdefined(x, i) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(getfield(x, i), seen, imm_seen, slot))
            acc isa _UnorderableDual && return acc
        end
    end
    return acc
end

function _has_duals(x)
    d = _dual_zero(x)
    return d isa Dual || d isa _UnorderableDual
end

mutable struct _MapState{R}
    memo::Base.IdDict{Any, Any}
    active::Base.IdSet{Any}
    imm_memo::Dict{Tuple{DataType, UInt}, Tuple{Any, Bool}}
    slot::R
    changes::Int
end
function _MapState()
    return _MapState(
        Base.IdDict{Any, Any}(), Base.IdSet{Any}(),
        Dict{Tuple{DataType, UInt}, Tuple{Any, Bool}}(), Ref{Any}(nothing), 0,
    )
end

# Leaf maps. Converting to the promoted Dual type `D` first keeps differently tagged
# leaves apart.
struct StripDual{D} end
(::StripDual{D})(x::Dual) where {D} = ForwardDiff.value(convert(D, x))

struct RetagDual{T, D} end
function (::RetagDual{T, D})(x::Dual) where {T, D}
    d = convert(D, x)
    return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
end

# Strip Duals from a container element/value type without synthesizing arbitrarily deep
# nested Dict/ImmutableDict types.
function _strip_type(g::G, @nospecialize(T)) where {G}
    T === Union{} && return Union{}
    T === Any && return Any
    if T <: Dual
        return isconcretetype(T) ? typeof(g(zero(T))) : Real
    end
    if T isa Union
        return Union{_strip_type(g, T.a), _strip_type(g, T.b)}
    end
    if T <: AbstractArray
        T isa DataType || return T
        E = eltype(T)
        (_dual_type(E) === Nothing || Real <: E) && return T
        if T <: Array && isconcretetype(T)
            return Array{_strip_type(g, E), ndims(T)}
        end
        return AbstractArray
    end
    if T <: AbstractDict
        T isa DataType || return T
        V = valtype(T)
        (_dual_type(V) === Nothing || Real <: V) && return T
        if T <: Dict && isconcretetype(T)
            return Dict{keytype(T), _strip_type(g, V)}
        elseif T <: Base.ImmutableDict && isconcretetype(T)
            return Base.ImmutableDict{keytype(T), _strip_type(g, V)}
        end
        return AbstractDict
    end
    if T <: Tuple && T isa DataType && isconcretetype(T)
        return Tuple{map(S -> _strip_type(g, S), T.parameters)...}
    end
    if T <: NamedTuple && T isa DataType && isconcretetype(T)
        names, vals = T.parameters
        return NamedTuple{names, _strip_type(g, vals)}
    end
    if _dual_type(T) !== Nothing
        return T isa DataType ? T.name.wrapper : Any
    end
    return T
end

function _same_elements(a, b)
    for i in eachindex(a, b)
        isassigned(a, i) == isassigned(b, i) || return false
        isassigned(a, i) && (a[i] === b[i] || return false)
    end
    return true
end

function _fill_array!(out, tmp, x)
    for i in eachindex(x)
        isassigned(x, i) || continue
        out[i] = tmp[i]
    end
    return out
end

function _fill_dict!(out, entries)
    for (k, v) in entries
        out[k] = v
    end
    return out
end

function _alloc_cyclic_container(g::G, x::AbstractDict) where {G}
    return empty(x, keytype(x), _strip_type(g, valtype(x)))
end
function _alloc_cyclic_container(g::G, x::AbstractArray) where {G}
    return similar(x, _strip_type(g, eltype(x)))
end

function _narrow_array(x, tmp, ::Type{V_strip}) where {V_strip}
    R = V_strip
    ok = true
    for i in eachindex(x)
        isassigned(x, i) || continue
        if !(tmp[i] isa R)
            ok = false
            break
        end
    end
    if !ok
        R = Union{}
        n = 0
        for i in eachindex(x)
            isassigned(x, i) || continue
            T = typeof(tmp[i])
            if !(T <: R)
                R = n < 4 ? Union{R, T} : typejoin(R, T)
                n += 1
            end
        end
        R === Union{} && (R = Any)
    end
    R === eltype(tmp) && return tmp
    return _fill_array!(similar(x, R), tmp, x)
end

function _build_immutable_dict(::Type{K}, ::Type{V}, entries) where {K, V}
    out = Base.ImmutableDict{K, V}()
    for (k, v) in Iterators.reverse(entries)
        out = Base.ImmutableDict{K, V}(out, k, v)
    end
    return out
end

function _map_duals(g::G, x::Dual, state = nothing) where {G}
    state !== nothing && (state.changes += 1)
    return g(x)
end
_map_duals(::G, x::Number, state = nothing) where {G} = x
function _map_duals(g::G, x::Array{D, N}, state = nothing) where {G, D <: Dual, N}
    state === nothing && return map(g, x)
    state.changes += 1
    isconcretetype(D) || return get!(() -> map(g, x), state.memo, x)
    R = typeof(g(zero(D)))
    return get!(state.memo, x) do
        map(g, x)
    end::Array{R, N}
end
function _map_duals(g::G, x::AbstractArray{<:Dual}, state = nothing) where {G}
    if state === nothing || isbitstype(typeof(x))
        state !== nothing && (state.changes += 1)
        return map(g, x)
    end
    state.changes += 1
    RT = Core.Compiler.return_type(map, Tuple{G, typeof(x)})
    if isconcretetype(RT)
        return get!(state.memo, x) do
            map(g, x)
        end::RT
    end
    return get!(state.memo, x) do
        map(g, x)
    end
end

function _map_duals(g::G, x::AbstractArray, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    if state !== nothing && ismutable(x)
        haskey(state.memo, x) && return state.memo[x]
        if x in state.active
            if !_has_duals(x)
                state.memo[x] = x
                return x
            end
            out = _alloc_cyclic_container(g, x)
            state.memo[x] = out
            return out
        end
    end
    st = state === nothing ? _MapState() : state
    # Immutable containers (e.g. `SVector{2, Real}`, `SVector{1, Any}`) must not pass
    # through mutable `similar`, and `IdDict` hashes immutable values recursively.
    if !ArrayInterface.can_setindex(x)
        imm_heap = !ismutable(x) && !isbitstype(typeof(x))
        addr = (DataType, UInt(0))
        if imm_heap
            addr = _imm_key(st.slot, x)
            cached = get(st.imm_memo, addr, nothing)
            if cached !== nothing
                cached_out, cached_changed = cached
                cached_changed && (st.changes += 1)
                return cached_out
            end
        end
        c0 = st.changes
        if x isa StaticArray && eltype(x) === Any && isconcretetype(typeof(x))
            vals = Vector{Any}(undef, length(x))
            changed = false
            idx = 1
            for i in eachindex(x)
                v = x[i]
                c_entry = st.changes
                nv = _map_duals(g, v, st)
                entry_changed = st.changes != c_entry ||
                    ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
                vals[idx] = nv
                changed |= entry_changed
                idx += 1
            end
            out = changed ? typeof(x)(Tuple(vals)) : x
            imm_heap && (st.imm_memo[addr] = (out, changed))
            return out
        end
        out = map(v -> _map_duals(g, v, st), x)
        changed = st.changes != c0 || !(_static_dual_type(x) === Any && _same_elements(out, x))
        if !changed
            ismutable(x) && (st.memo[x] = x)
            imm_heap && (st.imm_memo[addr] = (x, false))
            return x
        end
        ismutable(x) && (st.memo[x] = out)
        imm_heap && (st.imm_memo[addr] = (out, true))
        return out
    end
    push!(st.active, x)
    tmp = similar(x, Real <: eltype(x) ? eltype(x) : Any)
    changed = false
    try
        for i in eachindex(x)
            isassigned(x, i) || continue
            v = x[i]
            nv = _map_duals(g, v, st)
            tmp[i] = nv
            changed |= nv !== v
        end
    finally
        delete!(st.active, x)
    end
    if haskey(st.memo, x)
        out = st.memo[x]
        out === x && return x
        return _fill_array!(out, tmp, x)
    end
    if !changed
        if isempty(x) && !(Real <: eltype(x)) && _static_dual_type(x) !== Nothing
            st.changes += 1
        else
            st.memo[x] = x
            return x
        end
    end
    if Real <: eltype(x)
        st.memo[x] = tmp
        return tmp
    end
    out = _narrow_array(x, tmp, _strip_type(g, eltype(x)))
    st.memo[x] = out
    return out
end

function _map_duals(g::G, x::Union{Tuple, NamedTuple}, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    need_memo = state === nothing &&
        (_static_dual_type(x) === Any || (!isbitstype(typeof(x)) && nfields(x) > 1))
    st = need_memo ? _MapState() : state
    return map(v -> _map_duals(g, v, st), x)
end

function _map_duals(g::G, x::Base.ImmutableDict, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    st = state === nothing ? _MapState() : state
    imm_heap = !isbitstype(typeof(x))
    addr = (DataType, UInt(0))
    if imm_heap
        addr = _imm_key(st.slot, x)
        cached = get(st.imm_memo, addr, nothing)
        if cached !== nothing
            cached_out, cached_changed = cached
            cached_changed && (st.changes += 1)
            return cached_out
        end
    end
    K = keytype(x)
    V_in = valtype(x)
    if isempty(x)
        V_out = V_in <: Dual ? (isconcretetype(V_in) ? typeof(g(zero(V_in))) : Any) :
            _strip_type(g, V_in)
        changed = V_out !== V_in
        changed && (st.changes += 1)
        out = Base.ImmutableDict{K, V_out}()
        imm_heap && (st.imm_memo[addr] = (out, changed))
        return out
    end
    entries = Any[]
    changed = false
    for (k, v) in x
        c_entry = st.changes
        nv = _map_duals(g, v, st)
        entry_changed = st.changes != c_entry ||
            ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
        push!(entries, (k, nv))
        changed |= entry_changed
    end
    if !changed
        imm_heap && (st.imm_memo[addr] = (x, false))
        return x
    end
    V_out = _strip_type(g, V_in)
    if !(Real <: V_in) && !all(e -> e[2] isa V_out, entries)
        V_out = mapreduce(e -> typeof(e[2]), promote_type, entries)
    end
    out = _build_immutable_dict(K, V_out, entries)
    imm_heap && (st.imm_memo[addr] = (out, true))
    return out
end

function _map_duals(g::G, x::AbstractDict, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    if state !== nothing
        haskey(state.memo, x) && return state.memo[x]
        if x in state.active
            if !_has_duals(x)
                state.memo[x] = x
                return x
            end
            out = _alloc_cyclic_container(g, x)
            state.memo[x] = out
            return out
        end
    end
    st = state === nothing ? _MapState() : state
    push!(st.active, x)
    entries = Tuple{keytype(x), Any}[]
    changed = false
    try
        for (k, v) in x
            nv = _map_duals(g, v, st)
            push!(entries, (k, nv))
            changed |= nv !== v
        end
    finally
        delete!(st.active, x)
    end
    if haskey(st.memo, x)
        out = st.memo[x]
        out === x && return x
        return _fill_dict!(out, entries)
    end
    V_in = valtype(x)
    if !changed
        if isempty(x) && !(Real <: V_in) && _static_dual_type(x) !== Nothing
            st.changes += 1
        else
            st.memo[x] = x
            return x
        end
    end
    V_out = _strip_type(g, V_in)
    if !(Real <: V_in) && !all(e -> e[2] isa V_out, entries)
        V_out = isempty(entries) ? V_out :
            mapreduce(e -> typeof(e[2]), promote_type, entries)
    end
    out = empty(x, keytype(x), V_out)
    st.memo[x] = out
    return _fill_dict!(out, entries)
end

function _map_duals(g::G, x::SciMLBase.DespecializedParameters, state = nothing) where {G}
    return SciMLBase.DespecializedParameters(_map_duals(g, SciMLBase.unwrap_parameters(x), state))
end

const FD_PORTIONS = (
    SciMLStructures.Tunable(), SciMLStructures.Initials(), SciMLStructures.Discrete(),
    SciMLStructures.Constants(), SciMLStructures.Caches(), SciMLStructures.Input(),
)

function _map_duals(g::G, x, state = nothing) where {G}
    SciMLStructures.isscimlstructure(x) && _has_duals(x) || return x
    # Keep `isbits` `SciMLStructures` (e.g. scalar/SVector structs) allocation-free.
    isbitstype(typeof(x)) && return _map_portions(g, x, FD_PORTIONS, state)
    # Bypass memo lookup for a top-level call so return type inference stays concrete
    # while still sharing a `_MapState` across portions (e.g. `SP2(v, v)`).
    if state === nothing
        st = _MapState()
        return _map_portions(g, x, FD_PORTIONS, st)
    end
    if ismutable(x)
        haskey(state.memo, x) && return state.memo[x]
        out = _map_portions(g, x, FD_PORTIONS, state)
        state.memo[x] = out
        return out
    end
    addr = _imm_key(state.slot, x)
    cached = get(state.imm_memo, addr, nothing)
    if cached !== nothing
        cached_out, cached_changed = cached
        cached_changed && (state.changes += 1)
        return cached_out
    end
    c0 = state.changes
    out = _map_portions(g, x, FD_PORTIONS, state)
    state.imm_memo[addr] = (out, state.changes != c0)
    return out
end

_map_portions(::G, x, ::Tuple{}, state) where {G} = x
function _map_portions(g::G, x, portions::Tuple, state) where {G}
    return _map_portions(
        g, _map_portion(g, x, first(portions), state), Base.tail(portions), state
    )
end

# `hasportion` is optional in practice (`MTKParameters` omits it), so support for a
# portion is read off `canonicalize`.
function _map_portion(g::G, x, portion::S, state) where {G, S}
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(x)}) || return x
    buf, repack, _ = SciMLStructures.canonicalize(portion, x)
    (buf === x || !_has_duals(buf)) && return x
    mapped = _map_duals(g, buf, state)
    if hasmethod(SciMLStructures.replace, Tuple{S, typeof(x), typeof(mapped)})
        return SciMLStructures.replace(portion, x, mapped)
    end
    return repack(mapped)
end

# Remove the outermost Dual level of `x`.
function _strip_duals(x)
    d = _dual_zero(x)
    d isa Dual || return x
    return GC.@preserve x _map_duals(StripDual{typeof(d)}(), x)
end

NonlinearSolveBase.nodual_value(x) = _strip_duals(x)

# Whether `stripped` lost the outermost Dual level of `x`. Duals in an object that cannot
# be rebuilt, such as a field of a user-defined struct, survive stripping.
function _is_stripped(x, stripped)
    rest = _dual_zero(stripped)
    rest isa _UnorderableDual && return false
    return !(rest isa Dual) || rest isa typeof(ForwardDiff.value(_dual_zero(x)))
end

function _unwrap_f(prob)
    is_fw_wrapped(prob.f.f) || return prob
    return @set prob.f.f = NonlinearSolveBase.get_raw_f(prob.f.f)
end

# `prob` without its outermost Dual level, or `nothing` if that level cannot be removed.
function _primal_problem(prob::IntervalNonlinearProblem)
    endpoints = _interval_endpoints(prob.tspan)
    endpoints === nothing && return nothing
    tspan, p = _strip_duals(endpoints), _strip_duals(prob.p)
    _is_stripped(endpoints, tspan) && _is_stripped(prob.p, p) || return nothing
    return IntervalNonlinearProblem(prob.f, tspan, p; prob.kwargs...)
end

_set_p(prob, p) = @set prob.p = p
function _set_p(prob::ImmutableNonlinearProblem, p)
    return ImmutableNonlinearProblem{SciMLBase.isinplace(prob)}(
        prob.f, prob.u0, p, prob.problem_type; prob.kwargs...
    )
end

function _replace_u0_p(prob, u0, p)
    if p isa AbstractDict
        newprob = u0 === prob.u0 ? prob : remake(prob; u0)
        return _set_p(newprob, p)
    end
    return remake(prob; u0, p)
end

function _primal_problem(prob)
    d_p = _dual_zero(prob.p)
    if d_p isa Dual
        p = _strip_duals(prob.p)
        _is_stripped(prob.p, p) || return nothing
        d_u = _dual_zero(prob.u0)
        if d_u isa Dual && _same_tag(d_p, d_u)
            u0 = _strip_duals(prob.u0)
            _is_stripped(prob.u0, u0) || return nothing
        else
            u0 = prob.u0
        end
    else
        u0, p = _strip_duals(prob.u0), _strip_duals(prob.p)
        _is_stripped(prob.u0, u0) && _is_stripped(prob.p, p) || return nothing
    end
    # The wrapper signatures in `prob.f.f` may be keyed off a Dual `u0` and would miss the
    # primal calls. The inner solve wraps the raw function again.
    newprob = _unwrap_f(_replace_u0_p(prob, u0, p))
    if hasfield(typeof(newprob), :lb) && (_has_duals(newprob.lb) || _has_duals(newprob.ub))
        lb = _strip_duals(newprob.lb)
        ub = _strip_duals(newprob.ub)
        _is_stripped(newprob.lb, lb) && _is_stripped(newprob.ub, ub) || return nothing
        newprob = @set newprob.lb = lb
        newprob = @set newprob.ub = ub
    end
    return newprob
end

@inline _has_tag_duals(::Dual{T}, ::Dual{T}) where {T} = true
@inline _has_tag_duals(::Dual{T}, u0::AbstractArray{<:Dual{T}}) where {T} = true
@inline function _has_tag_duals(::Dual{T}, u0::AbstractArray) where {T}
    _static_dual_type(u0) === Nothing && return false
    return any(x -> x isa Dual{T}, u0)
end
@inline _has_tag_duals(::Dual, _) = false

_partial_for_tag(::Dual{T}, x::Dual{T}, j::Int) where {T} = ForwardDiff.partials(x, j)
_partial_for_tag(::Dual{T, V}, x, j::Int) where {T, V} = zero(V)

function _apply_u0_kernel_partials(Jᵤ, z, d::Dual{T, V, N}, u0) where {T, V, N}
    _has_tag_duals(d, u0) || return z
    U0ₚ = hcat(ntuple(j -> vec(map(x -> _partial_for_tag(d, x, j), u0)), Val(N))...)
    nU0 = norm(U0ₚ)
    iszero(nU0) && return z
    Jᵤ_U0 = Jᵤ * U0ₚ
    corr = iszero(Jᵤ_U0) ? U0ₚ :
        U0ₚ - NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jᵤ_U0)
    if norm(corr) > sqrt(eps(float(real(eltype(corr))))) * nU0
        return z - corr
    end
    return z
end

function _apply_postcondition_dual(post, prob, u, u_partials, dual, dual_p)
    skip_initial = post isa NonlinearSolveBase.PostconditionSpecifier{
        NonlinearSolveBase.PostconditionSpace.Transformed,
    } && hasproperty(prob, :lb) && (prob.lb !== nothing || prob.ub !== nothing)
    skip_initial && return nothing
    u_dual = NonlinearSolveBase.nonlinearsolve_dual_solution(u, u_partials, dual)
    if SciMLBase.isinplace(prob)
        u_out = copy(u_dual)
        post(u_out, u_dual, dual_p, nothing)
        return u_out
    else
        return post(u_dual, u_dual, dual_p, nothing)
    end
end

_dual_tag(::Dual{T}) where {T} = T
_dual_npartials(::Dual{T, V, N}) where {T, V, N} = N

# Partials of the root `sol.u` with respect to the Duals in `p`, whose primal is `values_p`.
function _root_partials(prob, sol, p, values_p, u = sol.u, postcondition = nothing)
    # ForwardDiff tags created here do not match the wrapper signatures.
    ad_prob = _unwrap_f(prob)
    fn = ad_prob isa NonlinearLeastSquaresProblem ?
        NonlinearSolveBase.nlls_generate_vjp_function(ad_prob, sol, u) : ad_prob.f
    # A fresh tag orders after any tag that `fn` nests inside; fall back to `d`'s own
    # tag if a nested `Symbol` inner tag cannot be ordered against `ForwardDiff.Tag`.
    d = _dual_zero(p)
    V = typeof(ForwardDiff.value(d))
    tag = ForwardDiff.Tag(fn, V)
    T_retag = if V <: Dual &&
            _safe_promote_dual(Dual{typeof(tag), V, _dual_npartials(d)}, V) === _UnorderableDual
        _dual_tag(d)
    else
        typeof(tag)
    end
    retag = RetagDual{T_retag, typeof(d)}()
    dual = retag(d)
    dual_p = GC.@preserve p _map_duals(retag, p)
    # Wrap nested-tag `u` in the outer tag `T_retag` so `fn(u_eval, dual_p)` never tries
    # to order mutually unorderable `Symbol` tags against each other.
    u_eval = if T_retag === _dual_tag(d) && V <: Dual && eltype(u) <: Dual &&
            !(eltype(u) <: Dual{T_retag})
        u isa Number ? Dual{T_retag}(u) : map(x -> Dual{T_retag}(x), u)
    else
        u
    end
    resid = if SciMLBase.isinplace(ad_prob)
        du = Utils.safe_similar(u, promote_type(eltype(u), typeof(dual)))
        fn(du, u_eval, dual_p)
        du
    else
        fn(u_eval, dual_p)
    end
    Jᵤ = if V <: Dual && _dual_tag(ForwardDiff.value(d)) isa Symbol
        d_in = ForwardDiff.value(d)
        S_in = _dual_tag(d_in)
        T_safe = typeof(ForwardDiff.Tag(Base.Fix2(fn, values_p), typeof(ForwardDiff.value(d_in))))
        retag_in = RetagDual{T_safe, typeof(d_in)}()
        retag_out = RetagDual{S_in, typeof(retag_in(d_in))}()
        u_safe = _map_duals(retag_in, u)
        p_safe = _map_duals(retag_in, values_p)
        J_safe = NonlinearSolveBase.nonlinearsolve_∂f_∂u(ad_prob, fn, u_safe, p_safe)
        _map_duals(retag_out, J_safe)
    else
        NonlinearSolveBase.nonlinearsolve_∂f_∂u(ad_prob, fn, u, values_p)
    end
    u0 = ad_prob isa IntervalNonlinearProblem ? nothing : ad_prob.u0
    return _implicit_partials(Jᵤ, resid, u, d, u0, dual, dual_p, ad_prob, postcondition)
end

function _implicit_partials(
        Jᵤ, resid, u::Number, d::Dual{T, V, N}, u0, dual, dual_p, prob, postcondition
    ) where {T, V, N}
    if iszero(Jᵤ)
        if postcondition !== nothing
            u0_partials = _has_tag_duals(d, u0) ?
                ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d, u0, j), Val(N))) :
                zero(ForwardDiff.partials(d))
            u_post = _apply_postcondition_dual(postcondition, prob, u, u0_partials, dual, dual_p)
            if u_post !== nothing && _has_tag_duals(dual, u_post)
                return ForwardDiff.Partials(ntuple(j -> _partial_for_tag(dual, u_post, j), Val(N)))
            end
        end
        if _has_tag_duals(d, u0)
            return ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d, u0, j), Val(N)))
        end
    end
    return ForwardDiff.Partials(ntuple(j -> -(Jᵤ \ ForwardDiff.partials(resid, j)), Val(N)))
end

function _partials_from_matrix(z, ::Val{N}) where {N}
    col(j) = ArrayInterface.can_setindex(z) ? view(z, :, j) : z[:, j]
    return map((zs...) -> -ForwardDiff.Partials(zs), ntuple(col, Val(N))...)
end

function _implicit_partials(
        Jᵤ, resid, u, d::Dual{T, V, N}, u0, dual, dual_p, prob, postcondition
    ) where {T, V, N}
    Jₚ = hcat(ntuple(j -> vec(map(r -> ForwardDiff.partials(r, j), resid)), Val(N))...)
    z0 = NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jₚ)
    z = _apply_u0_kernel_partials(Jᵤ, z0, d, u0)
    if postcondition !== nothing
        u_partials = _partials_from_matrix(z, Val(N))
        u_post = _apply_postcondition_dual(postcondition, prob, u, u_partials, dual, dual_p)
        if u_post !== nothing
            return _partials_from_matrix(
                _apply_u0_kernel_partials(Jᵤ, z0, dual, u_post), Val(N)
            )
        end
    end
    return _partials_from_matrix(z, Val(N))
end

_zero_partials(::Number, d) = zero(ForwardDiff.partials(d))
_zero_partials(u, d) = map(_ -> zero(ForwardDiff.partials(d)), vec(u))

_primal_tol(x::Dual) = _strip_all_duals(x)
_primal_tol(x) = x

# Nested Duals leave Duals in the stripped problem, which needs the full entry point again.
function _run_primal(
        primal::F, full::G, prob, args...;
        sensealg = nothing, abstol = nothing, reltol = nothing, kwargs...
    ) where {F, G}
    guess = prob isa IntervalNonlinearProblem ? prob.tspan : prob.u0
    if _has_duals(prob.p) || _has_duals(guess)
        if abstol === nothing && reltol === nothing
            return full(prob, args...; sensealg, kwargs...)
        elseif abstol !== nothing && reltol !== nothing
            return full(prob, args...; sensealg, abstol, reltol, kwargs...)
        elseif abstol !== nothing
            return full(prob, args...; sensealg, abstol, kwargs...)
        else
            return full(prob, args...; sensealg, reltol, kwargs...)
        end
    end
    if abstol === nothing && has_kwargs(prob) && haskey(prob.kwargs, :abstol) &&
            prob.kwargs[:abstol] isa Dual
        abstol = _primal_tol(prob.kwargs[:abstol])
    end
    if reltol === nothing && has_kwargs(prob) && haskey(prob.kwargs, :reltol) &&
            prob.kwargs[:reltol] isa Dual
        reltol = _primal_tol(prob.kwargs[:reltol])
    end
    abstol = _primal_tol(abstol)
    reltol = _primal_tol(reltol)
    if abstol === nothing && reltol === nothing
        return primal(prob, args...; kwargs...)
    elseif abstol !== nothing && reltol !== nothing
        return primal(prob, args...; abstol, reltol, kwargs...)
    elseif abstol !== nothing
        return primal(prob, args...; abstol, kwargs...)
    else
        return primal(prob, args...; reltol, kwargs...)
    end
end

function _alias_u0(prob, kwargs)
    alias = get(kwargs, :alias, has_kwargs(prob) ? get(prob.kwargs, :alias, nothing) : nothing)
    if alias isa SciMLBase.NonlinearAliasSpecifier
        return alias.alias_u0 === true
    elseif alias isa Bool
        return alias
    end
    alias_u0 = get(
        kwargs, :alias_u0, has_kwargs(prob) ? get(prob.kwargs, :alias_u0, false) : false
    )
    return alias_u0 === true
end

_dual_or_nothing(::Nothing, _, _) = nothing
function _dual_or_nothing(x, partials, proto)
    return NonlinearSolveBase.nonlinearsolve_dual_solution(x, partials, proto)
end

function _u0_only_partials(
        prob, sol, values_p, d::Dual{T, V, N}, u, postcondition
    ) where {T, V, N}
    ad_prob = _unwrap_f(prob)
    fn = ad_prob isa NonlinearLeastSquaresProblem ?
        NonlinearSolveBase.nlls_generate_vjp_function(ad_prob, sol, u) : ad_prob.f
    Jᵤ = NonlinearSolveBase.nonlinearsolve_∂f_∂u(ad_prob, fn, u, values_p)
    if u isa Number
        if iszero(Jᵤ)
            u0_p = ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d, ad_prob.u0, j), Val(N)))
            if postcondition !== nothing
                u_post = _apply_postcondition_dual(postcondition, ad_prob, u, u0_p, d, values_p)
                if u_post !== nothing && _has_tag_duals(d, u_post)
                    return ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d, u_post, j), Val(N)))
                end
            end
            return u0_p
        end
        return zero(ForwardDiff.partials(d))
    end
    z0 = zeros(eltype(u), length(u), N)
    z = _apply_u0_kernel_partials(Jᵤ, z0, d, ad_prob.u0)
    if postcondition !== nothing
        u_partials = _partials_from_matrix(z, Val(N))
        u_post = _apply_postcondition_dual(postcondition, ad_prob, u, u_partials, d, values_p)
        if u_post !== nothing
            return map(
                x -> ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d, x, j), Val(N))),
                vec(u_post),
            )
        end
    end
    return _partials_from_matrix(z, Val(N))
end

function _build_dual_solution(
        prob, alg, sol, p, values_p, d, u = sol.u;
        alias_u0::Bool = false, postcondition = nothing
    )
    partials = if sol.retcode == SciMLBase.ReturnCode.InitialFailure
        _zero_partials(u, d)
    elseif _has_duals(p)
        _root_partials(prob, sol, p, values_p, u, postcondition)
    elseif !(prob isa IntervalNonlinearProblem) && _has_tag_duals(d, prob.u0)
        _u0_only_partials(prob, sol, values_p, d, u, postcondition)
    else
        _zero_partials(u, d)
    end
    dual_u = _dual_or_nothing(u, partials, d)
    if alias_u0 && !(prob isa IntervalNonlinearProblem) &&
            prob.u0 isa AbstractArray && ArrayInterface.can_setindex(prob.u0) &&
            eltype(prob.u0) === eltype(dual_u) && axes(prob.u0) == axes(dual_u)
        copyto!(prob.u0, dual_u)
        dual_u = prob.u0
    end
    # Bracketing endpoints approximate the root, so they share its partials.
    return SciMLBase.build_solution(
        prob, alg, dual_u, sol.resid; sol.retcode, sol.stats, sol.original, sol.trace,
        left = _dual_or_nothing(sol.left, partials, d),
        right = _dual_or_nothing(sol.right, partials, d)
    )
end

function NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(
        prob::Union{
            IntervalNonlinearProblem, NonlinearProblem,
            ImmutableNonlinearProblem, NonlinearLeastSquaresProblem,
        },
        alg, args...; kwargs...
    )
    newprob = _primal_problem(prob)
    if newprob === nothing
        ForwardDiff.can_dual(eltype(prob.u0)) || throw(
            ArgumentError(lazy"Cannot create a dual over scalar type $(eltype(prob.u0))")
        )
        throw(
            ArgumentError(
                lazy"cannot strip ForwardDiff Duals from problem with u0::$(typeof(prob.u0)) and p::$(typeof(prob.p))"
            )
        )
    end
    sol = _run_primal(solve, solve, newprob, alg, args...; kwargs...)
    d = _dual_zero(prob.p)
    d isa Dual || (d = _dual_zero(prob isa IntervalNonlinearProblem ? prob.tspan : prob.u0))
    partials = _has_duals(prob.p) ? _root_partials(prob, sol, prob.p, newprob.p) :
        _zero_partials(sol.u, d)
    return sol, partials
end

function NonlinearSolveBase.nonlinearsolve_∂f_∂p(prob, f::F, u, p) where {F}
    if SciMLBase.isinplace(prob)
        f2 = @closure p -> begin
            du = Utils.safe_similar(u, promote_type(eltype(u), eltype(p)))
            f(du, u, p)
            return du
        end
    else
        f2 = Base.Fix1(f, u)
    end
    if p isa Number
        return Utils.safe_reshape(ForwardDiff.derivative(f2, p), :, 1)
    elseif u isa Number
        return Utils.safe_reshape(ForwardDiff.gradient(f2, p), 1, :)
    else
        return ForwardDiff.jacobian(f2, p)
    end
end

function NonlinearSolveBase.nonlinearsolve_∂f_∂u(prob, f::F, u, p) where {F}
    if SciMLBase.isinplace(prob)
        jac_f = @closure((du, u) -> f(du, u, p))
        du_cache = Utils.safe_similar(u)
        return ForwardDiff.jacobian(jac_f, du_cache, u)
    end
    g = Base.Fix2(f, p)
    u isa Number && return ForwardDiff.derivative(g, u)
    if u isa Array && eltype(u) <: AbstractFloat
        YT = Core.Compiler.return_type(g, Tuple{typeof(u)})
        if YT <: Array && isconcretetype(YT) && eltype(YT) === eltype(u)
            return ForwardDiff.jacobian(g, u)::Matrix{eltype(u)}
        end
    end
    return ForwardDiff.jacobian(g, u)
end

function NonlinearSolveBase.nonlinearsolve_dual_solution(
        u::Number, partials,
        ::Union{<:AbstractArray{<:Dual{T}}, Dual{T}}
    ) where {T}
    return Dual{T}(u, partials)
end

function NonlinearSolveBase.nonlinearsolve_dual_solution(
        u::AbstractArray, partials,
        ::Union{<:AbstractArray{<:Dual{T}}, Dual{T}}
    ) where {T}
    return map(Dual{T}, u, Utils.restructure(u, partials))
end

for algType in GENERAL_SOLVER_TYPES
    @eval function SciMLBase.__solve(
            prob::DualAbstractNonlinearProblem, alg::$(algType), args...; kwargs...
        )
        sol,
            partials = NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(
            prob, alg, args...; kwargs...
        )
        dual_soln = NonlinearSolveBase.nonlinearsolve_dual_solution(sol.u, partials, prob.p)
        return SciMLBase.build_solution(
            prob, alg, dual_soln, sol.resid; sol.retcode, sol.stats, sol.original, sol.trace
        )
    end
end

function _lift_to_dual_p(template::T, p) where {T}
    p isa T && return p
    if template isa Dual && p isa Real
        return convert(T, p)
    elseif template isa Base.ImmutableDict && p isa Base.ImmutableDict
        K = keytype(template)
        V = valtype(template)
        entries = [
            (k, haskey(template, k) ? _lift_to_dual_p(template[k], v) : convert(V, v))
                for (k, v) in p
        ]
        return _build_immutable_dict(K, V, entries)
    elseif template isa NamedTuple && p isa NamedTuple && keys(template) === keys(p)
        return NamedTuple{keys(template)}(map(_lift_to_dual_p, values(template), values(p)))
    elseif template isa Tuple && p isa Tuple && length(template) == length(p)
        return map(_lift_to_dual_p, template, p)
    elseif template isa AbstractArray
        return convert(T, p)
    elseif SciMLStructures.isscimlstructure(template) && SciMLStructures.isscimlstructure(p)
        return _lift_portions(template, p, FD_PORTIONS)
    end
    return convert(T, p)
end

_lift_portions(template, p, ::Tuple{}) = p
function _lift_portions(template, p, portions::Tuple)
    return _lift_portions(
        template, _lift_portion(template, p, first(portions)), Base.tail(portions)
    )
end

function _lift_portion(template, p, portion::S) where {S}
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(template)}) || return p
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(p)}) || return p
    tbuf = SciMLStructures.canonicalize(portion, template)[1]
    pbuf, repack, _ = SciMLStructures.canonicalize(portion, p)
    (tbuf === template && pbuf === p) && return p
    typeof(pbuf) === typeof(tbuf) && return p
    _has_duals(tbuf) || return p
    lifted = _lift_to_dual_p(tbuf, pbuf)
    if hasmethod(SciMLStructures.replace, Tuple{S, typeof(p), typeof(lifted)})
        return SciMLStructures.replace(portion, p, lifted)
    end
    return repack(lifted)
end

function _reinit_inner!(inner, u0, p, abstol, reltol, kwargs)
    if abstol === nothing && reltol === nothing
        return SciMLBase.reinit!(inner, u0; p, kwargs...)
    elseif abstol !== nothing && reltol !== nothing
        return SciMLBase.reinit!(inner, u0; p, abstol, reltol, kwargs...)
    elseif abstol !== nothing
        return SciMLBase.reinit!(inner, u0; p, abstol, kwargs...)
    else
        return SciMLBase.reinit!(inner, u0; p, reltol, kwargs...)
    end
end

function InternalAPI.reinit!(
        cache::NonlinearSolveForwardDiffCache, args...;
        p = cache.p, u0 = nothing, u = nothing, abstol = nothing, reltol = nothing, kwargs...
    )
    raw_values_p = _strip_duals(p)
    _is_stripped(p, raw_values_p) || throw(
        ArgumentError(lazy"cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
    )
    # A Dual-free `p` lifts to the Dual container type with zero partials before stripping
    # so nested AD caches preserve the inner-Dual type of `cache.values_p`.
    dual_p = _lift_to_dual_p(cache.p, p)
    values_p = dual_p === p ? raw_values_p : _strip_duals(dual_p)
    u0_state = u0 === nothing ? NonlinearSolveBase.get_u(cache.cache) : u0
    if cache.native isa Val{true}
        state = convert(typeof(NonlinearSolveBase.get_u(cache.cache)), u0_state)
        _reinit_inner!(cache.cache, state, dual_p, abstol, reltol, kwargs)
    else
        inner_abstol = _has_duals(values_p) ? abstol : _primal_tol(abstol)
        inner_reltol = _has_duals(values_p) ? reltol : _primal_tol(reltol)
        _reinit_inner!(
            cache.cache, _strip_duals(u0_state), values_p, inner_abstol, inner_reltol, kwargs
        )
    end
    cache.p = dual_p
    cache.values_p = values_p
    if !(cache.prob isa IntervalNonlinearProblem)
        prob_p = typeof(cache.prob.p) === typeof(dual_p) ? dual_p :
            (typeof(cache.prob.p) === typeof(values_p) ? values_p : cache.prob.p)
        prob_u0 = if u0 === nothing
            cache.prob.u0
        elseif _has_duals(cache.prob.u0) ||
                (cache.prob.u0 isa AbstractArray && eltype(cache.prob.u0) <: Dual) ||
                cache.prob.u0 isa Dual
            convert(typeof(cache.prob.u0), u0)
        else
            convert(typeof(cache.prob.u0), _strip_duals(u0))
        end
        cache.prob = _replace_u0_p(cache.prob, prob_u0, prob_p)
    end
    return cache
end

for algType in GENERAL_SOLVER_TYPES
    @eval function SciMLBase.__init(
            prob::DualAbstractNonlinearProblem, alg::$(algType), args...; kwargs...
        )
        newprob = _primal_problem(prob)
        cache = init(newprob, alg, args...; kwargs...)
        return NonlinearSolveForwardDiffCache(
            cache, newprob, alg, prob.p, newprob.p, ForwardDiff.partials(prob.p)
        )
    end
end

function CommonSolve.solve!(cache::NonlinearSolveForwardDiffCache)
    sol = solve!(cache.cache)
    u = cache.native isa Val{true} ? _strip_duals(sol.u) : sol.u
    return _build_dual_solution(
        cache.prob, cache.alg, sol, cache.p, cache.values_p, cache.dual, u;
        alias_u0 = cache.alias_u0, postcondition = cache.postcondition
    )
end

# Interception hooks called with the problem as the user passed it, along with any `u0`/`p`
# overrides. They return `nothing` for problems without Duals, and for Duals in objects
# that cannot be rebuilt. `primal` solves or initializes the problem once it is Dual-free.
const InterceptedProblem = Union{
    NonlinearProblem, ImmutableNonlinearProblem, NonlinearLeastSquaresProblem,
}

# The problem with its conditioned residual (for sensitivities) and its primal counterpart,
# or `nothing` if the Duals of `d` cannot be separated. `initialization_data` can compute
# `u0` and `p` from the Dual `p`, so it runs first and is then dropped. The solver conditions
# the primal problem itself.
struct _FallbackInitialized{P}
    prob::P
end

function _refresh_dual(d, ad_prob)
    d_post = _dual_zero(ad_prob.p)
    d_post isa Dual && return d_post
    d_u0 = _dual_zero(ad_prob.u0)
    return d_u0 isa Dual ? d_u0 : d
end

function _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    u0 !== nothing && d isa Dual || return nothing
    ForwardDiff.can_dual(eltype(u0)) || return nothing
    u0 === prob.u0 && p === prob.p || (prob = _replace_u0_p(prob, u0, p))
    _has_duals(_unwrap_f(prob).f.f) && return nothing
    precond = get(
        kwargs, :precondition,
        has_kwargs(prob) ? get(prob.kwargs, :precondition, nothing) : nothing
    )
    precond !== nothing && _has_duals(precond) && return nothing
    post = NonlinearSolveBase.get_postcondition(prob, kwargs)
    post !== nothing && _has_duals(post) && return nothing
    did_init = false
    if SciMLBase.has_initialization_data(prob.f)
        abstol = get(kwargs, :abstol, nothing)
        reltol = get(kwargs, :reltol, nothing)
        prob, success = NonlinearSolveBase.run_initialization!(
            prob, initializealg, prob; abstol, reltol
        )
        prob = _without_initialization(prob)
        did_init = true
        success || return prob, nothing
    end
    ad_prob = NonlinearSolveBase.transform_conditioned_problem(prob, kwargs)
    if _has_duals(_unwrap_f(ad_prob).f.f)
        return did_init ? _FallbackInitialized(prob) : nothing
    end
    newprob = _primal_problem(prob)
    if newprob === nothing || !ForwardDiff.can_dual(eltype(newprob.u0))
        return did_init ? _FallbackInitialized(prob) : nothing
    end
    return ad_prob, newprob
end

# `remake` would restore the data from the original problem.
_without_initialization(prob) = @set prob.f.initialization_data = nothing
function _without_initialization(prob::ImmutableNonlinearProblem)
    f = prob.f
    return ImmutableNonlinearProblem{SciMLBase.isinplace(prob)}(
        (@set f.initialization_data = nothing), prob.u0, prob.p, prob.problem_type;
        prob.kwargs...
    )
end

function InternalAPI.forwarddiff_solve(
        prob::InterceptedProblem, args...; primal::F = solve, u0 = prob.u0, p = prob.p,
        initializealg = get(prob.kwargs, :initializealg, NonlinearSolveBase.NonlinearSolveDefaultInit()),
        kwargs...
    ) where {F}
    d = _dual_zero(p)
    probs = _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    probs === nothing && return nothing
    probs isa _FallbackInitialized &&
        return primal(probs.prob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    ad_prob, newprob = probs
    d = _refresh_dual(d, ad_prob)
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    if newprob === nothing
        failed_primal = _primal_problem(ad_prob)
        eval_prob = failed_primal === nothing ? ad_prob : failed_primal
        resid = if SciMLBase.isinplace(eval_prob)
            proto = eval_prob.f.resid_prototype === nothing ? eval_prob.u0 :
                eval_prob.f.resid_prototype
            fu = Utils.safe_similar(proto, promote_type(eltype(proto), eltype(eval_prob.u0)))
            eval_prob.f(fu, eval_prob.u0, eval_prob.p)
            fu
        else
            eval_prob.f(eval_prob.u0, eval_prob.p)
        end
        u_out = failed_primal === nothing || _has_duals(ad_prob.u0) ? ad_prob.u0 :
            _dual_or_nothing(ad_prob.u0, _zero_partials(ad_prob.u0, d), d)
        return SciMLBase.build_solution(
            ad_prob, alg_in, u_out, resid;
            retcode = SciMLBase.ReturnCode.InitialFailure
        )
    end
    sol = _run_primal(primal, solve, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    alg = alg_in === nothing ? sol.alg : alg_in
    return _build_dual_solution(
        ad_prob, alg, sol, ad_prob.p, newprob.p, d;
        alias_u0 = _alias_u0(prob, kwargs),
        postcondition = NonlinearSolveBase.get_postcondition(prob, kwargs)
    )
end

_strip_all_duals(x::Dual) = _strip_all_duals(ForwardDiff.value(x))
_strip_all_duals(x) = x

_strip_tag(::Dual{T}, x::Dual{T}) where {T} = ForwardDiff.value(x)
_strip_tag(::Dual{T}, x) where {T} = x

_same_tag(::Dual{T}, ::Dual{T}) where {T} = true
_same_tag(_, _) = false

@inline _interval_endpoints(tspan::Tuple{Any, Any}) = tspan

function _interval_endpoints(tspan)
    it = iterate(tspan)
    it === nothing && return nothing
    t1, st = it
    it = iterate(tspan, st)
    it === nothing && return nothing
    t2, st = it
    iterate(tspan, st) === nothing || return nothing
    return t1, t2
end

function _refine_interval_slope(slope_at::F, h0::U, tol::U) where {F, U <: AbstractFloat}
    h = h0
    prev = nothing
    best_slope = nothing
    best_rel = U(Inf)
    for _ in 1:24
        slope = slope_at(h)
        slope === nothing && break
        if isfinite(slope)
            if prev !== nothing
                scale = max(abs(slope), abs(prev))
                rel = iszero(scale) ? zero(U) :
                    U(_strip_all_duals(abs(slope - prev) / scale))
                if rel ≤ tol
                    return slope, rel, true
                end
                if rel < best_rel
                    best_rel = rel
                    best_slope = slope
                elseif best_rel < U(0.1) && rel > 2 * best_rel
                    return best_slope, best_rel, false
                end
            else
                best_slope = slope
            end
            prev = slope
        end
        h_next = h / 2
        h_next ≤ zero(U) && break
        h = h_next
    end
    return best_slope, best_rel, false
end

# Finite-difference ∂f/∂t at a root, using only samples inside `[t_lo, t_hi]` when the root
# lies within the bracket. The first step follows the local root scale, then shrinks until
# consecutive slopes agree or relative disagreement starts growing from cancellation. Time
# arguments stay free of the active AD tag so interpolants keep their floating-point buffers
# while nested outer Dual tags still propagate through `u`.
function _interval_time_derivative(f_orig, p, u, f_at_root, t_lo, t_hi)
    u_val = float(_strip_all_duals(u))
    U = typeof(u_val)
    uu = float(u)
    lo_val = U(_strip_all_duals(t_lo))
    hi_val = U(_strip_all_duals(t_hi))
    scale = max(abs(u_val), one(U))
    tol = sqrt(eps(U))
    eval_f(t) = _strip_tag(f_at_root, f_orig(t, p))

    # Unbracketed solvers (e.g. `Muller`) can converge outside `[lo_val, hi_val]`.
    if u_val < lo_val || u_val > hi_val
        h0 = cbrt(eps(U)) * scale
        slope, _, _ = _refine_interval_slope(h0, tol) do h
            (u_val - h == u_val || u_val + h == u_val) && return nothing
            t_m = uu - h
            t_p = uu + h
            return (eval_f(t_p) - eval_f(t_m)) / (t_p - t_m)
        end
        return slope === nothing ? zero(U) : slope
    end

    room_lo = u_val - lo_val
    room_hi = hi_val - u_val
    c_slope = nothing
    c_rel = U(Inf)
    if room_lo > zero(U) && room_hi > zero(U)
        h0 = min(cbrt(eps(U)) * scale, room_lo, room_hi)
        c_slope, c_rel, converged = _refine_interval_slope(h0, tol) do h
            (
                u_val - h == u_val || u_val + h == u_val ||
                    u_val - h < lo_val || u_val + h > hi_val
            ) && return nothing
            t_m = uu - h
            t_p = uu + h
            return (eval_f(t_p) - eval_f(t_m)) / (t_p - t_m)
        end
        if converged && c_slope !== nothing && !iszero(c_slope) && isfinite(c_slope)
            return c_slope
        end
    end

    inward_room = max(room_lo, room_hi)
    f0 = _strip_tag(f_at_root, f_at_root)
    best = (c_slope !== nothing && !iszero(c_slope) && isfinite(c_slope)) ? c_slope : nothing
    if inward_room > zero(U)
        direction = room_hi ≥ room_lo ? one(U) : -one(U)
        h0 = min(sqrt(eps(U)) * scale, inward_room)
        o_slope, o_rel, converged = _refine_interval_slope(h0, tol) do h
            t_val = u_val + direction * h
            (t_val == u_val || t_val < lo_val || t_val > hi_val) && return nothing
            t_step = uu + direction * h
            return (eval_f(t_step) - f0) / (t_step - uu)
        end
        if o_slope !== nothing && !iszero(o_slope) && isfinite(o_slope)
            (converged || best === nothing || o_rel < c_rel) && return o_slope
        end
    end
    best !== nothing && return best

    # Zero-width degenerate bracket (`t_lo == t_hi`) or adjacent-float bracket where all
    # in-bracket samples rounded to zero: fall back to a one-sided backward secant step.
    delta = sqrt(eps(U)) * scale
    t_other = uu - delta
    f_other = try
        eval_f(t_other)
    catch e
        e isa DomainError || rethrow()
        t_other = uu + delta
        eval_f(t_other)
    end
    return (f_other - f0) / (t_other - uu)
end

function _interval_secant_solve(
        primal::F, prob::IntervalNonlinearProblem, d::Dual{T}, t1, t2, input_d, args...;
        kwargs...
    ) where {F, T}
    f_orig = prob.f
    # `p` may hold Duals, so it is captured instead of passed as a parameter.
    f_stripped = _StrippedIntervalF{T}(f_orig, prob.p)
    jac_stripped = SciMLBase.has_jac(f_orig) ?
        _StrippedIntervalF{T}(f_orig.jac, prob.p) : nothing
    st1, st2 = _strip_tag(d, t1), _strip_tag(d, t2)
    t_lo, t_hi = minmax(st1, st2)
    newprob = IntervalNonlinearProblem{false}(
        IntervalNonlinearFunction{false}(f_stripped; jac = jac_stripped), (st1, st2);
        prob.kwargs...
    )
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    # NewtonBracket carries both `autodiff` and `alg`: without `jac` and with default
    # `autodiff === nothing`, use `AutoFiniteDiff()` so Newton steps stay active without
    # sending a foreign Dual tag into a closure that captures Duals or requires real `t`.
    is_newton_bracket = alg_in !== nothing && hasfield(typeof(alg_in), :autodiff) &&
        hasfield(typeof(alg_in), :alg)
    d_val = ForwardDiff.value(d)
    sol = if d_val isa Dual
        _interval_secant_solve(
            primal, newprob, d_val, st1, st2, false, args...; kwargs...
        )
    elseif is_newton_bracket && jac_stripped === nothing && alg_in.autodiff === nothing
        alg_fd = @set alg_in.autodiff = ADTypes.AutoFiniteDiff()
        rest_args = length(args) > 1 ? Base.tail(args) : ()
        sol_kwargs = haskey(kwargs, :alg) ?
            (; (k => v for (k, v) in pairs(kwargs) if k !== :alg)...) : kwargs
        _run_primal(primal, solve, newprob, alg_fd, rest_args...; sol_kwargs...)
    else
        _run_primal(primal, solve, newprob, args...; kwargs...)
    end
    u = sol.u
    f_at_root = f_orig(u, prob.p)
    alg = alg_in === nothing ? sol.alg : alg_in
    if _same_tag(d, f_at_root)
        dfdt = (is_newton_bracket && jac_stripped !== nothing) ?
            _strip_tag(f_at_root, f_orig.jac(u, prob.p)) :
            _interval_time_derivative(f_orig, prob.p, u, f_at_root, t_lo, t_hi)
        partials = (!iszero(dfdt) && isfinite(dfdt)) ?
            -ForwardDiff.partials(f_at_root) / dfdt : zero(ForwardDiff.partials(f_at_root))
        return SciMLBase.build_solution(
            prob, alg, _dual_or_nothing(u, partials, f_at_root), sol.resid;
            sol.retcode, sol.stats, sol.original, sol.trace,
            left = _dual_or_nothing(sol.left, partials, f_at_root),
            right = _dual_or_nothing(sol.right, partials, f_at_root)
        )
    elseif input_d isa Dual && _same_tag(d, input_d)
        partials = zero(ForwardDiff.partials(d))
        return SciMLBase.build_solution(
            prob, alg, _dual_or_nothing(u, partials, d), sol.resid;
            sol.retcode, sol.stats, sol.original, sol.trace,
            left = _dual_or_nothing(sol.left, partials, d),
            right = _dual_or_nothing(sol.right, partials, d)
        )
    end
    return SciMLBase.build_solution(
        prob, alg, u, sol.resid; sol.retcode, sol.stats, sol.original, sol.trace,
        left = sol.left, right = sol.right
    )
end

function InternalAPI.forwarddiff_solve(
        prob::IntervalNonlinearProblem, args...; primal::F = solve, kwargs...
    ) where {F}
    endpoints = _interval_endpoints(prob.tspan)
    endpoints === nothing && return nothing
    t1, t2 = endpoints
    d_p = _dual_zero(prob.p)
    d_t = _combine_dual(_dual_zero(t1), _dual_zero(t2))
    d_f = _dual_zero(_unwrap_f(prob).f.f)
    input_d = _combine_dual(d_p, d_t)
    d = _combine_dual(input_d, d_f)
    if d isa _UnorderableDual && d_t isa Dual && !(d_p isa Dual)
        return _interval_secant_solve(primal, prob, d_t, t1, t2, d_t, args...; kwargs...)
    end
    d isa Dual || return nothing
    if d_f isa Dual || !(d_p isa Dual) || !_same_tag(d, d_p) ||
            (d_t isa Dual && !_same_tag(d, d_t))
        return _interval_secant_solve(primal, prob, d, t1, t2, input_d, args...; kwargs...)
    end
    newprob = _primal_problem(prob)
    newprob === nothing &&
        return _interval_secant_solve(primal, prob, d, t1, t2, input_d, args...; kwargs...)
    sol = _run_primal(primal, solve, newprob, args...; kwargs...)
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    alg = alg_in === nothing ? sol.alg : alg_in
    return _build_dual_solution(prob, alg, sol, prob.p, newprob.p, d)
end

_native_parameter_tag(::Dual) = false
_native_parameter_tag(::Dual{ForwardDiff.Tag{F, V}, V}) where {F, V <: AbstractFloat} = F isa Type

_supports_native_dual_stepping(::Nothing) = false
_supports_native_dual_stepping(::NonlinearSolvePolyAlgorithm) = false
_supports_native_dual_stepping(alg) = !hasfield(typeof(alg), :update_rule)

# `init` requires a `u0`, so `IntervalNonlinearProblem` only supports `solve`. Duals only in
# `u0` keep the native cache, whose iterates `step!` exposes. Non-quasi-Newton solvers with
# ordered tuple or `NamedTuple` parameter tags also retain native Dual stepping.
function InternalAPI.forwarddiff_init(
        prob::InterceptedProblem, args...; primal::F = init, u0 = prob.u0, p = prob.p,
        initializealg = get(prob.kwargs, :initializealg, NonlinearSolveBase.NonlinearSolveDefaultInit()),
        kwargs...
    ) where {F}
    d = _dual_zero(p)
    probs = _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    probs === nothing && return nothing
    probs isa _FallbackInitialized &&
        return primal(probs.prob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    ad_prob, newprob = probs
    d = _refresh_dual(d, ad_prob)
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    alias_u0 = _alias_u0(prob, kwargs)
    postcondition = NonlinearSolveBase.get_postcondition(prob, kwargs)
    if newprob === nothing
        failed_primal = _primal_problem(ad_prob)
        failed_primal === nothing && return nothing
        cache = _run_primal(
            primal, init, failed_primal, args...;
            initializealg = SciMLBase.NoInit(), kwargs...
        )
        isdefined(cache, :retcode) && (cache.retcode = SciMLBase.ReturnCode.InitialFailure)
        alg = alg_in === nothing ? cache.alg : alg_in
        return NonlinearSolveForwardDiffCache(
            cache, ad_prob, alg, ad_prob.p, failed_primal.p, nothing, d,
            Val(false), alias_u0, postcondition
        )
    end
    unbounded = !hasproperty(ad_prob, :lb) || (ad_prob.lb === nothing && ad_prob.ub === nothing)
    native = primal !== init && prob isa NonlinearProblem &&
        unbounded && ad_prob.p isa Union{NamedTuple, Tuple} &&
        _native_parameter_tag(d) &&
        typeof(ForwardDiff.value(d)) === eltype(newprob.u0) &&
        _supports_native_dual_stepping(alg_in)
    if native
        cache = primal(ad_prob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
        if cache isa NonlinearSolveBase.NonlinearSolveNoInitCache
            primal_cache = _run_primal(
                primal, init, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...
            )
            alg = alg_in === nothing ? primal_cache.alg : alg_in
            return NonlinearSolveForwardDiffCache(
                primal_cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
                Val(false), alias_u0, postcondition
            )
        end
        alg = alg_in === nothing ? cache.alg : alg_in
        return NonlinearSolveForwardDiffCache(
            cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
            Val(true), alias_u0, postcondition
        )
    end
    cache = _run_primal(
        primal, init, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...
    )
    alg = alg_in === nothing ? cache.alg : alg_in
    return NonlinearSolveForwardDiffCache(
        cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
        Val(false), alias_u0, postcondition
    )
end

@inline NonlinearSolveBase.pickchunksize(x) = pickchunksize(length(x))
@inline NonlinearSolveBase.pickchunksize(x::Int) = ForwardDiff.pickchunksize(x)

# Precompile common Dual number operations to reduce first-solve latency.
# Nonlinear solvers compute Jacobians via ForwardDiff, triggering compilation of
# Dual arithmetic, broadcast, and SubArray patterns at runtime. Exercising these
# patterns here moves that overhead to precompile time.
# NonlinearSolveTag and dualT are already defined at the top of this extension.

import PrecompileTools
PrecompileTools.@compile_workload begin
    # Scalar operations on Dual numbers (arithmetic, math functions, comparisons)
    d1 = dualT(1.0, ForwardDiff.Partials((0.5,)))
    d2 = dualT(2.0, ForwardDiff.Partials((1.0,)))
    s = 3.14

    # Arithmetic: Dual-Dual and Dual-scalar
    d1 + d2
    d1 - d2
    d1 * d2
    d1 / d2
    d1 + s
    s + d1
    d1 - s
    s - d1
    d1 * s
    s * d1
    d1 / s
    s / d1
    -d1
    abs(d1)

    # Powers and roots
    d1^2
    d1^3
    d2^0.5
    sqrt(d2)
    cbrt(d2)

    # Transcendental functions
    exp(d1)
    log(d2)
    sin(d1)
    cos(d1)
    tan(d1)
    asin(dualT(0.5, ForwardDiff.Partials((1.0,))))
    acos(dualT(0.5, ForwardDiff.Partials((1.0,))))
    atan(d1)
    atan(d1, d2)
    sinh(d1)
    cosh(d1)
    tanh(d1)

    # Comparisons and predicates
    d1 < d2
    d1 > d2
    d1 <= d2
    d1 >= d2
    d1 == d2
    isnan(d1)
    isinf(d1)
    isfinite(d1)

    # min/max (used in convergence checks, damping)
    min(d1, d2)
    max(d1, d2)
    min(d1, s)
    max(d1, s)

    # Conversion and promotion
    zero(dualT)
    one(dualT)
    float(d1)
    ForwardDiff.value(d1)
    ForwardDiff.partials(d1)

    # Array operations on Vector{dualT}
    v1 = [d1, d2, dualT(0.0, ForwardDiff.Partials((0.0,)))]
    v2 = [d2, d1, dualT(1.0, ForwardDiff.Partials((0.1,)))]

    # Basic array ops
    v1 + v2
    v1 - v2
    v1 .* v2
    v1 ./ v2
    s .* v1
    v1 .+ s
    v1 .- s
    v1 .^ 2
    v1 .^ 0.5

    # In-place array operations
    out = similar(v1)
    out .= v1 .+ v2
    out .= v1 .- v2
    out .= v1 .* v2
    out .= s .* v1
    out .= v1 .* s .+ v2
    out .= v1 .* s .- v2 .* s

    # Reductions (used in norm calculations, convergence checks)
    sum(v1)
    sum(abs2, v1)
    maximum(abs, v1)

    # LinearAlgebra operations
    dot(v1, v2)
    norm(v1)
    norm(v1, Inf)
    norm(v1, 1)

    # copy / fill
    copy(v1)
    fill!(out, zero(dualT))

    # SubArray broadcast operations for Float64 and Dual types.
    # Nonlinear functions that use @view with broadcast (e.g. residual computations
    # on subsets of state) trigger compilation of deeply-nested Broadcasted types
    # for SubArray at runtime. Exercising common patterns here moves that
    # compilation from first-solve to precompile time.
    for T in (Float64, dualT)
        x = zeros(T, 6)
        dx = zeros(T, 6)
        sv1 = @view x[1:2]
        sv2 = @view x[3:4]
        sv3 = @view x[5:6]
        dsv1 = @view dx[1:2]
        dsv2 = @view dx[3:4]
        dsv3 = @view dx[5:6]
        k = 0.04

        # Common broadcast patterns from nonlinear residual functions
        # Pattern 1a: dst .= -k .* src1 .+ k .* src2 .* src3
        dsv1 .= .-k .* sv1 .+ k .* sv2 .* sv3
        # Pattern 1b: dst .= k .* src1 .+ k .* src2 .* src3
        dsv1 .= k .* sv1 .+ k .* sv2 .* sv3
        # Pattern 2: dst .= k .* src1 .- k .* src2 .^ 2 .- k .* src2 .* src3
        dsv2 .= k .* sv1 .- k .* sv2 .^ 2 .- k .* sv2 .* sv3
        # Pattern 3: dst .= k .* src .^ 2
        dsv3 .= k .* sv2 .^ 2

        # Additional SubArray patterns
        # Simple assignment and scaling
        dsv1 .= sv1
        dsv1 .= k .* sv1
        dsv1 .= sv1 .+ sv2
        dsv1 .= sv1 .- sv2
        dsv1 .= sv1 .* sv2
        # Negation patterns
        dsv1 .= .-sv1
        dsv1 .= .-sv1 .+ sv2
    end
end

end
