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

struct _StrippedIntervalF{T, N, F, P}
    f::F
    p::P
end
_StrippedIntervalF{T, N}(f::F, p::P) where {T, N, F, P} =
    _StrippedIntervalF{T, N, F, P}(f, p)

@inline _make_partials(::Type{V}, ::Tuple{}) where {V} = ForwardDiff.Partials{0, V}(())
@inline _make_partials(::Type, t::NTuple{N, V}) where {N, V} = ForwardDiff.Partials{N, V}(t)
@inline _convert_partial_tuple(::Type{P}, t::Tuple) where {P} =
    map(Base.Fix1(_convert_dual_leaf, P), t)
@inline _convert_raw_tuple(::Type{V}, t::Tuple) where {V} = map(Base.Fix1(convert, V), t)
function _make_partials(::Type{V}, t::Tuple) where {V}
    P = foldl(
        (acc, x) -> begin
            if acc === Number || acc === Any
                return acc
            elseif acc === Real
                return x isa Real ? Real : Number
            end
            R = _safe_promote_type_or_unord(acc, typeof(x))
            if R === _UnorderableDual
                J = typejoin(acc, typeof(x))
                return (J <: Dual && !(J isa DataType)) ? Real : J
            end
            return R
        end,
        Base.tail(t); init = typeof(first(t)),
    )
    if _is_concrete_num_type(P)
        return ForwardDiff.Partials{length(t), P}(_convert_partial_tuple(P, t))
    end
    E = (P <: Dual && !(P isa DataType)) ? Real : (P <: Number ? P : Number)
    if all(x -> x isa E, t)
        return ForwardDiff.Partials{length(t), E}(t)
    end
    if all(x -> x isa Real, t)
        return ForwardDiff.Partials{length(t), Real}(t)
    end
    if all(x -> x isa Number, t)
        return ForwardDiff.Partials{length(t), Number}(t)
    end
    return ForwardDiff.Partials{length(t), V}(_convert_raw_tuple(V, t))
end

@inline function _safe_promote_val_type(::Type{A}, ::Type{B}) where {A, B}
    P = _safe_promote_type_or_unord(A, B)
    return P === _UnorderableDual ? promote_type(A, B) : P
end

struct _WidenInnerDual{V} end
@inline function (::_WidenInnerDual{V})(x::Dual) where {V <: Dual}
    V isa DataType || return x
    if typeof(x).parameters[1] === V.parameters[1]
        return typeof(x) === V ? x : _convert_dual_leaf(V, x)
    end
    if V.parameters[2] <: Dual && _has_dual_tag(typeof(x).parameters[1], V.parameters[2])
        return _WidenInnerDual{V.parameters[2]}()(x)
    end
    return x
end
@inline function (w::_WidenInnerDual{V})(x::Complex{<:Dual}) where {V <: Dual}
    r = w(real(x))
    im = w(imag(x))
    return (r === real(x) && im === imag(x)) ? x : Complex(r, im)
end
(::_WidenInnerDual)(x) = x

@inline function _widen_for_dual_wrap(u::Dual, ::ForwardDiff.Partials{N, Vp}) where {N, Vp}
    if Vp isa DataType && Vp <: Dual && typeof(u) !== Vp
        P = _safe_promote_type_or_unord(typeof(u), Vp)
        if P !== _UnorderableDual && P isa DataType && P <: Dual
            return !_is_concrete_dual_type(P) ? _convert_dual_leaf(P, u) : _WidenInnerDual{P}()(u)
        end
    end
    return u
end
@inline function _widen_for_dual_wrap(u::Real, ::ForwardDiff.Partials{N, Vp}) where {N, Vp}
    if Vp isa DataType && Vp <: Dual && !_is_concrete_dual_type(Vp)
        return _convert_dual_leaf(Vp, u)
    end
    return u
end
@inline _widen_for_dual_wrap(u, _) = u

@inline function _widen_partials_for_dual_wrap(
        u::Dual, p::ForwardDiff.Partials{N, Vp}
    ) where {N, Vp}
    if !_is_concrete_num_type(Vp) && Vp !== Real && Vp !== Number &&
            !(Vp isa DataType && Vp <: Dual)
        return ForwardDiff.Partials{N, Vp <: Real ? Real : Number}(Tuple(p))
    elseif Vp isa DataType && Vp <: Dual && typeof(u) !== Vp
        P = _safe_promote_type_or_unord(typeof(u), Vp)
        if P === _UnorderableDual || !(P isa DataType)
            return ForwardDiff.Partials{N, Real}(Tuple(p))
        elseif P <: Dual && P !== Vp
            return _make_partials(P, _convert_partial_tuple(P, Tuple(p)))
        end
    elseif isconcretetype(Vp) && Vp <: Real && !_is_concrete_num_type(typeof(u))
        return _make_partials(typeof(u), _convert_partial_tuple(typeof(u), Tuple(p)))
    end
    return p
end
@inline function _widen_partials_for_dual_wrap(
        _, p::ForwardDiff.Partials{N, Vp}
    ) where {N, Vp}
    if !_is_concrete_num_type(Vp) && Vp !== Real && Vp !== Number &&
            !(Vp isa DataType && Vp <: Dual)
        return ForwardDiff.Partials{N, Vp <: Real ? Real : Number}(Tuple(p))
    end
    return p
end
@inline _widen_partials_for_dual_wrap(_, p) = p

struct _SafeDualPair{T} end
@inline (::_SafeDualPair{T})(u::Number, p::ForwardDiff.Partials) where {T} =
    Dual{T}(_widen_for_dual_wrap(u, p), _widen_partials_for_dual_wrap(u, p))
@inline (::_SafeDualPair{T})(u, p) where {T} = Dual{T}(u, p)

_strip_tag_type(::Val{T}, x::Dual{T}) where {T} = ForwardDiff.value(x)
function _strip_tag_type(v::Val{T}, x::Dual{S}) where {T, S}
    P = _safe_promote_dual(Dual{S, Float64, 1}, Dual{T, Float64, 1})
    if P !== _UnorderableDual && P.parameters[1] === S
        v_new = _strip_tag_type(v, ForwardDiff.value(x))
        return _SafeDualPair{S}()(
            v_new,
            _make_partials(
                typeof(v_new),
                map(p -> _strip_tag_type(v, p), Tuple(ForwardDiff.partials(x))),
            ),
        )
    end
    return x
end
_strip_tag_type(::Val{T}, x) where {T} = x

function _promote_nondual_with_dual(
        ::Type{R}, ::Type{Dual{T, V, N}}
    ) where {R, T, V, N}
    R <: Real || return _UnorderableDual
    Vp = V <: Dual ? _promote_nondual_with_dual(R, V) : promote_type(R, V)
    (Vp === _UnorderableDual || !(Vp <: Real)) && return _UnorderableDual
    return Dual{T, Vp, N}
end
_promote_nondual_with_dual(::Type{R}, ::Type{D}) where {R, D <: Dual} = _UnorderableDual

function _safe_promote_dual(
        ::Type{D1}, ::Type{D2}
    ) where {T1, V1, N1, T2, V2, N2, D1 <: Dual{T1, V1, N1}, D2 <: Dual{T2, V2, N2}}
    D1 === D2 && return D1
    if T1 === T2
        if N1 == 0 || N2 == 0 || N1 == N2
            Vp = if V1 <: Dual && V2 <: Dual
                _safe_promote_dual(V1, V2)
            elseif V1 <: Dual
                _promote_nondual_with_dual(V2, V1)
            elseif V2 <: Dual
                _promote_nondual_with_dual(V1, V2)
            else
                promote_type(V1, V2)
            end
            Vp === _UnorderableDual && return _UnorderableDual
            return Dual{T1, Vp, N1 == 0 ? N2 : N1}
        end
        return _UnorderableDual
    end
    P_tag = try
        promote_type(Dual{T1, Float64, 1}, Dual{T2, Float64, 1})
    catch
        _UnorderableDual
    end
    P_tag === _UnorderableDual && return _UnorderableDual
    if P_tag <: Dual{T1}
        Vp = V1 <: Dual ? _safe_promote_dual(V1, D2) : _promote_nondual_with_dual(V1, D2)
        Vp === _UnorderableDual && return _UnorderableDual
        return Dual{T1, Vp, N1}
    elseif P_tag <: Dual{T2}
        Vp = V2 <: Dual ? _safe_promote_dual(D1, V2) : _promote_nondual_with_dual(V2, D1)
        Vp === _UnorderableDual && return _UnorderableDual
        return Dual{T2, Vp, N2}
    end
    return _UnorderableDual
end
function _safe_promote_dual(::Type{D1}, ::Type{D2}) where {D1 <: Dual, D2 <: Dual}
    D1 === D2 && return D1
    (!isconcretetype(D1) || !isconcretetype(D2)) && return _UnorderableDual
    try
        return promote_type(D1, D2)
    catch
        return _UnorderableDual
    end
end

@inline function _safe_promote_type_or_unord(::Type{A}, ::Type{B}) where {A, B}
    if (A <: Dual && !(A isa DataType)) || (B <: Dual && !(B isa DataType)) ||
            (A <: Complex && !(A isa DataType)) || (B <: Complex && !(B isa DataType))
        return _UnorderableDual
    end
    if A <: Complex || B <: Complex
        Pr = _safe_promote_type_or_unord(real(A), real(B))
        return Pr === _UnorderableDual ? _UnorderableDual : Complex{Pr}
    end
    if A <: Dual && B <: Dual
        return _safe_promote_dual(A, B)
    elseif A <: Dual
        return _promote_nondual_with_dual(B, A)
    elseif B <: Dual
        return _promote_nondual_with_dual(A, B)
    end
    return promote_type(A, B)
end

@inline _ntuple_val(z, ::Val{N}) where {N} = ntuple(_ -> z, Val(N))

@inline _nonconcrete_partials(::Type{Vt}, ::Val{N}, v) where {Vt, N} =
    ForwardDiff.Partials{N, Vt}(_ntuple_val(v, Val(N)))

@inline function _safe_zero_val(x::Dual{T, V, N}) where {T, V, N}
    _is_concrete_dual_type(Dual{T, V, N}) && return zero(x)
    zv = _safe_zero_val(ForwardDiff.value(x))
    return Dual{T, V, N}(zv, _nonconcrete_partials(V, Val(N), zv))
end
@inline function _safe_zero_val(x::Complex{D}) where {D <: Dual}
    _is_concrete_dual_type(D) && return zero(x)
    return Complex(_safe_zero_val(real(x)), _safe_zero_val(imag(x)))
end
@inline _safe_zero_val(x) = zero(x)

@inline function _zero_partials_val(x, ::Val{N}) where {N}
    return _make_partials(typeof(x), _ntuple_val(_safe_zero_val(x), Val(N)))
end

@inline _wrap_unorderable_t(::Val, ::Val, t) = t
@inline _wrap_unorderable_t(::Val{T}, ::Val, t::Dual{T}) where {T} = t
@inline function _wrap_unorderable_t(::Val{T}, ::Val{N}, t::Dual) where {T, N}
    return _safe_promote_dual(Dual{T, Float64, 1}, typeof(t)) === _UnorderableDual ?
        Dual{T}(t, _zero_partials_val(t, Val(N))) : t
end

function (s::_StrippedIntervalF{T, N})(t, _) where {T, N}
    t_eval = _wrap_unorderable_t(Val(T), Val(N), t)
    return _strip_tag_type(Val(T), s.f(t_eval, s.p))
end

# Whether values of type `T` carry ForwardDiff Duals:
#   - `Nothing` if statically Dual-free
#   - `_UnorderableDual` if statically containing mutually unorderable Dual tags
#   - a concrete `Dual` subtype if every instance carries that promoted Dual type
#   - `Any` if untyped storage or a union hides the answer
function _is_concrete_dual_type(@nospecialize(T))
    isconcretetype(T) && T <: Dual || return false
    V = T.parameters[2]
    return V <: Dual ? _is_concrete_dual_type(V) : isconcretetype(V)
end

@inline function _is_concrete_num_type(@nospecialize(T))
    isconcretetype(T) && T <: Number || return false
    T <: Dual && return _is_concrete_dual_type(T)
    T <: Complex && return _is_concrete_num_type(real(T))
    return true
end

function _dual_type(@nospecialize(T), memo = Base.IdDict{Any, Any}())
    # `Union{}`, the `eltype` of some empty arrays, is a subtype of `Dual`.
    T === Union{} && return Nothing
    T === Core.SimpleVector && return Any
    T <: Dual && return _is_concrete_dual_type(T) ? T : Any
    T <: Union{
        Type, Module, _StrippedIntervalF, ForwardDiff.AbstractConfig,
    } && return Nothing
    if T isa Union
        return _dual_type(T.a, memo) === Nothing && _dual_type(T.b, memo) === Nothing ?
            Nothing : Any
    end
    isconcretetype(T) || return Any
    haskey(memo, T) && return memo[T]
    memo[T] = Nothing
    fields = if T <: Array || (@static isdefined(Base, :GenericMemory) ? T <: GenericMemory : false)
        (eltype(T),)
    elseif T <: AbstractArray
        (eltype(T), fieldtypes(T)...)
    elseif T <: Union{Dict, Base.ImmutableDict, Base.IdDict}
        (keytype(T), valtype(T))
    elseif T <: AbstractDict
        (keytype(T), valtype(T), fieldtypes(T)...)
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
    return zero(D)
end
_combine_dual(a::Dual, _) = a
_combine_dual(_, b) = b

struct _UndefField end
struct _NoImmKey end
const _NO_IMM_KEY = _NoImmKey()
struct _PtrKey
    addr::UInt
end
struct _StructId
    id::Int
end

@inline function _obj_ptr!(slot::R, @nospecialize(v)) where {R}
    slot[] = v
    p = GC.@preserve slot unsafe_load(Ptr{UInt}(pointer_from_objref(slot)))
    slot[] = nothing
    return p
end

function _intern_struct_key!(intern::Base.IdDict{Any, Int}, flat)
    id = get(intern, flat, 0)
    if id == 0
        id = length(intern) + 1
        intern[flat] = id
    end
    return _StructId(id)
end

function _field_val_key!(
        slot::R, @nospecialize(fv), @nospecialize(F), depth::Int,
        intern::Base.IdDict{Any, Int}, budget::B, parent_sizeof::Int,
    ) where {R, B <: Ref{Int}}
    budget[] -= 1
    budget[] < 0 && return _NO_IMM_KEY
    TF = typeof(fv)
    if isbitstype(TF)
        return isbitstype(F) ? fv : (TF, fv)
    end
    if isconcretetype(F) && isstructtype(F) && !ismutabletype(F) &&
            fieldcount(F) > 0 && !(F <: Base.ImmutableDict) && sizeof(F) <= parent_sizeof
        depth < 32 || return _NO_IMM_KEY
        return _struct_field_key!(slot, fv, depth + 1, intern, budget)
    end
    return _PtrKey(_obj_ptr!(slot, fv))
end

function _struct_field_key!(
        slot::R, @nospecialize(u), depth::Int,
        intern::Base.IdDict{Any, Int}, budget::B,
    ) where {R, B <: Ref{Int}}
    budget[] -= 1
    budget[] < 0 && return _NO_IMM_KEY
    TU = typeof(u)
    psz = sizeof(TU)
    nf = fieldcount(TU)
    if nf == 1
        k1 = isdefined(u, 1) ?
            _field_val_key!(slot, getfield(u, 1), fieldtype(TU, 1), depth, intern, budget, psz) :
            _UndefField()
        k1 === _NO_IMM_KEY && return _NO_IMM_KEY
        return _intern_struct_key!(intern, (TU, k1))
    elseif nf == 2
        d1 = isdefined(u, 1)
        f1 = d1 ? getfield(u, 1) : nothing
        k1 = d1 ? _field_val_key!(slot, f1, fieldtype(TU, 1), depth, intern, budget, psz) : _UndefField()
        k1 === _NO_IMM_KEY && return _NO_IMM_KEY
        d2 = isdefined(u, 2)
        f2 = d2 ? getfield(u, 2) : nothing
        k2 = if !d2
            _UndefField()
        elseif d1 && fieldtype(TU, 1) === fieldtype(TU, 2) && f2 === f1
            k1
        else
            _field_val_key!(slot, f2, fieldtype(TU, 2), depth, intern, budget, psz)
        end
        k2 === _NO_IMM_KEY && return _NO_IMM_KEY
        return _intern_struct_key!(intern, (TU, k1, k2))
    elseif nf == 3
        d1 = isdefined(u, 1)
        f1 = d1 ? getfield(u, 1) : nothing
        k1 = d1 ? _field_val_key!(slot, f1, fieldtype(TU, 1), depth, intern, budget, psz) : _UndefField()
        k1 === _NO_IMM_KEY && return _NO_IMM_KEY
        d2 = isdefined(u, 2)
        f2 = d2 ? getfield(u, 2) : nothing
        k2 = if !d2
            _UndefField()
        elseif d1 && fieldtype(TU, 1) === fieldtype(TU, 2) && f2 === f1
            k1
        else
            _field_val_key!(slot, f2, fieldtype(TU, 2), depth, intern, budget, psz)
        end
        k2 === _NO_IMM_KEY && return _NO_IMM_KEY
        d3 = isdefined(u, 3)
        f3 = d3 ? getfield(u, 3) : nothing
        k3 = if !d3
            _UndefField()
        elseif d1 && fieldtype(TU, 1) === fieldtype(TU, 3) && f3 === f1
            k1
        elseif d2 && fieldtype(TU, 2) === fieldtype(TU, 3) && f3 === f2
            k2
        else
            _field_val_key!(slot, f3, fieldtype(TU, 3), depth, intern, budget, psz)
        end
        k3 === _NO_IMM_KEY && return _NO_IMM_KEY
        return _intern_struct_key!(intern, (TU, k1, k2, k3))
    elseif nf == 4
        d1 = isdefined(u, 1)
        f1 = d1 ? getfield(u, 1) : nothing
        k1 = d1 ? _field_val_key!(slot, f1, fieldtype(TU, 1), depth, intern, budget, psz) : _UndefField()
        k1 === _NO_IMM_KEY && return _NO_IMM_KEY
        d2 = isdefined(u, 2)
        f2 = d2 ? getfield(u, 2) : nothing
        k2 = if !d2
            _UndefField()
        elseif d1 && fieldtype(TU, 1) === fieldtype(TU, 2) && f2 === f1
            k1
        else
            _field_val_key!(slot, f2, fieldtype(TU, 2), depth, intern, budget, psz)
        end
        k2 === _NO_IMM_KEY && return _NO_IMM_KEY
        d3 = isdefined(u, 3)
        f3 = d3 ? getfield(u, 3) : nothing
        k3 = if !d3
            _UndefField()
        elseif d1 && fieldtype(TU, 1) === fieldtype(TU, 3) && f3 === f1
            k1
        elseif d2 && fieldtype(TU, 2) === fieldtype(TU, 3) && f3 === f2
            k2
        else
            _field_val_key!(slot, f3, fieldtype(TU, 3), depth, intern, budget, psz)
        end
        k3 === _NO_IMM_KEY && return _NO_IMM_KEY
        d4 = isdefined(u, 4)
        f4 = d4 ? getfield(u, 4) : nothing
        k4 = if !d4
            _UndefField()
        elseif d1 && fieldtype(TU, 1) === fieldtype(TU, 4) && f4 === f1
            k1
        elseif d2 && fieldtype(TU, 2) === fieldtype(TU, 4) && f4 === f2
            k2
        elseif d3 && fieldtype(TU, 3) === fieldtype(TU, 4) && f4 === f3
            k3
        else
            _field_val_key!(slot, f4, fieldtype(TU, 4), depth, intern, budget, psz)
        end
        k4 === _NO_IMM_KEY && return _NO_IMM_KEY
        return _intern_struct_key!(intern, (TU, k1, k2, k3, k4))
    else
        ks = Vector{Any}(undef, nf)
        for i in 1:nf
            if !isdefined(u, i)
                ks[i] = _UndefField()
            elseif i > 1 && isdefined(u, i - 1) && fieldtype(TU, i) === fieldtype(TU, i - 1) &&
                    getfield(u, i) === getfield(u, i - 1)
                ks[i] = ks[i - 1]
            else
                ki = _field_val_key!(slot, getfield(u, i), fieldtype(TU, i), depth, intern, budget, psz)
                ki === _NO_IMM_KEY && return _NO_IMM_KEY
                ks[i] = ki
            end
        end
        return _intern_struct_key!(intern, (TU, Tuple(ks)))
    end
end

@inline function _imm_key!(
        slot::R, @nospecialize(v), intern::Base.IdDict{Any, Int} = Base.IdDict{Any, Int}(),
    ) where {R}
    T = typeof(v)
    # `StaticArray` wraps a single `data::Tuple` field and reboxes the wrapper when passed
    # as `Any`; its underlying `Tuple` has the stable heap address when non-isbits.
    u = v isa StaticArray && fieldcount(T) == 1 && hasfield(T, :data) ? getfield(v, :data) : v
    TU = typeof(u)
    # An `isbits` `u` has no heap children to form a DAG and would box freshly on every call.
    isbitstype(TU) && return nothing
    if isconcretetype(TU) && isstructtype(TU) && !ismutabletype(TU) &&
            fieldcount(TU) > 0 && !(u isa Base.ImmutableDict)
        fk = _struct_field_key!(slot, u, 0, intern, Ref(1024))
        fk === _NO_IMM_KEY && return nothing
        slot[] = u
        return (T, fk)
    end
    p = _obj_ptr!(slot, u)
    slot[] = u
    return (T, _PtrKey(p))
end

@inline function _dual_zero(x)
    D = _static_dual_type(x)
    D === Nothing && return false
    D === _UnorderableDual && return _UnorderableDual()
    D !== Any && return zero(D)
    return GC.@preserve x _dual_zero_runtime(
        x, Base.IdSet{Any}(), Base.IdDict{Any, Any}(), Ref{Any}(nothing), Base.IdDict{Any, Int}()
    )
end

function _is_dense_offset_array(x)
    T = typeof(x)
    return nameof(T) === :OffsetArray && hasfield(T, :parent) &&
        _is_dense_indexable(getfield(x, :parent))
end

_is_dense_indexable(::Array) = true
_is_dense_indexable(::StaticArray) = true
_is_dense_indexable(x::SubArray) = _is_dense_indexable(parent(x))
_is_dense_indexable(x::AbstractArray) = _is_dense_offset_array(x)
_is_dense_indexable(::Any) = false

@static if isdefined(Base, :GenericMemory)
    _is_generic_memory(::GenericMemory) = true
    _is_dense_indexable(::GenericMemory) = true
end
_is_generic_memory(::Any) = false

_has_non_oneto_axes(a) = any(ax -> !(ax isa Base.OneTo), axes(a))
_is_builtin_array(x) = x isa Array || x isa StaticArray || _is_generic_memory(x)
_is_builtin_dict(x) = x isa Dict || x isa Base.ImmutableDict || x isa Base.IdDict

function _is_sparse_csc(x)
    T = typeof(x)
    return hasfield(T, :nzval) && hasfield(T, :rowval) && hasfield(T, :colptr) &&
        nameof(T) === :SparseMatrixCSC
end

function _is_sparse_vec(x)
    T = typeof(x)
    return hasfield(T, :nzval) && hasfield(T, :nzind) &&
        nameof(T) === :SparseVector
end

function _is_banded_matrix(x)
    T = typeof(x)
    return x isa AbstractMatrix && nameof(T) === :BandedMatrix &&
        hasfield(T, :data) && hasfield(T, :l) && hasfield(T, :u)
end

@inline _is_structured_array(x) =
    x isa LinearAlgebra.Diagonal ||
    x isa Union{
    LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
    LinearAlgebra.UnitUpperTriangular, LinearAlgebra.UnitLowerTriangular,
    LinearAlgebra.Symmetric, LinearAlgebra.Hermitian,
    LinearAlgebra.Adjoint, LinearAlgebra.Transpose,
    LinearAlgebra.UpperHessenberg, LinearAlgebra.Bidiagonal,
    LinearAlgebra.Tridiagonal, LinearAlgebra.SymTridiagonal,
    Base.ReshapedArray, PermutedDimsArray,
    LinRange, UnitRange, StepRangeLen, StepRange,
} ||
    x isa SubArray ||
    _is_sparse_csc(x) ||
    _is_sparse_vec(x) ||
    _is_banded_matrix(x)


const _TriSymHessWrapper = Union{
    LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
    LinearAlgebra.UnitUpperTriangular, LinearAlgebra.UnitLowerTriangular,
    LinearAlgebra.Symmetric, LinearAlgebra.Hermitian,
    LinearAlgebra.UpperHessenberg,
}

@inline function _is_active_entry(x::_TriSymHessWrapper, i::Int, j::Int)
    if x isa LinearAlgebra.UpperTriangular
        return i <= j
    elseif x isa LinearAlgebra.UnitUpperTriangular
        return i < j
    elseif x isa LinearAlgebra.LowerTriangular
        return i >= j
    elseif x isa LinearAlgebra.UnitLowerTriangular
        return i > j
    elseif x isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}
        return x.uplo == 'U' ? (i <= j) : (i >= j)
    elseif x isa LinearAlgebra.UpperHessenberg
        return i <= j + 1
    end
    return true
end

@inline function _is_rect_csc_view(x::SubArray)
    return _is_sparse_csc(parent(x)) && length(x.indices) == 2 &&
        !(x.indices[1] isa AbstractArray{<:CartesianIndex}) &&
        !(x.indices[2] isa AbstractArray{<:CartesianIndex})
end

@inline function _is_1d_sparse_vec_view(x::SubArray)
    return _is_sparse_vec(parent(x)) && length(x.indices) == 1 &&
        !(x.indices[1] isa AbstractArray{<:CartesianIndex})
end


const _LAStructuredParent = Union{
    _TriSymHessWrapper,
    LinearAlgebra.Diagonal,
    LinearAlgebra.Bidiagonal,
    LinearAlgebra.Tridiagonal,
    LinearAlgebra.SymTridiagonal,
}

@inline function _in_sub_idx(idx, k::Int)
    return idx isa Colon || k in idx
end

@inline function _transform_sym_herm(p, ri::Int, ci::Int, v)
    if p isa LinearAlgebra.Hermitian
        if ri == ci
            return real(v)
        elseif (p.uplo == 'U' ? ri > ci : ri < ci)
            return adjoint(v)
        end
    elseif p isa LinearAlgebra.Symmetric &&
            (p.uplo == 'U' ? ri > ci : ri < ci) && !(v isa Number)
        return transpose(v)
    end
    return v
end

const _AnyWrappedArray = Union{
    _LAStructuredParent,
    LinearAlgebra.Transpose,
    LinearAlgebra.Adjoint,
    Base.ReshapedArray,
    PermutedDimsArray,
    SubArray,
}

@inline function _has_union_sparse_or_la_parent(p)
    E = eltype(p)
    (_is_concrete_num_type(E) || (isconcretetype(E) && !(E <: Number))) && return false
    cur = p
    while true
        (
            _is_sparse_csc(cur) || _is_sparse_vec(cur) || _is_banded_matrix(cur) ||
                cur isa _LAStructuredParent
        ) && return true
        if cur isa _AnyWrappedArray
            cur = parent(cur)
        else
            return false
        end
    end
    return
end

# Status codes: Int8(-1) = unassigned, Int8(0) = structural zero,
# Int8(1) = structural unit, Int8(2) = stored value (with wrapper transforms applied).
function _safe_stored_1d(p, k::Int)
    if _is_sparse_vec(p)
        1 <= k <= length(p) || return (Int8(-1), nothing)
        found, v = _sparse_vec_lookup(p, k)
        return found ? (Int8(2), v) : (Int8(0), nothing)
    elseif _is_sparse_csc(p) || p isa _AnyWrappedArray
        if p isa SubArray
            checkbounds(Bool, p, k) || return (Int8(-1), nothing)
            if ndims(p) == 0
                coords = _subarray_parent_coords(p.indices, ())
            elseif ndims(p) == 1
                coords = _subarray_parent_coords(p.indices, (k,))
            else
                ci = CartesianIndices(axes(p))[k]
                coords = _subarray_parent_coords(p.indices, Tuple(ci))
            end
            return _safe_stored_coords(parent(p), coords)
        end
        if p isa Base.ReshapedArray
            checkbounds(Bool, p, k) || return (Int8(-1), nothing)
            pp = parent(p)
            return ndims(pp) == 0 ? _safe_stored_coords(pp, ()) :
                (ndims(pp) == 1 ? _safe_stored_1d(pp, firstindex(pp) + k - 1) : _safe_stored_coords(pp, Tuple(CartesianIndices(pp)[k])))
        end
        if p isa PermutedDimsArray
            checkbounds(Bool, p, k) || return (Int8(-1), nothing)
            if ndims(p) == 1
                return _safe_stored_1d(parent(p), firstindex(parent(p)) + k - firstindex(p))
            end
            return _safe_stored_coords(p, Tuple(CartesianIndices(p)[k]))
        end
        checkbounds(Bool, p, k) || return (Int8(-1), nothing)
        if ndims(p) == 2
            ci = CartesianIndices(p)[k]
            return _safe_stored_entry(p, ci[1], ci[2])
        end
        return _safe_stored_coords(p, Tuple(CartesianIndices(p)[k]))
    end
    return (checkbounds(Bool, p, k) && isassigned(p, k)) ? (Int8(2), p[k]) : (Int8(-1), nothing)
end

function _safe_stored_coords(p, coords::Vector{Int})
    return _safe_stored_coords(p, Tuple(coords))
end

function _safe_stored_coords(p, coords::Tuple)
    if p isa SubArray
        if length(coords) == 1
            return _safe_stored_1d(p, coords[1])
        elseif ndims(p) == 1 && length(coords) == 2
            coords[2] == 1 || return (Int8(-1), nothing)
            return _safe_stored_1d(p, coords[1])
        elseif ndims(p) == 0
            all(==(1), coords) || return (Int8(-1), nothing)
            return _safe_stored_coords(parent(p), _subarray_parent_coords(p.indices, ()))
        elseif length(coords) > ndims(p)
            all(c -> coords[c] == 1, (ndims(p) + 1):length(coords)) || return (Int8(-1), nothing)
            coords = coords[1:ndims(p)]
        end
        checkbounds(Bool, p, coords...) || return (Int8(-1), nothing)
        return _safe_stored_coords(parent(p), _subarray_parent_coords(p.indices, coords))
    elseif p isa Base.ReshapedArray
        pp = parent(p)
        if isempty(coords)
            length(p) == 1 || return (Int8(-1), nothing)
            lin = 1
        elseif length(coords) == 1
            return _safe_stored_1d(p, coords[1])
        else
            checkbounds(Bool, p, coords...) || return (Int8(-1), nothing)
            lin = LinearIndices(axes(p))[coords...]
        end
        return ndims(pp) == 0 ? _safe_stored_coords(pp, ()) :
            (ndims(pp) == 1 ? _safe_stored_1d(pp, firstindex(pp) + lin - 1) : _safe_stored_coords(pp, Tuple(CartesianIndices(pp)[lin])))
    elseif p isa PermutedDimsArray
        length(coords) == 1 && ndims(p) != 1 && return _safe_stored_1d(p, coords[1])
        checkbounds(Bool, p, coords...) || return (Int8(-1), nothing)
        perm = _permuted_dims_perm(p)
        N = length(perm)
        length(coords) == N || return _safe_stored_1d(p, LinearIndices(axes(p))[coords...])
        pcoords = ntuple(j -> coords[findfirst(==(j), perm)::Int], N)
        return _safe_stored_coords(parent(p), pcoords)
    elseif isempty(coords)
        return (checkbounds(Bool, p) && isassigned(p)) ? (Int8(2), p[]) : (Int8(-1), nothing)
    elseif length(coords) == 1
        return _safe_stored_1d(p, coords[1])
    elseif length(coords) == 2
        return _safe_stored_entry(p, coords[1], coords[2])
    elseif p isa _AnyWrappedArray || _is_sparse_csc(p) || _is_sparse_vec(p)
        all(c -> coords[c] == 1, 3:length(coords)) && return _safe_stored_entry(p, coords[1], coords[2])
        return (Int8(-1), nothing)
    else
        return (checkbounds(Bool, p, coords...) && isassigned(p, coords...)) ?
            (Int8(2), p[coords...]) : (Int8(-1), nothing)
    end
end

function _safe_stored_entry(p, ri::Int, ci::Int)
    if _is_sparse_csc(p)
        (1 <= ri <= size(p, 1) && 1 <= ci <= size(p, 2)) || return (Int8(-1), nothing)
        found, v = _sparse_csc_lookup(p, ri, ci)
        return found ? (Int8(2), v) : (Int8(0), nothing)
    elseif _is_sparse_vec(p)
        ci == 1 || return (Int8(-1), nothing)
        return _safe_stored_1d(p, ri)
    elseif _is_banded_matrix(p)
        m, n = size(p)
        (1 <= ri <= m && 1 <= ci <= n) || return (Int8(-1), nothing)
        l = getfield(p, :l)
        u = getfield(p, :u)
        (ci - u <= ri <= ci + l) || return (Int8(0), nothing)
        data = getfield(p, :data)
        dr = u + ri - ci + 1
        return isassigned(data, dr, ci) ? (Int8(2), data[dr, ci]) : (Int8(-1), nothing)
    elseif p isa LinearAlgebra.Diagonal
        return ri == ci ? _safe_stored_1d(p.diag, ri) : (Int8(0), nothing)
    elseif p isa LinearAlgebra.UnitUpperTriangular
        return ri == ci ? (Int8(1), nothing) :
            (ri < ci ? _safe_stored_entry(parent(p), ri, ci) : (Int8(0), nothing))
    elseif p isa LinearAlgebra.UnitLowerTriangular
        return ri == ci ? (Int8(1), nothing) :
            (ri > ci ? _safe_stored_entry(parent(p), ri, ci) : (Int8(0), nothing))
    elseif p isa LinearAlgebra.UpperTriangular
        return ri <= ci ? _safe_stored_entry(parent(p), ri, ci) : (Int8(0), nothing)
    elseif p isa LinearAlgebra.LowerTriangular
        return ri >= ci ? _safe_stored_entry(parent(p), ri, ci) : (Int8(0), nothing)
    elseif p isa LinearAlgebra.UpperHessenberg
        return ri <= ci + 1 ? _safe_stored_entry(parent(p), ri, ci) : (Int8(0), nothing)
    elseif p isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}
        sr, sc = p.uplo == 'U' ? (min(ri, ci), max(ri, ci)) : (max(ri, ci), min(ri, ci))
        st_e, v = _safe_stored_entry(parent(p), sr, sc)
        st_e == Int8(2) && (v = _transform_sym_herm(p, ri, ci, v))
        return st_e, v
    elseif p isa LinearAlgebra.Transpose
        pp = parent(p)
        if pp isa AbstractVector
            ri == 1 || return (Int8(-1), nothing)
            st_e, v = _safe_stored_1d(pp, ci)
        else
            st_e, v = _safe_stored_entry(pp, ci, ri)
        end
        st_e == Int8(2) && !(v isa Number) && (v = transpose(v))
        return st_e, v
    elseif p isa LinearAlgebra.Adjoint
        pp = parent(p)
        if pp isa AbstractVector
            ri == 1 || return (Int8(-1), nothing)
            st_e, v = _safe_stored_1d(pp, ci)
        else
            st_e, v = _safe_stored_entry(pp, ci, ri)
        end
        st_e == Int8(2) && (v = adjoint(v))
        return st_e, v
    elseif p isa LinearAlgebra.Bidiagonal
        if ri == ci
            return _safe_stored_1d(p.dv, ri)
        elseif (p.uplo == 'U' ? ci == ri + 1 : ri == ci + 1)
            return _safe_stored_1d(p.ev, min(ri, ci))
        end
        return (Int8(0), nothing)
    elseif p isa LinearAlgebra.Tridiagonal
        if ri == ci
            return _safe_stored_1d(p.d, ri)
        elseif ri == ci + 1
            return _safe_stored_1d(p.dl, ci)
        elseif ci == ri + 1
            return _safe_stored_1d(p.du, ri)
        end
        return (Int8(0), nothing)
    elseif p isa LinearAlgebra.SymTridiagonal
        if ri == ci
            return _safe_stored_1d(p.dv, ri)
        elseif abs(ri - ci) == 1
            return _safe_stored_1d(p.ev, min(ri, ci))
        end
        return (Int8(0), nothing)
    elseif p isa Base.ReshapedArray
        checkbounds(Bool, p, ri, ci) || return (Int8(-1), nothing)
        pp = parent(p)
        lin = LinearIndices(axes(p))[ri, ci]
        return ndims(pp) == 0 ? _safe_stored_coords(pp, ()) :
            (ndims(pp) == 1 ? _safe_stored_1d(pp, firstindex(pp) + lin - 1) : _safe_stored_coords(pp, Tuple(CartesianIndices(pp)[lin])))
    elseif p isa PermutedDimsArray
        checkbounds(Bool, p, ri, ci) || return (Int8(-1), nothing)
        perm = _permuted_dims_perm(p)
        length(perm) == 2 || return _safe_stored_1d(p, LinearIndices(axes(p))[ri, ci])
        pcoords = ntuple(j -> (ri, ci)[findfirst(==(j), perm)::Int], length(perm))
        return _safe_stored_coords(parent(p), pcoords)
    elseif p isa SubArray
        if ndims(p) == 1
            ci == 1 || return (Int8(-1), nothing)
            return _safe_stored_1d(p, ri)
        end
        checkbounds(Bool, p, ri, ci) || return (Int8(-1), nothing)
        return _safe_stored_coords(parent(p), _subarray_parent_coords(p.indices, (ri, ci)))
    end
    return (checkbounds(Bool, p, ri, ci) && isassigned(p, ri, ci)) ? (Int8(2), p[ri, ci]) : (Int8(-1), nothing)
end

@inline function _visit_la_stored_ij(visit::F, p, i::Int, j::Int) where {F}
    st_e, v = _safe_stored_entry(p, i, j)
    return st_e == Int8(2) ? visit(v) : false
end

@inline function _subarray_parent_coords(inds::Tuple, I::Tuple)
    coords = Int[]
    k = 1
    for idx in inds
        if idx isa Integer
            push!(coords, Int(idx))
        else
            idx_ndims = ndims(idx)
            val = idx_ndims == 0 ? idx[] : idx[ntuple(d -> I[k + d - 1], idx_ndims)...]
            k += idx_ndims
            if val isa CartesianIndex
                for c in Tuple(val)
                    push!(coords, Int(c))
                end
            else
                push!(coords, Int(val))
            end
        end
    end
    return coords
end

function _visit_wrapped_custom_fields(visit::F, x) where {F}
    if x isa Union{
            SubArray, _TriSymHessWrapper,
            LinearAlgebra.Transpose, LinearAlgebra.Adjoint,
            Base.ReshapedArray, PermutedDimsArray,
        }
        return _visit_wrapped_custom_fields(visit, parent(x))
    elseif x isa LinearAlgebra.Diagonal
        return _visit_wrapped_custom_fields(visit, x.diag)
    elseif x isa Union{LinearAlgebra.Bidiagonal, LinearAlgebra.SymTridiagonal}
        return _visit_wrapped_custom_fields(visit, x.dv) ||
            _visit_wrapped_custom_fields(visit, x.ev)
    elseif x isa LinearAlgebra.Tridiagonal
        return _visit_wrapped_custom_fields(visit, x.dl) ||
            _visit_wrapped_custom_fields(visit, x.d) ||
            _visit_wrapped_custom_fields(visit, x.du)
    elseif _is_banded_matrix(x)
        return _visit_wrapped_custom_fields(visit, getfield(x, :data))
    elseif (x isa AbstractMatrix && _is_sparse_csc(x)) ||
            (x isa AbstractVector && _is_sparse_vec(x))
        return _visit_wrapped_custom_fields(visit, getfield(x, :nzval))
    elseif nameof(typeof(x)) === :OffsetArray && hasfield(typeof(x), :parent)
        return _visit_wrapped_custom_fields(visit, getfield(x, :parent))
    elseif x isa AbstractArray && !_is_builtin_array(x) && !_is_structured_array(x)
        for k in 1:fieldcount(typeof(x))
            isdefined(x, k) || continue
            visit(getfield(x, k)) && return true
        end
    end
    return false
end

function _visit_la_subarray(visit::F, x::SubArray) where {F}
    p = parent(x)
    m, n = ndims(p) >= 2 ? (size(p, 1), size(p, 2)) : (length(p), 1)
    inds = x.indices
    if length(inds) == 2 &&
            !(inds[1] isa AbstractArray{<:CartesianIndex}) &&
            !(inds[2] isa AbstractArray{<:CartesianIndex})
        ridx, cidx = inds[1], inds[2]
        if p isa LinearAlgebra.Diagonal
            d = p.diag
            for i in 1:min(m, n)
                (_in_sub_idx(ridx, i) && _in_sub_idx(cidx, i)) || continue
                st_e, val = _safe_stored_1d(d, i)
                st_e == Int8(2) && (visit(val) && return true)
            end
            return _visit_wrapped_custom_fields(visit, p)
        elseif p isa LinearAlgebra.Bidiagonal
            dv, ev = p.dv, p.ev
            for i in 1:min(m, n)
                if _in_sub_idx(ridx, i) && _in_sub_idx(cidx, i)
                    st_e, val = _safe_stored_1d(dv, i)
                    st_e == Int8(2) && (visit(val) && return true)
                end
            end
            is_u = p.uplo == 'U'
            for k in eachindex(ev)
                ri, ci = is_u ? (k, k + 1) : (k + 1, k)
                if _in_sub_idx(ridx, ri) && _in_sub_idx(cidx, ci)
                    st_e, val = _safe_stored_1d(ev, k)
                    st_e == Int8(2) && (visit(val) && return true)
                end
            end
            return _visit_wrapped_custom_fields(visit, p)
        elseif p isa LinearAlgebra.Tridiagonal
            dl, d, du = p.dl, p.d, p.du
            for i in eachindex(d)
                if _in_sub_idx(ridx, i) && _in_sub_idx(cidx, i)
                    st_e, val = _safe_stored_1d(d, i)
                    st_e == Int8(2) && (visit(val) && return true)
                end
            end
            for k in eachindex(dl)
                if _in_sub_idx(ridx, k + 1) && _in_sub_idx(cidx, k)
                    st_e, val = _safe_stored_1d(dl, k)
                    st_e == Int8(2) && (visit(val) && return true)
                end
            end
            for k in eachindex(du)
                if _in_sub_idx(ridx, k) && _in_sub_idx(cidx, k + 1)
                    st_e, val = _safe_stored_1d(du, k)
                    st_e == Int8(2) && (visit(val) && return true)
                end
            end
            return _visit_wrapped_custom_fields(visit, p)
        elseif p isa LinearAlgebra.SymTridiagonal
            dv, ev = p.dv, p.ev
            for i in eachindex(dv)
                if _in_sub_idx(ridx, i) && _in_sub_idx(cidx, i)
                    st_e, val = _safe_stored_1d(dv, i)
                    st_e == Int8(2) && (visit(val) && return true)
                end
            end
            for k in eachindex(ev)
                if (_in_sub_idx(ridx, k) && _in_sub_idx(cidx, k + 1)) ||
                        (_in_sub_idx(ridx, k + 1) && _in_sub_idx(cidx, k))
                    st_e, val = _safe_stored_1d(ev, k)
                    st_e == Int8(2) && (visit(val) && return true)
                end
            end
            return _visit_wrapped_custom_fields(visit, p)
        end
        rows = ridx isa Integer ? (ridx:ridx) : (ridx isa Colon ? (1:m) : ridx)
        cols = cidx isa Integer ? (cidx:cidx) : (cidx isa Colon ? (1:n) : cidx)
        for j in cols, i in rows
            _visit_la_stored_ij(visit, p, i, j) && return true
        end
        return _visit_wrapped_custom_fields(visit, p)
    end
    for I in CartesianIndices(axes(x))
        coords = _subarray_parent_coords(inds, Tuple(I))
        st_e, v = _safe_stored_coords(p, coords)
        st_e == Int8(2) && (visit(v) && return true)
    end
    return _visit_wrapped_custom_fields(visit, p)
end

@inline function _scalar_proto_type(::Type{D}) where {D}
    z = _strip_all_duals(zero(D))
    return z isa Complex ? typeof(real(z)) : typeof(z)
end

function _visit_tri_sym_hess(visit::F, x::_TriSymHessWrapper) where {F}
    p = parent(x)
    if _is_sparse_csc(p)
        rv = getfield(p, :rowval)
        cp = getfield(p, :colptr)
        nz = getfield(p, :nzval)
        for col in 1:size(p, 2)
            for ptr in cp[col]:(cp[col + 1] - 1)
                row = rv[ptr]
                _is_active_entry(x, row, col) || continue
                isassigned(nz, ptr) || continue
                visit(nz[ptr]) && return true
            end
        end
        return _visit_wrapped_custom_fields(visit, p)
    elseif _is_banded_matrix(p)
        m, n = size(p)
        l = getfield(p, :l)
        u = getfield(p, :u)
        data = getfield(p, :data)
        for j in 1:n
            for i in max(1, j - u):min(m, j + l)
                _is_active_entry(x, i, j) || continue
                dr = u + i - j + 1
                isassigned(data, dr, j) || continue
                visit(data[dr, j]) && return true
            end
        end
        return _visit_wrapped_custom_fields(visit, p)
    elseif p isa _AnyWrappedArray
        m, n = size(p)
        for j in 1:n, i in 1:m
            _is_active_entry(x, i, j) || continue
            _visit_la_stored_ij(visit, p, i, j) && return true
        end
        return _visit_wrapped_custom_fields(visit, p)
    elseif !_is_dense_indexable(p) && fieldcount(typeof(p)) > 0
        for k in 1:fieldcount(typeof(p))
            isdefined(p, k) || continue
            visit(getfield(p, k)) && return true
        end
        return false
    end
    m, n = size(p)
    for j in 1:n, i in 1:m
        _is_active_entry(x, i, j) || continue
        isassigned(p, i, j) || continue
        visit(p[i, j]) && return true
    end
    return false
end

function _is_dense_subarray_parent(x)
    p = x
    while p isa Union{SubArray, Base.ReshapedArray, PermutedDimsArray}
        p = parent(p)
    end
    return _is_dense_indexable(p)
end

function _dual_zero_runtime(x, seen, imm_seen, slot, intern)
    D = _static_dual_type(x)
    D === Nothing && return false
    D === _UnorderableDual && return _UnorderableDual()
    D !== Any && return zero(D)
    if ismutable(x)
        x in seen && return false
        push!(seen, x)
    elseif !isbitstype(typeof(x))
        key = _imm_key!(slot, x, intern)
        if key !== nothing
            if haskey(imm_seen, key)
                slot[] = nothing
                return false
            end
            imm_seen[key] = slot[]
            slot[] = nothing
        end
    end
    if x isa Dual
        v_raw = ForwardDiff.value(x)
        v_z = _dual_zero_runtime(v_raw, seen, imm_seen, slot, intern)
        v_z isa _UnorderableDual && return v_z
        V_pr = typeof(_strip_all_duals(v_raw))
        for p_i in ForwardDiff.partials(x)
            p_z = _dual_zero_runtime(p_i, seen, imm_seen, slot, intern)
            p_z isa _UnorderableDual && return p_z
            v_z = _combine_dual(v_z, p_z)
            v_z isa _UnorderableDual && return v_z
            V_pr = promote_type(V_pr, typeof(_strip_all_duals(p_i)))
        end
        V_z = if v_z isa Dual
            P_vz = _safe_promote_type_or_unord(V_pr, typeof(v_z))
            P_vz === _UnorderableDual && return _UnorderableDual()
            P_vz
        else
            V_pr
        end
        return zero(Dual{_dual_tag(x), V_z, _dual_npartials(x)})
    end
    acc = false
    if x isa SubArray && _is_rect_csc_view(x)
        sp = parent(x)
        ridx = x.indices[1]
        cidx = x.indices[2]
        rv = sp.rowval
        cp = sp.colptr
        nz = sp.nzval
        cols = cidx isa Integer ? (cidx:cidx) : (cidx isa Colon ? (1:size(sp, 2)) : cidx)
        for col in cols
            (1 <= col <= size(sp, 2)) || continue
            for ptr in cp[col]:(cp[col + 1] - 1)
                row = rv[ptr]
                (ridx isa Colon || row in ridx) || continue
                isassigned(nz, ptr) || continue
                acc = _combine_dual(acc, _dual_zero_runtime(nz[ptr], seen, imm_seen, slot, intern))
                acc isa _UnorderableDual && return acc
            end
        end
        _visit_wrapped_custom_fields(sp) do v
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot, intern))
            return acc isa _UnorderableDual
        end
        acc isa _UnorderableDual && return acc
    elseif x isa SubArray && _is_1d_sparse_vec_view(x)
        sv = parent(x)
        idx = x.indices[1]
        ni = getfield(sv, :nzind)
        nz = getfield(sv, :nzval)
        for ptr in eachindex(ni)
            row = ni[ptr]
            (idx isa Colon || row in idx) || continue
            isassigned(nz, ptr) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(nz[ptr], seen, imm_seen, slot, intern))
            acc isa _UnorderableDual && return acc
        end
        _visit_wrapped_custom_fields(sv) do v
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot, intern))
            return acc isa _UnorderableDual
        end
        acc isa _UnorderableDual && return acc
    elseif x isa _TriSymHessWrapper
        _visit_tri_sym_hess(x) do v
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot, intern))
            return acc isa _UnorderableDual
        end
        acc isa _UnorderableDual && return acc
    elseif _is_banded_matrix(x)
        m, n = size(x)
        l = getfield(x, :l)
        u = getfield(x, :u)
        data = getfield(x, :data)
        for j in 1:n
            for i in max(1, j - u):min(m, j + l)
                dr = u + i - j + 1
                isassigned(data, dr, j) || continue
                acc = _combine_dual(acc, _dual_zero_runtime(data[dr, j], seen, imm_seen, slot, intern))
                acc isa _UnorderableDual && return acc
            end
        end
        _visit_wrapped_custom_fields(data) do v
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot, intern))
            return acc isa _UnorderableDual
        end
        acc isa _UnorderableDual && return acc
    elseif x isa SubArray && (
            parent(x) isa _LAStructuredParent || _is_banded_matrix(parent(x)) ||
                _has_union_sparse_or_la_parent(parent(x))
        )
        _visit_la_subarray(x) do v
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot, intern))
            return acc isa _UnorderableDual
        end
        acc isa _UnorderableDual && return acc
    elseif x isa AbstractArray && (
            _is_dense_indexable(x) ||
                (x isa SubArray && _is_dense_subarray_parent(parent(x))) ||
                fieldcount(typeof(x)) == 0
        )
        for i in eachindex(x)
            isassigned(x, i) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(x[i], seen, imm_seen, slot, intern))
            acc isa _UnorderableDual && return acc
        end
    elseif x isa AbstractDict
        for (k, v) in x
            acc = _combine_dual(acc, _dual_zero_runtime(k, seen, imm_seen, slot, intern))
            acc isa _UnorderableDual && return acc
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot, intern))
            acc isa _UnorderableDual && return acc
        end
        if !_is_builtin_dict(x)
            for i in 1:fieldcount(typeof(x))
                isdefined(x, i) || continue
                acc = _combine_dual(acc, _dual_zero_runtime(getfield(x, i), seen, imm_seen, slot, intern))
                acc isa _UnorderableDual && return acc
            end
        end
    elseif x isa Core.SimpleVector
        for i in 1:length(x)
            isassigned(x, i) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(x[i], seen, imm_seen, slot, intern))
            acc isa _UnorderableDual && return acc
        end
    else
        for i in 1:fieldcount(typeof(x))
            isdefined(x, i) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(getfield(x, i), seen, imm_seen, slot, intern))
            acc isa _UnorderableDual && return acc
        end
    end
    return acc
end

function _has_duals(x)
    d = _dual_zero(x)
    return d isa Dual || d isa _UnorderableDual
end
