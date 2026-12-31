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
using Accessors: @set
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
@inline _make_partials(::Type, t::Tuple) = ForwardDiff.Partials(t)

_strip_tag_type(::Val{T}, x::Dual{T}) where {T} = ForwardDiff.value(x)
function _strip_tag_type(v::Val{T}, x::Dual{S}) where {T, S}
    v_new = _strip_tag_type(v, ForwardDiff.value(x))
    return Dual{S}(
        v_new,
        _make_partials(typeof(v_new), map(p -> _strip_tag_type(v, p), Tuple(ForwardDiff.partials(x))))
    )
end
_strip_tag_type(::Val{T}, x) where {T} = x

function _safe_promote_dual(::Type{D1}, ::Type{D2}) where {D1 <: Dual, D2 <: Dual}
    D1 === D2 && return D1
    try
        return promote_type(D1, D2)
    catch
        return _UnorderableDual
    end
end

@inline function _zero_partials_val(x, ::Val{N}) where {N}
    z = zero(x)
    return _make_partials(typeof(x), ntuple(_ -> z, Val(N)))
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
function _dual_type(@nospecialize(T), memo = Base.IdDict{Any, Any}())
    # `Union{}`, the `eltype` of some empty arrays, is a subtype of `Dual`.
    T === Union{} && return Nothing
    T === Core.SimpleVector && return Any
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
    return convert(D, a) + convert(D, b)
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

_is_dense_indexable(::Array) = true
_is_dense_indexable(::StaticArray) = true
_is_dense_indexable(x::SubArray) = _is_dense_indexable(parent(x))
_is_dense_indexable(::Any) = false

@static if isdefined(Base, :GenericMemory)
    _is_generic_memory(::GenericMemory) = true
    _is_dense_indexable(::GenericMemory) = true
end
_is_generic_memory(::Any) = false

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
    _is_sparse_vec(x)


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
    isconcretetype(eltype(p)) && return false
    cur = p
    while true
        (_is_sparse_csc(cur) || _is_sparse_vec(cur) || cur isa _LAStructuredParent) && return true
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
        length(coords) == 1 && return _safe_stored_1d(p, coords[1])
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
            return false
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
            return false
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
            return false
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
            return false
        end
        rows = ridx isa Integer ? (ridx:ridx) : (ridx isa Colon ? (1:m) : ridx)
        cols = cidx isa Integer ? (cidx:cidx) : (cidx isa Colon ? (1:n) : cidx)
        for j in cols, i in rows
            _visit_la_stored_ij(visit, p, i, j) && return true
        end
        return false
    end
    for I in CartesianIndices(axes(x))
        coords = _subarray_parent_coords(inds, Tuple(I))
        st_e, v = _safe_stored_coords(p, coords)
        st_e == Int8(2) && (visit(v) && return true)
    end
    return false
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
                visit(nz[ptr]) && return true
            end
        end
        return false
    elseif p isa _AnyWrappedArray
        m, n = size(p)
        for j in 1:n, i in 1:m
            _is_active_entry(x, i, j) || continue
            _visit_la_stored_ij(visit, p, i, j) && return true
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
                acc = _combine_dual(acc, _dual_zero_runtime(nz[ptr], seen, imm_seen, slot, intern))
                acc isa _UnorderableDual && return acc
            end
        end
    elseif x isa SubArray && _is_1d_sparse_vec_view(x)
        sv = parent(x)
        idx = x.indices[1]
        ni = getfield(sv, :nzind)
        nz = getfield(sv, :nzval)
        for ptr in eachindex(ni)
            row = ni[ptr]
            (idx isa Colon || row in idx) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(nz[ptr], seen, imm_seen, slot, intern))
            acc isa _UnorderableDual && return acc
        end
    elseif x isa _TriSymHessWrapper
        _visit_tri_sym_hess(x) do v
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot, intern))
            return acc isa _UnorderableDual
        end
        acc isa _UnorderableDual && return acc
    elseif x isa SubArray && (parent(x) isa _LAStructuredParent || _has_union_sparse_or_la_parent(parent(x)))
        _visit_la_subarray(x) do v
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen, imm_seen, slot, intern))
            return acc isa _UnorderableDual
        end
        acc isa _UnorderableDual && return acc
    elseif x isa AbstractArray && (
            _is_dense_indexable(x) ||
                x isa SubArray ||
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

mutable struct _MapState{R}
    memo::Base.IdDict{Any, Any}
    active::Base.IdSet{Any}
    imm_memo::Base.IdDict{Any, Tuple{Any, Bool}}
    imm_active::Base.IdSet{Any}
    imm_roots::Vector{Any}
    intern::Base.IdDict{Any, Int}
    slot::R
    changes::Int
end
function _MapState()
    return _MapState(
        Base.IdDict{Any, Any}(), Base.IdSet{Any}(),
        Base.IdDict{Any, Tuple{Any, Bool}}(), Base.IdSet{Any}(), Any[],
        Base.IdDict{Any, Int}(), Ref{Any}(nothing), 0,
    )
end

function _imm_memo_call(f::F, st::_MapState, @nospecialize(x)) where {F}
    key = _imm_key!(st.slot, x, st.intern)
    if key === nothing
        out, _ = f(x)
        return out
    end
    cached = get(st.imm_memo, key, nothing)
    if cached !== nothing
        st.slot[] = nothing
        cached_out, cached_changed = cached
        cached_changed && (st.changes += 1)
        return cached_out
    end
    # Copy the raw `Any` pointer into `imm_roots::Vector{Any}` before calling `f(x)`
    # so both `x` and all child pointers stored in `key` stay GC-rooted for the traversal.
    push!(st.imm_roots, st.slot[])
    st.slot[] = nothing
    out, changed = f(x)
    st.imm_memo[key] = (out, changed)
    return out
end

# Leaf maps. Converting to the promoted Dual type `D` first keeps differently tagged
# leaves apart.
struct StripDual{D} end
@inline (::StripDual{Dual{Td, Vd, N_d}})(x::Dual{Td}) where {Td, Vd, N_d} = ForwardDiff.value(x)
@inline function (g::StripDual{Dual{Td, Vd, N_d}})(
        x::Dual{T_t, V_t, N_t}
    ) where {Td, Vd, N_d, T_t, V_t, N_t}
    if V_t <: Dual && _has_dual_tag(Td, V_t)
        v = g(ForwardDiff.value(x))
        return Dual{T_t}(
            v, _make_partials(typeof(v), map(g, Tuple(ForwardDiff.partials(x))))
        )
    end
    return x
end
(::StripDual)(x) = x

struct RetagDual{T, D} end
@inline function (::RetagDual{T, Dual{Td, Vd, N_d}})(
        x::Dual{Td, V_x, N_d}
    ) where {T, Td, Vd, N_d, V_x}
    return Dual{T}(ForwardDiff.value(x), ForwardDiff.partials(x))
end
@inline function (::RetagDual{T, Dual{Td, Vd, N_d}})(
        x::Dual{Td, V_x, 0}
    ) where {T, Td, Vd, N_d, V_x}
    return Dual{T}(ForwardDiff.value(x), _make_partials(V_x, ntuple(_ -> zero(V_x), Val(N_d))))
end
function (::RetagDual{T, D})(x::Dual) where {T, D}
    d = convert(D, x)
    return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
end
(::RetagDual)(x) = x

function _strip_leaf_type(
        g::StripDual{Dual{Td, Vd, N_d}}, ::Type{Dual{T_t, V_t, N_t}},
    ) where {Td, Vd, N_d, T_t, V_t, N_t}
    D = Dual{Td, Vd, N_d}
    T = Dual{T_t, V_t, N_t}
    _safe_promote_dual(D, T) === D && return typeof(g(zero(T)))
    T_t === Td && return V_t
    if V_t <: Dual && _has_dual_tag(Td, V_t)
        return Dual{T_t, _strip_leaf_type(g, V_t), N_t}
    end
    return T
end
function _retag_leaf_type(g, ::Type{D}, ::Type{T}) where {D <: Dual, T <: Dual}
    return _safe_promote_dual(D, T) === D ? typeof(g(zero(T))) : T
end
_strip_leaf_type(g::RetagDual{T_new, D}, ::Type{T}) where {T_new, D <: Dual, T <: Dual} =
    _retag_leaf_type(g, D, T)
_strip_leaf_type(g, ::Type{T}) where {T <: Dual} = typeof(g(zero(T)))

# Strip Duals from a container element/value type without synthesizing arbitrarily deep
# nested Dict/ImmutableDict types.
function _abstract_super_param_bound(
        @nospecialize(T), target_mod::Module, target_name::Symbol, idx::Int,
    )
    U = T
    while U isa UnionAll
        U = U.body
    end
    while U isa DataType && U !== Any
        if nameof(U) === target_name && parentmodule(U) === target_mod
            P = U.parameters[idx]
            return P isa TypeVar ? P.ub : P
        end
        U = supertype(U)
    end
    return Any
end

@inline _is_open_scalar_type(@nospecialize(T)) = T === Any || T === Number || T === Real

function _strip_type(g::G, @nospecialize(T)) where {G}
    T === Union{} && return Union{}
    T === Any && return Any
    if T isa Union
        return Union{_strip_type(g, T.a), _strip_type(g, T.b)}
    end
    if T <: Dual
        return isconcretetype(T) ? _strip_leaf_type(g, T) : Real
    end
    if T <: Complex
        isconcretetype(T) && return real(T) <: Dual ? Complex{_strip_type(g, real(T))} : T
        return Complex{Float64} <: T ? T : Complex
    end
    if T <: AbstractArray
        E = (T isa DataType && isconcretetype(T)) ? eltype(T) :
            _abstract_super_param_bound(T, Core, :AbstractArray, 1)
        (_dual_type(E) === Nothing || _is_open_scalar_type(E)) && return T
        if T isa DataType && T <: Array && isconcretetype(T)
            return Array{_strip_type(g, E), ndims(T)}
        end
        return AbstractArray
    end
    if T <: AbstractDict
        V = (T isa DataType && isconcretetype(T)) ? valtype(T) :
            _abstract_super_param_bound(T, Base, :AbstractDict, 2)
        (_dual_type(V) === Nothing || _is_open_scalar_type(V)) && return T
        if T isa DataType && T <: Dict && isconcretetype(T)
            return Dict{keytype(T), _strip_type(g, V)}
        elseif T isa DataType && T <: Base.ImmutableDict && isconcretetype(T)
            return Base.ImmutableDict{keytype(T), _strip_type(g, V)}
        elseif T isa DataType && T <: Base.IdDict && isconcretetype(T)
            return Base.IdDict{keytype(T), _strip_type(g, V)}
        end
        return AbstractDict
    end
    if T <: Tuple && T isa DataType && all(S -> S isa Type, T.parameters)
        return Tuple{map(S -> _strip_type(g, S), T.parameters)...}
    end
    if T <: NamedTuple
        if T isa DataType && isconcretetype(T)
            names, vals = T.parameters
            return NamedTuple{names, _strip_type(g, vals)}
        end
        U = T
        while U isa UnionAll
            U = U.body
        end
        if U isa DataType && U <: NamedTuple
            names, vals = U.parameters
            vals isa TypeVar && vals.ub === Tuple && return T
            return names isa Tuple ? NamedTuple{names} : NamedTuple
        end
    end
    if _dual_type(T) !== Nothing
        U = T
        while U isa UnionAll
            U = U.body
        end
        return U isa DataType ? U.name.wrapper : Any
    end
    return T
end

function _same_elements(a::Tuple, b::Tuple)
    length(a) == length(b) || return false
    for i in 1:length(a)
        a[i] === b[i] || return false
    end
    return true
end
function _same_elements(a::NamedTuple{K}, b::NamedTuple{K}) where {K}
    return _same_elements(Tuple(a), Tuple(b))
end
_same_elements(::NamedTuple, ::NamedTuple) = false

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

function _is_closed_tuple_type(@nospecialize(P))
    P isa Type || return false
    isconcretetype(P) && return true
    P isa Union && return _is_closed_tuple_type(P.a) && _is_closed_tuple_type(P.b)
    if P isa DataType && P <: Tuple
        return all(_is_closed_tuple_type, P.parameters)
    elseif P isa DataType && P <: NamedTuple && P.parameters[2] isa DataType &&
            P.parameters[2] <: Tuple
        return all(_is_closed_tuple_type, P.parameters[2].parameters)
    end
    return false
end

function _needs_concrete_narrow(::Type{V_in}, ::Type{V_strip}) where {V_in, V_strip}
    _is_open_scalar_type(V_in) && return false
    V_strip === V_in && return false
    isconcretetype(V_strip) && return false
    V_strip === Union{} && return true
    if V_strip isa Union
        return _needs_concrete_narrow(V_in, V_strip.a) || _needs_concrete_narrow(V_in, V_strip.b)
    end
    if V_strip isa DataType && (V_strip <: Tuple || V_strip <: NamedTuple) &&
            _is_closed_tuple_type(V_strip)
        return false
    end
    V_strip <: V_in && return false
    return true
end

function _narrow_array(x, tmp, ::Type{V_strip}, ::Type{V_in} = V_strip) where {V_strip, V_in}
    R = V_strip
    ok = !_needs_concrete_narrow(V_in, V_strip)
    if ok
        for i in eachindex(x)
            isassigned(x, i) || continue
            if !(tmp[i] isa R)
                ok = false
                break
            end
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
        R === Union{} && (R = V_strip === Union{} ? Any : V_strip)
    end
    R === eltype(tmp) && return tmp
    return _fill_array!(similar(x, R), tmp, x)
end

function _narrow_conflict_array(tmp, ::Type{T0}) where {T0}
    has_assigned = any(i -> isassigned(tmp, i), eachindex(tmp))
    return _narrow_array(tmp, tmp, has_assigned ? Union{} : T0)
end


function _build_immutable_dict(::Type{K}, ::Type{V}, entries) where {K, V}
    out = Base.ImmutableDict{K, V}()
    for (k, v) in Iterators.reverse(entries)
        out = Base.ImmutableDict{K, V}(out, k, v)
    end
    return out
end

struct _MapComplex{G}
    g::G
end
@inline (m::_MapComplex)(x::Complex{<:Dual}) = Complex(m.g(real(x)), m.g(imag(x)))
@inline (m::_MapComplex)(x::Dual) = m.g(x)
@inline (m::_MapComplex)(x::Number) = x

function _map_duals(g::G, x::Dual, state = nothing) where {G}
    state !== nothing && (state.changes += 1)
    return g(x)
end
function _map_duals(g::G, x::Complex{<:Dual}, state = nothing) where {G}
    state !== nothing && (state.changes += 1)
    return Complex(g(real(x)), g(imag(x)))
end
_map_duals(::G, x::Number, state = nothing) where {G} = x
function _map_nonbits_dual_array(g::G, x::AbstractArray{D}) where {G, D <: Dual}
    x isa StaticArray && !ismutable(x) && return map(g, x)
    R = isconcretetype(D) ? typeof(g(zero(D))) : Real
    out = ArrayInterface.can_setindex(x) ? similar(x, R) : similar(Array{R}, axes(x))
    for i in eachindex(x)
        isassigned(x, i) || continue
        out[i] = g(x[i])
    end
    return out
end

function _map_duals(g::G, x::Array{D, N}, state = nothing) where {G, D <: Dual, N}
    if isbitstype(D)
        state === nothing && return map(g, x)
        state.changes += 1
        R = typeof(g(zero(D)))
        return get!(state.memo, x) do
            map(g, x)
        end::Array{R, N}
    end
    state === nothing && return _map_nonbits_dual_array(g, x)
    state.changes += 1
    isconcretetype(D) || return get!(() -> _map_nonbits_dual_array(g, x), state.memo, x)
    R = typeof(g(zero(D)))
    return get!(state.memo, x) do
        _map_nonbits_dual_array(g, x)
    end::Array{R, N}
end
function _map_diagonal(g::G, x::LinearAlgebra.Diagonal, state) where {G}
    d_new = _map_duals(g, parent(x), state)
    return d_new === parent(x) ? x : LinearAlgebra.Diagonal(d_new)
end

@inline function _wrap_tri_sym_hess(x::_TriSymHessWrapper, d_new)
    if x isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}
        return typeof(x).name.wrapper(d_new, Symbol(x.uplo))
    end
    return typeof(x).name.wrapper(d_new)
end

function _map_tri_sym_hess_wrapper(g::G, x::_TriSymHessWrapper, state) where {G}
    p = parent(x)
    D = _leaf_target_dual(g)
    if D !== nothing
        d_p = _dual_zero(p)
        d_x = _dual_zero(x)
        conflict = d_p isa _UnorderableDual ||
            (d_p isa Dual && _safe_promote_dual(D, typeof(d_p)) !== D) ||
            (d_p isa Dual && !(d_x isa Dual))
        if conflict
            st = state === nothing ? _MapState() : state
            imm_key = _imm_key!(st.slot, x, st.intern)
            m, n = size(p)
            E = eltype(p)
            if imm_key !== nothing
                cached = get(st.imm_memo, imm_key, nothing)
                if cached !== nothing
                    st.slot[] = nothing
                    cached_out, cached_changed = cached
                    cached_changed && (st.changes += 1)
                    return cached_out
                end
                if imm_key in st.imm_active
                    st.slot[] = nothing
                    if _is_sparse_csc(p)
                        cyc_cp = fill(one(eltype(getfield(p, :colptr))), n + 1)
                        cyc_rv = eltype(getfield(p, :rowval))[]
                        cyc_nz = Vector{_is_open_scalar_type(E) ? E : Any}()
                        cyc_parent = typeof(p).name.wrapper(m, n, cyc_cp, cyc_rv, cyc_nz)
                    else
                        cyc_parent = similar(Array{_is_open_scalar_type(E) ? E : Any}, m, n)
                    end
                    cyc_out = _wrap_tri_sym_hess(x, cyc_parent)
                    st.changes += 1
                    st.imm_memo[imm_key] = (cyc_out, true)
                    return cyc_out
                end
                push!(st.imm_roots, st.slot[])
                st.slot[] = nothing
                push!(st.imm_active, imm_key)
            end
            T0 = _scalar_proto_type(D)
            if _is_sparse_csc(p)
                rv = getfield(p, :rowval)
                cp = getfield(p, :colptr)
                nz = getfield(p, :nzval)
                new_cp = Vector{eltype(cp)}(undef, n + 1)
                new_rv = eltype(rv)[]
                new_nz = Vector{_is_open_scalar_type(E) ? E : Any}()
                changed = false
                try
                    for col in 1:n
                        new_cp[col] = length(new_rv) + 1
                        for ptr in cp[col]:(cp[col + 1] - 1)
                            row = rv[ptr]
                            if _is_active_entry(x, row, col)
                                v = nz[ptr]
                                nv = _map_duals(g, v, st)
                                push!(new_rv, row)
                                push!(new_nz, nv)
                                changed |= nv !== v
                            else
                                changed = true
                            end
                        end
                    end
                    new_cp[n + 1] = length(new_rv) + 1
                finally
                    imm_key !== nothing && delete!(st.imm_active, imm_key)
                end
                if imm_key !== nothing
                    cached_after = get(st.imm_memo, imm_key, nothing)
                    if cached_after !== nothing
                        out_c = cached_after[1]
                        out_c === x && return x
                        pc = parent(out_c)
                        copyto!(getfield(pc, :colptr), new_cp)
                        resize!(getfield(pc, :rowval), length(new_rv))
                        copyto!(getfield(pc, :rowval), new_rv)
                        resize!(getfield(pc, :nzval), length(new_nz))
                        copyto!(getfield(pc, :nzval), new_nz)
                        return out_c
                    end
                end
                if !changed && !(!_is_open_scalar_type(E) && _strip_type(g, E) !== E)
                    imm_key !== nothing && (st.imm_memo[imm_key] = (x, false))
                    return x
                end
                out_nz = _is_open_scalar_type(E) ? new_nz :
                    _narrow_conflict_array(new_nz, T0)
                out_sp = typeof(p).name.wrapper(m, n, new_cp, new_rv, out_nz)
                out = _wrap_tri_sym_hess(x, out_sp)
                st.changes += 1
                imm_key !== nothing && (st.imm_memo[imm_key] = (out, true))
                return out
            end
            tmp = similar(Array{_is_open_scalar_type(E) ? E : Any}, m, n)
            changed = false
            nested_la_p = !isconcretetype(eltype(p)) && _has_union_sparse_or_la_parent(p)
            try
                for j in 1:n, i in 1:m
                    if nested_la_p
                        st_e, val_e = _safe_stored_entry(p, i, j)
                        st_e == Int8(-1) && continue
                        v = st_e == Int8(2) ? val_e : (st_e == Int8(1) ? one(T0) : zero(T0))
                    else
                        isassigned(p, i, j) || continue
                        v = p[i, j]
                    end
                    if _is_active_entry(x, i, j)
                        nv = _map_duals(g, v, st)
                        tmp[i, j] = nv
                        changed |= nv !== v
                    elseif v isa Dual || v isa Complex{<:Dual}
                        nv = zero(typeof(_strip_all_duals(v)))
                        tmp[i, j] = nv
                        changed |= nv !== v
                    elseif _has_duals(v)
                        if v isa Number
                            tmp[i, j] = zero(typeof(_strip_all_duals(v)))
                        end
                        changed = true
                    else
                        tmp[i, j] = v
                    end
                end
            finally
                imm_key !== nothing && delete!(st.imm_active, imm_key)
            end
            if imm_key !== nothing
                cached_after = get(st.imm_memo, imm_key, nothing)
                if cached_after !== nothing
                    out_c = cached_after[1]
                    out_c === x && return x
                    _fill_array!(parent(out_c), tmp, tmp)
                    return out_c
                end
            end
            if !changed && !(!_is_open_scalar_type(E) && _strip_type(g, E) !== E)
                imm_key !== nothing && (st.imm_memo[imm_key] = (x, false))
                return x
            end
            out_arr = _is_open_scalar_type(E) ? tmp : _narrow_conflict_array(tmp, T0)
            out = _wrap_tri_sym_hess(x, out_arr)
            st.changes += 1
            imm_key !== nothing && (st.imm_memo[imm_key] = (out, true))
            return out
        end
    end
    d_new = _map_duals(g, p, state)
    return d_new === p ? x : _wrap_tri_sym_hess(x, d_new)
end

function _map_triangular(
        g::G,
        x::Union{
            LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
            LinearAlgebra.UnitUpperTriangular, LinearAlgebra.UnitLowerTriangular,
        },
        state,
    ) where {G}
    return _map_tri_sym_hess_wrapper(g, x, state)
end

function _map_sparse_csc(g::G, x, state) where {G}
    nz_new = _map_duals(g, getfield(x, :nzval), state)
    nz_new === getfield(x, :nzval) && return x
    return typeof(x).name.wrapper(
        size(x, 1), size(x, 2), copy(getfield(x, :colptr)), copy(getfield(x, :rowval)), nz_new
    )
end

function _map_sym_herm(
        g::G, x::Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}, state,
    ) where {G}
    return _map_tri_sym_hess_wrapper(g, x, state)
end

function _map_adj_trans(
        g::G, x::Union{LinearAlgebra.Adjoint, LinearAlgebra.Transpose}, state,
    ) where {G}
    d_new = _map_duals(g, parent(x), state)
    d_new === parent(x) && return x
    return x isa LinearAlgebra.Adjoint ? LinearAlgebra.Adjoint(d_new) :
        LinearAlgebra.Transpose(d_new)
end

function _map_upper_hessenberg(g::G, x::LinearAlgebra.UpperHessenberg, state) where {G}
    return _map_tri_sym_hess_wrapper(g, x, state)
end

function _map_bidiagonal(g::G, x::LinearAlgebra.Bidiagonal, state) where {G}
    dv_new = _map_duals(g, x.dv, state)
    ev_new = _map_duals(g, x.ev, state)
    dv_new === x.dv && ev_new === x.ev && return x
    return LinearAlgebra.Bidiagonal(dv_new, ev_new, Symbol(x.uplo))
end

function _map_tridiagonal(g::G, x::LinearAlgebra.Tridiagonal, state) where {G}
    dl_new = _map_duals(g, x.dl, state)
    d_new = _map_duals(g, x.d, state)
    du_new = _map_duals(g, x.du, state)
    dl_new === x.dl && d_new === x.d && du_new === x.du && return x
    return LinearAlgebra.Tridiagonal(dl_new, d_new, du_new)
end

function _map_symtridiagonal(g::G, x::LinearAlgebra.SymTridiagonal, state) where {G}
    dv_new = _map_duals(g, x.dv, state)
    ev_new = _map_duals(g, x.ev, state)
    dv_new === x.dv && ev_new === x.ev && return x
    return LinearAlgebra.SymTridiagonal(dv_new, ev_new)
end

function _map_sparse_vec(g::G, x, state) where {G}
    nz_new = _map_duals(g, getfield(x, :nzval), state)
    nz_new === getfield(x, :nzval) && return x
    return typeof(x).name.wrapper(length(x), copy(getfield(x, :nzind)), nz_new)
end

function _map_reshaped(g::G, x::Base.ReshapedArray, state) where {G}
    p = parent(x)
    p_new = _map_duals(g, p, state)
    return p_new === p ? x : reshape(p_new, size(x))
end

function _map_permuted_dims(g::G, x::PermutedDimsArray, state) where {G}
    p = parent(x)
    p_new = _map_duals(g, p, state)
    return p_new === p ? x : PermutedDimsArray(p_new, _permuted_dims_perm(x))
end

_leaf_target_dual(::StripDual{D}) where {D} = D
_leaf_target_dual(::RetagDual{T, D}) where {T, D} = D
_leaf_target_dual(::Any) = nothing

function _subarray_shape(template::SubArray, p_size::Tuple)
    t_inds = template.indices
    parent_dims = Int[]
    new_inds = Vector{Any}(undef, length(t_inds))
    k = 1
    for i in eachindex(t_inds)
        idx = t_inds[i]
        if idx isa Int
            push!(parent_dims, 1)
            new_inds[i] = 1
        elseif idx isa AbstractArray{<:CartesianIndex}
            idx_ndims = ndims(idx)
            sub_dims = ntuple(d -> p_size[k + d - 1], idx_ndims)
            k += idx_ndims
            n_el = prod(sub_dims)
            N = length(eltype(idx))
            if N >= 1
                push!(parent_dims, n_el)
                for _ in 2:N
                    push!(parent_dims, 1)
                end
            end
            raw_ci = N == 0 ? fill(CartesianIndex(), n_el) :
                [CartesianIndex(j, ntuple(_ -> 1, Val(N - 1))...) for j in 1:n_el]
            shaped_ci = idx_ndims == 1 ? raw_ci : reshape(raw_ci, sub_dims)
            new_inds[i] = (
                    (idx isa Array) || (idx isa StaticArray && size(idx) == sub_dims)
                ) ? convert(typeof(idx), shaped_ci) : shaped_ci
        else
            idx_ndims = ndims(idx)
            sub_dims = ntuple(d -> p_size[k + d - 1], idx_ndims)
            k += idx_ndims
            sz = prod(sub_dims)
            push!(parent_dims, sz)
            new_inds[i] = if nameof(typeof(idx)) === :Slice
                (:)
            elseif idx isa Base.OneTo
                convert(typeof(idx), Base.OneTo(sz))
            elseif idx isa UnitRange
                convert(typeof(idx), 1:sz)
            elseif idx isa StepRange
                convert(typeof(idx), 1:1:sz)
            elseif idx isa AbstractUnitRange && idx == axes(parent(template), i)
                (:)
            elseif idx isa AbstractVector
                cand = collect(1:sz)
                (idx isa Array || (idx isa StaticArray && length(idx) == sz)) ?
                    convert(typeof(idx), cand) : cand
            elseif idx isa AbstractArray
                cand = reshape(collect(1:sz), sub_dims)
                (idx isa Array || (idx isa StaticArray && size(idx) == sub_dims)) ?
                    convert(typeof(idx), cand) : cand
            else
                1:sz
            end
        end
    end
    return parent_dims, new_inds
end

@inline function _sparse_csc_lookup(sp, ri::Int, ci::Int)
    cp = getfield(sp, :colptr)
    rv = getfield(sp, :rowval)
    nz = getfield(sp, :nzval)
    lo = cp[ci]
    hi = cp[ci + 1] - 1
    lo <= hi || return (false, nothing)
    pos = searchsortedfirst(view(rv, lo:hi), ri)
    ptr = lo + pos - 1
    return (ptr <= hi && rv[ptr] == ri) ? (true, nz[ptr]) : (false, nothing)
end

@inline function _sparse_vec_lookup(sv, ri::Int)
    ni = getfield(sv, :nzind)
    nz = getfield(sv, :nzval)
    pos = searchsortedfirst(ni, ri)
    return (pos <= length(ni) && ni[pos] == ri) ? (true, nz[pos]) : (false, nothing)
end

function _map_subarray(g::G, x::SubArray, state) where {G}
    if _static_dual_type(x) === Any && !_has_duals(x) && (
            _is_open_scalar_type(eltype(x)) || _strip_type(g, eltype(x)) === eltype(x)
        )
        return x
    end
    p = parent(x)
    D = _leaf_target_dual(g)
    if D !== nothing
        d_p = _dual_zero(p)
        if d_p isa _UnorderableDual || (d_p isa Dual && _safe_promote_dual(D, typeof(d_p)) !== D)
            st = state === nothing ? _MapState() : state
            imm_key = _imm_key!(st.slot, x, st.intern)
            if imm_key !== nothing
                cached = get(st.imm_memo, imm_key, nothing)
                if cached !== nothing
                    st.slot[] = nothing
                    cached_out, cached_changed = cached
                    cached_changed && (st.changes += 1)
                    return cached_out
                end
                if imm_key in st.imm_active
                    st.slot[] = nothing
                    if !_has_duals(x)
                        st.imm_memo[imm_key] = (x, false)
                        return x
                    end
                    out_cyc = if any(ax -> first(ax) != 1, axes(x))
                        similar(x, _is_open_scalar_type(eltype(x)) ? eltype(x) : Any)
                    else
                        parent_dims, new_inds = _subarray_shape(x, size(x))
                        cyc_parent = similar(Array{_is_open_scalar_type(eltype(x)) ? eltype(x) : Any}, parent_dims...)
                        view(cyc_parent, new_inds...)
                    end
                    st.changes += 1
                    st.imm_memo[imm_key] = (out_cyc, true)
                    return out_cyc
                end
                push!(st.imm_roots, st.slot[])
                st.slot[] = nothing
                push!(st.imm_active, imm_key)
            end
            tmp = similar(Array{_is_open_scalar_type(eltype(x)) ? eltype(x) : Any}, size(x))
            changed = false
            T0 = _scalar_proto_type(D)
            safe_union_p = _has_union_sparse_or_la_parent(p)
            try
                if safe_union_p
                    inds_x = x.indices
                    for (ti, I) in zip(eachindex(tmp), CartesianIndices(axes(x)))
                        coords = _subarray_parent_coords(inds_x, Tuple(I))
                        st_e, val_e = _safe_stored_coords(p, coords)
                        st_e == Int8(-1) && continue
                        v = st_e == Int8(2) ? val_e : (st_e == Int8(1) ? one(T0) : zero(T0))
                        nv = _map_duals(g, v, st)
                        tmp[ti] = nv
                        changed |= nv !== v
                    end
                else
                    for (ti, i) in zip(eachindex(tmp), eachindex(x))
                        isassigned(x, i) || continue
                        v = x[i]
                        nv = _map_duals(g, v, st)
                        tmp[ti] = nv
                        changed |= nv !== v
                    end
                end
            finally
                imm_key !== nothing && delete!(st.imm_active, imm_key)
            end
            if imm_key !== nothing
                cached_after = get(st.imm_memo, imm_key, nothing)
                if cached_after !== nothing
                    out_c = cached_after[1]
                    out_c === x && return x
                    for (oi, ti, i) in zip(eachindex(out_c), eachindex(tmp), eachindex(x))
                        (safe_union_p || isassigned(x, i)) || continue
                        isassigned(tmp, ti) || continue
                        out_c[oi] = tmp[ti]
                    end
                    return out_c
                end
            end
            if !changed && !(
                    !_is_open_scalar_type(eltype(x)) && _strip_type(g, eltype(x)) !== eltype(x)
                )
                imm_key !== nothing && (st.imm_memo[imm_key] = (x, false))
                return x
            end
            out_arr = _is_open_scalar_type(eltype(x)) ? tmp : _narrow_conflict_array(tmp, T0)
            if any(ax -> first(ax) != 1, axes(x))
                out_s = similar(x, eltype(out_arr))
                for (oi, ti) in zip(eachindex(out_s), eachindex(out_arr))
                    isassigned(out_arr, ti) || continue
                    out_s[oi] = out_arr[ti]
                end
                st.changes += 1
                imm_key !== nothing && (st.imm_memo[imm_key] = (out_s, true))
                return out_s
            end
            parent_dims, new_inds = _subarray_shape(x, size(out_arr))
            out_parent = Tuple(parent_dims) == size(out_arr) ? out_arr :
                reshape(out_arr, parent_dims...)
            out = view(out_parent, new_inds...)
            st.changes += 1
            imm_key !== nothing && (st.imm_memo[imm_key] = (out, true))
            return out
        end
    end
    p_new = _map_duals(g, p, state)
    return p_new === p ? x : view(p_new, x.indices...)
end

@inline function _is_twice_precision_type(::Type{T}) where {T}
    return hasfield(T, :hi) && hasfield(T, :lo) && nameof(T) === :TwicePrecision
end

function _map_twice_precision(g::G, r, state) where {G}
    hi = getfield(r, :hi)
    lo = getfield(r, :lo)
    hi_new = _map_duals(g, hi, state)
    lo_new = _map_duals(g, lo, state)
    return (hi_new === hi && lo_new === lo) ? r : typeof(r).name.wrapper(hi_new, lo_new)
end

function _map_range(g::G, x::LinRange, state) where {G}
    s_new = _map_duals(g, x.start, state)
    e_new = _map_duals(g, x.stop, state)
    return (s_new === x.start && e_new === x.stop) ? x : LinRange(s_new, e_new, x.len)
end

function _map_range(g::G, x::UnitRange, state) where {G}
    s_new = _map_duals(g, x.start, state)
    e_new = _map_duals(g, x.stop, state)
    (s_new === x.start && e_new === x.stop) && return x
    e_pad = (
            !isempty(x) && (
                _strip_all_duals(s_new) isa AbstractFloat ||
                _strip_all_duals(e_new) isa AbstractFloat
            )
        ) ? e_new + oftype(e_new, 0.5) : e_new
    return UnitRange(s_new, e_pad)
end

function _map_range(g::G, x::StepRangeLen, state) where {G}
    r_new = _is_twice_precision_type(typeof(x.ref)) ?
        _map_twice_precision(g, x.ref, state) : _map_duals(g, x.ref, state)
    st_new = _is_twice_precision_type(typeof(x.step)) ?
        _map_twice_precision(g, x.step, state) : _map_duals(g, x.step, state)
    return (r_new === x.ref && st_new === x.step) ? x :
        StepRangeLen(r_new, st_new, x.len, x.offset)
end

function _map_range(g::G, x::StepRange, state) where {G}
    s_new = _map_duals(g, x.start, state)
    st_new = _map_duals(g, x.step, state)
    e_new = _map_duals(g, x.stop, state)
    (s_new === x.start && st_new === x.step && e_new === x.stop) && return x
    if s_new isa AbstractFloat || st_new isa AbstractFloat || e_new isa AbstractFloat
        return StepRangeLen(s_new, st_new, length(x))
    end
    e_pad = (
            !isempty(x) && (
                _strip_all_duals(s_new) isa AbstractFloat ||
                _strip_all_duals(st_new) isa AbstractFloat ||
                _strip_all_duals(e_new) isa AbstractFloat
            )
        ) ? e_new + oftype(e_new, st_new / 2) : e_new
    return StepRange{typeof(s_new), typeof(st_new)}(s_new, st_new, e_pad)
end

function _map_structured_array(g::G, x, state) where {G}
    x isa LinearAlgebra.Diagonal && return _map_diagonal(g, x, state)
    if x isa Union{
            LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
            LinearAlgebra.UnitUpperTriangular, LinearAlgebra.UnitLowerTriangular,
        }
        return _map_triangular(g, x, state)
    end
    if x isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}
        return _map_sym_herm(g, x, state)
    end
    if x isa Union{LinearAlgebra.Adjoint, LinearAlgebra.Transpose}
        return _map_adj_trans(g, x, state)
    end
    x isa LinearAlgebra.UpperHessenberg && return _map_upper_hessenberg(g, x, state)
    x isa LinearAlgebra.Bidiagonal && return _map_bidiagonal(g, x, state)
    x isa LinearAlgebra.Tridiagonal && return _map_tridiagonal(g, x, state)
    x isa LinearAlgebra.SymTridiagonal && return _map_symtridiagonal(g, x, state)
    x isa Base.ReshapedArray && return _map_reshaped(g, x, state)
    x isa PermutedDimsArray && return _map_permuted_dims(g, x, state)
    x isa SubArray && return _map_subarray(g, x, state)
    x isa Union{LinRange, UnitRange, StepRangeLen, StepRange} && return _map_range(g, x, state)
    _is_sparse_csc(x) && return _map_sparse_csc(g, x, state)
    return _map_sparse_vec(g, x, state)
end

function _strip_tag_cleared(g, out)
    g isa StripDual || return true
    D = typeof(g).parameters[1]
    d_out = _dual_zero(out)
    d_out isa _UnorderableDual && return false
    return !(d_out isa Dual && _same_tag(zero(D), d_out))
end

function _is_array_partition(x)
    return nameof(typeof(x)) === :ArrayPartition && hasfield(typeof(x), :x)
end

function _is_vector_of_array(x)
    return nameof(typeof(x)) === :VectorOfArray && hasfield(typeof(x), :u)
end

function _is_self_aliasing_array_buf(x, buf)
    buf isa Base.ReshapedArray && parent(buf) === x && return true
    buf isa SubArray && parent(buf) === x && return true
    x isa AbstractArray && buf === x && return true
    return false
end

function _accept_custom_mapped(g, x, out)
    return typeof(out).name.wrapper === typeof(x).name.wrapper && _strip_tag_cleared(g, out)
end

function _map_array_partition(g::G, x, state) where {G}
    st = state === nothing ? _MapState() : state
    tx = getfield(x, :x)
    c0 = st.changes
    tx_new = _map_duals(g, tx, st)
    if tx_new === tx && st.changes == c0
        return x
    end
    st.changes == c0 && (st.changes += 1)
    return typeof(x).name.wrapper(tx_new)
end

function _map_duals(g::G, x::AbstractArray{<:Dual}, state = nothing) where {G}
    _is_array_partition(x) && return _map_array_partition(g, x, state)
    _is_structured_array(x) && return _map_structured_array(g, x, state)
    if !_is_builtin_array(x)
        if !_is_array_partition(x) && SciMLStructures.isscimlstructure(x)
            sciml_out = _map_sciml(g, x, state)
            if sciml_out !== x && _strip_tag_cleared(g, sciml_out)
                return sciml_out
            end
        end
        imm_key = nothing
        if state !== nothing
            if ismutable(x)
                if haskey(state.memo, x)
                    cached = state.memo[x]
                    cached !== x && (state.changes += 1)
                    return cached
                end
            elseif !isbitstype(typeof(x))
                imm_key = _imm_key!(state.slot, x, state.intern)
                if imm_key !== nothing
                    cached = get(state.imm_memo, imm_key, nothing)
                    if cached !== nothing
                        state.slot[] = nothing
                        cached_out, cached_changed = cached
                        cached_changed && (state.changes += 1)
                        return cached_out
                    end
                    push!(state.imm_roots, state.slot[])
                    state.slot[] = nothing
                end
            end
        end
        out = isbitstype(eltype(x)) ? map(g, x) : _map_nonbits_dual_array(g, x)
        if typeof(out).name.wrapper !== typeof(x).name.wrapper && isbitstype(eltype(x))
            bc = broadcast(g, x)
            if typeof(bc).name.wrapper === typeof(x).name.wrapper && size(bc) == size(x)
                out = bc
            elseif ArrayInterface.can_setindex(x)
                R = typeof(g(zero(eltype(x))))
                sim = similar(x, R)
                if typeof(sim).name.wrapper === typeof(x).name.wrapper && size(sim) == size(x)
                    map!(g, sim, x)
                    out = sim
                end
            end
        end
        if !_accept_custom_mapped(g, x, out)
            if state !== nothing
                ismutable(x) && (state.memo[x] = x)
                imm_key !== nothing && (state.imm_memo[imm_key] = (x, false))
            end
            return x
        end
        if state !== nothing
            state.changes += 1
            ismutable(x) && (state.memo[x] = out)
            imm_key !== nothing && (state.imm_memo[imm_key] = (out, true))
        end
        return out
    end
    if isbitstype(eltype(x))
        if state === nothing || isbitstype(typeof(x))
            state !== nothing && (state.changes += 1)
            return map(g, x)
        end
        state.changes += 1
        if ismutable(x)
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
        RT = Core.Compiler.return_type(map, Tuple{G, typeof(x)})
        if isconcretetype(RT)
            return _imm_memo_call(v -> (map(g, v), true), state, x)::RT
        end
        return _imm_memo_call(v -> (map(g, v), true), state, x)
    end
    state === nothing && return _map_nonbits_dual_array(g, x)
    state.changes += 1
    if ismutable(x)
        return get!(state.memo, x) do
            _map_nonbits_dual_array(g, x)
        end
    end
    if !isbitstype(typeof(x))
        return _imm_memo_call(v -> (_map_nonbits_dual_array(g, v), true), state, x)
    end
    return _map_nonbits_dual_array(g, x)
end

function _map_nonbits_complex_dual_array(
        g::G, x::AbstractArray{Complex{D}}
    ) where {G, D <: Dual}
    mg = _MapComplex(g)
    x isa StaticArray && !ismutable(x) && return map(mg, x)
    R = isconcretetype(D) ? Complex{typeof(g(zero(D)))} : Complex
    out = ArrayInterface.can_setindex(x) ? similar(x, R) : similar(Array{R}, axes(x))
    for i in eachindex(x)
        isassigned(x, i) || continue
        out[i] = mg(x[i])
    end
    return out
end

function _map_duals(g::G, x::Array{Complex{D}, N}, state = nothing) where {G, D <: Dual, N}
    mg = _MapComplex(g)
    if isbitstype(D)
        state === nothing && return map(mg, x)
        state.changes += 1
        R = Complex{typeof(g(zero(D)))}
        return get!(state.memo, x) do
            map(mg, x)
        end::Array{R, N}
    end
    state === nothing && return _map_nonbits_complex_dual_array(g, x)
    state.changes += 1
    isconcretetype(D) ||
        return get!(() -> _map_nonbits_complex_dual_array(g, x), state.memo, x)
    R = Complex{typeof(g(zero(D)))}
    return get!(state.memo, x) do
        _map_nonbits_complex_dual_array(g, x)
    end::Array{R, N}
end

function _map_duals(g::G, x::AbstractArray{Complex{D}}, state = nothing) where {G, D <: Dual}
    _is_array_partition(x) && return _map_array_partition(g, x, state)
    _is_structured_array(x) && return _map_structured_array(g, x, state)
    mg = _MapComplex(g)
    if !_is_builtin_array(x)
        if !_is_array_partition(x) && SciMLStructures.isscimlstructure(x)
            sciml_out = _map_sciml(g, x, state)
            if sciml_out !== x && _strip_tag_cleared(g, sciml_out)
                return sciml_out
            end
        end
        imm_key = nothing
        if state !== nothing
            if ismutable(x)
                if haskey(state.memo, x)
                    cached = state.memo[x]
                    cached !== x && (state.changes += 1)
                    return cached
                end
            elseif !isbitstype(typeof(x))
                imm_key = _imm_key!(state.slot, x, state.intern)
                if imm_key !== nothing
                    cached = get(state.imm_memo, imm_key, nothing)
                    if cached !== nothing
                        state.slot[] = nothing
                        cached_out, cached_changed = cached
                        cached_changed && (state.changes += 1)
                        return cached_out
                    end
                    push!(state.imm_roots, state.slot[])
                    state.slot[] = nothing
                end
            end
        end
        out = isbitstype(D) ? map(mg, x) : _map_nonbits_complex_dual_array(g, x)
        if typeof(out).name.wrapper !== typeof(x).name.wrapper && isbitstype(D)
            bc = broadcast(mg, x)
            if typeof(bc).name.wrapper === typeof(x).name.wrapper && size(bc) == size(x)
                out = bc
            elseif ArrayInterface.can_setindex(x)
                R = Complex{typeof(g(zero(D)))}
                sim = similar(x, R)
                if typeof(sim).name.wrapper === typeof(x).name.wrapper && size(sim) == size(x)
                    map!(mg, sim, x)
                    out = sim
                end
            end
        end
        if !_accept_custom_mapped(g, x, out)
            if state !== nothing
                ismutable(x) && (state.memo[x] = x)
                imm_key !== nothing && (state.imm_memo[imm_key] = (x, false))
            end
            return x
        end
        if state !== nothing
            state.changes += 1
            ismutable(x) && (state.memo[x] = out)
            imm_key !== nothing && (state.imm_memo[imm_key] = (out, true))
        end
        return out
    end
    if isbitstype(D)
        if state === nothing || isbitstype(typeof(x))
            state !== nothing && (state.changes += 1)
            return map(mg, x)
        end
        state.changes += 1
        if ismutable(x)
            RT = Core.Compiler.return_type(map, Tuple{_MapComplex{G}, typeof(x)})
            if isconcretetype(RT)
                return get!(state.memo, x) do
                    map(mg, x)
                end::RT
            end
            return get!(state.memo, x) do
                map(mg, x)
            end
        end
        RT = Core.Compiler.return_type(map, Tuple{_MapComplex{G}, typeof(x)})
        if isconcretetype(RT)
            return _imm_memo_call(v -> (map(mg, v), true), state, x)::RT
        end
        return _imm_memo_call(v -> (map(mg, v), true), state, x)
    end
    state === nothing && return _map_nonbits_complex_dual_array(g, x)
    state.changes += 1
    if ismutable(x)
        return get!(state.memo, x) do
            _map_nonbits_complex_dual_array(g, x)
        end
    end
    if !isbitstype(typeof(x))
        return _imm_memo_call(v -> (_map_nonbits_complex_dual_array(g, v), true), state, x)
    end
    return _map_nonbits_complex_dual_array(g, x)
end

function _map_readonly_array(g::G, arr, st::_MapState) where {G}
    c0 = st.changes
    if arr isa StaticArray && eltype(arr) === Any && isconcretetype(typeof(arr))
        vals = Vector{Any}(undef, length(arr))
        ro_changed = false
        idx = 1
        for i in eachindex(arr)
            v = arr[i]
            c_entry = st.changes
            nv = _map_duals(g, v, st)
            entry_changed = st.changes != c_entry ||
                ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
            vals[idx] = nv
            ro_changed |= entry_changed
            idx += 1
        end
        ro_changed && st.changes == c0 && (st.changes += 1)
        return ro_changed ? typeof(arr)(Tuple(vals)) : arr, ro_changed
    elseif eltype(arr) === Any
        out_arr = similar(Array{Any}, axes(arr))
        ro_changed = false
        for i in eachindex(arr)
            isassigned(arr, i) || continue
            v = arr[i]
            c_entry = st.changes
            nv = _map_duals(g, v, st)
            out_arr[i] = nv
            ro_changed |= st.changes != c_entry ||
                ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
        end
        ro_changed && st.changes == c0 && (st.changes += 1)
        return ro_changed ? out_arr : arr, ro_changed
    end
    out_m = map(v -> _map_duals(g, v, st), arr)
    narrowed = !_is_open_scalar_type(eltype(arr)) && _strip_type(g, eltype(arr)) !== eltype(arr)
    ro_changed = narrowed || st.changes != c0 ||
        !(_static_dual_type(arr) === Any && _same_elements(out_m, arr))
    ro_changed && st.changes == c0 && (st.changes += 1)
    return ro_changed ? out_m : arr, ro_changed
end

function _map_duals(g::G, x::AbstractArray, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    _is_array_partition(x) && return _map_array_partition(g, x, state)
    _is_structured_array(x) && return _map_structured_array(g, x, state)
    if !_is_builtin_array(x) && !_is_array_partition(x) && SciMLStructures.isscimlstructure(x)
        sciml_out = _map_sciml(g, x, state)
        if sciml_out !== x && _strip_tag_cleared(g, sciml_out)
            return sciml_out
        end
    end
    !_is_dense_indexable(x) && _is_open_scalar_type(eltype(x)) && !_has_duals(x) && return x
    if state !== nothing && ismutable(x)
        if haskey(state.memo, x)
            cached = state.memo[x]
            cached !== x && (state.changes += 1)
            return cached
        end
        if x in state.active
            if !_has_duals(x)
                state.memo[x] = x
                return x
            end
            out = _alloc_cyclic_container(g, x)
            state.changes += 1
            state.memo[x] = out
            return out
        end
    end
    st = state === nothing ? _MapState() : state
    # Immutable containers (e.g. `SVector{2, Real}`, `SVector{1, Any}`) must not pass
    # through mutable `similar`, and `IdDict` hashes immutable values recursively.
    if !ArrayInterface.can_setindex(x)
        if !ismutable(x) && !isbitstype(typeof(x))
            if x isa StaticArray && fieldcount(typeof(x)) == 1 &&
                    hasfield(typeof(x), :data) && getfield(x, :data) isa Tuple
                return _imm_memo_call(v -> _map_readonly_array(g, v, st), st, x)
            end
            imm_key = _imm_key!(st.slot, x, st.intern)
            if imm_key === nothing
                out, _ = _map_readonly_array(g, x, st)
                return out
            end
            cached = get(st.imm_memo, imm_key, nothing)
            if cached !== nothing
                st.slot[] = nothing
                cached_out, cached_changed = cached
                cached_changed && (st.changes += 1)
                return cached_out
            end
            if imm_key in st.imm_active
                st.slot[] = nothing
                if !_has_duals(x)
                    st.imm_memo[imm_key] = (x, false)
                    return x
                end
                out_cyc = _alloc_cyclic_container(g, x)
                st.changes += 1
                st.imm_memo[imm_key] = (out_cyc, true)
                return out_cyc
            end
            push!(st.imm_roots, st.slot[])
            st.slot[] = nothing
            push!(st.imm_active, imm_key)
            out_ro, ro_changed = try
                _map_readonly_array(g, x, st)
            finally
                delete!(st.imm_active, imm_key)
            end
            cached_after = get(st.imm_memo, imm_key, nothing)
            if cached_after !== nothing
                out_c = cached_after[1]
                out_c === x && return x
                return _fill_array!(out_c, out_ro, x)
            end
            if !_is_builtin_array(x) && ro_changed && !_accept_custom_mapped(g, x, out_ro)
                st.imm_memo[imm_key] = (x, false)
                return x
            end
            st.imm_memo[imm_key] = (out_ro, ro_changed)
            return out_ro
        end
        out, ro_changed = _map_readonly_array(g, x, st)
        if !_is_builtin_array(x) && ro_changed && !_accept_custom_mapped(g, x, out)
            ismutable(x) && (st.memo[x] = x)
            return x
        end
        ismutable(x) && (st.memo[x] = ro_changed ? out : x)
        return out
    end
    is_mut = ismutable(x)
    imm_key = nothing
    if is_mut
        push!(st.active, x)
    elseif !isbitstype(typeof(x))
        imm_key = _imm_key!(st.slot, x, st.intern)
        if imm_key !== nothing
            cached = get(st.imm_memo, imm_key, nothing)
            if cached !== nothing
                st.slot[] = nothing
                cached_out, cached_changed = cached
                cached_changed && (st.changes += 1)
                return cached_out
            end
            if imm_key in st.imm_active
                st.slot[] = nothing
                if !_has_duals(x)
                    st.imm_memo[imm_key] = (x, false)
                    return x
                end
                out = _alloc_cyclic_container(g, x)
                st.changes += 1
                st.imm_memo[imm_key] = (out, true)
                return out
            end
            push!(st.imm_roots, st.slot[])
            st.slot[] = nothing
            push!(st.imm_active, imm_key)
        end
    end
    tmp = similar(x, _is_open_scalar_type(eltype(x)) ? eltype(x) : Any)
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
        if is_mut
            delete!(st.active, x)
        elseif imm_key !== nothing
            delete!(st.imm_active, imm_key)
        end
    end
    if is_mut
        if haskey(st.memo, x)
            out = st.memo[x]
            out === x && return x
            return _fill_array!(out, tmp, x)
        end
    elseif imm_key !== nothing
        cached = get(st.imm_memo, imm_key, nothing)
        if cached !== nothing
            out = cached[1]
            out === x && return x
            return _fill_array!(out, tmp, x)
        end
    end
    if !changed
        if !_is_open_scalar_type(eltype(x)) && _strip_type(g, eltype(x)) !== eltype(x)
            st.changes += 1
        else
            if is_mut
                st.memo[x] = x
            elseif imm_key !== nothing
                st.imm_memo[imm_key] = (x, false)
            end
            return x
        end
    end
    out = _is_open_scalar_type(eltype(x)) ? tmp : _narrow_array(x, tmp, _strip_type(g, eltype(x)), eltype(x))
    if !_is_builtin_array(x) && !_accept_custom_mapped(g, x, out)
        if is_mut
            st.memo[x] = x
        elseif imm_key !== nothing
            st.imm_memo[imm_key] = (x, false)
        end
        return x
    end
    if is_mut
        st.memo[x] = out
    elseif imm_key !== nothing
        st.changes += 1
        st.imm_memo[imm_key] = (out, true)
    end
    return out
end

@noinline function _map_large_tuple(
        g::G, @nospecialize(x::Tuple), state, memo = Base.IdDict{Any, Any}()
    ) where {G}
    haskey(memo, x) && return memo[x]
    if sizeof(x) <= 256
        out = _map_duals(g, x, state)
        memo[x] = out
        return out
    end
    vals = Vector{Any}(undef, length(x))
    for i in eachindex(x)
        v = x[i]
        vals[i] = v isa Tuple && isbitstype(typeof(v)) && sizeof(v) > 256 ?
            _map_large_tuple(g, v, state, memo) : _map_duals(g, v, state)
    end
    out = Tuple(vals)
    memo[x] = out
    return out
end

@inline function _map_tuple_elems(g::G, x::Tuple{T, T}, st::_MapState) where {G, T}
    a, b = x
    ma = _map_duals(g, a, st)
    mb = b === a ? ma : _map_duals(g, b, st)
    return (ma, mb)
end
@inline function _map_tuple_elems(g::G, x::Tuple, st::_MapState) where {G}
    return map(v -> _map_duals(g, v, st), x)
end

Base.@assume_effects :foldable function _is_deep_nonbits_tuple(::Type{T}, rem::Int = 2) where {T}
    isbitstype(T) && return false
    if T <: Tuple
        isconcretetype(T) || return true
        rem <= 0 && return true
        for i in 1:fieldcount(T)
            _is_deep_nonbits_tuple(fieldtype(T, i), rem - 1) && return true
        end
        return false
    elseif T <: NamedTuple
        isconcretetype(T) || return true
        return _is_deep_nonbits_tuple(T.parameters[2], rem)
    end
    return false
end

function _map_tuple_elems_dyn(g::G, @nospecialize(x), st::_MapState) where {G}
    n = nfields(x)
    vals = Vector{Any}(undef, n)
    changed = false
    for i in 1:n
        v = getfield(x, i)
        dup = 0
        if n <= 8
            for j in 1:(i - 1)
                if v === getfield(x, j)
                    dup = j
                    break
                end
            end
        elseif i > 1 && v === getfield(x, i - 1)
            dup = i - 1
        end
        if dup > 0
            vals[i] = vals[dup]
        else
            c_entry = st.changes
            nv = if v isa Tuple && !isbitstype(typeof(v))
                _map_nonbits_tuple(g, v, st)
            elseif v isa NamedTuple && !isbitstype(typeof(v))
                _map_nonbits_namedtuple(g, v, st)
            else
                _map_duals(g, v, st)
            end
            vals[i] = nv
            changed |= st.changes != c_entry ||
                ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
        end
    end
    return vals, changed
end

function _map_nonbits_tuple(g::G, @nospecialize(x::Tuple), st::_MapState) where {G}
    key = _imm_key!(st.slot, x, st.intern)
    if key !== nothing
        cached = get(st.imm_memo, key, nothing)
        if cached !== nothing
            st.slot[] = nothing
            cached_out, cached_changed = cached
            cached_changed && (st.changes += 1)
            return cached_out
        end
        push!(st.imm_roots, st.slot[])
        st.slot[] = nothing
    end
    c0 = st.changes
    vals, changed = _map_tuple_elems_dyn(g, x, st)
    out = if !changed
        x
    else
        st.changes == c0 && (st.changes += 1)
        Tuple(vals)
    end
    key !== nothing && (st.imm_memo[key] = (out, changed))
    return out
end

function _map_duals(g::G, x::Tuple, state = nothing) where {G}
    D = _static_dual_type(x)
    D === Nothing && return x
    if isbitstype(typeof(x))
        sizeof(x) > 1024 && return _map_large_tuple(g, x, state)
        return map(v -> _map_duals(g, v, state), x)
    end
    if state === nothing
        if D === Any || sizeof(x) > 256 || _is_deep_nonbits_tuple(typeof(x))
            return _map_nonbits_tuple(g, x, _MapState())
        elseif nfields(x) > 1
            return let st = _MapState()
                _map_tuple_elems(g, x, st)
            end
        end
        return map(v -> _map_duals(g, v, nothing), x)
    end
    (D === Any || sizeof(x) > 256 || _is_deep_nonbits_tuple(typeof(x))) &&
        return _map_nonbits_tuple(g, x, state)
    return _map_tuple_elems(g, x, state)
end

function _map_nonbits_namedtuple(g::G, @nospecialize(x::NamedTuple), st::_MapState) where {G}
    key = _imm_key!(st.slot, x, st.intern)
    if key !== nothing
        cached = get(st.imm_memo, key, nothing)
        if cached !== nothing
            st.slot[] = nothing
            cached_out, cached_changed = cached
            cached_changed && (st.changes += 1)
            return cached_out
        end
        push!(st.imm_roots, st.slot[])
        st.slot[] = nothing
    end
    c0 = st.changes
    vals, changed = _map_tuple_elems_dyn(g, x, st)
    out = if !changed
        x
    else
        st.changes == c0 && (st.changes += 1)
        n = length(vals)
        tv = Tuple(vals)
        names = keys(x)
        if !isconcretetype(typeof(x).parameters[2])
            if all(i -> vals[i] isa fieldtype(typeof(x), i), 1:n)
                typeof(x)(tv)
            else
                NT_stripped = _strip_type(g, typeof(x))
                if NT_stripped isa DataType && isconcretetype(NT_stripped) &&
                        all(i -> vals[i] isa fieldtype(NT_stripped, i), 1:n)
                    NT_stripped(tv)
                else
                    NamedTuple{names}(tv)
                end
            end
        else
            NamedTuple{names}(tv)
        end
    end
    key !== nothing && (st.imm_memo[key] = (out, changed))
    return out
end

function _map_duals(g::G, x::NamedTuple{names, T}, state = nothing) where {G, names, T}
    D = _static_dual_type(x)
    D === Nothing && return x
    if isbitstype(typeof(x))
        sizeof(x) > 1024 && return NamedTuple{names}(_map_large_tuple(g, Tuple(x), state))
        return map(v -> _map_duals(g, v, state), x)
    end
    if !isconcretetype(T)
        st_dyn = state === nothing ? _MapState() : state
        return _map_nonbits_namedtuple(g, x, st_dyn)
    end
    if state === nothing
        if sizeof(x) > 256 || _is_deep_nonbits_tuple(typeof(x))
            return _map_nonbits_namedtuple(g, x, _MapState())
        elseif nfields(x) > 1
            return let st_top = _MapState()
                NamedTuple{names}(_map_tuple_elems(g, Tuple(x), st_top))
            end
        end
        return map(v -> _map_duals(g, v, nothing), x)
    end
    (D === Any || sizeof(x) > 256 || _is_deep_nonbits_tuple(typeof(x))) &&
        return _map_nonbits_namedtuple(g, x, state)
    return NamedTuple{names}(_map_tuple_elems(g, Tuple(x), state))
end

function _widen_entry_valtype(entries)
    R = Union{}
    n = 0
    for e in entries
        T = typeof(e[2])
        if !(T <: R)
            R = n < 4 ? Union{R, T} : typejoin(R, T)
            n += 1
        end
    end
    return R
end

function _map_immutable_dict(g::G, d::Base.ImmutableDict, st::_MapState) where {G}
    K = keytype(d)
    V_in = valtype(d)
    if isempty(d)
        V_out = _strip_type(g, V_in)
        id_changed = V_out !== V_in
        id_changed && (st.changes += 1)
        return Base.ImmutableDict{K, V_out}(), id_changed
    end
    c0 = st.changes
    entries = Any[]
    id_changed = false
    for (k, v) in d
        c_entry = st.changes
        nv = _map_duals(g, v, st)
        entry_changed = st.changes != c_entry ||
            ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
        push!(entries, (k, nv))
        id_changed |= entry_changed
    end
    V_out = _strip_type(g, V_in)
    if !id_changed
        if !_is_open_scalar_type(V_in) && V_out !== V_in
            st.changes += 1
        else
            return d, false
        end
    else
        st.changes == c0 && (st.changes += 1)
    end
    if !_is_open_scalar_type(V_in) &&
            (_needs_concrete_narrow(V_in, V_out) || !all(e -> e[2] isa V_out, entries))
        V_out = _widen_entry_valtype(entries)
    end
    return _build_immutable_dict(K, V_out, entries), true
end

function _map_duals(g::G, x::Base.ImmutableDict, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    st = state === nothing ? _MapState() : state
    if !isbitstype(typeof(x))
        return _imm_memo_call(d -> _map_immutable_dict(g, d, st), st, x)
    end
    out, _ = _map_immutable_dict(g, x, st)
    return out
end

function _map_duals(g::G, x::AbstractDict, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    if !_is_builtin_dict(x)
        if SciMLStructures.isscimlstructure(x)
            sciml_out = _map_sciml(g, x, state)
            if sciml_out !== x
                return _strip_tag_cleared(g, sciml_out) ? sciml_out : x
            end
        end
        typeof(empty(x, keytype(x), valtype(x))).name.wrapper === typeof(x).name.wrapper || return x
    end
    if state !== nothing
        if haskey(state.memo, x)
            cached = state.memo[x]
            cached !== x && (state.changes += 1)
            return cached
        end
        if x in state.active
            if !_has_duals(x)
                state.memo[x] = x
                return x
            end
            out = _alloc_cyclic_container(g, x)
            state.changes += 1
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
        if !_is_open_scalar_type(V_in) && _strip_type(g, V_in) !== V_in
            st.changes += 1
        else
            st.memo[x] = x
            return x
        end
    end
    V_out = _strip_type(g, V_in)
    if !_is_open_scalar_type(V_in) &&
            (_needs_concrete_narrow(V_in, V_out) || !all(e -> e[2] isa V_out, entries))
        V_out = isempty(entries) ? V_out : _widen_entry_valtype(entries)
    end
    out = empty(x, keytype(x), V_out)
    _fill_dict!(out, entries)
    if !_is_builtin_dict(x) && !_accept_custom_mapped(g, x, out)
        st.memo[x] = x
        return x
    end
    st.memo[x] = out
    return out
end

function _map_duals(g::G, x::SciMLBase.DespecializedParameters, state = nothing) where {G}
    return SciMLBase.DespecializedParameters(_map_duals(g, SciMLBase.unwrap_parameters(x), state))
end

const FD_PORTIONS = (
    SciMLStructures.Tunable(), SciMLStructures.Initials(), SciMLStructures.Discrete(),
    SciMLStructures.Constants(), SciMLStructures.Caches(), SciMLStructures.Input(),
)

function _alloc_cyclic_placeholder(g::G, buf, st::_MapState, depth::Int = 0) where {G}
    if ismutable(buf) && haskey(st.memo, buf)
        return st.memo[buf]
    end
    if buf isa Dual
        return g(buf)
    elseif (buf isa AbstractArray || buf isa AbstractDict) && _has_duals(buf)
        return _alloc_cyclic_container(g, buf)
    elseif depth < 16 && buf isa Tuple && _has_duals(buf)
        return isbitstype(typeof(buf)) ? _map_duals(g, buf) :
            map(v -> _alloc_cyclic_placeholder(g, v, st, depth + 1), buf)
    elseif depth < 16 && buf isa NamedTuple && _has_duals(buf)
        return isbitstype(typeof(buf)) ? _map_duals(g, buf) :
            NamedTuple{keys(buf)}(
                map(v -> _alloc_cyclic_placeholder(g, v, st, depth + 1), values(buf))
            )
    end
    return buf
end

function _alloc_cyclic_sciml(g::G, x, st::_MapState) where {G}
    shell = x
    for portion in FD_PORTIONS
        hasmethod(SciMLStructures.canonicalize, Tuple{typeof(portion), typeof(shell)}) || continue
        buf, _, _ = SciMLStructures.canonicalize(portion, shell)
        buf === nothing && continue
        (buf === shell || buf === x) && continue
        pbuf = _alloc_cyclic_placeholder(g, buf, st)
        if hasmethod(SciMLStructures.replace, Tuple{typeof(portion), typeof(shell), typeof(pbuf)})
            cand = SciMLStructures.replace(portion, shell, pbuf)
            if cand !== shell && ismutable(cand)
                shell = cand
                continue
            end
        end
        if shell === x && pbuf !== buf &&
                hasmethod(SciMLStructures.replace, Tuple{typeof(portion), typeof(shell), typeof(buf)})
            cand2 = SciMLStructures.replace(portion, shell, buf)
            if cand2 !== shell && ismutable(cand2)
                shell = cand2
            end
        end
    end
    return shell
end

function _copy_const_field!(dst, src)
    dst === src && return true
    if dst isa AbstractArray && src isa AbstractArray &&
            ArrayInterface.can_setindex(dst) && axes(dst) == axes(src)
        _fill_array!(dst, src, src)
        return true
    elseif dst isa AbstractDict && src isa AbstractDict && ismutable(dst)
        empty!(dst)
        for (k, v) in src
            dst[k] = v
        end
        return true
    elseif dst isa Tuple && src isa Tuple && length(dst) == length(src)
        return all(i -> _copy_const_field!(dst[i], src[i]), 1:length(dst))
    elseif dst isa NamedTuple && src isa NamedTuple && keys(dst) === keys(src)
        return _copy_const_field!(Tuple(dst), Tuple(src))
    end
    return false
end

function _finish_mutable_sciml!(x, out, st::_MapState)
    if haskey(st.memo, x)
        shell = st.memo[x]
        if typeof(shell) === typeof(out) && ismutable(shell) && shell !== out
            ok = true
            for i in 1:fieldcount(typeof(out))
                isdefined(out, i) || continue
                v = getfield(out, i)
                if isconst(typeof(shell), i)
                    if !isdefined(shell, i)
                        ok = false
                        break
                    end
                    sf = getfield(shell, i)
                    sf === v && continue
                    if (isdefined(x, i) && sf === getfield(x, i)) || !_copy_const_field!(sf, v)
                        ok = false
                        break
                    end
                elseif !isdefined(shell, i) || getfield(shell, i) !== v
                    setfield!(shell, i, v)
                end
            end
            ok && return shell::typeof(out)
            st.memo[x] = x
            return x
        end
        st.memo[x] = x
        return x
    end
    st.memo[x] = out
    return out
end

function _map_imm_sciml(g::G, x, st::_MapState, ::Val{top}) where {G, top}
    imm_key = _imm_key!(st.slot, x, st.intern)
    if imm_key !== nothing
        if !top
            cached = get(st.imm_memo, imm_key, nothing)
            if cached !== nothing
                st.slot[] = nothing
                cached_out, cached_changed = cached
                cached_changed && (st.changes += 1)
                return cached_out
            end
            if imm_key in st.imm_active
                st.slot[] = nothing
                return x
            end
        end
        push!(st.imm_roots, st.slot[])
        st.slot[] = nothing
        push!(st.imm_active, imm_key)
    end
    c0 = st.changes
    out = try
        _map_portions(g, x, FD_PORTIONS, st)
    finally
        imm_key !== nothing && delete!(st.imm_active, imm_key)
    end
    changed = st.changes != c0 || out !== x
    changed && st.changes == c0 && (st.changes += 1)
    if !top && imm_key !== nothing
        st.imm_memo[imm_key] = (out, changed)
    end
    return out
end

function _map_duals(g::G, x::LinearAlgebra.UniformScaling, state = nothing) where {G}
    λ_new = _map_duals(g, x.λ, state)
    return λ_new === x.λ ? x : LinearAlgebra.UniformScaling(λ_new)
end

_map_duals(g::G, x, state = nothing) where {G} = _map_sciml(g, x, state)

function _map_sciml(g::G, x, state) where {G}
    SciMLStructures.isscimlstructure(x) && _has_duals(x) || return x
    # Keep `isbits` `SciMLStructures` (e.g. scalar/SVector structs) allocation-free.
    isbitstype(typeof(x)) && return _map_portions(g, x, FD_PORTIONS, state)
    # Bypass memo lookup for a top-level immutable call so return type inference stays
    # concrete while still sharing a `_MapState` across portions (e.g. `SP2(v, v)`).
    if state === nothing
        st = _MapState()
        ismutabletype(typeof(x)) || return _map_imm_sciml(g, x, st, Val(true))
        push!(st.active, x)
        out = try
            _map_portions(g, x, FD_PORTIONS, st)
        finally
            delete!(st.active, x)
        end
        return _finish_mutable_sciml!(x, out, st)
    end
    if ismutable(x)
        if haskey(state.memo, x)
            cached = state.memo[x]
            cached !== x && (state.changes += 1)
            return cached
        end
        if x in state.active
            shell = _alloc_cyclic_sciml(g, x, state)
            shell !== x && (state.changes += 1)
            state.memo[x] = shell
            return shell
        end
        push!(state.active, x)
        out_mut = try
            _map_portions(g, x, FD_PORTIONS, state)
        finally
            delete!(state.active, x)
        end
        return _finish_mutable_sciml!(x, out_mut, state)
    end
    return _map_imm_sciml(g, x, state, Val(false))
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
    is_active_cycle = state !== nothing && ismutable(x) && x in state.active
    (
        buf === nothing ||
            _is_self_aliasing_array_buf(x, buf) ||
            (buf === x && !is_active_cycle) ||
            !_has_duals(buf)
    ) && return x
    mapped = _map_duals(g, buf, state)
    if hasmethod(SciMLStructures.replace, Tuple{S, typeof(x), typeof(mapped)})
        return SciMLStructures.replace(portion, x, mapped)
    end
    (
        repack === nothing || ismutable(x) || (
            hasmethod(SciMLStructures.ismutablescimlstructure, Tuple{typeof(x)}) &&
                SciMLStructures.ismutablescimlstructure(x)
        )
    ) && return x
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
    rest isa Dual || return true
    d_x = _dual_zero(x)
    d_x isa Dual || return true
    return rest isa typeof(ForwardDiff.value(d_x)) ||
        !_has_dual_tag(_dual_tag(d_x), typeof(rest))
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

_set_f(prob, f) = @set prob.f = f
function _set_f(prob::ImmutableNonlinearProblem, f)
    return ImmutableNonlinearProblem{SciMLBase.isinplace(prob)}(
        f, prob.u0, prob.p, prob.problem_type; prob.kwargs...
    )
end

function _replace_u0_p(prob, u0, p)
    if p isa AbstractDict && prob.p isa AbstractDict
        newprob = u0 === prob.u0 ? prob : remake(prob; u0)
        return _set_p(newprob, p)
    end
    return remake(prob; u0, p)
end

struct _SafeTag{S} end
struct _SafeTagAfter{S, W} end

_is_nonstandard_tag(T) = !(T isa DataType && T <: ForwardDiff.Tag)

_has_symbol_tag(::Type{Dual{T, V, N}}) where {T, V, N} =
    _is_nonstandard_tag(T) || _has_symbol_tag(V)
_has_symbol_tag(::Type) = false

_tag_skeleton(::Type{Dual{T, V, N}}) where {T, V, N} = Dual{T, _tag_skeleton(V), 1}
_tag_skeleton(::Type) = Float64

struct _SanitizeSymbolTags{M}
    tag_map::M
end
_SanitizeSymbolTags() = _SanitizeSymbolTags(nothing)

_sanitized_tag(::_SanitizeSymbolTags{Nothing}, T, ::Type{V}) where {V} =
    typeof(ForwardDiff.Tag(_SafeTag{T}(), _tag_skeleton(V)))
function _sanitized_tag(s::_SanitizeSymbolTags{Base.IdDict{Any, Any}}, T, ::Type{V}) where {V}
    return get(s.tag_map, T) do
        typeof(ForwardDiff.Tag(_SafeTag{T}(), _tag_skeleton(V)))
    end
end

function (s::_SanitizeSymbolTags)(x::Dual{T, V, N}) where {T, V, N}
    v = s(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(s, Tuple(ForwardDiff.partials(x))))
    T_new = _is_nonstandard_tag(T) ? _sanitized_tag(s, T, typeof(v)) : T
    return Dual{T_new}(v, ps)
end
(::_SanitizeSymbolTags)(x) = x

function _collect_dual_types!(
        x, out::Base.IdSet{Any}, seen::Base.IdSet{Any},
        imm_seen::Base.IdSet{Any}, imm_roots::Vector{Any},
        slot::Ref{Any}, intern::Base.IdDict{Any, Int},
    )
    x === nothing && return nothing
    D = _static_dual_type(x)
    D === Nothing && return nothing
    if D !== Any && D !== _UnorderableDual
        push!(out, D)
        return nothing
    end
    if ismutable(x)
        x in seen && return nothing
        push!(seen, x)
    elseif isbitstype(typeof(x))
        D === _UnorderableDual || return nothing
    else
        imm_key = _imm_key!(slot, x, intern)
        if imm_key !== nothing
            if imm_key in imm_seen
                slot[] = nothing
                return nothing
            end
            push!(imm_roots, slot[])
            slot[] = nothing
            push!(imm_seen, imm_key)
        end
    end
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
                _collect_dual_types!(nz[ptr], out, seen, imm_seen, imm_roots, slot, intern)
            end
        end
    elseif x isa SubArray && _is_1d_sparse_vec_view(x)
        sv = parent(x)
        idx = x.indices[1]
        ni = getfield(sv, :nzind)
        nz = getfield(sv, :nzval)
        for ptr in eachindex(ni)
            row = ni[ptr]
            (idx isa Colon || row in idx) || continue
            _collect_dual_types!(nz[ptr], out, seen, imm_seen, imm_roots, slot, intern)
        end
    elseif x isa _TriSymHessWrapper
        _visit_tri_sym_hess(x) do v
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
            return false
        end
    elseif x isa SubArray && (parent(x) isa _LAStructuredParent || _has_union_sparse_or_la_parent(parent(x)))
        _visit_la_subarray(x) do v
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
            return false
        end
    elseif x isa AbstractArray && (
            _is_dense_indexable(x) ||
                x isa SubArray ||
                fieldcount(typeof(x)) == 0
        )
        for i in eachindex(x)
            isassigned(x, i) || continue
            _collect_dual_types!(x[i], out, seen, imm_seen, imm_roots, slot, intern)
        end
    elseif x isa AbstractDict
        for (k, v) in x
            _collect_dual_types!(k, out, seen, imm_seen, imm_roots, slot, intern)
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
        end
        if !_is_builtin_dict(x)
            for i in 1:fieldcount(typeof(x))
                isdefined(x, i) || continue
                _collect_dual_types!(getfield(x, i), out, seen, imm_seen, imm_roots, slot, intern)
            end
        end
    elseif x isa Core.SimpleVector
        for i in 1:length(x)
            isassigned(x, i) || continue
            _collect_dual_types!(x[i], out, seen, imm_seen, imm_roots, slot, intern)
        end
    else
        for i in 1:fieldcount(typeof(x))
            isdefined(x, i) || continue
            _collect_dual_types!(getfield(x, i), out, seen, imm_seen, imm_roots, slot, intern)
        end
    end
    return nothing
end

function _add_inner_tags!(::Type{Dual{T, V, N}}, ds::Base.IdSet{Any}) where {T, V, N}
    push!(ds, T)
    return _add_inner_tags!(V, ds)
end
_add_inner_tags!(::Type, ::Base.IdSet{Any}) = nothing

function _record_dual_tag_deps!(
        ::Type{Dual{T, V, N}}, deps::Base.IdDict{Any, Base.IdSet{Any}}
    ) where {T, V, N}
    if _is_nonstandard_tag(T)
        ds = get!(() -> Base.IdSet{Any}(), deps, T)
        _add_inner_tags!(V, ds)
    end
    return _record_dual_tag_deps!(V, deps)
end
_record_dual_tag_deps!(::Type, ::Base.IdDict{Any, Base.IdSet{Any}}) = nothing

function _tag_precedes(T_in, T_out)
    T_in === T_out && return false
    if T_in isa DataType && T_in <: ForwardDiff.Tag &&
            T_out isa DataType && T_out <: ForwardDiff.Tag
        D_prom = _safe_promote_dual(Dual{T_in, Float64, 1}, Dual{T_out, Float64, 1})
        return D_prom !== _UnorderableDual && D_prom <: Dual{T_out}
    end
    return true
end

function _resolve_safe_tag!(
        T, deps::Base.IdDict{Any, Base.IdSet{Any}},
        resolved::Base.IdDict{Any, Any}, visiting::Base.IdSet{Any},
    )
    haskey(resolved, T) && return resolved[T]
    T in visiting && return typeof(ForwardDiff.Tag(_SafeTag{T}(), Float64))
    push!(visiting, T)
    inner_resolved = Any[]
    W = Float64
    for dep in deps[T]
        dep === T && continue
        dep_tag = (_is_nonstandard_tag(dep) && haskey(deps, dep)) ?
            _resolve_safe_tag!(dep, deps, resolved, visiting) : dep
        push!(inner_resolved, dep_tag)
        W = Dual{dep_tag, W, 1}
    end
    delete!(visiting, T)
    T_cand = typeof(ForwardDiff.Tag(_SafeTag{T}(), W))
    ok = true
    for dep_tag in inner_resolved
        ok &= _tag_precedes(dep_tag, T_cand)
    end
    T_final = ok ? T_cand : typeof(ForwardDiff.Tag(_SafeTagAfter{T, W}(), W))
    resolved[T] = T_final
    return T_final
end

function _build_sanitizer(objs...)
    dtypes = Base.IdSet{Any}()
    seen = Base.IdSet{Any}()
    imm_seen = Base.IdSet{Any}()
    imm_roots = Any[]
    slot = Ref{Any}(nothing)
    intern = Base.IdDict{Any, Int}()
    for obj in objs
        GC.@preserve obj _collect_dual_types!(
            obj, dtypes, seen, imm_seen, imm_roots, slot, intern
        )
    end
    deps = Base.IdDict{Any, Base.IdSet{Any}}()
    for D in dtypes
        _record_dual_tag_deps!(D, deps)
    end
    resolved = Base.IdDict{Any, Any}()
    visiting = Base.IdSet{Any}()
    for T in keys(deps)
        _resolve_safe_tag!(T, deps, resolved, visiting)
    end
    return _SanitizeSymbolTags(resolved)
end

struct _SanitizeAndRetag{T, D, S <: _SanitizeSymbolTags}
    san::S
end
_leaf_target_dual(::_SanitizeAndRetag{T, D}) where {T, D} = D
_SanitizeAndRetag{T, D}(san::S) where {T, D, S <: _SanitizeSymbolTags} =
    _SanitizeAndRetag{T, D, S}(san)
function (r::_SanitizeAndRetag{T, D})(x::Dual) where {T, D}
    d = r.san(convert(D, x))
    return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
end
(::_SanitizeAndRetag)(x) = x
_strip_leaf_type(g::_SanitizeAndRetag{T_new, D}, ::Type{T}) where {T_new, D <: Dual, T <: Dual} =
    _retag_leaf_type(g, D, T)

struct _RestoreSymbolTags end
function (r::_RestoreSymbolTags)(x::Dual{ForwardDiff.Tag{_SafeTag{S}, W}, V, N}) where {S, W, V, N}
    v = r(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(r, Tuple(ForwardDiff.partials(x))))
    return Dual{S}(v, ps)
end
function (r::_RestoreSymbolTags)(
        x::Dual{ForwardDiff.Tag{_SafeTagAfter{S, W0}, W}, V, N}
    ) where {S, W0, W, V, N}
    v = r(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(r, Tuple(ForwardDiff.partials(x))))
    return Dual{S}(v, ps)
end
function (r::_RestoreSymbolTags)(x::Dual{T, V, N}) where {T, V, N}
    v = r(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(r, Tuple(ForwardDiff.partials(x))))
    return Dual{T}(v, ps)
end
(::_RestoreSymbolTags)(x) = x

function _with_bounds(prob, lb, ub)
    newprob = lb === prob.lb ? prob : (@set prob.lb = lb)
    return ub === newprob.ub ? newprob : (@set newprob.ub = ub)
end

function _strip_bound_for_tag(b, d_outer, san)
    d_b = _dual_zero(b)
    b_u = (d_b isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_b))) ?
        _strip_duals(b) : b
    return san === nothing ? b_u : (GC.@preserve b_u _map_duals(san, b_u))
end

# Retains `d_cur` when `d_cur` and `d_other` have unorderable tags so the caller's outer tag wins.
function _merge_outer_dual(d_cur, d_other)
    d_other isa Dual || return d_cur
    d_cur isa Dual || return d_other
    if _same_tag(d_cur, d_other)
        d_comb = _combine_dual(d_cur, d_other)
        return d_comb isa Dual ? d_comb : d_cur
    end
    _has_dual_tag(_dual_tag(d_cur), typeof(ForwardDiff.value(d_other))) && return d_other
    _has_dual_tag(_dual_tag(d_other), typeof(ForwardDiff.value(d_cur))) && return d_cur
    d_comb = _combine_dual(d_cur, d_other)
    return d_comb isa Dual ? d_comb : d_cur
end

function _matching_outer_dual(d_hint, d_p, d_u, d_b = false)
    d_hint isa Dual || return false
    d_p isa Dual && _same_tag(d_hint, d_p) && return d_p
    d_u isa Dual && _same_tag(d_hint, d_u) && return d_u
    d_b isa Dual && _same_tag(d_hint, d_b) && return d_b
    return false
end

function _problem_outer_dual(prob, d_hint = nothing)
    d_p = _dual_zero(prob.p)
    d_u = _dual_zero(prob.u0)
    d_b = hasfield(typeof(prob), :lb) ? _dual_zero_bounds(prob) : false
    d = _matching_outer_dual(d_hint, d_p, d_u, d_b)
    d = _merge_outer_dual(d, d_p)
    d = _merge_outer_dual(d, d_u)
    d = _merge_outer_dual(d, d_b)
    return d
end

@inline function _has_tag_in_container(d::Dual, x)
    dx = _dual_zero(x)
    return dx isa Dual && _same_tag(d, dx)
end

function _primal_problem(prob, d_hint = nothing)
    d_p = _dual_zero(prob.p)
    d_u = _dual_zero(prob.u0)
    (d_p isa _UnorderableDual || d_u isa _UnorderableDual) && return nothing
    has_bounds = hasfield(typeof(prob), :lb)
    d_lb = has_bounds ? _dual_zero(prob.lb) : false
    d_ub = has_bounds ? _dual_zero(prob.ub) : false
    (d_lb isa _UnorderableDual || d_ub isa _UnorderableDual) && return nothing
    d_b = has_bounds ? _combine_dual(d_lb, d_ub) : false
    d_b isa _UnorderableDual && return nothing
    d_outer = _matching_outer_dual(d_hint, d_p, d_u, d_b)
    d_outer = _merge_outer_dual(d_outer, d_p)
    d_outer = _merge_outer_dual(d_outer, d_u)
    has_bounds && (d_outer = _merge_outer_dual(d_outer, d_b))
    if d_p isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_p))
        p = _strip_duals(prob.p)
        _is_stripped(prob.p, p) || return nothing
    else
        p = prob.p
    end
    if d_u isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_u))
        u0 = _strip_duals(prob.u0)
        _is_stripped(prob.u0, u0) || return nothing
    else
        u0 = prob.u0
    end
    # The wrapper signatures in `prob.f.f` may be keyed off a Dual `u0` and would miss the
    # primal calls. The inner solve wraps the raw function again.
    newprob = _unwrap_f(_replace_u0_p(prob, u0, p))
    if has_bounds && (d_lb isa Dual || d_ub isa Dual)
        lb = if d_lb isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_lb))
            s = _strip_duals(newprob.lb)
            _is_stripped(newprob.lb, s) || return nothing
            s
        else
            newprob.lb
        end
        ub = if d_ub isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_ub))
            s = _strip_duals(newprob.ub)
            _is_stripped(newprob.ub, s) || return nothing
            s
        else
            newprob.ub
        end
        newprob = _with_bounds(newprob, lb, ub)
    end
    if hasfield(typeof(newprob.f), :resid_prototype) && newprob.f.resid_prototype !== nothing
        d_rp = _dual_zero(newprob.f.resid_prototype)
        d_rp isa _UnorderableDual && return nothing
        if d_rp isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_rp))
            rp = _strip_duals(newprob.f.resid_prototype)
            _is_stripped(newprob.f.resid_prototype, rp) || return nothing
            f_rp = newprob.f
            newprob = _set_f(newprob, @set f_rp.resid_prototype = rp)
        end
    end
    if hasfield(typeof(newprob.f), :jac_prototype) && newprob.f.jac_prototype !== nothing
        old_jp = newprob.f.jac_prototype
        d_jp = _dual_zero(old_jp)
        d_jp isa _UnorderableDual && return nothing
        if d_jp isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_jp))
            jp = _strip_duals(old_jp)
            _is_stripped(old_jp, jp) || return nothing
            f_jp = newprob.f
            same_sp = hasfield(typeof(f_jp), :sparsity) && f_jp.sparsity === old_jp
            f_jp = @set f_jp.jac_prototype = jp
            same_sp && (f_jp = @set f_jp.sparsity = jp)
            newprob = _set_f(newprob, f_jp)
        end
    end
    if hasfield(typeof(newprob.f), :sparsity) && newprob.f.sparsity isa AbstractMatrix
        d_sp = _dual_zero(newprob.f.sparsity)
        d_sp isa _UnorderableDual && return nothing
        if d_sp isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_sp))
            sp = _strip_duals(newprob.f.sparsity)
            _is_stripped(newprob.f.sparsity, sp) || return nothing
            f_sp = newprob.f
            newprob = _set_f(newprob, @set f_sp.sparsity = sp)
        end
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

struct _RetagAfter{F, V} end

# Check every nested ForwardDiff.Tag in `Dual` without short-circuiting so all inner
# tags have their `tagcount` assigned before `_fresh_retag_type` creates a fallback tag.
@inline function _inner_tags_precede(::Type{Dual{T, V, N}}, ::Type{T_out}) where {T, V, N, T_out}
    ok_self = T !== T_out
    ok_inner = _inner_tags_precede(V, T_out)
    ok_order = if T isa DataType && T <: ForwardDiff.Tag &&
            T_out isa DataType && T_out <: ForwardDiff.Tag
        D_prom = _safe_promote_dual(Dual{T, Float64, 1}, Dual{T_out, Float64, 1})
        D_prom !== _UnorderableDual && D_prom <: Dual{T_out}
    else
        true
    end
    return ok_self & ok_inner & ok_order
end
@inline _inner_tags_precede(::Type, ::Type) = true

@noinline function _fresh_retag_type(fn::F, ::Type{V}) where {F, V}
    return typeof(ForwardDiff.Tag(_RetagAfter{F, V}(), V))
end

@inline function _safe_retag_type(fn, ::Type{V}) where {V}
    T_retag = typeof(ForwardDiff.Tag(fn, V))
    _inner_tags_precede(V, T_retag) && return T_retag
    return _fresh_retag_type(fn, V)
end

_has_dual_tag(tag, ::Type{Dual{T, V, N}}) where {T, V, N} =
    tag === T || _has_dual_tag(tag, V)
_has_dual_tag(_, ::Type) = false

_extract_tag_partial(::Type{T}, x::Dual{T}, j::Int) where {T} = ForwardDiff.partials(x, j)
function _extract_tag_partial(::Type{T}, x::Dual{S, W, M}, j::Int) where {T, S, W, M}
    v_out = _extract_tag_partial(T, ForwardDiff.value(x), j)
    return Dual{S}(
        v_out,
        _make_partials(
            typeof(v_out),
            ntuple(k -> _extract_tag_partial(T, ForwardDiff.partials(x, k), j), Val(M)),
        ),
    )
end
_extract_tag_partial(::Type, x::Real, j::Int) = zero(x)

_partial_for_tag(::Dual{T}, x::Dual{T}, j::Int) where {T} = ForwardDiff.partials(x, j)
function _partial_for_tag(::Dual{T, V}, x::Dual{S}, j::Int) where {T, V, S}
    _has_dual_tag(T, typeof(x)) || return zero(V)
    return _extract_tag_partial(T, x, j)
end
_partial_for_tag(::Dual{T, V}, x, j::Int) where {T, V} = zero(V)

function _dual_abs2(x::Dual)
    acc = _dual_abs2(ForwardDiff.value(x))
    ps = Tuple(ForwardDiff.partials(x))
    return isempty(ps) ? acc : acc + sum(_dual_abs2, ps)
end
_dual_abs2(x) = abs2(x)
function _dual_leaf_norm(A)
    isempty(A) && return zero(real(_strip_all_duals(zero(eltype(A)))))
    return sqrt(sum(_dual_abs2, A))
end

function _nullspace_projection(Jᵤ, Jᵤ_U0, U0ₚ)
    return U0ₚ - NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jᵤ_U0)
end

# Compute `(I - J⁺ J) U0ₚ` via a primal-SVD row-space basis and the saddle-point
# system `[I Jᵣ'; Jᵣ 0] [w; λ] = [U0ₚ; 0]`, which stays exact to all nested Dual
# orders for constant-rank `Jᵤ` (even with varying column space) because an
# invertible left factor cancels in the row-space orthogonal projector.
function _nullspace_projection(Jᵤ::AbstractMatrix{<:Dual}, Jᵤ_U0, U0ₚ)
    m, n = size(Jᵤ)
    J0 = float.(_strip_all_duals.(Array(Jᵤ)))
    all(isfinite, J0) ||
        return U0ₚ - NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jᵤ_U0)
    if eltype(J0) <: Union{Float32, Float64, ComplexF32, ComplexF64}
        F = LinearAlgebra.svd(J0)
        isempty(F.S) && return U0ₚ
        smax = F.S[1]
        iszero(smax) && return U0ₚ
        tol = max(m, n) * eps(typeof(smax)) * smax
        r = count(>(tol), F.S)
        r == 0 && return U0ₚ
        r == n && return nothing
        scale = inv(smax)
        Jr = if r == m
            scale .* Array(Jᵤ)
        else
            Ur = @view F.U[:, 1:r]
            (scale .* Ur') * Array(Jᵤ)
        end
    else
        k = min(m, n)
        k == 0 && return U0ₚ
        F = LinearAlgebra.qr(J0, LinearAlgebra.ColumnNorm())
        R = F.R
        smax = abs(R[1, 1])
        iszero(smax) && return U0ₚ
        tol = max(m, n) * eps(typeof(smax)) * smax
        r = count(i -> abs(R[i, i]) > tol, 1:k)
        r == 0 && return U0ₚ
        r == n && return nothing
        scale = inv(smax)
        Jr = if r == m
            scale .* Array(Jᵤ)
        else
            Ur = @view Matrix(F.Q)[:, 1:r]
            (scale .* Ur') * Array(Jᵤ)
        end
    end
    T = promote_type(eltype(Jr), eltype(U0ₚ))
    K = zeros(T, n + r, n + r)
    for i in 1:n
        K[i, i] = one(T)
    end
    K[1:n, (n + 1):(n + r)] .= Jr'
    K[(n + 1):(n + r), 1:n] .= Jr
    rhs = zeros(T, n + r, size(U0ₚ, 2))
    rhs[1:n, :] .= U0ₚ
    sol = K \ rhs
    return sol[1:n, :]
end

function _apply_u0_kernel_partials(Jᵤ, z, d::Dual{T, V, N}, u0) where {T, V, N}
    (N == 0 || !_has_tag_duals(d, u0)) && return z
    U0ₚ = hcat(ntuple(j -> vec(map(x -> _partial_for_tag(d, x, j), u0)), Val(N))...)
    nU0 = _dual_leaf_norm(U0ₚ)
    iszero(nU0) && return z
    Jᵤ_U0 = Jᵤ * U0ₚ
    corr = iszero(Jᵤ_U0) ? U0ₚ : _nullspace_projection(Jᵤ, Jᵤ_U0, U0ₚ)
    corr === nothing && return z
    tol = sqrt(eps(float(real(_strip_all_duals(zero(eltype(corr)))))))
    if _dual_leaf_norm(corr) > tol * nU0
        return z - corr
    end
    return z
end

struct _PostconditionSolutionCache{U, FU, A, R}
    u::U
    fu::FU
    nsteps::Int
    abstol::A
    reltol::R
end
NonlinearSolveBase.get_u(c::_PostconditionSolutionCache) = c.u
NonlinearSolveBase.get_fu(c::_PostconditionSolutionCache) = c.fu
NonlinearSolveBase.get_nsteps(c::_PostconditionSolutionCache) = c.nsteps
NonlinearSolveBase.get_abstol(c::_PostconditionSolutionCache) = c.abstol
NonlinearSolveBase.get_reltol(c::_PostconditionSolutionCache) = c.reltol

function _sanitize_post_cache(san, c)
    c === nothing && return nothing
    u_c = NonlinearSolveBase.get_u(c)
    fu_c = NonlinearSolveBase.get_fu(c)
    return _PostconditionSolutionCache(
        GC.@preserve(u_c, _map_duals(san, u_c)),
        GC.@preserve(fu_c, _map_duals(san, fu_c)),
        NonlinearSolveBase.get_nsteps(c),
        _primal_tol(NonlinearSolveBase.get_abstol(c)),
        _primal_tol(NonlinearSolveBase.get_reltol(c)),
    )
end

function _restore_partials(rest, p::ForwardDiff.Partials{N, V}) where {N, V}
    N == 0 && return ForwardDiff.Partials{0, typeof(_map_duals(rest, zero(V)))}(())
    return ForwardDiff.Partials(map(x -> GC.@preserve(x, _map_duals(rest, x)), Tuple(p)))
end
_restore_partials(rest, ps::AbstractArray) = map(p -> _restore_partials(rest, p), ps)

function _apply_postcondition_dual(
        post, prob, alg, u, u_partials, dual, dual_p, post_cache
    )
    skip_transformed = post isa NonlinearSolveBase.PostconditionSpecifier{
        NonlinearSolveBase.PostconditionSpace.Transformed,
    } && hasfield(typeof(prob), :lb) && hasfield(typeof(prob), :ub) &&
        (prob.lb !== nothing || prob.ub !== nothing) &&
        NonlinearSolveBase.needs_bounds_transform(prob, alg)
    skip_transformed && return nothing
    u_dual = NonlinearSolveBase.nonlinearsolve_dual_solution(u, u_partials, dual)
    if SciMLBase.isinplace(prob)
        u_out = copy(u_dual)
        post(u_out, u_dual, dual_p, post_cache)
        return u_out
    else
        return post(u_dual, u_dual, dual_p, post_cache)
    end
end

_dual_tag(::Dual{T}) where {T} = T
_dual_npartials(::Dual{T, V, N}) where {T, V, N} = N
_dual_npartials_val(::Dual{T, V, N}) where {T, V, N} = Val(N)

@inline function _retag_value_type(::Type{V_work}, ::Type{U_el}, d_vp, san) where {V_work, U_el}
    V0 = U_el <: Dual ? (V_work <: Dual ? promote_type(V_work, U_el) : U_el) : V_work
    d_vp isa Dual || return V0
    d_vp_work = san === nothing ? d_vp : san(d_vp)
    return V0 <: Dual ? promote_type(V0, typeof(d_vp_work)) : typeof(d_vp_work)
end

@inline function _zero_retag_dual(::Type{T_retag}, ::Type{V_tag}, ::Val{N}) where {T_retag, V_tag, N}
    z = zero(V_tag)
    return Dual{T_retag}(z, _make_partials(V_tag, ntuple(_ -> z, Val(N))))
end

function _dual_zero_bounds(prob)
    hasfield(typeof(prob), :lb) || return false
    return _combine_dual(_dual_zero(prob.lb), _dual_zero(prob.ub))
end

# Partials of the root `sol.u` with respect to the Duals in `p` (or bounds), whose
# primal is `values_p`.
function _root_partials(
        prob, sol, p, values_p, u = sol.u, postcondition = nothing, d_hint = nothing,
        alg = sol.alg, post_cache = nothing, u0_ad = nothing
    )
    # ForwardDiff tags created here do not match the wrapper signatures.
    ad_prob = _unwrap_f(prob)
    d_p = _dual_zero(p)
    d = d_hint isa Dual ? _merge_outer_dual(d_hint, d_p) : d_p
    d = _merge_outer_dual(d, _dual_zero_bounds(ad_prob))
    _dual_npartials(d) == 0 && return _zero_partials(u, d)
    V = typeof(ForwardDiff.value(d))
    has_bounds = hasfield(typeof(ad_prob), :lb) &&
        (ad_prob.lb !== nothing || ad_prob.ub !== nothing)
    d_vp = _dual_zero(values_p)
    d_lb = has_bounds ? _dual_zero(ad_prob.lb) : false
    d_ub = has_bounds ? _dual_zero(ad_prob.ub) : false
    u0 = ad_prob isa IntervalNonlinearProblem ? nothing :
        (u0_ad === nothing ? ad_prob.u0 : u0_ad)
    need_san = _has_symbol_tag(V) || _has_symbol_tag(eltype(u)) ||
        (d_vp isa Dual && _has_symbol_tag(typeof(d_vp))) ||
        (d_lb isa Dual && _has_symbol_tag(typeof(d_lb))) ||
        (d_ub isa Dual && _has_symbol_tag(typeof(d_ub)))
    san = need_san ? _build_sanitizer(
            d, u, p, values_p,
            has_bounds ? ad_prob.lb : nothing,
            has_bounds ? ad_prob.ub : nothing,
            u0,
            post_cache === nothing ? nothing : NonlinearSolveBase.get_u(post_cache),
            post_cache === nothing ? nothing : NonlinearSolveBase.get_fu(post_cache),
        ) : nothing
    if need_san
        d_work = san(d)
        V_work = typeof(ForwardDiff.value(d_work))
        u_work = GC.@preserve u _map_duals(san, u)
        values_p_work = GC.@preserve values_p _map_duals(san, values_p)
    else
        d_work = d
        V_work = V
        u_work = u
        values_p_work = values_p
    end
    V_tag = _retag_value_type(V_work, eltype(u_work), d_vp, san)
    has_dual_bounds = has_bounds && (d_lb isa Dual || d_ub isa Dual)
    use_projected_vjp = ad_prob isa NonlinearLeastSquaresProblem || has_bounds
    if use_projected_vjp
        lb_u = _strip_bound_for_tag(ad_prob.lb, d, san)
        ub_u = _strip_bound_for_tag(ad_prob.ub, d, san)
        vjp_prob_u = ad_prob isa NonlinearLeastSquaresProblem ?
            _with_bounds(ad_prob, lb_u, ub_u) :
            NonlinearLeastSquaresProblem(ad_prob.f, ad_prob.u0, ad_prob.p; lb = lb_u, ub = ub_u)
        fn_u = NonlinearSolveBase.nlls_generate_vjp_function(vjp_prob_u, sol, u_work)
        T_retag = _safe_retag_type(fn_u, V_tag)
        retag = need_san ? _SanitizeAndRetag{T_retag, typeof(d)}(san) : RetagDual{T_retag, typeof(d)}()
        if has_dual_bounds
            lb_raw = ad_prob.lb
            ub_raw = ad_prob.ub
            lb_p = d_lb isa Dual && _same_tag(d, d_lb) ?
                (GC.@preserve lb_raw _map_duals(retag, lb_raw)) :
                (need_san ? (GC.@preserve lb_raw _map_duals(san, lb_raw)) : lb_raw)
            ub_p = d_ub isa Dual && _same_tag(d, d_ub) ?
                (GC.@preserve ub_raw _map_duals(retag, ub_raw)) :
                (need_san ? (GC.@preserve ub_raw _map_duals(san, ub_raw)) : ub_raw)
            vjp_prob_p = ad_prob isa NonlinearLeastSquaresProblem ?
                _with_bounds(ad_prob, lb_p, ub_p) :
                NonlinearLeastSquaresProblem(ad_prob.f, ad_prob.u0, ad_prob.p; lb = lb_p, ub = ub_p)
            fn_p = NonlinearSolveBase.nlls_generate_vjp_function(vjp_prob_p, sol, u_work)
        else
            fn_p = fn_u
        end
        prob_u = vjp_prob_u
    else
        prob_u = ad_prob
        fn_u = ad_prob.f
        fn_p = ad_prob.f
        T_retag = _safe_retag_type(fn_u, V_tag)
        retag = need_san ? _SanitizeAndRetag{T_retag, typeof(d)}(san) : RetagDual{T_retag, typeof(d)}()
    end
    dual = V_tag === V_work ? retag(d) :
        _zero_retag_dual(T_retag, V_tag, _dual_npartials_val(d))
    dual_p = _has_tag_in_container(d, p) ? (GC.@preserve p _map_duals(retag, p)) : values_p_work
    resid = if SciMLBase.isinplace(ad_prob)
        du = Utils.safe_similar(u_work, promote_type(eltype(u_work), typeof(dual)))
        fn_p(du, u_work, dual_p)
        du
    else
        fn_p(u_work, dual_p)
    end
    Jᵤ = NonlinearSolveBase.nonlinearsolve_∂f_∂u(prob_u, fn_u, u_work, values_p_work)
    if need_san
        rest = _RestoreSymbolTags()
        u0_work = u0 === nothing ? nothing : (GC.@preserve u0 _map_duals(san, u0))
        post_cache_work = postcondition === nothing ? nothing : _sanitize_post_cache(san, post_cache)
        ps_work = _implicit_partials(
            Jᵤ, resid, u_work, d_work, u0_work, dual, dual_p,
            ad_prob, alg, postcondition, post_cache_work
        )
        return _restore_partials(rest, ps_work)
    end
    return _implicit_partials(
        Jᵤ, resid, u, d, u0, dual, dual_p, ad_prob, alg, postcondition, post_cache
    )
end

function _implicit_partials(
        Jᵤ, resid, u::Number, d::Dual{T, V, N}, u0, dual, dual_p, prob, alg,
        postcondition, post_cache
    ) where {T, V, N}
    N == 0 && return _zero_partials(u, d)
    u_partials = if iszero(Jᵤ)
        _has_tag_duals(d, u0) ?
            ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d, u0, j), Val(N))) :
            zero(ForwardDiff.partials(d))
    else
        ForwardDiff.Partials(ntuple(j -> -(Jᵤ \ _partial_for_tag(dual, resid, j)), Val(N)))
    end
    if postcondition !== nothing
        u_post = _apply_postcondition_dual(
            postcondition, prob, alg, u, u_partials, dual, dual_p, post_cache
        )
        if u_post !== nothing
            return ForwardDiff.Partials(ntuple(j -> _partial_for_tag(dual, u_post, j), Val(N)))
        end
    end
    return u_partials
end

_partials_from_matrix(z, ::Val{0}) = fill(ForwardDiff.Partials{0, eltype(z)}(()), size(z, 1))
function _partials_from_matrix(z, ::Val{N}) where {N}
    col(j) = ArrayInterface.can_setindex(z) ? view(z, :, j) : z[:, j]
    return map((zs...) -> -ForwardDiff.Partials(zs), ntuple(col, Val(N))...)
end

function _implicit_partials(
        Jᵤ, resid, u, d::Dual{T, V, N}, u0, dual, dual_p, prob, alg,
        postcondition, post_cache
    ) where {T, V, N}
    N == 0 && return _zero_partials(u, d)
    Jₚ = hcat(ntuple(j -> vec(map(r -> _partial_for_tag(dual, r, j), resid)), Val(N))...)
    z0 = NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jₚ)
    z = _apply_u0_kernel_partials(Jᵤ, z0, d, u0)
    if postcondition !== nothing
        u_partials = _partials_from_matrix(z, Val(N))
        u_post = _apply_postcondition_dual(
            postcondition, prob, alg, u, u_partials, dual, dual_p, post_cache
        )
        if u_post !== nothing
            return map(
                x -> ForwardDiff.Partials(ntuple(j -> _partial_for_tag(dual, x, j), Val(N))),
                vec(u_post),
            )
        end
    end
    return _partials_from_matrix(z, Val(N))
end

_zero_partials(::Number, d) = zero(ForwardDiff.partials(d))
_zero_partials(u, d) = map(_ -> zero(ForwardDiff.partials(d)), vec(u))

function _u0_initial_failure_partials(u, u0_ad, d::Dual{T, V, N}) where {T, V, N}
    N == 0 && return _zero_partials(u, d)
    if u0_ad isa Number && u isa Number
        return ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d, u0_ad, j), Val(N)))
    elseif u0_ad isa AbstractArray && u isa AbstractArray && length(u0_ad) == length(u)
        return map(
            x -> ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d, x, j), Val(N))),
            vec(u0_ad),
        )
    end
    return _zero_partials(u, d)
end

_primal_tol(x::Dual) = _strip_all_duals(x)
_primal_tol(x) = x

function _resolve_primal_tols(prob, abstol, reltol)
    if abstol === nothing && prob !== nothing && has_kwargs(prob) &&
            haskey(prob.kwargs, :abstol) && prob.kwargs[:abstol] isa Dual
        abstol = _primal_tol(prob.kwargs[:abstol])
    else
        abstol = _primal_tol(abstol)
    end
    if reltol === nothing && prob !== nothing && has_kwargs(prob) &&
            haskey(prob.kwargs, :reltol) && prob.kwargs[:reltol] isa Dual
        reltol = _primal_tol(prob.kwargs[:reltol])
    else
        reltol = _primal_tol(reltol)
    end
    return abstol, reltol
end

function _invoke_with_tols(f::F, abstol, reltol, args...; kwargs...) where {F}
    if abstol === nothing && reltol === nothing
        return f(args...; kwargs...)
    elseif abstol !== nothing && reltol !== nothing
        return f(args...; abstol, reltol, kwargs...)
    elseif abstol !== nothing
        return f(args...; abstol, kwargs...)
    else
        return f(args...; reltol, kwargs...)
    end
end

function _call_primal_tols(
        f::F, prob, args...; sensealg = nothing, abstol = nothing, reltol = nothing, kwargs...
    ) where {F}
    a, r = _resolve_primal_tols(prob, abstol, reltol)
    return _invoke_with_tols(f, a, r, prob, args...; kwargs...)
end

# Nested Duals leave Duals in the stripped problem, which needs the full entry point again.
function _run_primal(
        primal::F, full::G, prob, args...;
        sensealg = nothing, abstol = nothing, reltol = nothing, kwargs...
    ) where {F, G}
    guess = prob isa IntervalNonlinearProblem ? prob.tspan : prob.u0
    if _has_duals(prob.p) || _has_duals(guess)
        return _invoke_with_tols(full, abstol, reltol, prob, args...; sensealg, kwargs...)
    end
    a, r = _resolve_primal_tols(prob, abstol, reltol)
    has_bound_duals = hasfield(typeof(prob), :lb) && (_has_duals(prob.lb) || _has_duals(prob.ub))
    if has_bound_duals
        res = if full === solve && prob isa InterceptedProblem
            _invoke_with_tols(InternalAPI.forwarddiff_solve, a, r, prob, args...; primal, kwargs...)
        elseif full === init && prob isa InterceptedProblem
            _invoke_with_tols(InternalAPI.forwarddiff_init, a, r, prob, args...; primal, kwargs...)
        else
            nothing
        end
        res !== nothing && return res
    end
    return _invoke_with_tols(primal, a, r, prob, args...; kwargs...)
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
        prob, sol, values_p, d::Dual{T, V, N}, u, postcondition,
        alg = sol.alg, post_cache = nothing, u0_ad = nothing
    ) where {T, V, N}
    N == 0 && return _zero_partials(u, d)
    ad_prob = _unwrap_f(prob)
    u0_val = u0_ad === nothing ? ad_prob.u0 : u0_ad
    d_vp = _dual_zero(values_p)
    has_bounds = hasfield(typeof(ad_prob), :lb) &&
        (ad_prob.lb !== nothing || ad_prob.ub !== nothing)
    d_lb = has_bounds ? _dual_zero(ad_prob.lb) : false
    d_ub = has_bounds ? _dual_zero(ad_prob.ub) : false
    need_san = _has_symbol_tag(typeof(d)) || _has_symbol_tag(eltype(u)) ||
        (d_vp isa Dual && _has_symbol_tag(typeof(d_vp))) ||
        (d_lb isa Dual && _has_symbol_tag(typeof(d_lb))) ||
        (d_ub isa Dual && _has_symbol_tag(typeof(d_ub)))
    san = need_san ? _build_sanitizer(
            d, u, values_p,
            has_bounds ? ad_prob.lb : nothing,
            has_bounds ? ad_prob.ub : nothing,
            u0_val,
            post_cache === nothing ? nothing : NonlinearSolveBase.get_u(post_cache),
            post_cache === nothing ? nothing : NonlinearSolveBase.get_fu(post_cache),
        ) : nothing
    u_work = need_san ? (GC.@preserve u _map_duals(san, u)) : u
    values_p_work = need_san ? (GC.@preserve values_p _map_duals(san, values_p)) : values_p
    prob_u = if ad_prob isa NonlinearLeastSquaresProblem
        _with_bounds(
            ad_prob,
            _strip_bound_for_tag(ad_prob.lb, d, san),
            _strip_bound_for_tag(ad_prob.ub, d, san),
        )
    elseif has_bounds
        NonlinearLeastSquaresProblem(
            ad_prob.f, ad_prob.u0, ad_prob.p;
            lb = _strip_bound_for_tag(ad_prob.lb, d, san),
            ub = _strip_bound_for_tag(ad_prob.ub, d, san),
        )
    else
        ad_prob
    end
    fn = prob_u isa NonlinearLeastSquaresProblem ?
        NonlinearSolveBase.nlls_generate_vjp_function(prob_u, sol, u_work) : prob_u.f
    Jᵤ = NonlinearSolveBase.nonlinearsolve_∂f_∂u(prob_u, fn, u_work, values_p_work)
    d_work = need_san ? san(d) : d
    u0_work = need_san ? (GC.@preserve u0_val _map_duals(san, u0_val)) : u0_val
    post_cache_work = (need_san && postcondition !== nothing) ?
        _sanitize_post_cache(san, post_cache) : post_cache
    dual_post = if postcondition !== nothing
        V_work = typeof(ForwardDiff.value(d_work))
        need_post_retag = need_san || V_work <: Dual || eltype(u_work) <: Dual || d_vp isa Dual
        if need_post_retag
            V_tag = _retag_value_type(V_work, eltype(u_work), d_vp, san)
            T_retag = _safe_retag_type(postcondition, V_tag)
            _zero_retag_dual(T_retag, V_tag, Val(N))
        else
            d_work
        end
    else
        d_work
    end
    ps_work = if u isa Number
        u_p = iszero(Jᵤ) ?
            ForwardDiff.Partials(ntuple(j -> _partial_for_tag(d_work, u0_work, j), Val(N))) :
            zero(ForwardDiff.Partials(ntuple(_ -> zero(u_work), Val(N))))
        if postcondition !== nothing
            u_post = _apply_postcondition_dual(
                postcondition, ad_prob, alg, u_work, u_p, dual_post, values_p_work, post_cache_work
            )
            u_post !== nothing ?
                ForwardDiff.Partials(ntuple(j -> _partial_for_tag(dual_post, u_post, j), Val(N))) :
                u_p
        else
            u_p
        end
    else
        z0 = zeros(eltype(u_work), length(u_work), N)
        z = _apply_u0_kernel_partials(Jᵤ, z0, d_work, u0_work)
        u_partials = _partials_from_matrix(z, Val(N))
        if postcondition !== nothing
            u_post = _apply_postcondition_dual(
                postcondition, ad_prob, alg, u_work, u_partials, dual_post, values_p_work, post_cache_work
            )
            u_post !== nothing ?
                map(
                    x -> ForwardDiff.Partials(ntuple(j -> _partial_for_tag(dual_post, x, j), Val(N))),
                    vec(u_post),
                ) : u_partials
        else
            u_partials
        end
    end
    return need_san ? _restore_partials(_RestoreSymbolTags(), ps_work) : ps_work
end

function _step_range_zero_partials(d::Dual{T, V, N}, r::StepRange) where {T, V, N}
    N == 0 && return true
    for x in (r.start, r.step, r.stop)
        for j in 1:N
            iszero(_partial_for_tag(d, x, j)) || return false
        end
    end
    return true
end

function _scan_sr_zero_partials(
        d::Dual, @nospecialize(x), has_sr::Ref{Bool}, seen::Base.IdSet{Any},
        imm_seen::Base.IdSet{Any}, imm_roots::Vector{Any},
        slot::Ref{Any}, intern::Base.IdDict{Any, Int},
    )
    if x isa Dual
        return !_same_tag(d, x) || iszero(ForwardDiff.partials(x))
    elseif x isa Complex{<:Dual}
        return _scan_sr_zero_partials(d, real(x), has_sr, seen, imm_seen, imm_roots, slot, intern) &&
            _scan_sr_zero_partials(d, imag(x), has_sr, seen, imm_seen, imm_roots, slot, intern)
    elseif x isa StepRange
        if _has_tag_in_container(d, x)
            has_sr[] = true
            return _step_range_zero_partials(d, x)
        end
        return true
    end
    _static_dual_type(x) === Nothing && return true
    if ismutable(x)
        x in seen && return true
        push!(seen, x)
    elseif !isbitstype(typeof(x))
        imm_key = _imm_key!(slot, x, intern)
        if imm_key !== nothing
            if imm_key in imm_seen
                slot[] = nothing
                return true
            end
            push!(imm_roots, slot[])
            slot[] = nothing
            push!(imm_seen, imm_key)
        end
    end
    if x isa AbstractArray && (_is_dense_indexable(x) || fieldcount(typeof(x)) == 0)
        for i in eachindex(x)
            isassigned(x, i) || continue
            _scan_sr_zero_partials(d, x[i], has_sr, seen, imm_seen, imm_roots, slot, intern) ||
                return false
        end
        return true
    elseif x isa AbstractDict
        for (k, v) in x
            _scan_sr_zero_partials(d, k, has_sr, seen, imm_seen, imm_roots, slot, intern) ||
                return false
            _scan_sr_zero_partials(d, v, has_sr, seen, imm_seen, imm_roots, slot, intern) ||
                return false
        end
        return true
    elseif x isa Core.SimpleVector
        for i in 1:length(x)
            isassigned(x, i) || continue
            _scan_sr_zero_partials(d, x[i], has_sr, seen, imm_seen, imm_roots, slot, intern) ||
                return false
        end
        return true
    end
    has_prev = false
    prev = nothing
    for i in 1:fieldcount(typeof(x))
        isdefined(x, i) || continue
        fv = getfield(x, i)
        if has_prev && fv === prev
            continue
        end
        prev = fv
        has_prev = true
        _scan_sr_zero_partials(
            d, fv, has_sr, seen, imm_seen, imm_roots, slot, intern,
        ) || return false
    end
    return true
end

function _may_contain_type(@nospecialize(target), @nospecialize(T), seen = Base.IdSet{Any}())
    T <: target && return true
    T <: Union{Number, String, Symbol, Type, Module} && return false
    isconcretetype(T) || return true
    T in seen && return false
    push!(seen, T)
    if T <: AbstractArray
        return _may_contain_type(target, eltype(T), seen) ||
            any(S -> _may_contain_type(target, S, seen), fieldtypes(T))
    elseif T <: AbstractDict
        return _may_contain_type(target, keytype(T), seen) ||
            _may_contain_type(target, valtype(T), seen)
    end
    return any(S -> _may_contain_type(target, S, seen), fieldtypes(T))
end

@generated function _may_contain_step_range(::Type{T}) where {T}
    return _may_contain_type(StepRange, T)
end

function _has_container_match(
        @nospecialize(x), ::Type{Target}, seen::Base.IdSet{Any},
        imm_seen::Base.IdSet{Any}, imm_roots::Vector{Any},
        slot::Ref{Any}, intern::Base.IdDict{Any, Int},
    ) where {Target}
    x isa Target && return true
    (x isa Number || x isa String || x isa Symbol || x isa Type || x isa Module) && return false
    if ismutable(x)
        x in seen && return false
        push!(seen, x)
    elseif !isbitstype(typeof(x))
        imm_key = _imm_key!(slot, x, intern)
        if imm_key !== nothing
            if imm_key in imm_seen
                slot[] = nothing
                return false
            end
            push!(imm_roots, slot[])
            slot[] = nothing
            push!(imm_seen, imm_key)
        end
    end
    if x isa AbstractArray && (_is_dense_indexable(x) || fieldcount(typeof(x)) == 0)
        for i in eachindex(x)
            isassigned(x, i) || continue
            _has_container_match(x[i], Target, seen, imm_seen, imm_roots, slot, intern) &&
                return true
        end
        return false
    elseif x isa AbstractDict
        for (k, v) in x
            _has_container_match(k, Target, seen, imm_seen, imm_roots, slot, intern) &&
                return true
            _has_container_match(v, Target, seen, imm_seen, imm_roots, slot, intern) &&
                return true
        end
        return false
    end
    has_prev = false
    prev = nothing
    for i in 1:fieldcount(typeof(x))
        isdefined(x, i) || continue
        fv = getfield(x, i)
        if has_prev && fv === prev
            continue
        end
        prev = fv
        has_prev = true
        _has_container_match(fv, Target, seen, imm_seen, imm_roots, slot, intern) &&
            return true
    end
    return false
end

@inline function _has_step_range(x)
    _may_contain_step_range(typeof(x)) || return false
    return GC.@preserve x _has_container_match(
        x, StepRange, Base.IdSet{Any}(), Base.IdSet{Any}(), Any[], Ref{Any}(nothing),
        Base.IdDict{Any, Int}(),
    )
end

@inline function _step_range_only_zero_partials(d::Dual, p)
    p isa StepRange && return _step_range_zero_partials(d, p)
    _may_contain_step_range(typeof(p)) || return false
    has_sr = Ref(false)
    ok = GC.@preserve p _scan_sr_zero_partials(
        d, p, has_sr, Base.IdSet{Any}(), Base.IdSet{Any}(), Any[], Ref{Any}(nothing),
        Base.IdDict{Any, Int}(),
    )
    return has_sr[] && ok
end

function _build_dual_solution(
        prob, alg, sol, p, values_p, d, u = sol.u;
        alias_u0::Bool = false, postcondition = nothing, post_cache = nothing,
        abstol = nothing, reltol = nothing,
        u0_ad = prob isa IntervalNonlinearProblem ? nothing : prob.u0
    )
    eff_alg = sol.alg === nothing ? alg : sol.alg
    eff_post = (postcondition !== nothing && NonlinearSolveBase.supports_postcondition(eff_alg)) ?
        postcondition : nothing
    eff_post_cache = if eff_post !== nothing && post_cache === nothing
        a = abstol === nothing ? NonlinearSolveBase.get_abstol(prob) : abstol
        r = reltol === nothing ? NonlinearSolveBase.get_reltol(prob) : reltol
        nsteps = sol.stats === nothing ? 0 : sol.stats.nsteps
        _PostconditionSolutionCache(
            u, u === sol.u ? sol.resid : _strip_duals(sol.resid), nsteps, a, r
        )
    else
        post_cache
    end
    has_p_tag = _has_tag_in_container(d, p) && !_step_range_only_zero_partials(d, p)
    has_bound_tag = hasfield(typeof(prob), :lb) && (
        _has_tag_in_container(d, prob.lb) || _has_tag_in_container(d, prob.ub)
    )
    partials = if sol.retcode == SciMLBase.ReturnCode.InitialFailure
        (!(prob isa IntervalNonlinearProblem) && _has_tag_duals(d, u0_ad)) ?
            _u0_initial_failure_partials(u, u0_ad, d) : _zero_partials(u, d)
    elseif has_p_tag || has_bound_tag
        _root_partials(prob, sol, p, values_p, u, eff_post, d, eff_alg, eff_post_cache, u0_ad)
    elseif !(prob isa IntervalNonlinearProblem) && _has_tag_duals(d, u0_ad)
        _u0_only_partials(prob, sol, values_p, d, u, eff_post, eff_alg, eff_post_cache, u0_ad)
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
        if prob isa IntervalNonlinearProblem
            throw(
                ArgumentError(
                    lazy"cannot strip ForwardDiff Duals from problem with tspan::$(typeof(prob.tspan)) and p::$(typeof(prob.p))"
                )
            )
        end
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
    d = if prob isa IntervalNonlinearProblem
        _combine_dual(_dual_zero(prob.p), _dual_zero(prob.tspan))
    else
        _problem_outer_dual(prob)
    end
    has_p_tag = d isa Dual && _has_tag_in_container(d, prob.p) &&
        !_step_range_only_zero_partials(d, prob.p)
    has_bound_tag = d isa Dual && hasfield(typeof(prob), :lb) && (
        _has_tag_in_container(d, prob.lb) || _has_tag_in_container(d, prob.ub)
    )
    partials = if sol.retcode == SciMLBase.ReturnCode.InitialFailure
        (!(prob isa IntervalNonlinearProblem) && d isa Dual && _has_tag_duals(d, prob.u0)) ?
            _u0_initial_failure_partials(sol.u, prob.u0, d) : _zero_partials(sol.u, d)
    elseif has_p_tag || has_bound_tag
        _root_partials(prob, sol, prob.p, newprob.p, sol.u, nothing, d, alg)
    elseif !(prob isa IntervalNonlinearProblem) && d isa Dual && _has_tag_duals(d, prob.u0)
        _u0_only_partials(prob, sol, newprob.p, d, sol.u, nothing, alg)
    else
        _zero_partials(sol.u, d)
    end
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

function NonlinearSolveBase.nonlinearsolve_dual_solution(u, partials, p)
    d = _dual_zero(p)
    d isa Dual || throw(
        MethodError(NonlinearSolveBase.nonlinearsolve_dual_solution, (u, partials, p))
    )
    return NonlinearSolveBase.nonlinearsolve_dual_solution(u, partials, d)
end

_permuted_dims_perm(::PermutedDimsArray{T, N, perm}) where {T, N, perm} = perm

struct _LiftState
    memo::Base.IdDict{Any, Any}
    active::Base.IdSet{Any}
    imm_memo::Base.IdDict{Any, Any}
    imm_roots::Vector{Any}
    intern::Base.IdDict{Any, Int}
    slot::Ref{Any}
end
function _LiftState()
    return _LiftState(
        Base.IdDict{Any, Any}(), Base.IdSet{Any}(),
        Base.IdDict{Any, Any}(), Any[], Base.IdDict{Any, Int}(), Ref{Any}(nothing),
    )
end

function _alloc_cyclic_lift_placeholder(tbuf, pbuf, st::_LiftState, depth::Int = 0)
    depth > 4 && return pbuf
    if tbuf isa Dual && pbuf isa Real
        return convert(typeof(tbuf), pbuf)
    elseif tbuf isa Complex{<:Dual} && pbuf isa Number
        return convert(typeof(tbuf), pbuf)
    elseif tbuf isa AbstractArray && pbuf isa AbstractArray
        if ismutable(pbuf) && ArrayInterface.can_setindex(pbuf)
            E = eltype(tbuf)
            out = similar(pbuf, E)
            if E <: Number
                for i in eachindex(pbuf)
                    isassigned(pbuf, i) || continue
                    out[i] = convert(E, pbuf[i])
                end
            end
            return out
        elseif eltype(tbuf) <: Number
            return convert(typeof(tbuf), pbuf)
        end
    elseif tbuf isa AbstractDict && pbuf isa AbstractDict && ismutable(pbuf)
        return empty(tbuf, keytype(tbuf), valtype(tbuf))
    elseif tbuf isa Tuple && pbuf isa Tuple && length(tbuf) == length(pbuf)
        return map((tv, pv) -> _alloc_cyclic_lift_placeholder(tv, pv, st, depth + 1), tbuf, pbuf)
    elseif tbuf isa NamedTuple && pbuf isa NamedTuple && keys(tbuf) === keys(pbuf)
        return NamedTuple{keys(tbuf)}(
            map(
                (tv, pv) -> _alloc_cyclic_lift_placeholder(tv, pv, st, depth + 1),
                values(tbuf), values(pbuf),
            )
        )
    end
    return pbuf
end

function _alloc_cyclic_lift_sciml(template, p, st::_LiftState)
    shell = p
    for portion in FD_PORTIONS
        hasmethod(SciMLStructures.canonicalize, Tuple{typeof(portion), typeof(template)}) ||
            continue
        hasmethod(SciMLStructures.canonicalize, Tuple{typeof(portion), typeof(shell)}) || continue
        tbuf = SciMLStructures.canonicalize(portion, template)[1]
        pbuf = SciMLStructures.canonicalize(portion, shell)[1]
        (tbuf === nothing || pbuf === nothing) && continue
        (tbuf === template && pbuf === shell) && continue
        (pbuf === shell || pbuf === p) && continue
        lbuf = _alloc_cyclic_lift_placeholder(tbuf, pbuf, st)
        if hasmethod(SciMLStructures.replace, Tuple{typeof(portion), typeof(shell), typeof(lbuf)})
            cand = SciMLStructures.replace(portion, shell, lbuf)
            if cand !== shell && ismutable(cand)
                shell = cand
                continue
            end
        end
        if shell === p && lbuf !== pbuf &&
                hasmethod(SciMLStructures.replace, Tuple{typeof(portion), typeof(shell), typeof(pbuf)})
            cand2 = SciMLStructures.replace(portion, shell, pbuf)
            if cand2 !== shell && ismutable(cand2)
                shell = cand2
            end
        end
    end
    return shell
end

function _finish_mutable_lift_sciml!(::Type{T}, p, out, st::_LiftState) where {T}
    mkey = (T, p)
    if haskey(st.memo, mkey)
        shell = st.memo[mkey]
        if typeof(shell) === typeof(out) && ismutable(shell) && shell !== out
            ok = true
            for i in 1:fieldcount(typeof(out))
                isdefined(out, i) || continue
                v = getfield(out, i)
                if isconst(typeof(shell), i)
                    if !isdefined(shell, i)
                        ok = false
                        break
                    end
                    sf = getfield(shell, i)
                    sf === v && continue
                    if (isdefined(p, i) && sf === getfield(p, i)) || !_copy_const_field!(sf, v)
                        ok = false
                        break
                    end
                elseif !isdefined(shell, i) || getfield(shell, i) !== v
                    setfield!(shell, i, v)
                end
            end
            ok && return shell::typeof(out)
        end
        st.memo[mkey] = out
        return out
    end
    st.memo[mkey] = out
    return out
end

function _lift_subarray(template::SubArray, p::AbstractArray, st::_LiftState)
    pt0 = parent(template)
    if p isa SubArray && !(pt0 isa StaticArray && size(parent(p)) != size(pt0))
        same_inds = typeof(p.indices) === typeof(template.indices)
        same_la_wrapper = pt0 isa _LAStructuredParent &&
            parent(p) isa typeof(pt0).name.wrapper
        pp0 = parent(p)
        E_pt0 = eltype(pt0)
        E_pp0 = eltype(pp0)
        pp0_safe = (
            isconcretetype(E_pp0) && E_pp0 <: Number &&
                (_dual_type(E_pp0) === Nothing || _dual_type(E_pp0) === _dual_type(E_pt0)) &&
                (!(isconcretetype(E_pt0) && E_pt0 <: Number) || E_pp0 <: Real || E_pt0 <: Complex)
        ) || (same_la_wrapper && size(p) == size(pp0))
        if (same_la_wrapper || (same_inds && !(pt0 isa _LAStructuredParent))) && pp0_safe && (
                (isconcretetype(E_pt0) && E_pt0 <: Number) || (
                    typeof(_dual_zero(pt0)) === typeof(_dual_zero(template)) &&
                        size(pp0) == size(pt0) && p.indices == template.indices
                )
            )
            lifted_p = _lift_to_dual_p(pt0, parent(p), st)
            use_inds = (
                    !same_inds && size(parent(p)) == size(pt0) &&
                    length(p.indices) == length(template.indices) &&
                    all(map(==, p.indices, template.indices))
                ) ? template.indices : p.indices
            return view(lifted_p, use_inds...)
        end
    end
    parent_dims, new_inds = _subarray_shape(template, size(p))
    pt = parent(template)
    if pt isa Array && !(isconcretetype(eltype(pt)) && eltype(pt) <: Number)
        out_parent = Array{eltype(pt)}(undef, parent_dims...)
        use_arr_inds = any(idx -> any(ax -> first(ax) != 1, axes(idx)), template.indices) ?
            _match_offset_view_inds(template, out_parent, p) : new_inds
        out = view(out_parent, use_arr_inds...)
        if ismutable(p)
            st.memo[(typeof(template), p)] = out
        elseif !isbitstype(typeof(p))
            imm_key = _imm_key!(st.slot, p, st.intern)
            if imm_key !== nothing
                push!(st.imm_roots, st.slot[])
                st.slot[] = nothing
                st.imm_memo[(typeof(template), imm_key)] = out
            end
        end
        same_size = size(template) == size(p)
        t_iters = same_size ? eachindex(template) : Iterators.repeated(firstindex(template))
        for (idx_t, idx_out, idx_p) in zip(t_iters, eachindex(out), eachindex(p))
            isassigned(p, idx_p) || continue
            has_pos = same_size && isassigned(template, idx_t)
            out[idx_out] = _lift_array_elem(template, idx_t, has_pos, p[idx_p], eltype(pt), st)
        end
        return out
    end
    if pt isa StaticArray && Tuple(parent_dims) != size(pt)
        fits_in_pt = length(parent_dims) == ndims(pt) &&
            all(map(<=, parent_dims, size(pt)))
        if fits_in_pt
            is_injective = all(
                idx -> idx isa Int || idx isa AbstractRange ||
                    nameof(typeof(idx)) === :Slice || allunique(idx),
                template.indices,
            )
            use_inds = (size(p) == size(template) && is_injective) ? template.indices : new_inds
            E_pt = eltype(pt)
            if isconcretetype(E_pt) && E_pt <: Number
                buf = (isconcretetype(eltype(p)) && eltype(p) <: Number) ?
                    zeros(eltype(p), size(pt)...) : fill(zero(E_pt), size(pt)...)
                copyto!(view(buf, use_inds...), p)
                lifted_parent = _lift_to_dual_p(pt, buf, st)
                return view(lifted_parent, use_inds...)
            end
            # Non-concrete StaticArray parent: keep inactive slots free of foreign Dual tags.
            d_t = _dual_zero(template)
            ok_z, zv = _inactive_zero(E_pt)
            tmp_buf = Array{E_pt}(undef, size(pt)...)
            if d_t isa Dual && d_t isa E_pt
                fill!(tmp_buf, d_t)
            elseif ok_z
                fill!(tmp_buf, zv)
            else
                for j in eachindex(pt)
                    if isassigned(pt, j)
                        vj = pt[j]
                        if _dual_type(typeof(vj)) === Nothing ||
                                (d_t isa Dual && _same_tag(vj, d_t))
                            tmp_buf[j] = vj isa Number ? zero(vj) : _strip_duals(vj)
                        end
                    end
                end
            end
            out_v = view(tmp_buf, use_inds...)
            same_sz_t = size(p) == size(template)
            for (idx_o, idx_p) in zip(eachindex(out_v), eachindex(p))
                isassigned(p, idx_p) || continue
                pv = p[idx_p]
                if same_sz_t && isassigned(template, idx_o)
                    tv = template[idx_o]
                    out_v[idx_o] = (
                            _lift_compatible(tv, pv) &&
                            (
                                _dual_type(typeof(tv)) === Nothing ||
                                (d_t isa Dual && _same_tag(tv, d_t))
                            )
                        ) ? _lift_to_dual_p(tv, pv, st) : _convert_leaf_target(E_pt, pv)
                else
                    out_v[idx_o] = _convert_leaf_target(E_pt, pv)
                end
            end
            lifted_parent = typeof(pt)(Tuple(tmp_buf))
            return view(lifted_parent, use_inds...)
        end
        arr = reshape(_safe_materialize_array(p), parent_dims...)
        E_t = eltype(pt)
        lifted_arr = (isconcretetype(E_t) && E_t <: Number) ?
            _safe_convert_array(arr, E_t) : arr
        return view(lifted_arr, new_inds...)
    end
    mat_p = _safe_materialize_array(p)
    pt_has_offset = any(ax -> first(ax) != 1, axes(pt))
    p_has_offset = any(ax -> first(ax) != 1, axes(mat_p))
    tind_has_offset = any(idx -> any(ax -> first(ax) != 1, axes(idx)), template.indices)
    if pt_has_offset && !(pt isa _LAStructuredParent) && ArrayInterface.can_setindex(pt)
        target_axes = _offset_target_axes(template, pt, mat_p)
        lifted_parent = similar(pt, eltype(pt), target_axes)
        matched_inds = _match_offset_view_inds(template, lifted_parent, mat_p)
        out = view(lifted_parent, matched_inds...)
        concrete_num = isconcretetype(eltype(pt)) && eltype(pt) <: Number
        if !concrete_num
            _register_cyclic_lift_placeholder!(typeof(template), p, out, st)
        end
        same_size = size(template) == size(mat_p)
        t_iters = same_size ? eachindex(template) : Iterators.repeated(firstindex(template))
        for (ti, di, si) in zip(t_iters, eachindex(lifted_parent), eachindex(mat_p))
            isassigned(mat_p, si) || continue
            if concrete_num
                lifted_parent[di] = _convert_leaf_target(eltype(pt), mat_p[si])
            else
                has_pos = same_size && isassigned(template, ti)
                lifted_parent[di] = _lift_array_elem(
                    template, ti, has_pos, mat_p[si], eltype(pt), st
                )
            end
        end
        return out
    end
    keep_offset = false
    if p_has_offset
        arr = Array{eltype(mat_p)}(undef, parent_dims...)
        for (di, si) in zip(eachindex(arr), eachindex(mat_p))
            isassigned(mat_p, si) || continue
            arr[di] = mat_p[si]
        end
    else
        arr = reshape(mat_p, parent_dims...)
    end
    if pt isa _LAStructuredParent && !(arr isa typeof(pt).name.wrapper)
        if !keep_offset && _can_wrap_la_parent(pt, arr)
            lifted_arr = _safe_lift_la_array(pt, arr, st)
            wrapped = _rewrap_lifted_parent(pt, lifted_arr, st)
            return view(wrapped, new_inds...)
        end
        E_t = eltype(pt)
        lifted_arr = (isconcretetype(E_t) && E_t <: Number) ?
            _safe_convert_array(arr, E_t) : arr
        if any(ax -> first(ax) != 1, axes(lifted_arr)) || tind_has_offset
            return view(lifted_arr, _match_offset_view_inds(template, lifted_arr, mat_p)...)
        end
        return view(lifted_arr, new_inds...)
    end
    lifted_parent = _lift_to_dual_p(pt, arr, st)
    if any(ax -> first(ax) != 1, axes(lifted_parent)) || tind_has_offset
        return view(lifted_parent, _match_offset_view_inds(template, lifted_parent, mat_p)...)
    end
    return view(lifted_parent, new_inds...)
end

function _is_structural_zero(v, ::Type{D_t}) where {D_t}
    v isa Number || return false
    if v isa Complex
        return _is_structural_zero(real(v), D_t) && _is_structural_zero(imag(v), D_t)
    elseif v isa Dual
        _dual_type(typeof(v)) === D_t || return false
        return _is_structural_zero(ForwardDiff.value(v), D_t) &&
            all(x -> _is_structural_zero(x, D_t), ForwardDiff.partials(v))
    end
    return iszero(v)
end

function _is_structural_one(v, ::Type{D_t}) where {D_t}
    v isa Number || return false
    if v isa Complex
        return _is_structural_one(real(v), D_t) && _is_structural_zero(imag(v), D_t)
    elseif v isa Dual
        _dual_type(typeof(v)) === D_t || return false
        return _is_structural_one(ForwardDiff.value(v), D_t) &&
            all(x -> _is_structural_zero(x, D_t), ForwardDiff.partials(v))
    end
    return isone(v)
end

function _exact_la_entry_eq(va, vi, ::Type{D_t}) where {D_t}
    if va isa Number && vi isa Number
        (_dual_type(typeof(va)) === Nothing || _dual_type(typeof(va)) === D_t) || return false
        (_dual_type(typeof(vi)) === Nothing || _dual_type(typeof(vi)) === D_t) || return false
        if va isa Dual || vi isa Dual || va isa Complex{<:Dual} || vi isa Complex{<:Dual}
            return _is_structural_zero(va - vi, D_t)
        end
        return va == vi
    end
    return va === vi
end

function _can_wrap_la_parent(pt::_LAStructuredParent, arr::AbstractArray)
    ndims(arr) == 2 && !any(ax -> first(ax) != 1, axes(arr)) || return false
    m, n = size(arr)
    if !(pt isa LinearAlgebra.UpperHessenberg) && m != n
        return false
    end
    D_t = _dual_type(eltype(pt))
    if pt isa LinearAlgebra.UpperTriangular
        for j in 1:n, i in (j + 1):m
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.LowerTriangular
        for j in 1:n, i in 1:min(j - 1, m)
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.UnitUpperTriangular
        for j in 1:n, i in (j + 1):m
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
        for i in 1:n
            (!isassigned(arr, i, i) || _is_structural_one(arr[i, i], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.UnitLowerTriangular
        for j in 1:n, i in 1:min(j - 1, m)
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
        for i in 1:n
            (!isassigned(arr, i, i) || _is_structural_one(arr[i, i], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.UpperHessenberg
        for j in 1:n, i in (j + 2):m
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.Symmetric
        for j in 2:n, i in 1:(j - 1)
            ai, aj = pt.uplo == 'U' ? (i, j) : (j, i)
            ii, ij = aj, ai
            if isassigned(arr, ii, ij)
                isassigned(arr, ai, aj) || return false
                vi = arr[ii, ij]
                (vi isa Number || vi isa AbstractMatrix) || return false
                vi_m = vi isa Number ? vi : transpose(vi)
                _exact_la_entry_eq(arr[ai, aj], vi_m, D_t) || return false
            end
        end
    elseif pt isa LinearAlgebra.Hermitian
        for i in 1:n
            if isassigned(arr, i, i)
                v = arr[i, i]
                (
                    v isa Number && _is_structural_zero(imag(v), D_t) &&
                        (_dual_type(typeof(v)) === Nothing || _dual_type(typeof(v)) === D_t)
                ) || return false
            end
        end
        for j in 2:n, i in 1:(j - 1)
            ai, aj = pt.uplo == 'U' ? (i, j) : (j, i)
            ii, ij = aj, ai
            if isassigned(arr, ii, ij)
                (
                    isassigned(arr, ai, aj) && arr[ii, ij] isa Number &&
                        _exact_la_entry_eq(arr[ai, aj], adjoint(arr[ii, ij]), D_t)
                ) || return false
            end
        end
    elseif pt isa LinearAlgebra.Diagonal
        for j in 1:n, i in 1:m
            i == j && continue
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.Bidiagonal
        is_u = pt.uplo == 'U'
        for j in 1:n, i in 1:m
            (i == j || (is_u ? j == i + 1 : i == j + 1)) && continue
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.Tridiagonal
        for j in 1:n, i in 1:m
            abs(i - j) <= 1 && continue
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.SymTridiagonal
        for j in 1:n, i in 1:m
            abs(i - j) <= 1 && continue
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
        for k in 1:(n - 1)
            if isassigned(arr, k, k + 1) && isassigned(arr, k + 1, k)
                _exact_la_entry_eq(arr[k, k + 1], arr[k + 1, k], D_t) || return false
            end
        end
    else
        return false
    end
    return true
end

function _safe_lift_la_array(pt::_LAStructuredParent, arr::AbstractMatrix, st::_LiftState)
    E_t = eltype(pt)
    if isconcretetype(E_t) && E_t <: Number
        return _safe_convert_array(arr, E_t)
    end
    out = similar(Array{E_t}, axes(arr))
    ok_z, zv = _inactive_zero(E_t)
    m_t, n_t = size(pt)
    for j in axes(arr, 2), i in axes(arr, 1)
        if (pt isa _TriSymHessWrapper && !_is_active_entry(pt, i, j)) || !isassigned(arr, i, j)
            ok_z && (out[i, j] = zv)
            continue
        end
        pv = arr[i, j]
        if i <= m_t && j <= n_t
            st_t, tv = _safe_stored_entry(pt, i, j)
            if st_t == Int8(2) && _lift_compatible(tv, pv)
                out[i, j] = _lift_to_dual_p(tv, pv, st)
                continue
            end
        end
        out[i, j] = _convert_leaf_target(E_t, pv)
    end
    return out
end

function _safe_convert_array(arr::AbstractArray, ::Type{E_t}) where {E_t}
    out = similar(Array{E_t}, axes(arr))
    ok_z, zv = _inactive_zero(E_t)
    for i in eachindex(arr)
        if isassigned(arr, i)
            out[i] = _convert_leaf_target(E_t, arr[i])
        elseif ok_z
            out[i] = zv
        end
    end
    return out
end

@inline _safe_transpose_val(v) = v isa Number ? v : (v isa AbstractArray ? transpose(v) : v)
@inline _safe_adjoint_val(v) = v isa Number ? adjoint(v) : (v isa AbstractArray ? adjoint(v) : v)

function _offset_target_axes(
        template::SubArray, pt::AbstractArray, mat_p::AbstractArray
    )
    tinds = template.indices
    N = ndims(pt)
    target = Vector{UnitRange{Int}}(undef, N)
    k = 1
    d = 1
    for idx in tinds
        d > N && break
        if idx isa Int
            target[d] = idx:idx
            d += 1
        elseif idx isa AbstractArray{<:CartesianIndex}
            idx_ndims = ndims(idx)
            n_el = prod(ntuple(j -> size(mat_p, k + j - 1), idx_ndims))
            k += idx_ndims
            ci_N = length(eltype(idx))
            if ci_N >= 1
                f0 = first(axes(pt, d))
                target[d] = f0:(f0 + n_el - 1)
                d += 1
                for _ in 2:ci_N
                    d > N && break
                    f_j = first(axes(pt, d))
                    target[d] = f_j:f_j
                    d += 1
                end
            end
        else
            idx_ndims = ndims(idx)
            sz = prod(ntuple(j -> size(mat_p, k + j - 1), idx_ndims))
            if idx_ndims == 1
                p_ax = axes(mat_p, k)
                if first(p_ax) != 1 && (
                        nameof(typeof(idx)) === :Slice ||
                            nameof(typeof(idx)) === :IdOffsetRange
                    )
                    target[d] = first(p_ax):last(p_ax)
                elseif sz == length(axes(pt, d))
                    target[d] = first(axes(pt, d)):last(axes(pt, d))
                else
                    f0 = first(axes(pt, d))
                    target[d] = f0:(f0 + sz - 1)
                end
            else
                f0 = first(axes(pt, d))
                target[d] = f0:(f0 + sz - 1)
            end
            k += idx_ndims
            d += 1
        end
    end
    while d <= N
        target[d] = first(axes(pt, d)):last(axes(pt, d))
        d += 1
    end
    return Tuple(target)
end

function _match_offset_view_inds(
        template::SubArray, lifted_parent::AbstractArray, p::AbstractArray
    )
    tinds = template.indices
    N = length(tinds)
    matched = Vector{Any}(undef, N)
    k = 1
    for d in 1:N
        idx = tinds[d]
        ax = axes(lifted_parent, min(d, ndims(lifted_parent)))
        if idx isa Int
            matched[d] = first(ax)
        elseif nameof(typeof(idx)) === :Slice
            k += 1
            matched[d] = Colon()
        elseif idx isa Base.OneTo
            k += 1
            matched[d] = convert(typeof(idx), Base.OneTo(length(ax)))
        elseif idx isa UnitRange
            k += 1
            matched[d] = convert(typeof(idx), first(ax):last(ax))
        elseif idx isa StepRange
            k += 1
            matched[d] = convert(typeof(idx), first(ax):1:last(ax))
        elseif nameof(typeof(idx)) === :IdOffsetRange
            k += 1
            if length(idx) == length(ax) && first(idx) == first(ax)
                matched[d] = idx
            elseif typeof(idx).parameters[2] <: Base.OneTo
                matched[d] = typeof(idx)(Base.OneTo(length(ax)), first(ax) - 1)
            else
                matched[d] = typeof(idx)(1:length(ax), first(ax) - 1)
            end
        elseif idx isa AbstractVector{<:Integer}
            p_ax = k <= ndims(p) ? axes(p, k) : axes(idx, 1)
            k += 1
            if ArrayInterface.can_setindex(idx)
                out_idx = similar(idx, (p_ax,))
                for (di, v) in zip(eachindex(out_idx), ax)
                    out_idx[di] = v
                end
                matched[d] = out_idx
            else
                cand = collect(ax)
                matched[d] = (idx isa StaticArray && length(idx) == length(ax)) ?
                    convert(typeof(idx), cand) : cand
            end
        else
            k += ndims(idx)
            matched[d] = first(ax):last(ax)
        end
    end
    return Tuple(matched)
end

function _materialize_zero(::Type{E}) where {E}
    if isconcretetype(E)
        E <: Number && return (true, zero(E))
        applicable(zero, E) && return (true, zero(E))
        return (false, nothing)
    end
    Float64 <: E && return (true, 0.0)
    Float32 <: E && return (true, 0.0f0)
    Float16 <: E && return (true, Float16(0))
    Int <: E && return (true, 0)
    if E isa Union
        T = _first_concrete_num_type(E)
        T !== Nothing && return (true, zero(T))
    end
    return (true, 0.0)
end

function _first_concrete_num_type(@nospecialize(U))
    if U isa Union
        t1 = _first_concrete_num_type(U.a)
        t1 !== Nothing && return t1
        return _first_concrete_num_type(U.b)
    end
    return (isconcretetype(U) && U <: Number) ? U : Nothing
end

function _materialize_one(::Type{E}) where {E}
    if isconcretetype(E)
        E <: Number && return (true, one(E))
        applicable(one, E) && return (true, one(E))
        return (false, nothing)
    end
    Float64 <: E && return (true, 1.0)
    Float32 <: E && return (true, 1.0f0)
    Float16 <: E && return (true, Float16(1))
    Int <: E && return (true, 1)
    if E isa Union
        T = _first_concrete_num_type(E)
        T !== Nothing && return (true, one(T))
    end
    return (true, 1.0)
end

function _safe_materialize_array(p::AbstractArray)
    if _is_sparse_csc(p) || _is_sparse_vec(p) || _has_union_sparse_or_la_parent(p)
        E_raw = eltype(p)
        E = isconcretetype(E_raw) ? E_raw : Any
        out = similar(Array{E}, axes(p))
        ok_z, zv = _materialize_zero(E_raw)
        ok_o, ov = _materialize_one(E_raw)
        if ndims(p) == 1
            for i in axes(p, 1)
                st_e, v = _safe_stored_1d(p, i)
                st_e == Int8(-1) && continue
                if st_e == Int8(2)
                    out[i] = v
                elseif st_e == Int8(1)
                    ok_o && (out[i] = ov)
                elseif ok_z
                    out[i] = zv
                end
            end
        elseif ndims(p) == 2
            for j in axes(p, 2), i in axes(p, 1)
                st_e, v = _safe_stored_entry(p, i, j)
                st_e == Int8(-1) && continue
                if st_e == Int8(2)
                    out[i, j] = v
                elseif st_e == Int8(1)
                    ok_o && (out[i, j] = ov)
                elseif ok_z
                    out[i, j] = zv
                end
            end
        else
            for I in CartesianIndices(axes(p))
                st_e, v = _safe_stored_coords(p, Tuple(I))
                st_e == Int8(-1) && continue
                if st_e == Int8(2)
                    out[I] = v
                elseif st_e == Int8(1)
                    ok_o && (out[I] = ov)
                elseif ok_z
                    out[I] = zv
                end
            end
        end
        return out
    end
    if any(i -> !isassigned(p, i), eachindex(p))
        out = similar(Array{eltype(p)}, axes(p))
        for i in eachindex(p)
            isassigned(p, i) || continue
            out[i] = p[i]
        end
        return out
    end
    return any(ax -> first(ax) != 1, axes(p)) ? copy(p) : collect(p)
end

function _register_cyclic_lift_placeholder!(::Type{T}, p, placeholder, st::_LiftState) where {T}
    if ismutable(p)
        st.memo[(T, p)] = placeholder
    elseif !isbitstype(typeof(p))
        imm_key_cyc = _imm_key!(st.slot, p, st.intern)
        if imm_key_cyc !== nothing
            push!(st.imm_roots, st.slot[])
            st.slot[] = nothing
            st.imm_memo[(T, imm_key_cyc)] = placeholder
        end
    end
    return nothing
end

function _alloc_empty_container_like(pt, dims::Tuple)
    E_t = eltype(pt)
    if pt isa Array
        return Array{E_t, length(dims)}(undef, dims...)
    elseif pt isa SubArray && parent(pt) isa Array
        parent_dims, new_inds = _subarray_shape(pt, dims)
        arr_p = Array{E_t}(undef, parent_dims...)
        out = view(arr_p, new_inds...)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa PermutedDimsArray && parent(pt) isa Array
        perm = _permuted_dims_perm(pt)
        N = length(perm)
        length(dims) == N || return nothing
        iperm = ntuple(i -> findfirst(==(i), perm)::Int, Val(N))
        p_inv = Array{E_t, N}(undef, ntuple(d -> dims[iperm[d]], Val(N))...)
        out = PermutedDimsArray(p_inv, perm)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa Base.ReshapedArray && parent(pt) isa Array
        pt0 = parent(pt)
        len = prod(dims)
        p_out = if ndims(pt0) == 1
            Vector{E_t}(undef, len)
        elseif len == length(pt0)
            Array{E_t}(undef, size(pt0)...)
        else
            return nothing
        end
        out = reshape(p_out, dims)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa LinearAlgebra.Transpose && parent(pt) isa Array && length(dims) == 2
        m, n = dims
        E_p = eltype(parent(pt))
        tp = if parent(pt) isa AbstractVector && m == 1
            Vector{E_p}(undef, n)
        elseif !(parent(pt) isa AbstractVector)
            Matrix{E_p}(undef, n, m)
        else
            return nothing
        end
        out = LinearAlgebra.Transpose(tp)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa LinearAlgebra.Adjoint && parent(pt) isa Array && length(dims) == 2
        m, n = dims
        E_p = eltype(parent(pt))
        ap = if parent(pt) isa AbstractVector && m == 1
            Vector{E_p}(undef, n)
        elseif !(parent(pt) isa AbstractVector)
            Matrix{E_p}(undef, n, m)
        else
            return nothing
        end
        out = LinearAlgebra.Adjoint(ap)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa _TriSymHessWrapper && length(dims) == 2
        inner = _alloc_empty_container_like(parent(pt), dims)
        inner === nothing && return nothing
        out = _wrap_tri_sym_hess(pt, inner)
        return out isa typeof(pt) ? out : nothing
    end
    return nothing
end

function _fill_rewrapped_parent!(dst, out)
    dst === out && return dst
    if dst isa _TriSymHessWrapper
        _fill_rewrapped_parent!(parent(dst), out)
        return dst
    elseif dst isa SubArray && parent(dst) isa Array
        ok_z, zv = _inactive_zero(eltype(parent(dst)))
        for (di, si) in zip(eachindex(dst), eachindex(out))
            if isassigned(out, si)
                dst[di] = out[si]
            elseif ok_z
                dst[di] = zv
            end
        end
        return dst
    elseif dst isa PermutedDimsArray && parent(dst) isa Array
        perm = _permuted_dims_perm(dst)
        N = length(perm)
        iperm = ntuple(i -> findfirst(==(i), perm)::Int, Val(N))
        pd = parent(dst)
        ok_z, zv = _inactive_zero(eltype(pd))
        for I in CartesianIndices(axes(out))
            tI = Tuple(I)
            dst_I = ntuple(d -> tI[iperm[d]], Val(N))
            if isassigned(out, I)
                pd[dst_I...] = out[I]
            elseif ok_z
                pd[dst_I...] = zv
            end
        end
        return dst
    elseif dst isa Base.ReshapedArray && parent(dst) isa Array
        pd = parent(dst)
        ok_z, zv = _inactive_zero(eltype(pd))
        for (di, si) in zip(eachindex(pd), eachindex(out))
            if isassigned(out, si)
                pd[di] = out[si]
            elseif ok_z
                pd[di] = zv
            end
        end
        return dst
    elseif dst isa LinearAlgebra.Transpose && parent(dst) isa Array
        m, n = size(out)
        pd = parent(dst)
        ok_z, zv = _inactive_zero(eltype(pd))
        if pd isa AbstractVector && m == 1
            for j in 1:n
                if isassigned(out, 1, j)
                    pd[j] = _safe_transpose_val(out[1, j])
                elseif ok_z
                    pd[j] = zv
                end
            end
        else
            for j in 1:n, i in 1:m
                if isassigned(out, i, j)
                    pd[j, i] = _safe_transpose_val(out[i, j])
                elseif ok_z
                    pd[j, i] = zv
                end
            end
        end
        return dst
    elseif dst isa LinearAlgebra.Adjoint && parent(dst) isa Array
        m, n = size(out)
        pd = parent(dst)
        ok_z, zv = _inactive_zero(eltype(pd))
        if pd isa AbstractVector && m == 1
            for j in 1:n
                if isassigned(out, 1, j)
                    pd[j] = _safe_adjoint_val(out[1, j])
                elseif ok_z
                    pd[j] = zv
                end
            end
        else
            for j in 1:n, i in 1:m
                if isassigned(out, i, j)
                    pd[j, i] = _safe_adjoint_val(out[i, j])
                elseif ok_z
                    pd[j, i] = zv
                end
            end
        end
        return dst
    elseif dst isa Array
        ok_z, zv = _inactive_zero(eltype(dst))
        for (di, si) in zip(eachindex(dst), eachindex(out))
            if isassigned(out, si)
                dst[di] = out[si]
            elseif ok_z
                dst[di] = zv
            end
        end
        return dst
    end
    return dst
end

function _untranspose_for_lift(p::AbstractArray, is_adj::Bool, want_vec::Bool)
    mp = _safe_materialize_array(p)
    if want_vec && ndims(mp) == 2 && size(mp, 1) == 1
        n = size(mp, 2)
        out = Vector{Any}(undef, n)
        for (dst_j, j) in enumerate(axes(mp, 2))
            i1 = first(axes(mp, 1))
            isassigned(mp, i1, j) || continue
            v = mp[i1, j]
            out[dst_j] = is_adj ? _safe_adjoint_val(v) : _safe_transpose_val(v)
        end
        return out
    elseif ndims(mp) == 1
        n = length(mp)
        out = Matrix{Any}(undef, 1, n)
        for (dst_j, i) in enumerate(axes(mp, 1))
            isassigned(mp, i) || continue
            v = mp[i]
            out[1, dst_j] = is_adj ? _safe_adjoint_val(v) : _safe_transpose_val(v)
        end
        return out
    end
    m, n = size(mp)
    out = Matrix{Any}(undef, n, m)
    for (dst_j, j) in enumerate(axes(mp, 2)), (dst_i, i) in enumerate(axes(mp, 1))
        isassigned(mp, i, j) || continue
        v = mp[i, j]
        out[dst_j, dst_i] = is_adj ? _safe_adjoint_val(v) : _safe_transpose_val(v)
    end
    return out
end

function _lift_permuted_dims(template::PermutedDimsArray, p::AbstractArray, st::_LiftState)
    perm = _permuted_dims_perm(template)
    if p isa PermutedDimsArray && _permuted_dims_perm(p) == perm
        return PermutedDimsArray(_lift_to_dual_p(parent(template), parent(p), st), perm)
    end
    N = length(perm)
    iperm = ntuple(i -> findfirst(==(i), perm)::Int, Val(N))
    src = (!isconcretetype(eltype(p)) && (_is_sparse_csc(p) || _has_union_sparse_or_la_parent(p))) ?
        _safe_materialize_array(p) : p
    p_inv = similar(src, ntuple(d -> axes(src, iperm[d]), Val(N)))
    for I in CartesianIndices(axes(src))
        isassigned(src, I) || continue
        tI = Tuple(I)
        p_inv[ntuple(d -> tI[iperm[d]], Val(N))...] = src[I]
    end
    pt = parent(template)
    if ismutable(p) || !isbitstype(typeof(p))
        empty_pt = _alloc_empty_container_like(pt, size(p_inv))
        if empty_pt !== nothing
            placeholder = PermutedDimsArray(empty_pt, perm)
            if placeholder isa typeof(template)
                _register_cyclic_lift_placeholder!(typeof(template), p, placeholder, st)
                lifted_pt = _lift_to_dual_p(pt, p_inv, st)
                _fill_rewrapped_parent!(empty_pt, lifted_pt)
                return placeholder
            end
        end
    end
    return PermutedDimsArray(_lift_to_dual_p(pt, p_inv, st), perm)
end

function _lift_reshaped_array(template::Base.ReshapedArray, p::AbstractArray, st::_LiftState)
    pt = parent(template)
    if p isa Base.ReshapedArray && ndims(parent(p)) == ndims(pt)
        return reshape(_lift_to_dual_p(pt, parent(p), st), size(p))
    end
    flat = vec(_safe_materialize_array(p))
    N = ndims(pt)
    p_parent = if N == 0
        out0 = Array{eltype(flat), 0}(undef)
        isassigned(flat, 1) && (out0[] = flat[1])
        out0
    elseif N == 1
        flat
    elseif length(flat) == length(pt)
        reshape(flat, size(pt))
    else
        reshape(flat, (length(flat), ntuple(_ -> 1, N - 1)...))
    end
    if ismutable(p) || !isbitstype(typeof(p))
        empty_pt = _alloc_empty_container_like(pt, size(p_parent))
        if empty_pt !== nothing
            placeholder = reshape(empty_pt, size(p))
            if placeholder isa typeof(template)
                _register_cyclic_lift_placeholder!(typeof(template), p, placeholder, st)
                lifted_pt = _lift_to_dual_p(pt, p_parent, st)
                _fill_rewrapped_parent!(empty_pt, lifted_pt)
                return placeholder
            end
        end
    end
    return reshape(_lift_to_dual_p(pt, p_parent, st), size(p))
end

function _lift_compatible(tv, v)
    return (tv isa Dual && v isa Real) ||
        (tv isa Complex{<:Dual} && v isa Number) ||
        (SciMLStructures.isscimlstructure(tv) && SciMLStructures.isscimlstructure(v)) ||
        (tv isa AbstractDict && v isa AbstractDict && (isempty(v) || keytype(v) <: keytype(tv))) ||
        (tv isa AbstractArray && v isa AbstractArray && ndims(tv) == ndims(v) && _elem_branch_compat(eltype(tv), v)) ||
        (tv isa NamedTuple && v isa NamedTuple && keys(tv) === keys(v)) ||
        (tv isa Tuple && v isa Tuple && length(tv) == length(v)) ||
        (typeof(tv) === typeof(v) && !(v isa Number))
end

function _val_branch_compat(@nospecialize(EV), x)
    EV isa Union && return _val_branch_compat(EV.a, x) || _val_branch_compat(EV.b, x)
    if EV isa DataType && EV <: Tuple && all(S -> S isa Type, EV.parameters)
        x isa Tuple || return false
        length(EV.parameters) == length(x) || return false
        return all(i -> _val_branch_compat(EV.parameters[i], x[i]), eachindex(x))
    end
    if EV isa DataType && EV <: NamedTuple && EV.parameters[1] isa Tuple &&
            EV.parameters[2] isa DataType && EV.parameters[2] <: Tuple &&
            all(S -> S isa Type, EV.parameters[2].parameters)
        x isa NamedTuple && EV.parameters[1] === keys(x) || return false
        fts = EV.parameters[2].parameters
        return all(i -> _val_branch_compat(fts[i], getfield(x, i)), 1:length(fts))
    end
    isconcretetype(EV) || return true
    if x isa Number
        EV <: Number || return false
        x isa Complex && !(EV <: Complex) && return false
        if x isa Dual
            if EV <: Complex{<:Dual}
                return _safe_promote_dual(real(EV), typeof(x)) === real(EV)
            end
            return EV <: Dual && _safe_promote_dual(EV, typeof(x)) === EV
        elseif x isa Complex{<:Dual}
            return EV <: Complex{<:Dual} &&
                _safe_promote_dual(real(EV), typeof(real(x))) === real(EV)
        end
        EV <: Integer && !(x isa Integer) && return false
        return true
    elseif x isa AbstractArray
        return EV <: AbstractArray && ndims(EV) == ndims(x) && _elem_branch_compat(eltype(EV), x)
    elseif x isa AbstractDict
        return EV <: AbstractDict && (isempty(x) || keytype(x) <: keytype(EV)) &&
            all(v -> _val_branch_compat(valtype(EV), v), values(x))
    elseif x isa Tuple
        EV <: Tuple || return false
        fts = fieldtypes(EV)
        length(fts) == length(x) || return false
        return all(i -> _val_branch_compat(fts[i], x[i]), eachindex(x))
    elseif x isa NamedTuple
        EV <: NamedTuple && fieldnames(EV) === keys(x) || return false
        fts = fieldtypes(EV)
        return all(i -> _val_branch_compat(fts[i], getfield(x, i)), 1:length(fts))
    end
    return x isa EV
end

function _elem_branch_compat(@nospecialize(EV), v::AbstractArray)
    isempty(v) && return true
    if !(EV isa Union) && !(EV isa DataType && (isconcretetype(EV) || EV <: Tuple || EV <: NamedTuple))
        return true
    end
    for i in eachindex(v)
        isassigned(v, i) || continue
        _val_branch_compat(EV, v[i]) || return false
    end
    return true
end

function _find_union_dual_target_pass(
        ::Type{V}, v, allow_complex_for_real::Bool,
    ) where {V}
    if V isa Union
        t_a = _find_union_dual_target_pass(V.a, v, allow_complex_for_real)
        t_a !== Nothing && return t_a
        return _find_union_dual_target_pass(V.b, v, allow_complex_for_real)
    end
    is_tup_or_nt = V isa DataType && (
        (V <: Tuple && all(S -> S isa Type, V.parameters)) ||
            (
            V <: NamedTuple && V.parameters[1] isa Tuple &&
                V.parameters[2] isa DataType && V.parameters[2] <: Tuple &&
                all(S -> S isa Type, V.parameters[2].parameters)
        )
    )
    if isconcretetype(V) || is_tup_or_nt
        if v isa Number
            if isconcretetype(V)
                if v isa Complex{<:Dual}
                    V <: Complex{<:Dual} &&
                        _safe_promote_dual(real(V), typeof(real(v))) === real(V) &&
                        return V
                elseif v isa Complex
                    V <: Complex{<:Dual} && return V
                elseif allow_complex_for_real
                    v isa Dual && V <: Complex{<:Dual} &&
                        _safe_promote_dual(real(V), typeof(v)) === real(V) && return V
                    v isa Real && !(v isa Dual) && V <: Complex && return V
                else
                    v isa Dual && V <: Dual && _safe_promote_dual(V, typeof(v)) === V && return V
                    v isa Real && !(v isa Dual) && V <: Dual && return V
                end
            end
        elseif v isa AbstractArray && V <: AbstractArray && ndims(V) == ndims(v) &&
                _elem_branch_compat(eltype(V), v)
            return V
        elseif v isa AbstractDict && V <: AbstractDict &&
                (isempty(v) || keytype(v) <: keytype(V)) &&
                all(val -> _val_branch_compat(valtype(V), val), values(v))
            return V
        elseif v isa Tuple && V <: Tuple && _val_branch_compat(V, v)
            return V
        elseif v isa NamedTuple && V <: NamedTuple && _val_branch_compat(V, v)
            return V
        end
    end
    return Nothing
end

function _find_union_dual_target(::Type{V}, v) where {V}
    t = _find_union_dual_target_pass(V, v, false)
    t !== Nothing && return t
    return v isa Real ? _find_union_dual_target_pass(V, v, true) : Nothing
end

function _has_union_target(@nospecialize(T))
    T isa Union && return true
    T isa DataType || return false
    if T <: Array && isconcretetype(T)
        return _has_union_target(eltype(T))
    elseif T <: Union{Dict, Base.ImmutableDict} && isconcretetype(T)
        return _has_union_target(valtype(T))
    elseif T <: Tuple && all(S -> S isa Type, T.parameters)
        return any(_has_union_target, T.parameters)
    elseif T <: NamedTuple && T.parameters[1] isa Tuple &&
            T.parameters[2] isa DataType && T.parameters[2] <: Tuple &&
            all(S -> S isa Type, T.parameters[2].parameters)
        return any(_has_union_target, T.parameters[2].parameters)
    end
    return false
end

function _convert_leaf_target(::Type{V}, v) where {V}
    if V isa Union
        D = _find_union_dual_target(V, v)
        D !== Nothing && return _convert_leaf_target(D, v)
    elseif V isa DataType && _has_union_target(V)
        if V <: Array && v isa AbstractArray && isconcretetype(V)
            out = Array{eltype(V), ndims(V)}(undef, size(v))
            for i in eachindex(v)
                isassigned(v, i) || continue
                out[i] = _convert_leaf_target(eltype(V), v[i])
            end
            return out
        elseif V <: Base.ImmutableDict && v isa AbstractDict && isconcretetype(V)
            K, VV = keytype(V), valtype(V)
            entries = [(convert(K, k), _convert_leaf_target(VV, val)) for (k, val) in v]
            return _build_immutable_dict(K, VV, entries)
        elseif V <: Dict && v isa AbstractDict && isconcretetype(V)
            K, VV = keytype(V), valtype(V)
            out = Dict{K, VV}()
            for (k, val) in v
                out[convert(K, k)] = _convert_leaf_target(VV, val)
            end
            return out
        elseif V <: Tuple && v isa Tuple && all(S -> S isa Type, V.parameters) &&
                length(V.parameters) == length(v)
            return ntuple(i -> _convert_leaf_target(V.parameters[i], v[i]), length(v))
        elseif V <: NamedTuple && v isa NamedTuple && V.parameters[1] isa Tuple &&
                V.parameters[1] === keys(v) && V.parameters[2] isa DataType &&
                V.parameters[2] <: Tuple && all(S -> S isa Type, V.parameters[2].parameters)
            fts = V.parameters[2].parameters
            return V(ntuple(i -> _convert_leaf_target(fts[i], getfield(v, i)), length(fts)))
        end
    end
    return convert(V, v)
end

function _lift_dict_val(template, k, v, ::Type{V}, st::_LiftState) where {V}
    if haskey(template, k)
        tv = template[k]
        (v isa typeof(tv) || _lift_compatible(tv, v)) && return _lift_to_dual_p(tv, v, st)
    end
    if v isa V && (!(v isa Number) || v isa Integer || _dual_type(V) === Nothing)
        return v
    end
    for tv in values(template)
        _lift_compatible(tv, v) && return _lift_to_dual_p(tv, v, st)
    end
    return _convert_leaf_target(V, v)
end

function _lift_array_elem(
        template, i, has_pos::Bool, v, ::Type{V}, st::_LiftState,
    ) where {V}
    if has_pos
        tv = template[i]
        (v isa typeof(tv) || _lift_compatible(tv, v)) && return _lift_to_dual_p(tv, v, st)
    end
    if v isa V && (!(v isa Number) || v isa Integer || _dual_type(V) === Nothing)
        return v
    end
    for j in eachindex(template)
        isassigned(template, j) || continue
        tv = template[j]
        _lift_compatible(tv, v) && return _lift_to_dual_p(tv, v, st)
    end
    return _convert_leaf_target(V, v)
end

function _lift_to_dual_p(template::T, p, st::_LiftState = _LiftState()) where {T}
    p isa T && return p
    if ismutable(p)
        mkey = (T, p)
        haskey(st.memo, mkey) && return st.memo[mkey]
        return _lift_to_dual_p_body(template, p, st)
    end
    if isbitstype(typeof(p)) ||
            (template isa Dual && p isa Real) ||
            (template isa Complex{<:Dual} && p isa Number)
        return _lift_to_dual_p_body(template, p, st)
    end
    return GC.@preserve p begin
        imm_key = _imm_key!(st.slot, p, st.intern)
        if imm_key !== nothing
            mkey = (T, imm_key)
            if haskey(st.imm_memo, mkey)
                st.slot[] = nothing
                return st.imm_memo[mkey]
            end
            push!(st.imm_roots, st.slot[])
            st.slot[] = nothing
            out = _lift_to_dual_p_body(template, p, st)
            st.imm_memo[mkey] = out
            return out
        end
        _lift_to_dual_p_body(template, p, st)
    end
end

@inline function _inactive_zero(::Type{E}) where {E}
    if isconcretetype(E) && E <: Number
        return (true, zero(E))
    elseif Float64 <: E
        return (true, 0.0)
    elseif Int <: E
        return (true, 0)
    end
    return (false, nothing)
end

function _rewrap_lifted_parent(pt, out, st::_LiftState)
    out isa typeof(pt) && return out
    E_t = eltype(pt)
    ok_z, zv = _inactive_zero(E_t)
    if pt isa LinearAlgebra.Diagonal
        m, n = size(out)
        d_len = min(m, n)
        d_vec = Vector{E_t}(undef, d_len)
        for i in 1:d_len
            if isassigned(out, i, i)
                d_vec[i] = out[i, i]
            elseif ok_z
                d_vec[i] = zv
            end
        end
        dp = d_vec isa typeof(parent(pt)) ? d_vec : _lift_to_dual_p(parent(pt), d_vec, st)
        return LinearAlgebra.Diagonal(dp)
    elseif pt isa LinearAlgebra.Transpose
        m, n = size(out)
        E_p = eltype(parent(pt))
        ok_zp, zvp = _inactive_zero(E_p)
        if parent(pt) isa AbstractVector && m == 1
            t_vec = Vector{E_p}(undef, n)
            for j in 1:n
                if isassigned(out, 1, j)
                    t_vec[j] = _safe_transpose_val(out[1, j])
                elseif ok_zp
                    t_vec[j] = zvp
                end
            end
            tp = t_vec isa typeof(parent(pt)) ? t_vec : _lift_to_dual_p(parent(pt), t_vec, st)
            return LinearAlgebra.Transpose(tp)
        end
        t_out = Matrix{E_p}(undef, n, m)
        for j in 1:n, i in 1:m
            if isassigned(out, i, j)
                t_out[j, i] = _safe_transpose_val(out[i, j])
            elseif ok_zp
                t_out[j, i] = zvp
            end
        end
        tp = t_out isa typeof(parent(pt)) ? t_out : _lift_to_dual_p(parent(pt), t_out, st)
        return LinearAlgebra.Transpose(tp)
    elseif pt isa LinearAlgebra.Adjoint
        m, n = size(out)
        E_p = eltype(parent(pt))
        ok_zp, zvp = _inactive_zero(E_p)
        if parent(pt) isa AbstractVector && m == 1
            a_vec = Vector{E_p}(undef, n)
            for j in 1:n
                if isassigned(out, 1, j)
                    a_vec[j] = _safe_adjoint_val(out[1, j])
                elseif ok_zp
                    a_vec[j] = zvp
                end
            end
            ap = a_vec isa typeof(parent(pt)) ? a_vec : _lift_to_dual_p(parent(pt), a_vec, st)
            return LinearAlgebra.Adjoint(ap)
        end
        a_out = Matrix{E_p}(undef, n, m)
        for j in 1:n, i in 1:m
            if isassigned(out, i, j)
                a_out[j, i] = _safe_adjoint_val(out[i, j])
            elseif ok_zp
                a_out[j, i] = zvp
            end
        end
        ap = a_out isa typeof(parent(pt)) ? a_out : _lift_to_dual_p(parent(pt), a_out, st)
        return LinearAlgebra.Adjoint(ap)
    elseif pt isa LinearAlgebra.Bidiagonal
        m, n = size(out)
        d_len = min(m, n)
        dv = Vector{E_t}(undef, d_len)
        ev = Vector{E_t}(undef, max(d_len - 1, 0))
        for i in 1:d_len
            if isassigned(out, i, i)
                dv[i] = out[i, i]
            elseif ok_z
                dv[i] = zv
            end
        end
        is_u = pt.uplo == 'U'
        for k in 1:max(d_len - 1, 0)
            ri, ci = is_u ? (k, k + 1) : (k + 1, k)
            if isassigned(out, ri, ci)
                ev[k] = out[ri, ci]
            elseif ok_z
                ev[k] = zv
            end
        end
        dv_p = dv isa typeof(pt.dv) ? dv : _lift_to_dual_p(pt.dv, dv, st)
        ev_p = ev isa typeof(pt.ev) ? ev : _lift_to_dual_p(pt.ev, ev, st)
        return LinearAlgebra.Bidiagonal(dv_p, ev_p, Symbol(pt.uplo))
    elseif pt isa LinearAlgebra.Tridiagonal
        m, n = size(out)
        d_len = min(m, n)
        off_len = max(d_len - 1, 0)
        dl = Vector{E_t}(undef, off_len)
        d = Vector{E_t}(undef, d_len)
        du = Vector{E_t}(undef, off_len)
        for i in 1:d_len
            if isassigned(out, i, i)
                d[i] = out[i, i]
            elseif ok_z
                d[i] = zv
            end
        end
        for k in 1:off_len
            if isassigned(out, k + 1, k)
                dl[k] = out[k + 1, k]
            elseif ok_z
                dl[k] = zv
            end
            if isassigned(out, k, k + 1)
                du[k] = out[k, k + 1]
            elseif ok_z
                du[k] = zv
            end
        end
        dl_p = dl isa typeof(pt.dl) ? dl : _lift_to_dual_p(pt.dl, dl, st)
        d_p = d isa typeof(pt.d) ? d : _lift_to_dual_p(pt.d, d, st)
        du_p = du isa typeof(pt.du) ? du : _lift_to_dual_p(pt.du, du, st)
        return LinearAlgebra.Tridiagonal(dl_p, d_p, du_p)
    elseif pt isa LinearAlgebra.SymTridiagonal
        m, n = size(out)
        d_len = min(m, n)
        off_len = max(d_len - 1, 0)
        dv = Vector{E_t}(undef, d_len)
        ev = Vector{E_t}(undef, off_len)
        for i in 1:d_len
            if isassigned(out, i, i)
                dv[i] = out[i, i]
            elseif ok_z
                dv[i] = zv
            end
        end
        for k in 1:off_len
            if isassigned(out, k, k + 1)
                ev[k] = out[k, k + 1]
            elseif isassigned(out, k + 1, k)
                ev[k] = out[k + 1, k]
            elseif ok_z
                ev[k] = zv
            end
        end
        dv_p = dv isa typeof(pt.dv) ? dv : _lift_to_dual_p(pt.dv, dv, st)
        ev_p = ev isa typeof(pt.ev) ? ev : _lift_to_dual_p(pt.ev, ev, st)
        return LinearAlgebra.SymTridiagonal(dv_p, ev_p)
    elseif pt isa _TriSymHessWrapper
        return _wrap_tri_sym_hess(pt, _rewrap_lifted_parent(parent(pt), out, st))
    elseif pt isa SubArray
        parent_dims, new_inds = _subarray_shape(pt, size(out))
        pt0 = parent(pt)
        if pt0 isa Array
            arr_p = Array{E_t}(undef, parent_dims...)
            for (di, si) in zip(eachindex(arr_p), eachindex(out))
                if isassigned(out, si)
                    arr_p[di] = out[si]
                elseif ok_z
                    arr_p[di] = zv
                end
            end
            return view(arr_p, new_inds...)
        elseif pt0 isa StaticArray
            return _lift_subarray(pt, out, st)
        end
        arr = Tuple(parent_dims) == size(out) ? out : reshape(out, parent_dims...)
        wrapped_p = arr isa typeof(pt0) ? arr : _rewrap_lifted_parent(pt0, arr, st)
        return view(wrapped_p, new_inds...)
    elseif pt isa Base.ReshapedArray
        pt0 = parent(pt)
        p_out = if ndims(pt0) == 1
            v = Vector{E_t}(undef, length(out))
            for (di, si) in zip(eachindex(v), eachindex(out))
                if isassigned(out, si)
                    v[di] = out[si]
                elseif ok_z
                    v[di] = zv
                end
            end
            v
        elseif length(out) == length(pt0)
            a = Array{E_t}(undef, size(pt0)...)
            for (di, si) in zip(eachindex(a), eachindex(out))
                if isassigned(out, si)
                    a[di] = out[si]
                elseif ok_z
                    a[di] = zv
                end
            end
            a
        else
            out
        end
        rp = p_out isa typeof(pt0) ? p_out : _rewrap_lifted_parent(pt0, p_out, st)
        return reshape(rp, size(out))
    elseif pt isa PermutedDimsArray
        perm = _permuted_dims_perm(pt)
        N = length(perm)
        iperm = ntuple(i -> findfirst(==(i), perm)::Int, Val(N))
        p_inv = similar(Array{E_t}, ntuple(d -> axes(out, iperm[d]), Val(N)))
        for I in CartesianIndices(axes(out))
            tI = Tuple(I)
            dst_I = ntuple(d -> tI[iperm[d]], Val(N))
            if isassigned(out, I)
                p_inv[dst_I...] = out[I]
            elseif ok_z
                p_inv[dst_I...] = zv
            end
        end
        pp_w = p_inv isa typeof(parent(pt)) ? p_inv : _rewrap_lifted_parent(parent(pt), p_inv, st)
        return PermutedDimsArray(pp_w, perm)
    end
    return _lift_to_dual_p(pt, out, st)
end

function _lift_tri_sym_hess_parent(
        template::_TriSymHessWrapper,
        p::_TriSymHessWrapper,
        st::_LiftState,
    )
    pt = parent(template)
    pp = parent(p)
    is_sh = template isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian} &&
        p isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}
    same_uplo = !is_sh || template.uplo == p.uplo
    E_t = eltype(pt)
    E_p = eltype(pp)
    if same_uplo && isconcretetype(E_t) && E_t <: Number &&
            isconcretetype(E_p) && E_p <: Number &&
            (E_p <: Real || E_t <: Complex) &&
            (_dual_type(E_p) === Nothing || _dual_type(E_p) === _dual_type(E_t))
        return _lift_to_dual_p(pt, pp, st)
    end
    m, n = size(pp)
    if _is_sparse_csc(pp)
        rv = getfield(pp, :rowval)
        cp = getfield(pp, :colptr)
        nz = getfield(pp, :nzval)
        out_m, out_n = same_uplo ? (m, n) : (n, m)
        new_cp = fill(one(eltype(cp)), out_n + 1)
        new_rv = eltype(rv)[]
        new_nz = E_t[]
        out_sp = _is_sparse_csc(pt) ?
            typeof(pt).name.wrapper(out_m, out_n, new_cp, new_rv, new_nz) :
            typeof(pp).name.wrapper(out_m, out_n, new_cp, new_rv, new_nz)
        if out_sp isa typeof(pt)
            _register_cyclic_lift_placeholder!(
                typeof(template), p, _wrap_tri_sym_hess(template, out_sp), st
            )
        end
        D_t = _dual_type(E_t)
        if same_uplo
            for col in 1:n
                new_cp[col] = length(new_rv) + 1
                for ptr in cp[col]:(cp[col + 1] - 1)
                    row = rv[ptr]
                    pv = nz[ptr]
                    if !_is_active_entry(p, row, col)
                        if pv isa E_t && (_dual_type(typeof(pv)) === Nothing || _dual_type(typeof(pv)) === D_t)
                            push!(new_rv, row)
                            push!(new_nz, pv)
                        end
                        continue
                    end
                    if p isa LinearAlgebra.Hermitian && row == col && pv isa Number
                        pv = real(pv)
                    end
                    if _is_active_entry(template, row, col)
                        st_t, tv = _safe_stored_entry(pt, row, col)
                        lv = (
                                st_t == Int8(2) &&
                                (pv isa typeof(tv) || _lift_compatible(tv, pv))
                            ) ? _lift_to_dual_p(tv, pv, st) :
                            _convert_leaf_target(E_t, pv)
                    else
                        lv = _convert_leaf_target(E_t, pv)
                    end
                    push!(new_rv, row)
                    push!(new_nz, lv)
                end
            end
            new_cp[n + 1] = length(new_rv) + 1
        else
            # Flipped Symmetric/Hermitian uplo: transpose active entries into template.uplo's triangle.
            col_rows = [eltype(rv)[] for _ in 1:m]
            col_vals = [E_t[] for _ in 1:m]
            for col in 1:n
                for ptr in cp[col]:(cp[col + 1] - 1)
                    row = rv[ptr]
                    _is_active_entry(p, row, col) || continue
                    pv = nz[ptr]
                    if row != col
                        pv = p isa LinearAlgebra.Hermitian ? _safe_adjoint_val(pv) :
                            _safe_transpose_val(pv)
                    elseif p isa LinearAlgebra.Hermitian && pv isa Number
                        pv = real(pv)
                    end
                    ti, tj = col, row
                    if _is_active_entry(template, ti, tj)
                        st_t, tv = _safe_stored_entry(pt, ti, tj)
                        lv = (
                                st_t == Int8(2) &&
                                (pv isa typeof(tv) || _lift_compatible(tv, pv))
                            ) ? _lift_to_dual_p(tv, pv, st) :
                            _convert_leaf_target(E_t, pv)
                    else
                        lv = _convert_leaf_target(E_t, pv)
                    end
                    push!(col_rows[tj], ti)
                    push!(col_vals[tj], lv)
                end
            end
            for tj in 1:m
                new_cp[tj] = length(new_rv) + 1
                append!(new_rv, col_rows[tj])
                append!(new_nz, col_vals[tj])
            end
            new_cp[m + 1] = length(new_rv) + 1
        end
        return _rewrap_lifted_parent(pt, out_sp, st)
    end
    out = Array{E_t}(undef, m, n)
    placeholder = out isa typeof(pt) ? out : _alloc_empty_container_like(pt, (m, n))
    if placeholder !== nothing && placeholder isa typeof(pt)
        _register_cyclic_lift_placeholder!(
            typeof(template), p, _wrap_tri_sym_hess(template, placeholder), st
        )
    end
    ok_z, zv = _inactive_zero(E_t)
    concrete_num_t = isconcretetype(E_t) && E_t <: Number
    D_t = _dual_type(E_t)
    for j in 1:n, i in 1:m
        if !_is_active_entry(template, i, j)
            if same_uplo
                st_p, pv = _safe_stored_entry(pp, i, j)
                if st_p == Int8(2) && pv isa E_t &&
                        (_dual_type(typeof(pv)) === Nothing || _dual_type(typeof(pv)) === D_t)
                    out[i, j] = pv
                elseif ok_z
                    out[i, j] = zv
                end
            elseif ok_z
                out[i, j] = zv
            end
            continue
        end
        pi, pj = same_uplo ? (i, j) : (j, i)
        st_p, pv = _safe_stored_entry(pp, pi, pj)
        if st_p == Int8(-1)
            concrete_num_t && (out[i, j] = zero(E_t))
            continue
        elseif st_p == Int8(0)
            ok_z && (out[i, j] = zv)
            continue
        elseif st_p == Int8(1)
            out[i, j] = concrete_num_t ? one(E_t) : _convert_leaf_target(E_t, 1)
            continue
        end
        if i == j && p isa LinearAlgebra.Hermitian && pv isa Number
            pv = real(pv)
        elseif !same_uplo && i != j
            pv = p isa LinearAlgebra.Hermitian ? _safe_adjoint_val(pv) :
                _safe_transpose_val(pv)
        end
        st_t, tv = _safe_stored_entry(pt, i, j)
        out[i, j] = (
                st_t == Int8(2) &&
                (pv isa typeof(tv) || _lift_compatible(tv, pv))
            ) ? _lift_to_dual_p(tv, pv, st) :
            _convert_leaf_target(E_t, pv)
    end
    if placeholder !== nothing && placeholder isa typeof(pt)
        placeholder !== out && _fill_rewrapped_parent!(placeholder, out)
        return placeholder
    end
    return _rewrap_lifted_parent(pt, out, st)
end

function _lift_to_dual_p_body(template::T, p, st::_LiftState) where {T}
    if template isa Dual && p isa Real
        return convert(T, p)
    elseif template isa Complex{<:Dual} && p isa Number
        return convert(T, p)
    elseif _is_array_partition(template) && _is_array_partition(p)
        return T.name.wrapper(_lift_to_dual_p(getfield(template, :x), getfield(p, :x), st))
    elseif _is_vector_of_array(template) && _is_vector_of_array(p)
        return T.name.wrapper(_lift_to_dual_p(getfield(template, :u), getfield(p, :u), st))
    elseif !_is_builtin_dict(template) && !_is_builtin_array(template) &&
            !_is_structured_array(template) &&
            SciMLStructures.isscimlstructure(template) && SciMLStructures.isscimlstructure(p)
        lifted = _lift_sciml(template, p, st)
        lifted !== p && typeof(lifted).name.wrapper === T.name.wrapper && return lifted
    end
    if template isa Base.ImmutableDict && p isa Base.ImmutableDict
        K = keytype(template)
        V = valtype(template)
        entries = [(k, _lift_dict_val(template, k, v, V, st)) for (k, v) in p]
        return _build_immutable_dict(K, V, entries)
    elseif template isa AbstractDict && p isa AbstractDict
        K = keytype(template)
        V = valtype(template)
        out = empty(template, K, V)
        ismutable(p) && (st.memo[(T, p)] = out)
        for (k, v) in p
            out[k] = _lift_dict_val(template, k, v, V, st)
        end
        return out
    elseif template isa NamedTuple && p isa NamedTuple && keys(template) === keys(p)
        if T isa DataType && !isconcretetype(T.parameters[2])
            vals = ntuple(length(keys(template))) do i
                tv = getfield(template, i)
                pv = getfield(p, i)
                F = fieldtype(T, i)
                (pv isa typeof(tv) || _lift_compatible(tv, pv)) &&
                    return _lift_to_dual_p(tv, pv, st)
                if pv isa F && (!(pv isa Number) || pv isa Integer || _dual_type(F) === Nothing)
                    return pv
                end
                return _convert_leaf_target(F, pv)
            end
            return T(vals)
        end
        return NamedTuple{keys(template)}(
            map((tv, pv) -> _lift_to_dual_p(tv, pv, st), values(template), values(p))
        )
    elseif template isa Tuple && p isa Tuple && length(template) == length(p)
        return map((tv, pv) -> _lift_to_dual_p(tv, pv, st), template, p)
    elseif template isa SubArray && p isa AbstractArray
        return _lift_subarray(template, p, st)
    elseif template isa PermutedDimsArray && p isa AbstractArray
        return _lift_permuted_dims(template, p, st)
    elseif template isa Base.ReshapedArray && p isa AbstractArray
        return _lift_reshaped_array(template, p, st)
    elseif template isa LinearAlgebra.Diagonal && p isa LinearAlgebra.Diagonal
        return LinearAlgebra.Diagonal(_lift_to_dual_p(parent(template), parent(p), st))
    elseif template isa Union{
            LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
            LinearAlgebra.UnitUpperTriangular, LinearAlgebra.UnitLowerTriangular,
        } && p isa typeof(template).name.wrapper
        return typeof(template).name.wrapper(_lift_tri_sym_hess_parent(template, p, st))
    elseif template isa LinearAlgebra.Symmetric && p isa LinearAlgebra.Symmetric
        return LinearAlgebra.Symmetric(_lift_tri_sym_hess_parent(template, p, st), Symbol(template.uplo))
    elseif template isa LinearAlgebra.Hermitian && p isa LinearAlgebra.Hermitian
        return LinearAlgebra.Hermitian(_lift_tri_sym_hess_parent(template, p, st), Symbol(template.uplo))
    elseif template isa LinearAlgebra.Adjoint && p isa AbstractArray
        pt_p = parent(template)
        p_parent = if p isa LinearAlgebra.Adjoint
            pp_raw = parent(p)
            if pt_p isa AbstractVector && ndims(pp_raw) == 2 && size(pp_raw, 2) == 1
                vec(pp_raw)
            elseif pt_p isa AbstractMatrix && pp_raw isa AbstractVector
                reshape(pp_raw, :, 1)
            else
                pp_raw
            end
        elseif isconcretetype(eltype(p)) && eltype(p) <: Number
            (pt_p isa AbstractVector && ndims(p) == 2 && size(p, 1) == 1) ?
                vec(adjoint(p)) : adjoint(p)
        else
            _untranspose_for_lift(p, true, pt_p isa AbstractVector)
        end
        return LinearAlgebra.Adjoint(_lift_to_dual_p(pt_p, p_parent, st))
    elseif template isa LinearAlgebra.Transpose && p isa AbstractArray
        pt_p = parent(template)
        p_parent = if p isa LinearAlgebra.Transpose
            pp_raw = parent(p)
            if pt_p isa AbstractVector && ndims(pp_raw) == 2 && size(pp_raw, 2) == 1
                vec(pp_raw)
            elseif pt_p isa AbstractMatrix && pp_raw isa AbstractVector
                reshape(pp_raw, :, 1)
            else
                pp_raw
            end
        elseif isconcretetype(eltype(p)) && eltype(p) <: Number
            (pt_p isa AbstractVector && ndims(p) == 2 && size(p, 1) == 1) ?
                vec(transpose(p)) : transpose(p)
        else
            _untranspose_for_lift(p, false, pt_p isa AbstractVector)
        end
        return LinearAlgebra.Transpose(_lift_to_dual_p(pt_p, p_parent, st))
    elseif template isa LinearAlgebra.UpperHessenberg && p isa LinearAlgebra.UpperHessenberg
        return LinearAlgebra.UpperHessenberg(_lift_tri_sym_hess_parent(template, p, st))
    elseif template isa LinearAlgebra.Bidiagonal && p isa LinearAlgebra.Bidiagonal
        return LinearAlgebra.Bidiagonal(
            _lift_to_dual_p(template.dv, p.dv, st),
            _lift_to_dual_p(template.ev, p.ev, st),
            Symbol(p.uplo),
        )
    elseif template isa LinearAlgebra.Tridiagonal && p isa LinearAlgebra.Tridiagonal
        return LinearAlgebra.Tridiagonal(
            _lift_to_dual_p(template.dl, p.dl, st),
            _lift_to_dual_p(template.d, p.d, st),
            _lift_to_dual_p(template.du, p.du, st),
        )
    elseif template isa LinearAlgebra.SymTridiagonal && p isa LinearAlgebra.SymTridiagonal
        return LinearAlgebra.SymTridiagonal(
            _lift_to_dual_p(template.dv, p.dv, st),
            _lift_to_dual_p(template.ev, p.ev, st),
        )
    elseif _is_sparse_csc(template) && _is_sparse_csc(p)
        colptr = convert(typeof(getfield(template, :colptr)), getfield(p, :colptr))
        rowval = convert(typeof(getfield(template, :rowval)), getfield(p, :rowval))
        nz_new = _lift_to_dual_p(getfield(template, :nzval), getfield(p, :nzval), st)
        return typeof(template).name.wrapper(size(p, 1), size(p, 2), colptr, rowval, nz_new)
    elseif _is_sparse_vec(template) && _is_sparse_vec(p)
        nzind = convert(typeof(getfield(template, :nzind)), getfield(p, :nzind))
        nz_new = _lift_to_dual_p(getfield(template, :nzval), getfield(p, :nzval), st)
        return typeof(template).name.wrapper(length(p), nzind, nz_new)
    elseif _is_sparse_csc(template) && p isa AbstractMatrix
        m, n = size(p)
        Ti = eltype(getfield(template, :colptr))
        E_t = eltype(T)
        new_cp = fill(one(Ti), n + 1)
        new_rv = Ti[]
        new_nz = E_t[]
        out = T.name.wrapper(m, n, new_cp, new_rv, new_nz)
        _register_cyclic_lift_placeholder!(T, p, out, st)
        same_sz = size(template) == size(p)
        for (col, j) in enumerate(axes(p, 2))
            new_cp[col] = Ti(length(new_rv) + 1)
            for (row, i) in enumerate(axes(p, 1))
                st_p, pv = _safe_stored_entry(p, i, j)
                (st_p == Int8(-1) || st_p == Int8(0)) && continue
                pv_val = st_p == Int8(1) ? 1 : pv
                pv_val isa Number && iszero(pv_val) && continue
                lv = if same_sz
                    st_t, tv = _safe_stored_entry(template, row, col)
                    (
                            st_t == Int8(2) &&
                            (pv_val isa typeof(tv) || _lift_compatible(tv, pv_val))
                        ) ? _lift_to_dual_p(tv, pv_val, st) :
                        _convert_leaf_target(E_t, pv_val)
                else
                    _convert_leaf_target(E_t, pv_val)
                end
                push!(new_rv, Ti(row))
                push!(new_nz, lv)
            end
        end
        new_cp[n + 1] = Ti(length(new_rv) + 1)
        return out
    elseif _is_sparse_vec(template) && p isa AbstractVector
        n = length(p)
        Ti = eltype(getfield(template, :nzind))
        E_t = eltype(T)
        new_ind = Ti[]
        new_nz = E_t[]
        out = T.name.wrapper(n, new_ind, new_nz)
        _register_cyclic_lift_placeholder!(T, p, out, st)
        same_sz = length(template) == n
        for (pos, i) in enumerate(axes(p, 1))
            st_p, pv = _safe_stored_1d(p, i)
            (st_p == Int8(-1) || st_p == Int8(0)) && continue
            pv_val = st_p == Int8(1) ? 1 : pv
            pv_val isa Number && iszero(pv_val) && continue
            lv = if same_sz
                st_t, tv = _safe_stored_1d(template, pos)
                (
                        st_t == Int8(2) &&
                        (pv_val isa typeof(tv) || _lift_compatible(tv, pv_val))
                    ) ? _lift_to_dual_p(tv, pv_val, st) :
                    _convert_leaf_target(E_t, pv_val)
            else
                _convert_leaf_target(E_t, pv_val)
            end
            push!(new_ind, Ti(pos))
            push!(new_nz, lv)
        end
        return out
    elseif template isa UnitRange && p isa AbstractRange
        (p isa AbstractUnitRange || isone(step(p))) || throw(
            ArgumentError("cannot convert range with step $(step(p)) to $(T)")
        )
        E = eltype(T)
        s_v = convert(E, first(p))
        e_v = convert(E, last(p))
        e_pad = (
                !isempty(p) && (
                    _strip_all_duals(s_v) isa AbstractFloat ||
                    _strip_all_duals(e_v) isa AbstractFloat
                )
            ) ? e_v + oftype(e_v, 0.5) : e_v
        return UnitRange{E}(s_v, e_pad)
    elseif template isa LinRange && p isa AbstractRange
        E = eltype(T)
        return LinRange{E, typeof(template.len)}(
            convert(E, first(p)), convert(E, last(p)), length(p)
        )
    elseif template isa StepRangeLen && p isa AbstractRange
        E = eltype(T)
        R = typeof(template.ref)
        S = typeof(template.step)
        p_tp_ref = p isa StepRangeLen && _is_twice_precision_type(typeof(p.ref))
        ref_v = if _is_twice_precision_type(R)
            hi_T = typeof(getfield(template.ref, :hi))
            p_tp_ref ?
                R(convert(hi_T, getfield(p.ref, :hi)), convert(hi_T, getfield(p.ref, :lo))) :
                R(convert(hi_T, first(p)))
        else
            (p isa StepRangeLen && !p_tp_ref) ? convert(R, p.ref) : convert(R, first(p))
        end
        p_tp_step = p isa StepRangeLen && _is_twice_precision_type(typeof(p.step))
        step_v = if _is_twice_precision_type(S)
            hi_T = typeof(getfield(template.step, :hi))
            p_tp_step ?
                S(convert(hi_T, getfield(p.step, :hi)), convert(hi_T, getfield(p.step, :lo))) :
                S(convert(hi_T, step(p)))
        else
            convert(S, step(p))
        end
        off = (p isa StepRangeLen && (_is_twice_precision_type(R) == p_tp_ref)) ? p.offset : 1
        return StepRangeLen{E, R, S, typeof(template.len)}(ref_v, step_v, length(p), off)
    elseif template isa StepRange && p isa AbstractRange
        E = eltype(T)
        S = typeof(template.step)
        s_v = convert(E, first(p))
        if length(p) == 1 && iszero(step(p))
            return StepRange{E, S}(s_v, one(S), s_v)
        end
        if isempty(p) && iszero(step(p))
            return StepRange{E, S}(s_v, one(S), s_v - oneunit(s_v))
        end
        st_v = convert(S, step(p))
        e_v = convert(E, last(p))
        e_pad = (
                !isempty(p) && (
                    _strip_all_duals(s_v) isa AbstractFloat ||
                    _strip_all_duals(st_v) isa AbstractFloat ||
                    _strip_all_duals(e_v) isa AbstractFloat
                )
            ) ? e_v + oftype(e_v, st_v / 2) : e_v
        return StepRange{E, S}(s_v, st_v, e_pad)
    elseif template isa AbstractArray
        if isconcretetype(eltype(T)) && eltype(T) <: Number
            out = if p isa AbstractArray &&
                    any(ax -> first(ax) != 1, axes(template)) &&
                    !any(ax -> first(ax) != 1, axes(p)) &&
                    size(p) == size(template) &&
                    ArrayInterface.can_setindex(template)
                sim = similar(template, eltype(T))
                for (io, ip) in zip(eachindex(sim), eachindex(p))
                    isassigned(p, ip) || continue
                    sim[io] = _convert_leaf_target(eltype(T), p[ip])
                end
                sim
            elseif !(T <: Union{Array, StaticArray}) && p isa AbstractArray &&
                    !(p isa Union{SubArray, Base.ReshapedArray, PermutedDimsArray}) &&
                    typeof(p).name.wrapper === T.name.wrapper
                mapped = map(_ConvertEltype{eltype(T)}(), p)
                if mapped isa T
                    mapped
                else
                    bc = broadcast(_ConvertEltype{eltype(T)}(), p)
                    bc isa T ? bc : convert(T, p)
                end
            else
                convert(T, p)
            end
            ismutable(p) && ismutable(out) && (st.memo[(T, p)] = out)
            return out
        elseif p isa AbstractArray
            if any(ax -> first(ax) != 1, axes(template)) &&
                    !any(ax -> first(ax) != 1, axes(p)) &&
                    size(p) == size(template) &&
                    ArrayInterface.can_setindex(template)
                out = similar(template, eltype(T))
                ismutable(p) && (st.memo[(T, p)] = out)
                for (it, io, ip) in zip(eachindex(template), eachindex(out), eachindex(p))
                    isassigned(p, ip) || continue
                    has_pos = isassigned(template, it)
                    out[io] = _lift_array_elem(template, it, has_pos, p[ip], eltype(T), st)
                end
                return out
            end
            if template isa StaticArray && isconcretetype(T) && size(template) == size(p)
                vals = ntuple(length(template)) do i
                    tv = template[i]
                    pv = p[i]
                    (pv isa typeof(tv) || _lift_compatible(tv, pv)) ?
                        _lift_to_dual_p(tv, pv, st) :
                        _lift_array_elem(template, i, true, pv, eltype(T), st)
                end
                return T(vals)
            end
            if ArrayInterface.can_setindex(p)
                out = similar(p, eltype(T))
                _register_cyclic_lift_placeholder!(T, p, out, st)
                same_size = size(template) == size(p)
                for i in eachindex(p)
                    isassigned(p, i) || continue
                    has_pos = same_size && isassigned(template, i)
                    out[i] = _lift_array_elem(template, i, has_pos, p[i], eltype(T), st)
                end
                return out
            end
            if template isa Array && !(ismutable(p) && ArrayInterface.can_setindex(p))
                out = similar(Array{eltype(T)}, axes(p))
                same_size = size(template) == size(p)
                for i in eachindex(p)
                    isassigned(p, i) || continue
                    has_pos = same_size && isassigned(template, i)
                    out[i] = _lift_array_elem(template, i, has_pos, p[i], eltype(T), st)
                end
                return out
            end
            if size(template) == size(p)
                return map(
                    (tv, pv) -> (pv isa typeof(tv) || _lift_compatible(tv, pv)) ?
                        _lift_to_dual_p(tv, pv, st) :
                        _lift_array_elem(template, firstindex(template), false, pv, eltype(T), st),
                    template, p,
                )
            end
            return map(
                v -> _lift_array_elem(template, firstindex(template), false, v, eltype(T), st),
                p,
            )
        end
        return convert(T, p)
    elseif template isa LinearAlgebra.UniformScaling && p isa LinearAlgebra.UniformScaling
        return LinearAlgebra.UniformScaling(_lift_to_dual_p(template.λ, p.λ, st))
    elseif SciMLStructures.isscimlstructure(template) && SciMLStructures.isscimlstructure(p)
        return _lift_sciml(template, p, st)
    end
    return convert(T, p)
end

function _lift_sciml(template::T, p, st::_LiftState) where {T}
    if ismutable(p)
        mkey = (T, p)
        if mkey in st.active
            shell = _alloc_cyclic_lift_sciml(template, p, st)
            st.memo[mkey] = shell
            return shell
        end
        push!(st.active, mkey)
        out = try
            _lift_portions(template, p, FD_PORTIONS, st)
        finally
            delete!(st.active, mkey)
        end
        return _finish_mutable_lift_sciml!(T, p, out, st)
    end
    return _lift_portions(template, p, FD_PORTIONS, st)
end

_lift_portions(template, p, ::Tuple{}, st::_LiftState) = p
function _lift_portions(template, p, portions::Tuple, st::_LiftState)
    return _lift_portions(
        template, _lift_portion(template, p, first(portions), st), Base.tail(portions), st
    )
end

function _lift_portion(template, p, portion::S, st::_LiftState) where {S}
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(template)}) || return p
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(p)}) || return p
    tbuf = SciMLStructures.canonicalize(portion, template)[1]
    pbuf, repack, _ = SciMLStructures.canonicalize(portion, p)
    (tbuf === nothing || pbuf === nothing) && return p
    (
        _is_self_aliasing_array_buf(template, tbuf) ||
            _is_self_aliasing_array_buf(p, pbuf) ||
            (tbuf === template && pbuf === p && !(ismutable(p) && (typeof(template), p) in st.active))
    ) && return p
    typeof(pbuf) === typeof(tbuf) && return p
    _has_duals(tbuf) || return p
    lifted = _lift_to_dual_p(tbuf, pbuf, st)
    if hasmethod(SciMLStructures.replace, Tuple{S, typeof(p), typeof(lifted)})
        return SciMLStructures.replace(portion, p, lifted)
    end
    (
        repack === nothing || ismutable(p) || (
            hasmethod(SciMLStructures.ismutablescimlstructure, Tuple{typeof(p)}) &&
                SciMLStructures.ismutablescimlstructure(p)
        )
    ) && return p
    return repack(lifted)
end

struct _ConvertEltype{T} end
@inline (::_ConvertEltype{T})(x) where {T} = convert(T, x)

_convert_u0_eltype(::Type{D}, u0::Number) where {D} = convert(D, u0)
_convert_u0_eltype(::Type{D}, u0::AbstractArray{D}) where {D} = u0
_convert_u0_eltype(::Type{D}, u0::AbstractArray) where {D} = map(_ConvertEltype{D}(), u0)
_convert_u0_eltype(::Type, u0) = u0

function _lift_u0_to_dual(u0, d::Dual, copy_alias::Bool = false)
    E = eltype(u0)
    D_u0 = if E <: Dual
        P = _safe_promote_dual(E, typeof(d))
        P === _UnorderableDual ? E : P
    else
        promote_type(E, typeof(d))
    end
    if u0 isa AbstractArray && E === D_u0
        return copy_alias && ArrayInterface.can_setindex(u0) ? copy(u0) : u0
    end
    return _convert_u0_eltype(D_u0, u0)
end

function _coerce_prob_u0(target::T, u0) where {T}
    u0 isa T && return u0
    d_target = _dual_zero(target)
    if d_target isa Dual
        u0_clean = u0
        while true
            d_cur = _dual_zero(u0_clean)
            d_cur isa Dual || break
            _same_tag(d_target, d_cur) && break
            D_prom = _safe_promote_dual(typeof(d_cur), typeof(d_target))
            D_prom !== _UnorderableDual && _same_tag(zero(D_prom), d_target) && break
            u0_next = _strip_duals(u0_clean)
            u0_next === u0_clean && break
            u0_clean = u0_next
        end
        return convert(T, u0_clean)
    end
    u0_clean = u0
    while _has_duals(u0_clean)
        u0_next = _strip_duals(u0_clean)
        u0_next === u0_clean && break
        u0_clean = u0_next
    end
    return convert(T, u0_clean)
end

function InternalAPI.reinit!(
        cache::NonlinearSolveForwardDiffCache, args...;
        p = cache.p, u0 = nothing, u = nothing, abstol = nothing, reltol = nothing, kwargs...
    )
    _dual_zero(p) isa _UnorderableDual && throw(
        ArgumentError(lazy"cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
    )
    has_p_tag = _has_tag_in_container(cache.dual, p)
    raw_values_p = has_p_tag ? _strip_duals(p) : p
    if has_p_tag
        _is_stripped(p, raw_values_p) || throw(
            ArgumentError(lazy"cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
        )
    end
    if has_p_tag && !_has_tag_in_container(cache.dual, cache.p) && !(p isa typeof(cache.p))
        throw(
            ArgumentError(
                lazy"cannot reinitialize a cache initialized with primal parameters of type $(typeof(cache.p)) using Dual-valued parameters of type $(typeof(p))"
            )
        )
    end
    # A Dual-free `p` lifts to the Dual container type with zero partials before stripping
    # so nested AD caches preserve the inner-Dual type of `cache.values_p`.
    dual_p = _lift_to_dual_p(cache.p, p)
    values_p = if dual_p === p && has_p_tag
        raw_values_p
    elseif !has_p_tag && !_has_tag_in_container(cache.dual, cache.values_p)
        _lift_to_dual_p(cache.values_p, raw_values_p)
    else
        d_p = _dual_zero(dual_p)
        d_strip = (d_p isa Dual && _same_tag(d_p, cache.dual)) ? d_p :
            _combine_dual(cache.dual, d_p)
        d_strip isa _UnorderableDual && throw(
            ArgumentError(lazy"cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
        )
        d_strip isa Dual ?
            (GC.@preserve dual_p _map_duals(StripDual{typeof(d_strip)}(), dual_p)) :
            dual_p
    end
    if typeof(values_p) !== typeof(cache.values_p)
        values_p = _lift_to_dual_p(cache.values_p, values_p)
    end
    u0_state = u0 === nothing ? NonlinearSolveBase.get_u(cache.cache) : u0
    _dual_zero(u0_state) isa _UnorderableDual && throw(
        ArgumentError(lazy"cannot strip ForwardDiff Duals from u0 of type $(typeof(u0_state))")
    )
    a = _primal_tol(abstol)
    r = _primal_tol(reltol)
    if cache.native isa Val{true}
        u0_d = _dual_zero(u0_state)
        if u0_d isa Dual && !_same_tag(u0_d, cache.dual) &&
                _safe_promote_dual(typeof(cache.dual), typeof(u0_d)) !== typeof(cache.dual)
            throw(
                ArgumentError(
                    lazy"cannot reinitialize a cache with Dual tag $(typeof(cache.dual)) using u0 of type $(typeof(u0_state))"
                )
            )
        end
        state = convert(typeof(NonlinearSolveBase.get_u(cache.cache)), u0_state)
        _invoke_with_tols(SciMLBase.reinit!, a, r, cache.cache, state; p = dual_p, kwargs...)
    elseif u0 === nothing && cache.cache isa NonlinearSolveForwardDiffCache
        _invoke_with_tols(SciMLBase.reinit!, a, r, cache.cache; p = values_p, kwargs...)
    else
        has_u0_tag = _has_tag_in_container(cache.dual, u0_state)
        if !has_u0_tag
            u0_d = _dual_zero(u0_state)
            if u0_d isa Dual &&
                    _safe_promote_dual(typeof(cache.dual), typeof(u0_d)) !== typeof(cache.dual)
                throw(
                    ArgumentError(
                        lazy"cannot reinitialize a cache with Dual tag $(typeof(cache.dual)) using u0 of type $(typeof(u0_state))"
                    )
                )
            end
        end
        u0_stripped = has_u0_tag ? _strip_duals(u0_state) : u0_state
        if has_u0_tag
            _is_stripped(u0_state, u0_stripped) || throw(
                ArgumentError(lazy"cannot strip ForwardDiff Duals from u0 of type $(typeof(u0_state))")
            )
        end
        _invoke_with_tols(SciMLBase.reinit!, a, r, cache.cache, u0_stripped; p = values_p, kwargs...)
    end
    cache.p = dual_p
    cache.values_p = values_p
    if !(cache.prob isa IntervalNonlinearProblem)
        prob_p = typeof(cache.prob.p) === typeof(dual_p) ? dual_p :
            (typeof(cache.prob.p) === typeof(values_p) ? values_p : cache.prob.p)
        prob_u0 = u0 === nothing ? cache.prob.u0 : _coerce_prob_u0(cache.prob.u0, u0)
        cache.prob = _replace_u0_p(cache.prob, prob_u0, prob_p)
        if u0 !== nothing
            u0_dual = _coerce_prob_u0(cache.u0_dual, u0)
            cache.u0_dual = cache.alias_u0 && u0_dual isa AbstractArray &&
                ArrayInterface.can_setindex(u0_dual) ? copy(u0_dual) : u0_dual
        end
    end
    return cache
end

function _valid_post_cache(c)
    c === nothing && return nothing
    c isa NonlinearSolveForwardDiffCache && return _valid_post_cache(c.cache)
    c isa NonlinearSolveBase.NonlinearSolveNoInitCache && return nothing
    if c isa NonlinearSolveBase.NonlinearSolvePolyAlgorithmCache
        if 1 <= c.current <= length(c.caches)
            return _valid_post_cache(c.caches[c.current])
        elseif 1 <= c.best <= length(c.caches)
            return _valid_post_cache(c.caches[c.best])
        end
        return nothing
    end
    return c
end

function CommonSolve.solve!(cache::NonlinearSolveForwardDiffCache)
    sol = solve!(cache.cache)
    u = cache.native isa Val{true} ? _strip_duals(sol.u) : sol.u
    post_cache = if cache.native isa Val{true}
        vc = _valid_post_cache(cache.cache)
        if vc === nothing
            nothing
        else
            _PostconditionSolutionCache(
                u, _strip_duals(NonlinearSolveBase.get_fu(vc)),
                NonlinearSolveBase.get_nsteps(vc),
                _primal_tol(NonlinearSolveBase.get_abstol(vc)),
                _primal_tol(NonlinearSolveBase.get_reltol(vc)),
            )
        end
    else
        _valid_post_cache(cache.cache)
    end
    return _build_dual_solution(
        cache.prob, cache.alg, sol, cache.p, cache.values_p, cache.dual, u;
        alias_u0 = cache.alias_u0, postcondition = cache.postcondition,
        post_cache, u0_ad = cache.u0_dual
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
    d_out = _problem_outer_dual(ad_prob, d)
    return d_out isa Dual ? d_out : d
end

@inline function _is_symbolic_p_override(p, prob_p)
    return (p isa AbstractDict || p isa AbstractArray{<:Pair} || p isa Tuple{Vararg{Pair}}) &&
        !(prob_p isa AbstractDict)
end

@inline function _candidate_dual(prob, p)
    d = _dual_zero(p)
    d isa Dual && return d
    if p !== prob.p && _is_symbolic_p_override(p, prob.p)
        d = _dual_zero(prob.p)
        d isa Dual && return d
    end
    return _dual_zero_bounds(prob)
end

function _function_has_duals(f)
    raw_f = is_fw_wrapped(f.f) ? NonlinearSolveBase.get_raw_f(f.f) : f.f
    _has_duals(raw_f) && return true
    T = typeof(f)
    if hasfield(T, :jac) && (jac = getfield(f, :jac)) !== nothing && _has_duals(jac)
        return true
    end
    if hasfield(T, :jvp) && (jvp = getfield(f, :jvp)) !== nothing && _has_duals(jvp)
        return true
    end
    if hasfield(T, :vjp) && (vjp = getfield(f, :vjp)) !== nothing && _has_duals(vjp)
        return true
    end
    if hasfield(T, :hess) && (hess = getfield(f, :hess)) !== nothing && _has_duals(hess)
        return true
    end
    return false
end

function _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    u0 !== nothing && d isa Dual || return nothing
    if u0 === prob.u0
        ForwardDiff.can_dual(eltype(u0)) || return nothing
    end
    if u0 !== prob.u0 || p !== prob.p
        prob = _replace_u0_p(prob, u0, p)
        ForwardDiff.can_dual(eltype(prob.u0)) || return nothing
        (_dual_zero(prob.p) isa Dual || _dual_zero_bounds(prob) isa Dual) || return nothing
    end
    _function_has_duals(prob.f) && return nothing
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
        success || return NonlinearSolveBase.transform_conditioned_problem(prob, kwargs), nothing
    end
    ad_prob = NonlinearSolveBase.transform_conditioned_problem(prob, kwargs)
    if _function_has_duals(ad_prob.f)
        return did_init ? _FallbackInitialized(prob) : nothing
    end
    newprob = _primal_problem(prob, d)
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

@inline _can_dual_type(::Type{T}) where {T} =
    isconcretetype(T) ? ForwardDiff.can_dual(T) : true
@inline _can_dual_type(::Type{Dual{T, V, N}}) where {T, V, N} = _can_dual_type(V)
@inline _can_dual_state(u::Number) = _can_dual_type(typeof(u))
@inline _can_dual_state(u::AbstractArray) = _can_dual_type(eltype(u))
@inline _can_dual_state(::Any) = true

function InternalAPI.forwarddiff_solve(
        prob::InterceptedProblem, args...; primal::F = solve, u0 = prob.u0, p = prob.p,
        initializealg = get(prob.kwargs, :initializealg, NonlinearSolveBase.NonlinearSolveDefaultInit()),
        kwargs...
    ) where {F}
    d = _candidate_dual(prob, p)
    probs = _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    probs === nothing && return nothing
    probs isa _FallbackInitialized &&
        return _call_primal_tols(
        primal, probs.prob, args...; initializealg = SciMLBase.NoInit(), kwargs...
    )
    ad_prob, newprob = probs
    d = _refresh_dual(d, ad_prob)
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    if newprob === nothing
        failed_primal = _primal_problem(ad_prob)
        eval_prob = failed_primal === nothing ? ad_prob : failed_primal
        while _has_duals(eval_prob.p) || _has_duals(eval_prob.u0)
            next_prob = _primal_problem(eval_prob)
            next_prob === nothing && break
            eval_prob = next_prob
        end
        resid = if SciMLBase.isinplace(eval_prob)
            proto = eval_prob.f.resid_prototype === nothing ? eval_prob.u0 :
                eval_prob.f.resid_prototype
            d_ep = _dual_zero(eval_prob.p)
            E_pr = eltype(proto)
            E_u = eltype(eval_prob.u0)
            T_fu = (E_pr <: Dual && E_u <: Dual) ? _safe_promote_dual(E_pr, E_u) :
                promote_type(E_pr, E_u)
            if d_ep isa Dual && T_fu !== _UnorderableDual
                T_fu = T_fu <: Dual ? _safe_promote_dual(T_fu, typeof(d_ep)) :
                    promote_type(T_fu, typeof(d_ep))
            end
            T_fu === _UnorderableDual && (T_fu = Any)
            fu = Utils.safe_similar(proto, T_fu)
            eval_prob.f(fu, eval_prob.u0, eval_prob.p)
            fu
        else
            eval_prob.f(eval_prob.u0, eval_prob.p)
        end
        u_out = failed_primal === nothing ? ad_prob.u0 : _lift_u0_to_dual(ad_prob.u0, d)
        return SciMLBase.build_solution(
            ad_prob, alg_in, u_out, resid;
            retcode = SciMLBase.ReturnCode.InitialFailure
        )
    end
    sol = _run_primal(primal, solve, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    if !_can_dual_state(sol.u)
        SciMLBase.has_initialization_data(prob.f) || return nothing
        kw_no_pre = haskey(kwargs, :precondition) ? (; kwargs..., precondition = nothing) : kwargs
        return _call_primal_tols(
            primal, ad_prob, args...;
            initializealg = SciMLBase.NoInit(), kw_no_pre...
        )
    end
    alg = alg_in === nothing ? sol.alg : alg_in
    return _build_dual_solution(
        ad_prob, alg, sol, ad_prob.p, newprob.p, d;
        alias_u0 = _alias_u0(prob, kwargs),
        postcondition = NonlinearSolveBase.get_postcondition(prob, kwargs),
        abstol = _primal_tol(get(kwargs, :abstol, nothing)),
        reltol = _primal_tol(get(kwargs, :reltol, nothing))
    )
end

function InternalAPI.forwarddiff_solve(
        prob::SciMLBase.SteadyStateProblem, args...; primal::F = solve,
        u0 = prob.u0, p = prob.p, kwargs...
    ) where {F}
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    (alg_in === nothing || alg_in isa SciMLBase.AbstractNonlinearAlgorithm) || return nothing
    d = _candidate_dual(prob, p)
    d isa Dual || return nothing
    nlprob = NonlinearProblem(prob)
    return InternalAPI.forwarddiff_solve(
        nlprob, args...; primal, u0 = u0 === prob.u0 ? nlprob.u0 : u0,
        p = p === prob.p ? nlprob.p : p, kwargs...
    )
end

_strip_all_duals(x::Dual) = _strip_all_duals(ForwardDiff.value(x))
_strip_all_duals(x::Complex) = Complex(_strip_all_duals(real(x)), _strip_all_duals(imag(x)))
_strip_all_duals(x) = x

function _unwrap_interval_source(f, p)
    raw = f isa SciMLBase.AbstractSciMLFunction ? f.f : f
    while raw isa _StrippedIntervalF
        p = raw.p
        raw = raw.f
        raw isa SciMLBase.AbstractSciMLFunction && (raw = raw.f)
    end
    return raw, p
end

function _strip_tspan_only_duals(u::Dual, d_p, d_f)
    T = _dual_tag(u)
    (_has_dual_tag(T, typeof(d_p)) || _has_dual_tag(T, typeof(d_f))) && return u
    return _strip_tspan_only_duals(ForwardDiff.value(u), d_p, d_f)
end
_strip_tspan_only_duals(u, _, _) = u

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
@inline _wrap_interval_t(::Dual{T, V, N}, t) where {T, V, N} =
    Dual{T}(t, _zero_partials_val(t, Val(N)))

@inline function _all_finite_number(x::Dual)
    return _all_finite_number(ForwardDiff.value(x)) &&
        all(_all_finite_number, ForwardDiff.partials(x))
end
@inline function _all_finite_number(x::Complex)
    return _all_finite_number(real(x)) && _all_finite_number(imag(x))
end
@inline _all_finite_number(x::Real) = isfinite(x)

function _interval_time_derivative(f_orig, p, u, f_at_root, t_lo, t_hi)
    u_val = float(_strip_all_duals(u))
    U = typeof(u_val)
    uu = float(u)
    lo_val = U(_strip_all_duals(t_lo))
    hi_val = U(_strip_all_duals(t_hi))
    scale = max(abs(u_val), one(U))
    tol = sqrt(eps(U))
    wrap_t = u isa Dual && _safe_promote_dual(typeof(f_at_root), typeof(u)) === _UnorderableDual
    eval_f(t) = _strip_tag(
        f_at_root,
        f_orig(wrap_t ? _wrap_interval_t(f_at_root, t) : t, p),
    )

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

@inline function _run_primal_with_alg(
        primal::F, newprob, alg_fd, rest_args...; alg = nothing, kwargs...
    ) where {F}
    return _run_primal(primal, solve, newprob, alg_fd, rest_args...; kwargs...)
end

@noinline function _interval_secant_solve_nested(
        primal::F, @nospecialize(newprob::IntervalNonlinearProblem),
        @nospecialize(d_val::Dual), st1, st2, @nospecialize(input_d_inner), args...;
        kwargs...
    ) where {F}
    return Base.invokelatest(
        _interval_secant_solve, primal, newprob, d_val, st1, st2, input_d_inner, args...;
        kwargs...
    )
end

function _interval_secant_solve(
        primal::F, prob::IntervalNonlinearProblem, d::Dual{T, V, N}, t1, t2, input_d, args...;
        kwargs...
    ) where {F, T, V, N}
    f_orig = prob.f
    # Unwrap `IntervalNonlinearFunction` so `newprob` avoids nested function wrappers,
    # keeping Julia 1.10 inference and zero-allocation fast paths intact.
    raw_f = f_orig isa SciMLBase.AbstractSciMLFunction ? f_orig.f : f_orig
    # `p` may hold Duals, so it is captured instead of passed as a parameter.
    f_stripped = _StrippedIntervalF{T, N}(raw_f, prob.p)
    jac_stripped = SciMLBase.has_jac(f_orig) ?
        _StrippedIntervalF{T, N}(f_orig.jac, prob.p) : nothing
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
    sol = if !(isconcretetype(V) && !(V <: Dual)) && d_val isa Dual
        input_d_inner = input_d isa Dual ? _strip_tag(d, input_d) : false
        _interval_secant_solve_nested(
            primal, newprob, d_val, st1, st2, input_d_inner, args...; kwargs...
        )
    elseif is_newton_bracket && jac_stripped === nothing && alg_in.autodiff === nothing
        alg_fd = @set alg_in.autodiff = ADTypes.AutoFiniteDiff()
        rest_args = length(args) > 1 ? Base.tail(args) : ()
        _run_primal_with_alg(primal, newprob, alg_fd, rest_args...; kwargs...)
    else
        _run_primal(primal, solve, newprob, args...; kwargs...)
    end
    (sol === nothing || !_can_dual_state(sol.u)) && return nothing
    u = sol.u
    u_stripped = u
    u_eval = u
    has_T_in_src = true
    if u isa Dual
        src_f, src_p = _unwrap_interval_source(_unwrap_f(prob).f, prob.p)
        d_src_p = _dual_zero(src_p)
        d_src_f = _dual_zero(src_f)
        has_T_in_src = _has_dual_tag(T, typeof(d_src_p)) ||
            _has_dual_tag(T, typeof(d_src_f))
        u_stripped = _strip_tspan_only_duals(u, d_src_p, d_src_f)
        u_eval = u_stripped isa Dual &&
            _safe_promote_dual(typeof(d), typeof(u_stripped)) === _UnorderableDual ?
            Dual{T}(u_stripped, _zero_partials_val(u_stripped, Val(N))) : u_stripped
    end
    f_at_root = if !has_T_in_src && u_eval isa Dual
        f_probe = f_orig(_strip_all_duals(u_stripped), prob.p)
        _same_tag(d, f_probe) ? f_orig(u_eval, prob.p) : f_probe
    else
        f_orig(u_eval, prob.p)
    end
    alg = alg_in === nothing ? sol.alg : alg_in
    if _same_tag(d, f_at_root)
        partials = if sol.retcode == SciMLBase.ReturnCode.InitialFailure ||
                _dual_npartials(f_at_root) == 0
            zero(ForwardDiff.partials(f_at_root))
        else
            # Non-NewtonBracket bracketing methods ignore `jac` by contract.
            dfdt = (is_newton_bracket && jac_stripped !== nothing) ?
                _strip_tag(f_at_root, f_orig.jac(u_eval, prob.p)) :
                _interval_time_derivative(f_orig, prob.p, u_stripped, f_at_root, t_lo, t_hi)
            (!iszero(_strip_all_duals(dfdt)) && _all_finite_number(dfdt)) ?
                -ForwardDiff.partials(f_at_root) / dfdt : zero(ForwardDiff.partials(f_at_root))
        end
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
    if !ForwardDiff.can_dual(typeof(_strip_all_duals(t1))) ||
            !ForwardDiff.can_dual(typeof(_strip_all_duals(t2)))
        return nothing
    end
    alg_in_early = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    if alg_in_early !== nothing && hasfield(typeof(alg_in_early), :middle)
        mid = getfield(alg_in_early, :middle)
        if mid !== nothing && (
                !ForwardDiff.can_dual(typeof(_strip_all_duals(mid))) || _has_duals(mid)
            )
            return nothing
        end
    end
    d_p = _dual_zero(prob.p)
    d_t = _combine_dual(_dual_zero(t1), _dual_zero(t2))
    d_f = _dual_zero(_unwrap_f(prob).f.f)
    is_newton_bracket = alg_in_early !== nothing &&
        hasfield(typeof(alg_in_early), :autodiff) && hasfield(typeof(alg_in_early), :alg)
    if is_newton_bracket && SciMLBase.has_jac(prob.f)
        d_f = _combine_dual(d_f, _dual_zero(prob.f.jac))
    end
    input_d = _combine_dual(d_p, d_t)
    d = _combine_dual(input_d, d_f)
    if d isa _UnorderableDual && (d_t isa Dual || d_t isa _UnorderableDual) &&
            !(d_p isa _UnorderableDual)
        st1, st2 = _strip_all_duals(t1), _strip_all_duals(t2)
        d_pf = _combine_dual(d_p, d_f)
        d_pf isa _UnorderableDual && return nothing
        if d_pf isa Dual
            if !(d_f isa Dual) && d_p isa Dual && _same_tag(d_pf, d_p)
                prob_st = IntervalNonlinearProblem(prob.f, (st1, st2), prob.p; prob.kwargs...)
                newprob = _primal_problem(prob_st)
                if newprob !== nothing
                    sol = _run_primal(primal, solve, newprob, args...; kwargs...)
                    _can_dual_state(sol.u) || return nothing
                    alg_in = extract_alg(
                        args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs
                    )
                    alg = alg_in === nothing ? sol.alg : alg_in
                    return _build_dual_solution(prob, alg, sol, prob.p, newprob.p, d_pf)
                end
            end
            sol_pf = _interval_secant_solve(
                primal, prob, d_pf, st1, st2, d_p, args...; kwargs...
            )
            sol_pf === nothing && return nothing
            if d_t isa Dual && !(sol_pf.u isa Dual)
                partials = zero(ForwardDiff.partials(d_t))
                return SciMLBase.build_solution(
                    prob, sol_pf.alg, _dual_or_nothing(sol_pf.u, partials, d_t), sol_pf.resid;
                    sol_pf.retcode, sol_pf.stats, sol_pf.original, sol_pf.trace,
                    left = _dual_or_nothing(sol_pf.left, partials, d_t),
                    right = _dual_or_nothing(sol_pf.right, partials, d_t)
                )
            end
            return sol_pf
        end
        if d_t isa Dual
            return _interval_secant_solve(primal, prob, d_t, t1, t2, d_t, args...; kwargs...)
        end
        prob_st = IntervalNonlinearProblem(prob.f, (st1, st2), prob.p; prob.kwargs...)
        sol = _run_primal(primal, solve, prob_st, args...; kwargs...)
        alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
        alg = alg_in === nothing ? sol.alg : alg_in
        return SciMLBase.build_solution(
            prob, alg, sol.u, sol.resid;
            sol.retcode, sol.stats, sol.original, sol.trace,
            left = sol.left, right = sol.right
        )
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
    _can_dual_state(sol.u) || return nothing
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    alg = alg_in === nothing ? sol.alg : alg_in
    return _build_dual_solution(prob, alg, sol, prob.p, newprob.p, d)
end

_native_parameter_tag(::Dual) = false
_native_parameter_tag(::Dual{ForwardDiff.Tag{F, V}, V}) where {F, V <: AbstractFloat} = F isa Type

_supports_native_dual_stepping(::Nothing) = false
_supports_native_dual_stepping(::NonlinearSolvePolyAlgorithm) = false
@generated _supports_native_dual_stepping(alg) = !hasfield(alg, :update_rule)

_has_custom_linsolve(::Nothing) = false
@generated function _has_custom_linsolve(alg)
    checks = Expr[]
    hasfield(alg, :linsolve) && push!(checks, :(getfield(alg, :linsolve) !== nothing))
    for fname in (:descent, :newton_descent, :alg)
        hasfield(alg, fname) &&
            push!(checks, :(_has_custom_linsolve(getfield(alg, $(QuoteNode(fname))))))
    end
    return isempty(checks) ? false : foldr((a, b) -> :($a || $b), checks)
end

_has_custom_ad_tag(::Nothing) = false
@generated function _has_custom_ad_tag(alg)
    checks = Expr[]
    hasfield(alg, :autodiff) && push!(
        checks,
        :(
            let ad = getfield(alg, :autodiff)
                ad isa AutoForwardDiff && ad.tag !== nothing
            end
        ),
    )
    for fname in (:descent, :newton_descent, :alg)
        hasfield(alg, fname) &&
            push!(checks, :(_has_custom_ad_tag(getfield(alg, $(QuoteNode(fname))))))
    end
    return isempty(checks) ? false : foldr((a, b) -> :($a || $b), checks)
end

# `init` requires a `u0`, so `IntervalNonlinearProblem` only supports `solve`. Duals only in
# `u0` keep the native cache, whose iterates `step!` exposes. Non-quasi-Newton solvers with
# ordered tuple or `NamedTuple` parameter tags also retain native Dual stepping.
function _set_initial_failure!(cache)
    c = cache
    while c isa NonlinearSolveForwardDiffCache
        c = c.cache
    end
    isdefined(c, :retcode) && (c.retcode = SciMLBase.ReturnCode.InitialFailure)
    return cache
end

function InternalAPI.forwarddiff_init(
        prob::InterceptedProblem, args...; primal::F = init, u0 = prob.u0, p = prob.p,
        initializealg = get(prob.kwargs, :initializealg, NonlinearSolveBase.NonlinearSolveDefaultInit()),
        kwargs...
    ) where {F}
    d = _candidate_dual(prob, p)
    probs = _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    probs === nothing && return nothing
    probs isa _FallbackInitialized &&
        return _call_primal_tols(
        primal, probs.prob, args...; initializealg = SciMLBase.NoInit(), kwargs...
    )
    ad_prob, newprob = probs
    d = _refresh_dual(d, ad_prob)
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    alias_u0 = _alias_u0(prob, kwargs)
    postcondition = NonlinearSolveBase.get_postcondition(prob, kwargs)
    u0_dual = _lift_u0_to_dual(ad_prob.u0, d, alias_u0)
    if newprob === nothing
        failed_primal = _primal_problem(ad_prob)
        if failed_primal === nothing
            cache = _call_primal_tols(
                primal, ad_prob, args...; initializealg = SciMLBase.NoInit(), kwargs...
            )
            return _set_initial_failure!(cache)
        end
        cache = _run_primal(
            primal, init, failed_primal, args...;
            initializealg = SciMLBase.NoInit(), kwargs...
        )
        _set_initial_failure!(cache)
        alg = alg_in === nothing ? cache.alg : alg_in
        return NonlinearSolveForwardDiffCache(
            cache, ad_prob, alg, ad_prob.p, failed_primal.p, nothing, d,
            Val(false), alias_u0, postcondition, u0_dual
        )
    end
    unbounded = !hasproperty(ad_prob, :lb) || (ad_prob.lb === nothing && ad_prob.ub === nothing)
    supports_native = _supports_native_dual_stepping(alg_in)
    has_custom_linsolve = supports_native && _has_custom_linsolve(alg_in)
    has_custom_ad_tag = supports_native && _has_custom_ad_tag(alg_in)
    E_u0 = eltype(newprob.u0)
    target_dual = E_u0 <: Dual ? _safe_promote_dual(E_u0, typeof(d)) :
        promote_type(E_u0, typeof(d))
    has_incompatible_jac_prototype = hasfield(typeof(ad_prob.f), :jac_prototype) &&
        ad_prob.f.jac_prototype !== nothing &&
        eltype(ad_prob.f.jac_prototype) !== target_dual
    has_incompatible_resid_prototype = hasfield(typeof(ad_prob.f), :resid_prototype) &&
        ad_prob.f.resid_prototype !== nothing &&
        eltype(ad_prob.f.resid_prototype) !== target_dual
    native = primal !== init && prob isa NonlinearProblem &&
        target_dual !== _UnorderableDual &&
        unbounded && !has_custom_linsolve && !has_custom_ad_tag &&
        !has_incompatible_jac_prototype && !has_incompatible_resid_prototype &&
        ad_prob.p isa Union{NamedTuple, Tuple} &&
        _static_dual_type(ad_prob.p) === typeof(d) &&
        !_has_step_range(ad_prob.p) &&
        (eltype(ad_prob.u0) === target_dual || eltype(SciMLBase.promote_u0(ad_prob.u0, ad_prob.p, nothing)) === target_dual) &&
        _native_parameter_tag(d) &&
        typeof(ForwardDiff.value(d)) === eltype(newprob.u0) &&
        supports_native
    if native
        # Prime `T_param` before `T_jac` so `tagcount` orders `T_param ≺ T_jac`.
        T_param = _dual_tag(d)
        T_jac = ForwardDiff.Tag{typeof(ad_prob.f), target_dual}
        native = _tag_precedes(T_param, T_jac)
    end
    if native
        inner_prob = alias_u0 && ad_prob.u0 isa AbstractArray &&
            ArrayInterface.can_setindex(ad_prob.u0) ?
            _replace_u0_p(ad_prob, copy(ad_prob.u0), ad_prob.p) : ad_prob
        cache = _call_primal_tols(
            primal, inner_prob, args...; initializealg = SciMLBase.NoInit(), kwargs...
        )
        if cache isa NonlinearSolveBase.NonlinearSolveNoInitCache
            primal_cache = _run_primal(
                primal, init, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...
            )
            alg = alg_in === nothing ? primal_cache.alg : alg_in
            return NonlinearSolveForwardDiffCache(
                primal_cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
                Val(false), alias_u0, postcondition, u0_dual
            )
        end
        alg = alg_in === nothing ? cache.alg : alg_in
        return NonlinearSolveForwardDiffCache(
            cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
            Val(true), alias_u0, postcondition, u0_dual
        )
    end
    cache = _run_primal(
        primal, init, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...
    )
    alg = alg_in === nothing ? cache.alg : alg_in
    return NonlinearSolveForwardDiffCache(
        cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d,
        Val(false), alias_u0, postcondition, u0_dual
    )
end

function InternalAPI.forwarddiff_init(
        prob::SciMLBase.SteadyStateProblem, args...; primal::F = init,
        u0 = prob.u0, p = prob.p, kwargs...
    ) where {F}
    alg_in = extract_alg(args, kwargs, has_kwargs(prob) ? prob.kwargs : kwargs)
    (alg_in === nothing || alg_in isa SciMLBase.AbstractNonlinearAlgorithm) || return nothing
    d = _candidate_dual(prob, p)
    d isa Dual || return nothing
    nlprob = NonlinearProblem(prob)
    return InternalAPI.forwarddiff_init(
        nlprob, args...; primal, u0 = u0 === prob.u0 ? nlprob.u0 : u0,
        p = p === prob.p ? nlprob.p : p, kwargs...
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
