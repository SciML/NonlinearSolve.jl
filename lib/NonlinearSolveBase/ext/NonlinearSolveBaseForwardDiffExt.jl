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
    ImmutableNonlinearProblem, remake
using SciMLStructures: SciMLStructures
using Setfield: @set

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

# Whether values of type `T` carry ForwardDiff Duals:
#   - `Nothing` if statically Dual-free
#   - a concrete `Dual` subtype if every instance carries that promoted Dual type
#   - `Any` if untyped storage or a union hides the answer
function _dual_type(@nospecialize(T), memo = Base.IdDict{Any, Any}())
    # `Union{}`, the `eltype` of some empty arrays, is a subtype of `Dual`.
    T === Union{} && return Nothing
    T <: Dual && return isconcretetype(T) ? T : Any
    T <: Union{Type, Module, ForwardDiff.AbstractConfig, ForwardDiff.DiffResults.DiffResult} &&
        return Nothing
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
        acc = acc === Nothing ? D : promote_type(acc, D)
    end
    memo[T] = acc
    return acc
end

# Answering in a generator keeps Dual discovery out of GPU kernels compiled with an overlay
# method table and avoids traversing concrete Dual-free containers such as `Dict{Symbol, Float64}`.
@generated _static_dual_type(x) = QuoteNode(_dual_type(x))

_combine_dual(a::Dual, b::Dual) = a + b
_combine_dual(a::Dual, _) = a
_combine_dual(_, b) = b

@inline function _dual_zero(x)
    D = _static_dual_type(x)
    D === Nothing && return false
    D !== Any && return zero(D)
    return _dual_zero_runtime(x, Base.IdSet{Any}())
end

function _dual_zero_runtime(x, seen)
    D = _static_dual_type(x)
    D === Nothing && return false
    D !== Any && return zero(D)
    x in seen && return false
    push!(seen, x)
    acc = false
    if x isa AbstractArray
        for i in eachindex(x)
            isassigned(x, i) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(x[i], seen))
        end
    elseif x isa AbstractDict
        for v in values(x)
            acc = _combine_dual(acc, _dual_zero_runtime(v, seen))
        end
    else
        for i in 1:fieldcount(typeof(x))
            isdefined(x, i) || continue
            acc = _combine_dual(acc, _dual_zero_runtime(getfield(x, i), seen))
        end
    end
    return acc
end

_has_duals(x) = _dual_zero(x) isa Dual

# Leaf maps. Converting to the promoted Dual type `D` first keeps differently tagged
# leaves apart.
struct StripDual{D} end
(::StripDual{D})(x::Dual) where {D} = ForwardDiff.value(convert(D, x))

struct RetagDual{T, D} end
function (::RetagDual{T, D})(x::Dual) where {T, D}
    d = convert(D, x)
    return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
end

_map_duals(g::G, x::Dual, memo = nothing) where {G} = g(x)
_map_duals(::G, x::Number, memo = nothing) where {G} = x
function _map_duals(g::G, x::AbstractArray{<:Dual}, memo = nothing) where {G}
    memo === nothing && return map(g, x)
    return get!(memo, x) do
        map(g, x)
    end
end

function _map_duals(g::G, x::AbstractArray, memo = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    memo !== nothing && haskey(memo, x) && return memo[x]
    m = memo === nothing ? Base.IdDict{Any, Any}() : memo
    # A container whose eltype admits any `Real` can hold the mapped leaves itself.
    if Real <: eltype(x)
        out = similar(x)
        m[x] = out
        changed = false
        for i in eachindex(x)
            isassigned(x, i) || continue
            v = x[i]
            nv = _map_duals(g, v, m)
            out[i] = nv
            changed |= nv !== v
        end
        if !changed
            m[x] = x
            return x
        end
        return out
    end
    out = map(v -> _map_duals(g, v, m), x)
    if _static_dual_type(x) === Any && all(i -> out[i] === x[i], eachindex(x))
        m[x] = x
        return x
    end
    m[x] = out
    return out
end

function _map_duals(g::G, x::Union{Tuple, NamedTuple}, memo = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    m = (memo === nothing && _static_dual_type(x) === Any) ? Base.IdDict{Any, Any}() : memo
    return map(v -> _map_duals(g, v, m), x)
end

function _map_duals(g::G, x::AbstractDict, memo = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    memo !== nothing && haskey(memo, x) && return memo[x]
    if !_has_duals(x)
        memo === nothing || (memo[x] = x)
        return x
    end
    m = memo === nothing ? Base.IdDict{Any, Any}() : memo
    if Real <: valtype(x)
        out = empty(x)
        m[x] = out
        for (k, v) in x
            out[k] = _map_duals(g, v, m)
        end
        return out
    end
    raw_vals = collect(values(x))
    vals = _map_duals(g, raw_vals, m)
    out = empty(x, keytype(x), eltype(vals))
    m[x] = out
    for (k, v) in zip(keys(x), vals)
        out[k] = v
    end
    return out
end

function _map_duals(g::G, x::SciMLBase.DespecializedParameters, memo = nothing) where {G}
    return SciMLBase.DespecializedParameters(_map_duals(g, SciMLBase.unwrap_parameters(x), memo))
end

const FD_PORTIONS = (
    SciMLStructures.Tunable(), SciMLStructures.Initials(), SciMLStructures.Discrete(),
    SciMLStructures.Constants(), SciMLStructures.Caches(), SciMLStructures.Input(),
)

function _map_duals(g::G, x, memo = nothing) where {G}
    SciMLStructures.isscimlstructure(x) && _has_duals(x) || return x
    memo !== nothing && haskey(memo, x) && return memo[x]
    out = _map_portions(g, x, FD_PORTIONS, memo)
    memo !== nothing && (memo[x] = out)
    return out
end

_map_portions(::G, x, ::Tuple{}, memo) where {G} = x
function _map_portions(g::G, x, portions::Tuple, memo) where {G}
    return _map_portions(
        g, _map_portion(g, x, first(portions), memo), Base.tail(portions), memo
    )
end

# `hasportion` is optional in practice (`MTKParameters` omits it), so support for a
# portion is read off `canonicalize`.
function _map_portion(g::G, x, portion::S, memo) where {G, S}
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(x)}) || return x
    buf = SciMLStructures.canonicalize(portion, x)[1]
    _has_duals(buf) || return x
    return SciMLStructures.replace(portion, x, _map_duals(g, buf, memo))
end

# Remove the outermost Dual level of `x`.
function _strip_duals(x)
    d = _dual_zero(x)
    d isa Dual || return x
    return _map_duals(StripDual{typeof(d)}(), x)
end

NonlinearSolveBase.nodual_value(x) = _strip_duals(x)

# Whether `stripped` lost the outermost Dual level of `x`. Duals in an object that cannot
# be rebuilt, such as a field of a user-defined struct, survive stripping.
function _is_stripped(x, stripped)
    rest = _dual_zero(stripped)
    return !(rest isa Dual) || rest isa typeof(ForwardDiff.value(_dual_zero(x)))
end

function _unwrap_f(prob)
    is_fw_wrapped(prob.f.f) || return prob
    return @set prob.f.f = NonlinearSolveBase.get_raw_f(prob.f.f)
end

# `prob` without its outermost Dual level, or `nothing` if that level cannot be removed.
function _primal_problem(prob::IntervalNonlinearProblem)
    tspan, p = _strip_duals(prob.tspan), _strip_duals(prob.p)
    _is_stripped(prob.tspan, tspan) && _is_stripped(prob.p, p) || return nothing
    return IntervalNonlinearProblem(prob.f, tspan, p; prob.kwargs...)
end

function _primal_problem(prob)
    u0, p = _strip_duals(prob.u0), _strip_duals(prob.p)
    _is_stripped(prob.u0, u0) && _is_stripped(prob.p, p) || return nothing
    # The wrapper signatures in `prob.f.f` may be keyed off a Dual `u0` and would miss the
    # primal calls. The inner solve wraps the raw function again.
    return _unwrap_f(remake(prob; u0, p))
end

# Partials of the root `sol.u` with respect to the Duals in `p`, whose primal is `values_p`.
function _root_partials(prob, sol, p, values_p, u = sol.u)
    # ForwardDiff tags created here do not match the wrapper signatures.
    ad_prob = _unwrap_f(prob)
    fn = ad_prob isa NonlinearLeastSquaresProblem ?
        NonlinearSolveBase.nlls_generate_vjp_function(ad_prob, sol, u) : ad_prob.f
    # A fresh tag orders after any tag that `fn` nests inside.
    d = _dual_zero(p)
    tag = ForwardDiff.Tag(fn, typeof(ForwardDiff.value(d)))
    dual_p = _map_duals(RetagDual{typeof(tag), typeof(d)}(), p)
    resid = if SciMLBase.isinplace(ad_prob)
        dual = RetagDual{typeof(tag), typeof(d)}()(d)
        du = Utils.safe_similar(u, promote_type(eltype(u), typeof(dual)))
        fn(du, u, dual_p)
        du
    else
        fn(u, dual_p)
    end
    Jᵤ = NonlinearSolveBase.nonlinearsolve_∂f_∂u(ad_prob, fn, u, values_p)
    return _implicit_partials(Jᵤ, resid, u, ForwardDiff.partials(d))
end

function _implicit_partials(Jᵤ, resid, ::Number, ::ForwardDiff.Partials{N}) where {N}
    return ForwardDiff.Partials(ntuple(j -> -(Jᵤ \ ForwardDiff.partials(resid, j)), Val(N)))
end

function _implicit_partials(Jᵤ, resid, u, ::ForwardDiff.Partials{N}) where {N}
    Jₚ = hcat(ntuple(j -> vec(map(r -> ForwardDiff.partials(r, j), resid)), Val(N))...)
    z = NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jₚ)
    col(j) = ArrayInterface.can_setindex(z) ? view(z, :, j) : z[:, j]
    columns = ntuple(col, Val(N))
    return map((zs...) -> -ForwardDiff.Partials(zs), columns...)
end

_zero_partials(::Number, d) = zero(ForwardDiff.partials(d))
_zero_partials(u, d) = map(_ -> zero(ForwardDiff.partials(d)), vec(u))

# Nested Duals leave Duals in the stripped problem, which needs the full entry point again.
function _run_primal(primal::F, full::G, prob, args...; sensealg = nothing, kwargs...) where {F, G}
    guess = prob isa IntervalNonlinearProblem ? prob.tspan : prob.u0
    if _has_duals(prob.p) || _has_duals(guess)
        return full(prob, args...; sensealg, kwargs...)
    end
    return primal(prob, args...; kwargs...)
end

function _build_dual_solution(prob, alg, sol, p, values_p, d, u = sol.u)
    partials = _has_duals(p) ? _root_partials(prob, sol, p, values_p, u) :
        _zero_partials(u, d)
    to_dual(x) = NonlinearSolveBase.nonlinearsolve_dual_solution(x, partials, d)
    to_dual(::Nothing) = nothing
    # Bracketing endpoints approximate the root, so they share its partials.
    return SciMLBase.build_solution(
        prob, alg, to_dual(u), sol.resid; sol.retcode, sol.stats, sol.original, sol.trace,
        left = to_dual(sol.left), right = to_dual(sol.right)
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
    u isa Number && return ForwardDiff.derivative(Base.Fix2(f, p), u)
    return ForwardDiff.jacobian(Base.Fix2(f, p), u)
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

function InternalAPI.reinit!(
        cache::NonlinearSolveForwardDiffCache, args...;
        p = cache.p, u0 = NonlinearSolveBase.get_u(cache.cache), kwargs...
    )
    values_p = _strip_duals(p)
    _is_stripped(p, values_p) || throw(
        ArgumentError(lazy"cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
    )
    # A Dual-free `p` converts to the Dual container type with zero partials.
    dual_p = convert(typeof(cache.p), p)
    if cache.native isa Val{true}
        state = convert(typeof(NonlinearSolveBase.get_u(cache.cache)), u0)
        InternalAPI.reinit!(cache.cache; p = dual_p, u0 = state, kwargs...)
    else
        InternalAPI.reinit!(cache.cache; p = values_p, u0 = _strip_duals(u0), kwargs...)
    end
    cache.p = dual_p
    cache.values_p = values_p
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
    return _build_dual_solution(cache.prob, cache.alg, sol, cache.p, cache.values_p, cache.dual, u)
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
function _prepare_dual_problem(prob, u0, p, d, initializealg, kwargs)
    u0 !== nothing && d isa Dual || return nothing
    u0 === prob.u0 && p === prob.p || (prob = remake(prob; u0, p))
    if SciMLBase.has_initialization_data(prob.f)
        prob, success = NonlinearSolveBase.run_initialization!(prob, initializealg, prob)
        success || return nothing
        prob = _without_initialization(prob)
    end
    ad_prob = NonlinearSolveBase.transform_conditioned_problem(prob, kwargs)
    _has_duals(_unwrap_f(ad_prob).f.f) && return nothing
    newprob = _primal_problem(prob)
    newprob === nothing && return nothing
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
    ad_prob, newprob = probs
    sol = _run_primal(primal, solve, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    alg = length(args) > 0 ? args[1] : sol.alg
    return _build_dual_solution(ad_prob, alg, sol, ad_prob.p, newprob.p, d)
end

function _interval_secant_solve(
        primal::F, prob::IntervalNonlinearProblem, d, args...; kwargs...
    ) where {F}
    tspan = (ForwardDiff.value(prob.tspan[1]), ForwardDiff.value(prob.tspan[2]))
    t_lo, t_hi = minmax(tspan[1], tspan[2])
    span_w = t_hi - t_lo
    f_orig = prob.f
    # `p` may hold Duals, so it is captured instead of passed as a parameter.
    f_stripped(t, _) = ForwardDiff.value(f_orig(t, prob.p))
    newprob = IntervalNonlinearProblem{false}(
        IntervalNonlinearFunction{false}(f_stripped), tspan; prob.kwargs...
    )
    sol = primal(newprob, args...; kwargs...)
    u = sol.u
    f_at_root = f_orig(u, prob.p)
    if f_at_root isa Dual
        U = float(typeof(u))
        scale = max(abs(U(u)), U(span_w))
        h_c = min(cbrt(eps(U)) * scale, U(span_w) / 4)
        dfdt = if h_c > 0 && u - h_c ≥ t_lo && u + h_c ≤ t_hi && (u + h_c) > (u - h_c)
            t_m, t_p = u - h_c, u + h_c
            ForwardDiff.value(f_orig(t_p, prob.p) - f_orig(t_m, prob.p)) / (t_p - t_m)
        else
            h_1 = min(sqrt(eps(U)) * scale, U(span_w) / 2)
            step = max(h_1, eps(U(u)))
            t_other = if u + step ≤ t_hi
                u + step
            elseif u - step ≥ t_lo
                u - step
            elseif (t_hi - u) ≥ (u - t_lo)
                t_hi
            else
                t_lo
            end
            if t_other != u
                ForwardDiff.value(f_orig(t_other, prob.p) - f_at_root) / (t_other - u)
            else
                zero(ForwardDiff.value(f_at_root))
            end
        end
        partials = (!iszero(dfdt) && isfinite(dfdt)) ?
            -ForwardDiff.partials(f_at_root) / dfdt : zero(ForwardDiff.partials(f_at_root))
        proto = f_at_root
    else
        partials = zero(ForwardDiff.partials(d))
        proto = d
    end
    alg = length(args) > 0 ? args[1] : sol.alg
    to_dual(x) = NonlinearSolveBase.nonlinearsolve_dual_solution(x, partials, proto)
    to_dual(::Nothing) = nothing
    return SciMLBase.build_solution(
        prob, alg, to_dual(u), sol.resid; sol.retcode, sol.stats, sol.original, sol.trace,
        left = to_dual(sol.left), right = to_dual(sol.right)
    )
end

function InternalAPI.forwarddiff_solve(
        prob::IntervalNonlinearProblem, args...; primal::F = solve, kwargs...
    ) where {F}
    d = _dual_zero(prob.p)
    d isa Dual || (d = _dual_zero(prob.tspan))
    d isa Dual || return nothing
    if _has_duals(_unwrap_f(prob).f.f)
        return _interval_secant_solve(primal, prob, d, args...; kwargs...)
    end
    newprob = _primal_problem(prob)
    newprob === nothing && return _interval_secant_solve(primal, prob, d, args...; kwargs...)
    sol = _run_primal(primal, solve, newprob, args...; kwargs...)
    alg = length(args) > 0 ? args[1] : sol.alg
    return _build_dual_solution(prob, alg, sol, prob.p, newprob.p, d)
end

_native_parameter_tag(::Dual) = false
_native_parameter_tag(::Dual{ForwardDiff.Tag{F, V}, V}) where {F, V <: AbstractFloat} = F isa Type

_supports_native_dual_stepping(::Nothing) = false
_supports_native_dual_stepping(::NonlinearSolvePolyAlgorithm) = false
_supports_native_dual_stepping(alg) = !hasfield(typeof(alg), :update_rule)

function _effective_alg(prob, args, kwargs)
    length(args) > 0 && return args[1]
    haskey(kwargs, :alg) && return kwargs[:alg]
    return get(prob.kwargs, :alg, nothing)
end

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
    ad_prob, newprob = probs
    alg_in = _effective_alg(prob, args, kwargs)
    native = primal !== init && prob isa NonlinearProblem && p isa Union{NamedTuple, Tuple} &&
        _native_parameter_tag(d) &&
        typeof(ForwardDiff.value(d)) === eltype(newprob.u0) &&
        _supports_native_dual_stepping(alg_in)
    cache = if native
        primal(ad_prob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    else
        _run_primal(primal, init, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    end
    alg = alg_in === nothing ? cache.alg : alg_in
    return NonlinearSolveForwardDiffCache(
        cache, ad_prob, alg, ad_prob.p, newprob.p, nothing, d, Val(native)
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
