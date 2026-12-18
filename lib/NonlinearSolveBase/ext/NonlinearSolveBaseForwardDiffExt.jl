module NonlinearSolveBaseForwardDiffExt

using ADTypes: ADTypes, AutoForwardDiff, AutoPolyesterForwardDiff
using ArrayInterface: ArrayInterface
using CommonSolve: CommonSolve, solve, solve!, init
using DifferentiationInterface: DifferentiationInterface
using FastClosures: @closure
using ForwardDiff: ForwardDiff, Dual, pickchunksize
using FunctionWrappers: FunctionWrappers
import FunctionWrappersWrappers
using SciMLBase: SciMLBase, AbstractNonlinearProblem, IntervalNonlinearProblem,
    NonlinearProblem, NonlinearLeastSquaresProblem, ImmutableNonlinearProblem, remake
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

# Whether values of type `T` hold Duals, or `nothing` if untyped storage hides the answer.
function _holds_duals(::Type{T}, seen = Base.IdSet{Any}()) where {T}
    # `Union{}`, the `eltype` of some empty arrays, is a subtype of `Dual`.
    T === Union{} && return false
    T <: Dual && return true
    T in seen && return false
    push!(seen, T)
    isconcretetype(T) || return nothing
    fields = if T <: AbstractArray
        (eltype(T),)
    elseif T <: AbstractDict
        (valtype(T),)
    else
        fieldtypes(T)
    end
    answers = map(S -> _holds_duals(S, seen), fields)
    return true in filter(!isnothing, answers) ? true : nothing in answers ? nothing : false
end

# Answering in a generator keeps SciMLBase's Dual search, which only folds through concrete
# evaluation, out of GPU kernels compiled with an overlay method table.
@generated _typed_duals(x) = _holds_duals(x)
@generated _isbits_dual_free(x) = isbitstype(x) && _holds_duals(x) === false

# Zero of the promoted type of every Dual in `x`, or `false` if there is none.
# `promote_u0` searches only the tunable portion of a SciMLStructure, so the 1-tuple
# makes it search all of `x`.
_dual_zero(x) = _isbits_dual_free(x) ? false : SciMLBase.promote_u0(false, (x,), nothing)
_dual_zero(x::AbstractDict) =
    _typed_duals(x) === false ? false : invoke(_dual_zero, Tuple{Any}, x)

# SciMLBase picks one of several Dual types. Adding the zeros nests differently tagged
# Duals in tag order instead.
_dual_zero(x::Union{Tuple, NamedTuple}) = foldl(_add_zeros, map(_dual_zero, values(x)); init = false)
_add_zeros(a::Dual, b::Dual) = a + b
_add_zeros(a::Dual, _) = a
_add_zeros(_, b) = b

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

_map_duals(g::G, x::Dual) where {G} = g(x)
_map_duals(::G, x::Number) where {G} = x
_map_duals(g::G, x::AbstractArray{<:Dual}) where {G} = map(g, x)

function _map_duals(g::G, x::AbstractArray) where {G}
    _has_duals(x) || return x
    # A container whose eltype admits any `Real` can hold the mapped leaves itself.
    Real <: eltype(x) && return map!(Base.Fix1(_map_duals, g), similar(x), x)
    return map(Base.Fix1(_map_duals, g), x)
end

_map_duals(g::G, x::Union{Tuple, NamedTuple}) where {G} = map(Base.Fix1(_map_duals, g), x)

function _map_duals(g::G, x::AbstractDict) where {G}
    _has_duals(x) || return x
    vals = _map_duals(g, collect(values(x)))
    out = empty(x, keytype(x), eltype(vals))
    for (k, v) in zip(keys(x), vals)
        out[k] = v
    end
    return out
end

function _map_duals(g::G, x::SciMLBase.DespecializedParameters) where {G}
    return SciMLBase.DespecializedParameters(_map_duals(g, SciMLBase.unwrap_parameters(x)))
end

# `Initials` only exists in newer SciMLStructures versions.
const FD_PORTIONS = (
    SciMLStructures.Tunable(),
    (isdefined(SciMLStructures, :Initials) ? (SciMLStructures.Initials(),) : ())...,
    SciMLStructures.Discrete(), SciMLStructures.Constants(),
    SciMLStructures.Caches(), SciMLStructures.Input(),
)

function _map_duals(g::G, x) where {G}
    SciMLStructures.isscimlstructure(x) && _has_duals(x) || return x
    return _map_portions(g, x, FD_PORTIONS)
end

_map_portions(::G, x, ::Tuple{}) where {G} = x
function _map_portions(g::G, x, portions::Tuple) where {G}
    return _map_portions(g, _map_portion(g, x, first(portions)), Base.tail(portions))
end

# `hasportion` is optional in practice (`MTKParameters` omits it), so support for a
# portion is read off `canonicalize`.
function _map_portion(g::G, x, portion::S) where {G, S}
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(x)}) || return x
    buf = SciMLStructures.canonicalize(portion, x)[1]
    _has_duals(buf) || return x
    return SciMLStructures.replace(portion, x, _map_duals(g, buf))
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

_initial_guess(prob) = prob.u0
_initial_guess(prob::IntervalNonlinearProblem) = prob.tspan

# An interval's endpoints select the root. When only the bracket carries Duals,
# its type determines the Dual type of the result.
function _solution_dual(guess, p)
    d = _dual_zero(p)
    return d isa Dual ? d : _dual_zero(guess)
end

# `prob` without its outermost Dual level, or `nothing` if that level cannot be removed.
function _primal_problem(prob)
    guess, p = _strip_duals(_initial_guess(prob)), _strip_duals(prob.p)
    _is_stripped(_initial_guess(prob), guess) && _is_stripped(prob.p, p) || return nothing
    return _with_primal(prob, guess, p)
end

function _with_primal(prob, u0, p)
    # The wrapper signatures in `prob.f.f` may be keyed off a Dual `u0` and would miss the
    # primal calls. The inner solve wraps the raw function again.
    return _unwrap_f(remake(prob; u0, p))
end
function _with_primal(prob::IntervalNonlinearProblem, tspan, p)
    return IntervalNonlinearProblem(prob.f, tspan, p; prob.kwargs...)
end

function _unwrap_f(prob)
    is_fw_wrapped(prob.f.f) || return prob
    return @set prob.f.f = NonlinearSolveBase.get_raw_f(prob.f.f)
end

# Inspect the stored captures before solver setup, without evaluating the residual.
function _captures_duals(prob)
    f = _unwrap_f(prob).f.f
    detected = _typed_duals(f)
    return detected === nothing ? _captured_duals(f, Base.IdSet{Any}()) : detected
end

function _captured_duals(x, seen)
    detected = _typed_duals(x)
    detected === nothing || return detected
    x in seen && return false
    push!(seen, x)
    return _captured_dual_fields(x, seen)
end

_captured_dual_fields(x::Union{Type, Module}, seen) = false
_captured_dual_fields(x::AbstractArray, seen) = any(v -> _captured_duals(v, seen), x)
_captured_dual_fields(x::AbstractDict, seen) = any(v -> _captured_duals(v, seen), values(x))
function _captured_dual_fields(x, seen)
    return any(i -> isdefined(x, i) && _captured_duals(getfield(x, i), seen), 1:fieldcount(typeof(x)))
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
    columns = ntuple(j -> _column(z, j), Val(N))
    return map((zs...) -> -ForwardDiff.Partials(zs), columns...)
end

_column(z, j) = ArrayInterface.can_setindex(z) ? view(z, :, j) : z[:, j]

_zero_partials(::Number, d) = zero(ForwardDiff.partials(d))
_zero_partials(u, d) = map(_ -> zero(ForwardDiff.partials(d)), vec(u))

# Nested Duals leave Duals in the stripped problem, which needs the full entry point again.
function _run_primal(primal::F, full::G, prob, args...; sensealg = nothing, kwargs...) where {F, G}
    if _has_duals(prob.p) || _has_duals(_initial_guess(prob))
        return full(prob, args...; sensealg, kwargs...)
    end
    return primal(prob, args...; kwargs...)
end

function _partials_solve(primal::F, prob, newprob, d, args...; kwargs...) where {F}
    sol = _run_primal(primal, solve, newprob, args...; kwargs...)
    partials = _has_duals(prob.p) ? _root_partials(prob, sol, prob.p, newprob.p) :
        _zero_partials(sol.u, d)
    return sol, partials
end

function NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(
        prob::Union{
            IntervalNonlinearProblem, NonlinearProblem,
            ImmutableNonlinearProblem, NonlinearLeastSquaresProblem,
        },
        alg, args...; kwargs...
    )
    d = _solution_dual(_initial_guess(prob), prob.p)
    return _partials_solve(solve, prob, _primal_problem(prob), d, alg, args...; kwargs...)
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
        ArgumentError("cannot strip ForwardDiff Duals from parameters of type $(typeof(p))")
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
    prob = cache.prob
    u = cache.native isa Val{true} ? _strip_duals(sol.u) : sol.u
    partials = _has_duals(cache.p) ? _root_partials(prob, sol, cache.p, cache.values_p, u) :
        _zero_partials(u, cache.dual)
    dual_soln = NonlinearSolveBase.nonlinearsolve_dual_solution(u, partials, cache.dual)
    return SciMLBase.build_solution(
        prob, cache.alg, dual_soln, sol.resid; sol.retcode, sol.stats, sol.original, sol.trace
    )
end

# Interception hooks called with the problem as the user passed it, along with any `u0`/`p`
# overrides. They return `nothing` for problems without Duals, and for Duals in objects
# that cannot be rebuilt. `primal` solves or initializes the problem once it is Dual-free.
const InterceptedProblem = Union{
    NonlinearProblem, ImmutableNonlinearProblem, NonlinearLeastSquaresProblem,
}

_initializealg(prob) = get(
    prob.kwargs, :initializealg, NonlinearSolveBase.NonlinearSolveDefaultInit()
)

function InternalAPI.forwarddiff_solve(
        prob::InterceptedProblem, args...; primal::F = solve, u0 = prob.u0, p = prob.p,
        initializealg = _initializealg(prob), kwargs...
    ) where {F}
    d = _dual_zero(p)
    probs = _split_duals(prob, u0, p, d, initializealg, kwargs)
    probs === nothing && return nothing
    return _dual_solve(primal, probs..., d, args...; initializealg = SciMLBase.NoInit(), kwargs...)
end

function InternalAPI.forwarddiff_solve(
        prob::IntervalNonlinearProblem, args...; primal::F = solve, kwargs...
    ) where {F}
    d = _solution_dual(prob.tspan, prob.p)
    d isa Dual && !_captures_duals(prob) || return nothing
    newprob = _primal_problem(prob)
    newprob === nothing && return nothing
    return _dual_solve(primal, prob, newprob, d, args...; kwargs...)
end

_native_parameter_tag(::Dual) = false
_native_parameter_tag(::Dual{ForwardDiff.Tag{F, V}, V}) where {F, V <: AbstractFloat} = F isa Type

# `init` requires a `u0`, so `IntervalNonlinearProblem` only supports `solve`. Duals only in
# `u0` keep the native cache, whose iterates `step!` exposes.
function InternalAPI.forwarddiff_init(
        prob::InterceptedProblem, args...; primal::F = init, u0 = prob.u0, p = prob.p,
        initializealg = _initializealg(prob), kwargs...
    ) where {F}
    d = _dual_zero(p)
    probs = _split_duals(prob, u0, p, d, initializealg, kwargs)
    probs === nothing && return nothing
    dual_prob, newprob = probs
    # Native stepping needs the parameter tag to participate in ForwardDiff's tag
    # ordering when the iterative solver differentiates its residual with respect to u.
    native = primal !== init && prob isa NonlinearProblem && p isa NamedTuple &&
        _native_parameter_tag(d) &&
        typeof(ForwardDiff.value(d)) === eltype(newprob.u0)
    cache = if native
        primal(dual_prob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    else
        _run_primal(primal, init, newprob, args...; initializealg = SciMLBase.NoInit(), kwargs...)
    end
    alg = length(args) > 0 ? args[1] : cache.alg
    ad_prob = NonlinearSolveBase.transform_conditioned_problem(newprob, kwargs)
    return NonlinearSolveForwardDiffCache(
        cache, ad_prob, alg, dual_prob.p, newprob.p, nothing, d, Val(native)
    )
end

# The problem that is solved, with its Duals and without them, or `nothing` if the Duals of
# `d` cannot be separated. `initialization_data` can compute `u0` and `p` from the Dual `p`,
# so it runs first and is then dropped. Only the first problem has the conditioned residual,
# which the partials need. The solver conditions the second one itself.
function _split_duals(prob, u0, p, d, initializealg, kwargs)
    u0 !== nothing && d isa Dual || return nothing
    u0 === prob.u0 && p === prob.p || (prob = remake(prob; u0, p))
    if SciMLBase.has_initialization_data(prob.f)
        prob, success = NonlinearSolveBase.run_initialization!(prob, initializealg, prob)
        success || return nothing
        prob = _without_initialization(prob)
    end
    conditioned_prob = NonlinearSolveBase.transform_conditioned_problem(prob, kwargs)
    _captures_duals(conditioned_prob) && return nothing
    newprob = _primal_problem(prob)
    newprob === nothing && return nothing
    return conditioned_prob, newprob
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

function _dual_solve(primal::F, prob, newprob, d, args...; kwargs...) where {F}
    sol, partials = _partials_solve(primal, prob, newprob, d, args...; kwargs...)
    to_dual(u) = NonlinearSolveBase.nonlinearsolve_dual_solution(u, partials, d)
    to_dual(::Nothing) = nothing
    alg = length(args) > 0 ? args[1] : sol.alg
    # Bracketing endpoints approximate the root, so they share its partials.
    return SciMLBase.build_solution(
        prob, alg, to_dual(sol.u), sol.resid; sol.retcode, sol.stats, sol.original, sol.trace,
        left = to_dual(sol.left), right = to_dual(sol.right)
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
