module SCCNonlinearSolve

import SciMLBase
import CommonSolve
import NonlinearSolveBase
import SymbolicIndexingInterface
import SciMLBase: NonlinearProblem, NonlinearLeastSquaresProblem, LinearProblem
using SciMLPublic: @public

"""
    SCCAlg(; nlalg = nothing, linalg = nothing, store_original = Val(false))

Algorithm for solving Strongly Connected Component (SCC) problems containing
both nonlinear and linear subproblems.

### Keyword Arguments

  - `nlalg`: Algorithm to use for solving NonlinearProblem components
  - `linalg`: Algorithm to use for solving LinearProblem components
  - `store_original`: Whether to store the individual sub-solutions in the
    `original` field of the returned solution. Default `Val(false)` to keep
    the return type simple (required for Enzyme AD compatibility). Set to
    `Val(true)` for debugging to inspect individual sub-solutions.
"""
struct SCCAlg{N, L, S <: Val}
    nlalg::N
    linalg::L
    store_original::S
end

function SCCAlg(; nlalg = nothing, linalg = nothing, store_original = Val(false))
    return SCCAlg(nlalg, linalg, store_original)
end

struct InitializationBlockAlg{AD, B}
    autodiff::AD
    block_algs::B
end

function _select_block_alg(block, autodiff)
    block isa LinearProblem && return nothing
    return NonlinearSolveBase.initialization_alg(block, autodiff)
end

function _select_block_algs(probs::Tuple, autodiff)
    algs = map(block -> _select_block_alg(block, autodiff), probs)
    for i in eachindex(probs)
        !(probs[i] isa LinearProblem) && algs[i] === nothing && return nothing
    end
    return algs
end

function _select_block_algs(probs::AbstractVector, autodiff)
    algs = Vector{Any}(undef, length(probs))
    for i in eachindex(probs)
        block = probs[i]
        alg = _select_block_alg(block, autodiff)
        !(block isa LinearProblem) && alg === nothing && return nothing
        algs[i] = alg
    end
    return map(identity, algs)
end

# Returns `nothing` when any nonlinear block has no registered selector; mixed
# supported and unsupported blocks fall back together to the main solve's algorithm.
function NonlinearSolveBase.initialization_alg(prob::SciMLBase.SCCNonlinearProblem, autodiff)
    block_algs = _select_block_algs(prob.probs, autodiff)
    block_algs === nothing && return nothing
    return SCCAlg(; nlalg = InitializationBlockAlg(autodiff, block_algs))
end

# A `HomotopyProblem` block (e.g. a Modelica `homotopy` operator block from ModelingToolkit)
# is solved by continuation, not by the SCC's nonlinear algorithm directly: that algorithm
# would only solve the block's target-λ system (see
# `solve(::HomotopyProblem, ::AbstractNonlinearSolveAlgorithm)`). It is threaded in as the
# *inner corrector* instead, so its autodiff / linear-solver choices are honored while the
# block is swept from `simplified` to `actual`.
@inline function __block_alg(nlalg, prob, idx::Int)
    nlalg isa InitializationBlockAlg && return nlalg.block_algs[idx]
    return __block_alg(nlalg, prob)
end

function __block_alg(nlalg, prob)
    nlalg isa InitializationBlockAlg &&
        return NonlinearSolveBase.initialization_alg(prob, nlalg.autodiff)
    prob isa SciMLBase.HomotopyProblem &&
        return NonlinearSolveBase.HomotopyPolyAlgorithm(; inner = nlalg)
    return nlalg
end

function CommonSolve.solve(
        prob::SciMLBase.SCCNonlinearProblem;
        sensealg = nothing, u0 = nothing, p = nothing, kwargs...
    )
    return CommonSolve.solve(prob, SCCAlg(); sensealg, u0, p, kwargs...)
end

function CommonSolve.solve(prob::SciMLBase.SCCNonlinearProblem, ::Nothing; kwargs...)
    return CommonSolve.solve(prob; kwargs...)
end

function CommonSolve.solve(
        prob::SciMLBase.SCCNonlinearProblem,
        alg::SciMLBase.AbstractNonlinearAlgorithm;
        sensealg = nothing, u0 = nothing, p = nothing, kwargs...
    )
    return CommonSolve.solve(prob, SCCAlg(; nlalg = alg); sensealg, u0, p, kwargs...)
end

"""
    solve(prob::SciMLBase.SCCNonlinearProblem, alg::SCCAlg; u0 = nothing, p = nothing, kwargs...)

Solve the SCC blocks in order. Non-default `u0` and `p` overrides are applied
as in `SciMLBase.remake`: `u0` is split across the blocks, and replacing `p`
requires aliased parameters.
"""
function CommonSolve.solve(
        prob::SciMLBase.SCCNonlinearProblem, alg::SCCAlg;
        sensealg = nothing, u0 = nothing, p = nothing, kwargs...
    )
    return scc_solve_up(prob, sensealg, u0, p, alg; kwargs...)
end

function CommonSolve.init(
        prob::SciMLBase.SCCNonlinearProblem; sensealg = nothing, u0 = nothing,
        p = nothing, kwargs...
    )
    return CommonSolve.init(prob, SCCAlg(); sensealg, u0, p, kwargs...)
end

function CommonSolve.init(prob::SciMLBase.SCCNonlinearProblem, ::Nothing; kwargs...)
    return CommonSolve.init(prob; kwargs...)
end

function CommonSolve.init(
        prob::SciMLBase.SCCNonlinearProblem,
        alg::SciMLBase.AbstractNonlinearAlgorithm;
        sensealg = nothing, u0 = nothing, p = nothing, kwargs...
    )
    return CommonSolve.init(prob, SCCAlg(; nlalg = alg); sensealg, u0, p, kwargs...)
end

function CommonSolve.init(
        prob::SciMLBase.SCCNonlinearProblem, alg::SCCAlg;
        sensealg = nothing, u0 = nothing, p = nothing, kwargs...
    )
    prob = __scc_apply_overrides(prob, u0, p)
    concrete_prob = __scc_concretize(prob)
    return SCCNonlinearCache(
        prob, concrete_prob, alg, kwargs, __scc_fresh_sols(concrete_prob.probs), 1, nothing
    )
end

# An empty, per-block solution container in exactly the representation the driver
# builds up to: a growing `Tuple` for tuple-form blocks, or a concretely-`Vector{ST}`-
# typed vector (via `__scc_vector_sol_type`) for vector-form blocks. `view`s of the
# latter, even with zero elements so far, type-match what `solve_single_scc` passes a
# block's `explicitfuns!` during a full `solve`, which matters for e.g. tuple-typed or
# `FunctionWrappers`-typed `explicitfuns!`.
__scc_fresh_sols(probs::Tuple) = ()
__scc_fresh_sols(probs::AbstractVector) = Vector{__scc_vector_sol_type(probs)}()

"""
Internal solve function that can be hooked by ChainRulesCore for AD.
"""
function scc_solve_up(
        prob::SciMLBase.SCCNonlinearProblem, sensealg, u0, p, alg::SCCAlg;
        kwargs...
    )
    prob = __scc_apply_overrides(prob, u0, p)
    return _scc_solve(__scc_concretize(prob), alg; kwargs...)
end

function __scc_apply_overrides(prob, u0, p)
    u0 = u0 === nothing ? missing : u0
    p = p === nothing ? missing : p
    (u0 === missing && p === missing) && return prob
    u0 = __scc_noop_override(u0, prob.u0) ? missing : u0
    if p !== missing && prob.parameters_alias !== Val(false)
        p = __scc_noop_override(p, prob.p) ? missing : p
    end
    (u0 === missing && p === missing) && return prob
    remade = SciMLBase.remake(prob; u0, p)
    return u0 === missing ? __scc_restore_block_layouts(prob, remade) : remade
end

__scc_noop_override(::Missing, current) = true
function __scc_noop_override(supplied, current)
    supplied === current && return true
    supplied isa AbstractArray || supplied isa Number || return false
    current isa AbstractArray || current isa Number || return false
    return isequal(supplied, current)
end

function __scc_restore_block_layouts(orig, remade)
    restored = map(__scc_restore_block_layout, orig.probs, remade.probs)
    all(i -> restored[i] === remade.probs[i], eachindex(restored)) && return remade
    if restored isa AbstractVector && orig.probs isa AbstractVector &&
            all(Base.Fix2(isa, eltype(orig.probs)), restored)
        restored = copyto!(similar(orig.probs), restored)
    end
    return SciMLBase.remake(remade; probs = restored)
end

function __scc_restore_block_layout(orig_block, remade_block)
    ou = orig_block.u0
    ru = remade_block.u0
    (ou === nothing || ru === nothing || size(ou) == size(ru) || length(ou) != length(ru)) &&
        return remade_block
    return SciMLBase.remake(remade_block; u0 = reshape(ru, size(ou)))
end

function __scc_concretize(prob::SciMLBase.SCCNonlinearProblem)
    probs = map(_concrete_scc_problem, prob.probs)
    # Keep the caller's container eltype so homogeneous and heterogeneous
    # block vectors share one `_scc_solve`/`step!` instance.
    if probs isa AbstractVector && all(Base.Fix2(isa, eltype(prob.probs)), probs)
        probs = copyto!(similar(prob.probs), probs)
    end
    return SciMLBase.remake(prob; probs)
end

function _concrete_scc_problem(prob::Union{NonlinearProblem, NonlinearLeastSquaresProblem})
    SciMLBase.specialization(prob.f) === SciMLBase.AutoDespecialize || return prob
    return NonlinearSolveBase.get_concrete_problem(prob)
end
_concrete_scc_problem(prob) = prob

probvec(prob::Union{NonlinearProblem, NonlinearLeastSquaresProblem, SciMLBase.HomotopyProblem}) = prob.u0
probvec(prob::LinearProblem) = prob.b

iteratively_build_sols(alg, sols; kwargs...) = sols

function solve_single_scc(alg, prob, explicitfun, sols; kwargs...)
    return _solve_single_scc(
        alg, __block_alg(alg.nlalg, prob), prob, explicitfun, sols; kwargs...
    )
end

function _solve_single_scc(alg, blockalg, prob, explicitfun, sols; kwargs...)
    SciMLBase.invoke_with_despecialized_parameters(
        explicitfun, (prob.p, sols)
    )

    _sol = if prob isa SciMLBase.LinearProblem
        # `remake` to recalculate `A` and `b` based on updated parameters from `explicitfun`.
        # Pass `A` and `b` to avoid unnecessarily copying them.
        linprob = SciMLBase.remake(prob; prob.A, prob.b)
        sol = SciMLBase.solve(linprob, alg.linalg; kwargs...)
        # LinearSolution may have resid=nothing, so compute it: resid = A*u - b
        resid = isnothing(sol.resid) ? linprob.A * sol.u - linprob.b : sol.resid
        nlprob = NonlinearProblem{true}(Returns(nothing), sol.u, prob.p)
        SciMLBase.strip_solution(
            SciMLBase.build_solution(nlprob, nothing, sol.u, resid; sol.retcode)
        )
    else
        sol = SciMLBase.solve(prob, blockalg; kwargs...)
        SciMLBase.strip_solution(
            SciMLBase.build_solution(
                prob, nothing, sol.u, sol.resid; sol.retcode
            )
        )
    end

    return _sol
end

# Compute the stripped solution type deterministically from the first problem.
# This buffer type is also part of the view passed to each explicit callback.
function __scc_vector_sol_type(probs::AbstractVector)
    prob1 = first(probs)
    uType = typeof(probvec(prob1))
    T = eltype(uType)
    rType = uType  # resid has same type as u for nonlinear problems
    return SciMLBase.NonlinearSolution{
        T, 1, uType, rType,
        NamedTuple{(:p,), Tuple{Nothing}}, Nothing, Nothing, Nothing, Nothing, Nothing,
    }
end

function iteratively_build_sols(
        alg, probs::AbstractVector, explicitfuns::Union{AbstractVector, Tuple}; kwargs...
    )
    ST = __scc_vector_sol_type(probs)
    sols = Vector{ST}(undef, length(probs))
    for i in eachindex(probs)
        block = probs[i]
        blockalg = __block_alg(alg.nlalg, block, i)
        sols[i] = _solve_single_scc(
            alg, blockalg, block, explicitfuns[i], view(sols, 1:(i - 1)); kwargs...
        )::ST
    end
    return sols
end

@generated function iteratively_build_sols(alg, probs::Tuple, explicitfuns::Tuple, ::Val{N}; kwargs...) where {N}
    return quote
        Base.Cartesian.@nexprs $N i -> begin
            prob_i = _solve_single_scc(
                alg, __block_alg(alg.nlalg, probs[i], i), probs[i], explicitfuns[i],
                Base.Cartesian.@ntuple((i - 1), j -> prob_j); kwargs...
            )
        end
        return Base.Cartesian.@ntuple $N i -> prob_i
    end
end

function iteratively_build_sols(alg, sols, (prob, explicitfun), args...; kwargs...)
    p = SymbolicIndexingInterface.parameter_values(prob)
    SciMLBase.invoke_with_despecialized_parameters(
        explicitfun, (p, sols)
    )

    _sol = if prob isa SciMLBase.LinearProblem
        # `remake` to recalculate `A` and `b` based on updated parameters from `explicitfun`.
        # Pass `A` and `b` to avoid unnecessarily copying them.
        linprob = SciMLBase.remake(prob; prob.A, prob.b)
        sol = SciMLBase.solve(linprob, alg.linalg; kwargs...)
        # LinearSolution may have resid=nothing, so compute it: resid = A*u - b
        resid = isnothing(sol.resid) ? linprob.A * sol.u - linprob.b : sol.resid
        SciMLBase.build_linear_solution(
            alg.linalg, sol.u, resid, nothing; sol.retcode
        )
    else
        sol = SciMLBase.solve(
            prob, __block_alg(alg.nlalg, prob, length(sols) + 1); kwargs...
        )
        SciMLBase.build_solution(prob, nothing, sol.u, sol.resid; sol.retcode)
    end

    return iteratively_build_sols(alg, (sols..., _sol), args...; kwargs...)
end

# Combines the per-block solutions `sols` (in SCC order) into the single
# `NonlinearSolution` that `solve`/`solve!` return. Shared by `_scc_solve` (the
# all-at-once path) and `SCCNonlinearCache`'s `solve!` (the stepped path), so the
# two can only disagree if `solve_single_scc` itself is nondeterministic.
function __scc_combine_sols(prob::SciMLBase.SCCNonlinearProblem, alg::SCCAlg, sols)
    # Use splatted vcat instead of reduce (reduce over tuples infers Any,
    # which exceeds Enzyme's type analysis limits).
    u = vcat(map(s -> s.u, sols)...)
    resid = vcat(map(s -> s.resid, sols)...)

    # Simple loop instead of all/findfirst (higher-order functions over
    # tuples can confuse Enzyme's activity analysis).
    retcode = SciMLBase.ReturnCode.Success
    for s in sols
        if !SciMLBase.successful_retcode(s)
            retcode = s.retcode
            break
        end
    end

    # Only store sub-solutions in `original` when requested (Val(true)).
    # The sub-solutions tuple nested in the kwargs NamedTuple exceeds
    # Enzyme's type analysis depth, so it's off by default.
    original = if !(alg.store_original isa Val{true})
        nothing
    elseif sols isa Vector && !isconcretetype(eltype(sols))
        map(identity, sols)
    else
        sols
    end
    return SciMLBase.build_solution(prob, alg, u, resid; retcode, original)
end

"""
Internal solve implementation for SCCNonlinearProblem.
This is called by scc_solve_up and should NOT be hooked by ChainRulesCore.
"""
function _scc_solve(prob::SciMLBase.SCCNonlinearProblem, alg::SCCAlg; kwargs...)
    numscc = length(prob.probs)
    if prob.probs isa Tuple
        sols = iteratively_build_sols(alg, prob.probs, Tuple(prob.explicitfuns!), Val(numscc); kwargs...)
    else
        sols = iteratively_build_sols(alg, prob.probs, prob.explicitfuns!; kwargs...)
    end
    return __scc_combine_sols(prob, alg, sols)
end

"""
    SCCNonlinearCache

Cache returned by `init(prob::SCCNonlinearProblem, alg; u0 = nothing, p = nothing)`.
As with `solve`, overrides are applied using `SciMLBase.remake`. An `SCCNonlinearProblem`
solves as an ordered sequence of block solves rather than through a single mutable
nonlinear solver state, so this cache tracks progress through that sequence
(which blocks are solved, and their solutions so far) instead of wrapping one
solver's internal iterate. `cache.sols` holds the per-block solutions recorded so
far, in the *same* container representation `solve` itself builds up internally
(a growing `Tuple` for tuple-form blocks; a concretely-typed, growing `Vector` for
vector-form blocks) — `length(cache.sols)` is the number of blocks solved so far,
and `cache.sols[i]`/indexing into it works exactly as the `sols` argument that a
block's own `explicitfuns!` receives.

### Interface

  - `step!(cache)` solves the next unsolved block: it applies that block's
    `explicitfuns!` against the solutions of every previously solved block, in
    the exact representation (tuple, or typed vector view) that `solve` itself
    passes, and records the result. Calling `step!` on a cache with no
    remaining blocks is a no-op.
  - `solve!(cache)` solves every remaining block and returns the same
    `NonlinearSolution` that `solve(prob, alg)` returns: identical `u`, `resid`,
    `retcode`, and (with `store_original = Val(true)`) `original` container
    type. This holds whether `solve!` is called right after `init` (no blocks
    solved yet), after some number of `step!` calls, after stepping to
    completion, or repeated again afterward — `solve!` never redoes a block
    `step!`/a prior `solve!` already solved, and repeated calls keep returning
    the same completed solution.
  - `SciMLBase.reinit!(cache, u0 = missing; p = missing)` discards every
    block's recorded solution and rewinds `step!`/`solve!` progress back to the
    first block. If `u0`/`p` are given, the underlying `SCCNonlinearProblem` is
    first `remake`d with them (see that method's docstring for how `u0`/`p`
    are chunked and distributed across blocks, and the `parameters_alias`
    requirement on `p`) before resetting progress on the updated problem.

Zygote and ForwardDiff can differentiate the first `step!` on a fresh or
reinitialized tuple-backed cache when the block solve supports the backend.
The default ChainRules step rules reject vector-backed caches and caches
with recorded block solutions. ForwardDiff rejects dual values when advancing
a vector-backed or partly stepped cache. Enzyme rejects AD through `step!`
for all cache states.

Differentiate `solve!` on a fresh or reinitialized cache to include every block
in the derivative. Differentiating `solve!` with Zygote or Enzyme
throws an `ArgumentError` when the cache holds block solutions recorded before the
differentiated call, because their derivatives are not available. Blocks solved
earlier within the same differentiated call are included in the derivative. Zygote
throws even if no derivative with respect to the cache is requested; wrap the call in
`ChainRulesCore.ignore_derivatives` to treat such a cache as a constant.

`ChainRulesCore.rrule(solve!, cache)` returns `nothing` for a fresh cache, so AD
engines trace `solve!` or use a more specific downstream rule, and throws the same
error once the cache has recorded block solutions. Differentiating `solve!` on a
vector-backed cache requires an AD backend or rule that handles array mutation.

Does not support symbolic indexing or state access mid-solve (consistent with
`SteadyStateDiffEq.jl`'s analogous `SteadyStateSCCCache`, which has the same
block-sequential structure and the same limitation).
"""
mutable struct SCCNonlinearCache{A, K}
    # `remake` in `reinit!` can change the problems' types. Concretization can promote
    # `u0` to match `p`, so `reinit!` remakes `input_prob` and the blocks solve `prob`.
    input_prob::SciMLBase.SCCNonlinearProblem
    prob::SciMLBase.SCCNonlinearProblem
    const alg::A
    const kwargs::K
    sols
    idx::Int
    # Identifies the differentiated call that recorded `sols`, or `nothing`.
    ad_trace
end

function _step_ad_error()
    throw(ArgumentError("Differentiating step! on an SCCNonlinearCache is unsupported. Differentiate solve! on a fresh or reinitialized cache instead."))
end

function _solve_ad_error()
    throw(ArgumentError("Differentiating solve! on an SCCNonlinearCache with recorded block solutions is unsupported, including a completed cache. Call reinit!(cache) and differentiate solve! on the fresh cache."))
end

_has_recorded_sols(cache) = cache.idx != 1 || !isempty(cache.sols)

# AD extensions hook these to reject block solutions recorded outside the current trace.
# The write keeps the compiler from removing the call before Enzyme can apply its rule.
function _check_solve_ad(cache)
    cache.ad_trace = nothing
    return nothing
end

function _check_solve_ad(cache, trace)
    _has_recorded_sols(cache) && cache.ad_trace !== trace && _solve_ad_error()
    cache.ad_trace = trace
    return nothing
end

_check_step_ad(cache) = nothing
_check_step_duals(x) = nothing

function SciMLBase.step!(cache::SCCNonlinearCache, args...; kwargs...)
    _check_step_ad(cache)
    return _scc_step!(cache, cache.prob, Val(true); kwargs...)
end

function _scc_step!(
        cache::SCCNonlinearCache, prob::SciMLBase.SCCNonlinearProblem,
        ::Val{check_ad} = Val(false); kwargs...
    ) where {check_ad}
    probs = prob.probs
    cache.idx > length(probs) && return cache
    i = cache.idx
    block = probs[i]
    check_step_duals = check_ad && (probs isa AbstractVector || i != 1 || !isempty(cache.sols))
    if check_step_duals
        _check_step_duals((prob.p, values(cache.kwargs), values(kwargs), block.p, probvec(block)))
    end
    sols_so_far = probs isa Tuple ? cache.sols : view(cache.sols, 1:(i - 1))
    _sol = _solve_single_scc(
        cache.alg, __block_alg(cache.alg.nlalg, block, i), block, prob.explicitfuns![i],
        sols_so_far; cache.kwargs..., kwargs...
    )
    check_step_duals && _check_step_duals(_sol.u)
    if probs isa Tuple
        cache.sols = (cache.sols..., _sol)
    else
        push!(cache.sols, _sol)
    end
    cache.idx += 1
    return cache
end

function CommonSolve.solve!(cache::SCCNonlinearCache)
    _check_solve_ad(cache)
    return _scc_solve!(cache, cache.prob)
end

function _scc_solve!(cache::SCCNonlinearCache, prob::SciMLBase.SCCNonlinearProblem)
    probs = prob.probs
    if cache.idx == 1 && isempty(cache.sols)
        # No stepping has happened yet: build the per-block solutions with the same
        # driver `solve(prob, alg)` uses (the `@generated` Cartesian unrolling for a
        # `Tuple` of blocks, in particular, is more specialized than looping `step!`),
        # so performance and results are identical to a direct `solve`. Retained on
        # the cache so a *second* `solve!` (or a completion no-op `step!` followed by
        # `solve!`) recombines the real solutions instead of an empty history.
        sols = if probs isa Tuple
            iteratively_build_sols(cache.alg, probs, Tuple(prob.explicitfuns!), Val(length(probs)); cache.kwargs...)
        else
            iteratively_build_sols(cache.alg, probs, prob.explicitfuns!; cache.kwargs...)
        end
        cache.sols = sols
        cache.idx = length(probs) + 1
        return __scc_combine_sols(prob, cache.alg, sols)
    end
    while cache.idx <= length(probs)
        _scc_step!(cache, prob)
    end
    return __scc_combine_sols(prob, cache.alg, cache.sols)
end

"""
    SciMLBase.reinit!(cache::SCCNonlinearCache, u0 = missing; p = missing)

Reset `cache` to an `init`-fresh state: discards every block's recorded
solution and rewinds `step!`/`solve!` progress back to the first block.

If `u0` and/or `p` are given (anything other than the default `missing`), they
are first applied with `SciMLBase.remake` to the `SCCNonlinearProblem` last
supplied to the cache — `u0` is the whole-problem state vector, chunked and
distributed across blocks; `p` updates every block's parameters, and requires
the problem's `parameters_alias` to be `true` (see
`remake(::SCCNonlinearProblem)`'s docstring) — before progress is reset on the
updated problem. An omitted `u0` or `p` keeps the latest value supplied to the
cache, through `init` or an earlier `reinit!`.
"""
function SciMLBase.reinit!(
        cache::SCCNonlinearCache, u0 = missing; p = missing
    )
    input_prob, prob = cache.input_prob, cache.prob
    if u0 !== missing || p !== missing
        input_prob = SciMLBase.remake(input_prob; u0, p)
        prob = __scc_concretize(input_prob)
    end
    sols = __scc_fresh_sols(prob.probs)
    cache.input_prob = input_prob
    cache.prob = prob
    cache.sols = sols
    cache.idx = 1
    cache.ad_trace = nothing
    return cache
end

export scc_solve_up
@public SCCAlg, SCCNonlinearCache

end
