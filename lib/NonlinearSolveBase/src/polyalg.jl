"""
    NonlinearSolvePolyAlgorithm(algs; start_index::Int = 1, store_original = Val(false))

A general way to define PolyAlgorithms for `NonlinearProblem` and
`NonlinearLeastSquaresProblem`. This is a container for a tuple of algorithms that will be
tried in order until one succeeds. If none succeed, then the algorithm with the lowest
residual is returned.

If every stage natively supports box bounds, the polyalgorithm preserves the original
bounded coordinates and projects an infeasible initial guess onto the box without
mutating the supplied state. Otherwise, bound handling uses the variable transformation shared
by algorithms without native bound support.

### Arguments

  - `algs`: a tuple of algorithms to try in-order! (If this is not a Tuple, then the
    returned algorithm is not type-stable).

### Keyword Arguments

  - `start_index`: the index to start at. Defaults to `1`.
  - `store_original`: Whether to store the winning sub-algorithm's solution in the
    `original` field of the returned solution. Default `Val(false)` to keep the
    return type simple (required for Enzyme AD compatibility). Set to `Val(true)`
    for debugging to inspect the sub-algorithm's solution.

### Example

```julia
using NonlinearSolve

alg = NonlinearSolvePolyAlgorithm((NewtonRaphson(), Broyden()))
```

### Best-subalgorithm retention (`reinit!(cache; retain_best = true)`)

When the polyalgorithm's cache is reused across a sequence of warm-started solves
(`init`/`reinit!`/`solve!`), each `reinit!` by default restarts the ladder at
`start_index`, so every solve re-fails the same cheap subalgorithms before reaching
the one that works. Passing `retain_best = true` to `reinit!` makes the next `solve!`
start from the subalgorithm that produced the most recent success instead. Escalation
is preserved: if that subalgorithm fails, the ladder continues upward as usual, and
once the last subalgorithm fails it wraps around to the subalgorithms that were
skipped at the start (they occasionally succeed where the retained one stagnates), so
retention never tries fewer subalgorithms than a full ladder run. When no success has
been recorded yet, `retain_best = true` starts the ladder at `start_index` as usual.
The default (`retain_best = false`) is the status-quo full restart.

The wrap-around never goes below the algorithm's `start_index`, so retention never
attempts a subalgorithm the algorithm itself excludes.

Retention periodically *re-probes* the skipped cheaper subalgorithms: when the
retained subalgorithm sits above `start_index`, every
`RETAIN_REPROBE_INTERVAL`-th (8th) retained `reinit!` starts one solve from
`start_index` again. A cheap subalgorithm that failed once transiently (escalating
`best` to an expensive one that then always succeeds) is therefore rediscovered
instead of being locked out for the rest of the warm-started sequence, at a bounded
cost of at most one status-quo-style ladder step per interval.

A `retain_best = true` `reinit!` also reinitializes the subalgorithm caches *lazily*:
only the starting subalgorithm's cache is reinitialized up front, and each further
one is reinitialized at the moment escalation reaches it. Since every subcache
`reinit!` evaluates the residual at the new `u0`, this reduces the per-`reinit!`
residual cost from one evaluation per subalgorithm to one per subalgorithm actually
attempted (usually just the retained one). A consequence is that the shared `stats`
of a solution produced after mid-solve escalation only reflect the subalgorithms run
since the last deferred reinitialization, i.e. effectively the winning subalgorithm's
own effort. Updating solver options in the same `reinit!` updates constructed
subcaches immediately and saves the options for fallbacks constructed later.
"""
@concrete struct NonlinearSolvePolyAlgorithm <: AbstractNonlinearSolveAlgorithm
    static_length <: Val
    algs <: Tuple
    start_index::Int
    store_original <: Val
end

function NonlinearSolvePolyAlgorithm(algs; start_index::Int = 1, store_original = Val(false))
    @assert 0 < start_index ≤ length(algs)
    algs = Tuple(algs)
    return NonlinearSolvePolyAlgorithm(Val(length(algs)), algs, start_index, store_original)
end

function supports_postcondition(alg::NonlinearSolvePolyAlgorithm)
    return all(supports_postcondition, alg.algs)
end

SciMLBase.allowsbounds(alg::NonlinearSolvePolyAlgorithm) = all(SciMLBase.allowsbounds, alg.algs)

function prepare_default_bounds(prob, alg::NonlinearSolvePolyAlgorithm)
    return SciMLBase.allowsbounds(alg) ? prepare_default_bounds(prob, nothing) : prob
end

@concrete mutable struct NonlinearSolvePolyAlgorithmCache <: AbstractNonlinearSolveCache
    static_length <: Val
    prob <: AbstractNonlinearProblem

    caches::Vector{Union{Nothing, AbstractNonlinearSolveCache}}
    start_cache <: AbstractNonlinearSolveCache
    alg <: NonlinearSolvePolyAlgorithm
    init_args <: Tuple
    init_kwargs <: NamedTuple
    reinit_args::Tuple
    reinit_kwargs::NamedTuple
    reinit_seeds

    best::Int
    current::Int
    nsteps::Int
    stage_prepared::Bool

    # Best-subalgorithm retention (see the algorithm docstring): `retain_best` arms it
    # for the next solve, `start_current` records where that solve's ladder started
    # (so wrap-around knows where the already-attempted stretch begins), and `wrapped`
    # marks that the ladder already wrapped past the end back to index 1.
    # The owned `deferred_u0` snapshot and `deferred_p` carry the restart values for
    # subcaches whose reinitialization was deferred until escalation reaches them.
    retain_best::Bool
    start_current::Int
    wrapped::Bool
    retain_count::Int
    defer_reinit::Bool
    deferred_u0
    deferred_p
    staged_u0

    stats::NLStats
    total_time::Float64
    maxtime

    retcode::ReturnCode.T
    force_stop::Bool

    maxiters::Int
    internalnorm

    u0
    alias_u0::Bool

    initializealg

    verbose
end

@inline function Base.getproperty(cache::NonlinearSolvePolyAlgorithmCache, name::Symbol)
    name === :caches && return ntuple(i -> polyalg_subcache!(cache, i), cache.static_length)
    return invoke(getproperty, Tuple{AbstractNonlinearSolveCache, Symbol}, cache, name)
end

@inline function polyalg_subcache!(cache::NonlinearSolvePolyAlgorithmCache, i::Int)
    i == cache.alg.start_index && return cache.start_cache
    caches = getfield(cache, :caches)
    child = caches[i]
    return child === nothing ? init_polyalg_subcache!(cache, caches, i) : child
end

@noinline function init_polyalg_subcache!(
        cache, caches, i, u0 = cache.deferred_u0, p = cache.deferred_p,
        args = cache.reinit_args, kwargs = cache.reinit_kwargs
    )
    prob = cache.prob
    if cache.alias_u0 || u0 !== prob.u0 || p !== prob.p
        prob = SciMLBase.remake(prob; u0 = Utils.maybe_unaliased(u0, false), p)
    end
    child = SciMLBase.__init(prob, cache.alg.algs[i], cache.init_args...; cache.init_kwargs...)
    if !isempty(args) || !isempty(kwargs)
        stats = cache.stats
        counts = (stats.nf, stats.njacs, stats.nfactors, stats.nsolve, stats.nsteps)
        reinit_polyalg_child!(cache, child, i, u0, p, args...; kwargs...)
        stats.nf, stats.njacs, stats.nfactors, stats.nsolve, stats.nsteps = counts
    end
    return caches[i] = child
end

@inline current_polyalg_subcache(cache) = polyalg_subcache!(cache, cache.current)

# A polyalgorithm holds no termination cache of its own; the subsolver it is currently
# running owns one. Forwarding lets `solve_cache!`, `get_abstol` and `get_reltol` work on a
# polyalgorithm cache instead of throwing `has no field termination_cache`.
function get_termination_cache(cache::NonlinearSolvePolyAlgorithmCache)
    return get_termination_cache(current_polyalg_subcache(cache))
end

function get_trace(cache::NonlinearSolvePolyAlgorithmCache)
    return get_trace(current_polyalg_subcache(cache))
end

function update_initial_values!(cache::NonlinearSolvePolyAlgorithmCache, u0, p)
    seed = stage_polyalg_u0!(cache, u0)
    for (i, subcache) in enumerate(getfield(cache, :caches))
        subcache === nothing || update_initial_values!(
            subcache, polyalg_child_seed!(cache, i, get_u(subcache), seed), p
        )
    end
    cache.prob = SciMLBase.remake(cache.prob; u0, p)
    commit_polyalg_restart!(cache, seed, p)
    cache.stage_prepared = true
    return cache
end

@inline function reuse_polyalg_seed(buf, u0)
    if buf isa Array && typeof(buf) === typeof(u0) && axes(buf) == axes(u0)
        buf === u0 || copyto!(buf, u0)
        return buf
    end
    return Utils.maybe_unaliased(u0, false)
end

@inline function snapshot_polyalg_u0!(cache, u0)
    return cache.deferred_u0 = reuse_polyalg_seed(cache.deferred_u0, u0)
end

@inline function stage_polyalg_u0!(cache, u0)
    buf = cache.staged_u0
    # The staging and committed buffers initially share storage until the first reset.
    return cache.staged_u0 = reuse_polyalg_seed(buf === cache.deferred_u0 ? nothing : buf, u0)
end

@inline function commit_polyalg_restart!(cache, seed, p)
    cache.staged_u0 = cache.deferred_u0
    cache.deferred_u0 = seed
    cache.deferred_p = p
    return nothing
end

"""
    copies_polyalg_restart_seed(cache) -> Bool

Whether the child copies the restart seed into its own state without modifying or
retaining the seed. The default is `false`; children that return `true` may be passed
the polyalgorithm's reusable restart snapshot.
"""
copies_polyalg_restart_seed(::AbstractNonlinearSolveCache) = false

@inline function polyalg_child_seed!(cache, i, u, u0)
    buffers = cache.reinit_seeds
    (buffers === nothing || !(u isa Array)) && return Utils.maybe_unaliased(u0, false)
    buf, spare = buffers[i]
    # An out-of-place child may keep the seed as its iterate until the next reset.
    swap = buf !== nothing && pointer(buf) == pointer(u)
    if swap
        buf, spare = spare, buf
    end
    seed = reuse_polyalg_seed(buf, u0)
    (swap || seed !== buf) && (buffers[i] = (seed, spare))
    return seed
end

@inline function reinit_polyalg_child!(cache, child, i, u0, p, args...; kwargs...)
    u = get_u(child)
    seed = copies_polyalg_restart_seed(child) ? u0 : polyalg_child_seed!(cache, i, u, u0)
    return InternalAPI.reinit!(child, args...; u, u0 = seed, p, kwargs...)
end

function NonlinearSolveBase.get_abstol(cache::NonlinearSolvePolyAlgorithmCache)
    return NonlinearSolveBase.get_abstol(current_polyalg_subcache(cache))
end
function NonlinearSolveBase.get_reltol(cache::NonlinearSolvePolyAlgorithmCache)
    return NonlinearSolveBase.get_reltol(current_polyalg_subcache(cache))
end
function NonlinearSolveBase.get_u(cache::NonlinearSolvePolyAlgorithmCache)
    return NonlinearSolveBase.get_u(current_polyalg_subcache(cache))
end
function NonlinearSolveBase.get_fu(cache::NonlinearSolvePolyAlgorithmCache)
    return NonlinearSolveBase.get_fu(current_polyalg_subcache(cache))
end

function SII.symbolic_container(cache::NonlinearSolvePolyAlgorithmCache)
    return current_polyalg_subcache(cache)
end
function SII.state_values(cache::NonlinearSolvePolyAlgorithmCache)
    return SII.state_values(SII.symbolic_container(cache))
end
function SII.parameter_values(cache::NonlinearSolvePolyAlgorithmCache)
    return SII.parameter_values(SII.symbolic_container(cache))
end

function Base.show(io::IO, ::MIME"text/plain", cache::NonlinearSolvePolyAlgorithmCache)
    println(io, "NonlinearSolvePolyAlgorithmCache with \
                 $(Utils.unwrap_val(cache.static_length)) algorithms:")
    best_alg = ifelse(cache.best == -1, "nothing", cache.best)
    println(io, lazy"    Best Algorithm: $(best_alg)")
    println(
        io, lazy"    Current Algorithm: [$(cache.current) / $(Utils.unwrap_val(cache.static_length))]"
    )
    println(io, lazy"    nsteps: $(cache.nsteps)")
    println(io, lazy"    retcode: $(cache.retcode)")
    print(io, "    Current Cache: ")
    return NonlinearSolveBase.show_nonlinearsolve_cache(io, current_polyalg_subcache(cache), 4)
end

function SciMLBase.reinit!(
        cache::NonlinearSolvePolyAlgorithmCache; p = cache.prob.p, kwargs...
    )
    p = _prepare_reinit_parameters(p, cache.prob.p)
    return InternalAPI.reinit!(cache; p, kwargs...)
end
function SciMLBase.reinit!(
        cache::NonlinearSolvePolyAlgorithmCache, u0; p = cache.prob.p, kwargs...
    )
    p = _prepare_reinit_parameters(p, cache.prob.p)
    return InternalAPI.reinit!(cache; u0, p, kwargs...)
end
# Every RETAIN_REPROBE_INTERVAL-th retained `reinit!` whose retained subalgorithm sits
# above `start_index` starts one solve from `start_index` again instead. Without this,
# a single transient failure of a cheap subalgorithm escalates `best` to an expensive
# one that then succeeds on every later warm-started solve, locking the cheap winner
# out forever (measured: a near-linear n = 100 sweep where Broyden/Klement steady-state
# beats Newton ran ~2x slower under pure sticky-best than under the full-restart status
# quo). The re-probe rediscovers the cheaper subalgorithm at a bounded cost: at most
# one status-quo-style ladder step per interval.
const RETAIN_REPROBE_INTERVAL = 8

function InternalAPI.reinit!(
        cache::NonlinearSolvePolyAlgorithmCache, args...; p = cache.prob.p, u0 = cache.u0,
        retain_best::Bool = false, kwargs...
    )
    seed = stage_polyalg_u0!(cache, u0)
    retain_count = retain_best ? cache.retain_count + 1 : 0
    retained = retain_best && 1 ≤ cache.best ≤ Utils.unwrap_val(cache.static_length)
    reprobe = retained && cache.best > cache.alg.start_index &&
        retain_count % RETAIN_REPROBE_INTERVAL == 0
    start = cache.alg.start_index
    current = (retained && !reprobe) ? cache.best : start
    reinit_args = isempty(args) ? cache.reinit_args : args
    reinit_kwargs = isempty(kwargs) ? cache.reinit_kwargs : merge(cache.reinit_kwargs, (; kwargs...))
    defer_reinit = retain_best && isempty(args) && isempty(kwargs)
    caches = getfield(cache, :caches)
    starting_child = current == start ? cache.start_cache : caches[current]
    if defer_reinit
        # Lazy subcache reinitialization: every subcache `reinit!` evaluates the
        # residual at the new `u0` (`Utils.reinit_common!`), so eagerly
        # reinitializing all N subcaches costs N residual calls per warm-started
        # solve even though a retained solve usually runs only the starting
        # subalgorithm. Reinitialize just that one here and defer the rest to the
        # moment escalation actually reaches them.
        starting_child === nothing ||
            reinit_polyalg_child!(cache, starting_child, current, seed, p)
    else
        subcache = cache.start_cache
        reinit_polyalg_child!(cache, subcache, start, seed, p, args...; kwargs...)
        for (i, subcache) in enumerate(caches)
            i == start && continue
            subcache === nothing && continue
            reinit_polyalg_child!(cache, subcache, i, seed, p, args...; kwargs...)
        end
    end
    starting_child === nothing &&
        init_polyalg_subcache!(cache, caches, current, seed, p, reinit_args, reinit_kwargs)
    cache.alias_u0 && u0 !== cache.u0 && copyto!(cache.u0, seed)
    commit_polyalg_restart!(cache, seed, p)
    cache.retain_best = retain_best
    cache.retain_count = retain_count
    cache.current = current
    cache.start_current = current
    cache.wrapped = false
    cache.stage_prepared = true
    cache.reinit_args = reinit_args
    cache.reinit_kwargs = reinit_kwargs
    cache.defer_reinit = defer_reinit
    InternalAPI.reinit!(cache.stats)
    cache.nsteps = 0
    cache.force_stop = false
    cache.retcode = ReturnCode.Default
    return cache.total_time = 0.0
end

# Reinitializes a subcache whose reinitialization was deferred by a
# `retain_best = true` `reinit!`, at the moment ladder escalation reaches it.
# Mirrors the kwargs of the eager loop in `reinit!` above.
function prepare_polyalg_subcache!(cache::NonlinearSolvePolyAlgorithmCache, i::Int)
    caches = getfield(cache, :caches)
    child = caches[i]
    child === nothing && return init_polyalg_subcache!(cache, caches, i)
    if cache.defer_reinit && i != cache.start_current
        reinit_polyalg_child!(cache, child, i, cache.deferred_u0, cache.deferred_p)
    end
    return child
end

# `reinit!` with best-subalgorithm retention when the cache supports it (see the
# `NonlinearSolvePolyAlgorithm` docstring), a plain `reinit!` otherwise. The
# continuation drivers call this on their warm-started tracking steps so the inner
# default polyalgorithm resumes from the subalgorithm that won the previous step
# instead of re-failing the cheaper ones every step.
reinit_retaining!(cache, u0) = SciMLBase.reinit!(cache, u0)
function reinit_retaining!(cache::NonlinearSolvePolyAlgorithmCache, u0)
    return SciMLBase.reinit!(cache, u0; retain_best = true)
end
reinit_retaining!(cache, u0, p) = SciMLBase.reinit!(cache, u0; p)
function reinit_retaining!(cache::NonlinearSolvePolyAlgorithmCache, u0, p)
    return SciMLBase.reinit!(cache, u0; p, retain_best = true)
end

function SciMLBase.__init(
        prob::AbstractNonlinearProblem, alg::NonlinearSolvePolyAlgorithm, args...;
        stats = NLStats(0, 0, 0, 0, 0), maxtime = nothing, maxiters = 1000,
        internalnorm::IN = L2_NORM, alias = NonlinearAliasSpecifier(alias_u0 = false), verbose = NonlinearVerbosity(),
        initializealg = NonlinearSolveDefaultInit(), kwargs...
    ) where {IN}
    if haskey(kwargs, :alias_u0)
        alias = NonlinearAliasSpecifier(alias_u0 = kwargs[:alias_u0])
    end
    alias_u0 = alias.alias_u0
    if alias_u0 && !ArrayInterface.ismutable(prob.u0)
        @SciMLMessage("`alias_u0` has been set to `true`, but `u0` is 
            immutable (checked using `ArrayInterface.ismutable``).", verbose, :alias_u0_immutable)
        alias_u0 = false  # If immutable don't care about aliasing
    end

    if verbose isa Bool
        if verbose
            verbose = NonlinearVerbosity()
        else
            verbose = NonlinearVerbosity(None())
        end
    elseif verbose isa AbstractVerbosityPreset
        verbose = NonlinearVerbosity(verbose)
    end

    # Native child caches evaluate the residual and validate bounds during construction.
    initialize_before_cache = has_box_bounds(prob) && SciMLBase.allowsbounds(alg)
    success = true
    if initialize_before_cache
        prob, success = run_initialization!(prob, initializealg, prob)
    end

    u0 = prob.u0
    alias_u0 && (prob = SciMLBase.remake(prob; u0 = copy(u0)))
    seed = Utils.maybe_unaliased(u0, false)

    init_kwargs = (;
        stats, maxtime, maxiters, internalnorm, alias, verbose,
        initializealg = SciMLBase.NoInit(), kwargs...,
    )
    start = alg.start_index
    start_cache = SciMLBase.__init(prob, alg.algs[start], args...; init_kwargs...)
    caches = Vector{Union{Nothing, AbstractNonlinearSolveCache}}(nothing, length(alg.algs))
    caches[start] = start_cache
    reinit_seeds = if seed isa Array
        fill!(Vector{NTuple{2, Union{Nothing, typeof(seed)}}}(undef, length(caches)), (nothing, nothing))
    else
        nothing
    end
    cache = NonlinearSolvePolyAlgorithmCache(
        alg.static_length, prob, caches, start_cache, alg, args, init_kwargs, (), (;), reinit_seeds,
        -1, start, 0, false, false, start, false, 0, false, seed, prob.p, seed,
        stats, 0.0, maxtime,
        ReturnCode.Default, false, maxiters, internalnorm,
        u0, alias_u0, initializealg, verbose
    )
    if initialize_before_cache
        success || (cache.retcode = ReturnCode.InitialFailure)
    else
        run_initialization!(cache)
    end
    return cache
end

function InternalAPI.step!(
        cache::NonlinearSolvePolyAlgorithmCache{Val{N}}, args...; kwargs...
    ) where {N}
    i = cache.current
    if i == cache.alg.start_index
        step_polyalg_child!(cache, cache.start_cache, i, N, args...; kwargs...)
    elseif 1 ≤ i ≤ N
        step_polyalg_child!(cache, polyalg_subcache!(cache, i), i, N, args...; kwargs...)
    end
    return nothing
end

@inline function step_polyalg_child!(cache, child::C, i, last, args...; kwargs...) where {C}
    cache.stage_prepared = true
    InternalAPI.step!(child, args...; kwargs...)
    child.nsteps += 1
    if !NonlinearSolveBase.not_terminated(child)
        # If a NonlinearLeastSquaresProblem StalledSuccess, try the next
        # solver to see if you get a lower residual
        if SciMLBase.successful_retcode(child.retcode) && child.retcode != ReturnCode.StalledSuccess
            cache.best = i
            cache.force_stop = true
            cache.retcode = child.retcode
        else
            advance_polyalg_step!(cache, i + 1, last)
        end
    end
    return nothing
end

function advance_polyalg_step!(cache, next, last)
    if next > last && cache.retain_best && !cache.wrapped &&
            cache.start_current > cache.alg.start_index
        cache.wrapped = true
        next = cache.alg.start_index
    end
    if next > last || (cache.wrapped && next ≥ cache.start_current)
        caches = getfield(cache, :caches)
        _, idx = findmin_caches(cache.prob, caches, cache.alg.start_index)
        cache.current = cache.best = idx
        cache.retcode = caches[idx].retcode
        cache.force_stop = true
    else
        prepare_polyalg_subcache!(cache, next)
        cache.current = next
        cache.stage_prepared = true
    end
    return nothing
end

# `original` is determined by runtime polyalg branch choice, so we deliberately
# avoid specializing the returned `NonlinearSolution` on its concrete type. The
# old `Any`-typed slot left the solution type with a non-concrete field, which
# trips Enzyme's `MixedReturnException` when the polyalg sits inside a
# reverse-mode differentiated function (#878). To keep the default Enzyme-
# friendly while preserving opt-in introspection, the polyalg now carries a
# `store_original::Val` field (default `Val(false)`) and we branch here on it:
#  - `Val(false)`: drop the payload and pin the type slot to `Nothing`. Type
#    is fully concrete and Enzyme is happy.
#  - `Val(true)`: keep the payload with type slot `Any` (matches the legacy
#    behavior). Useful for debugging; not Enzyme-differentiable.
function build_solution_less_specialize(
        prob::AbstractNonlinearProblem, alg, u, resid;
        retcode = ReturnCode.Default, original = nothing, left = nothing,
        right = nothing, stats = nothing, trace = nothing,
        store_original::Val = Val(false), kwargs...
    )
    if store_original isa Val{true}
        return SciMLBase.NonlinearSolution{
            eltype(eltype(u)), ndims(u), typeof(u), typeof(resid), typeof(prob),
            typeof(alg), Any, typeof(left), typeof(stats), typeof(trace),
        }(
            u, resid, prob, alg, retcode, original, left, right, stats, trace
        )
    end
    return SciMLBase.NonlinearSolution{
        eltype(eltype(u)), ndims(u), typeof(u), typeof(resid), typeof(prob),
        typeof(alg), Nothing, typeof(left), typeof(stats), typeof(trace),
    }(
        u, resid, prob, alg, retcode, nothing, left, right, stats, trace
    )
end

function findmin_caches(prob::AbstractNonlinearProblem, caches, start = 1)
    resids = map(eachindex(caches)) do i
        cache = caches[i]
        (i < start || cache === nothing) && return nothing
        return NonlinearSolveBase.get_fu(cache)
    end
    return findmin_resids(prob, resids)
end

@views function findmin_resids(prob::AbstractNonlinearProblem, caches)
    norm_fn = prob isa NonlinearLeastSquaresProblem ? Base.Fix2(norm, 2) :
        Base.Fix2(norm, Inf)
    idx = findfirst(Base.Fix2(!==, nothing), caches)
    # This is an internal function so we assume that inputs are consistent and there is
    # atleast one non-`nothing` value
    fx_idx = norm_fn(caches[idx])
    idx == length(caches) && return fx_idx, idx
    fmin = @closure xᵢ -> begin
        xᵢ === nothing && return oftype(fx_idx, Inf)
        fx = norm_fn(xᵢ)
        return ifelse(isnan(fx), oftype(fx, Inf), fx)
    end
    x_min, x_min_idx = findmin(fmin, caches[(idx + 1):length(caches)])
    x_min < fx_idx && return x_min, x_min_idx + idx
    return fx_idx, idx
end
