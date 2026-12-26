struct NonlinearSolveDefaultInit <: SciMLBase.DAEInitializationAlgorithm end

function run_initialization!(cache, initializealg = cache.initializealg, prob = cache.prob)
    return _run_initialization!(cache, initializealg, prob, SciMLBase.isinplace(cache))
end

function _run_initialization!(cache, ::NonlinearSolveDefaultInit, prob, isinplace::Bool)
    if SciMLBase.has_initialization_data(prob.f) &&
            prob.f.initialization_data isa SciMLBase.OverrideInitData
        ReactantCore.within_compile() && throw(
            ArgumentError("Auxiliary initialization (OverrideInitData) is not supported under Reactant compilation.")
        )
        return _run_initialization!(cache, SciMLBase.OverrideInit(), prob, isinplace)
    end
    return cache, true
end

function _run_initialization!(
        cache, initalg::SciMLBase.OverrideInit, prob,
        isinplace::Bool
    )
    ReactantCore.within_compile() && throw(
        ArgumentError("OverrideInit auxiliary initialization is not supported under Reactant compilation.")
    )
    if cache isa AbstractNonlinearSolveCache && isdefined(cache.alg, :autodiff)
        autodiff = cache.alg.autodiff
    else
        autodiff = ADTypes.AutoForwardDiff()
    end
    # `get_initial_values` prefers its `nlsolve_alg` keyword to `initalg.nlsolve`.
    alg = initalg.nlsolve
    if alg === nothing
        alg = initialization_alg(prob.f.initialization_data.initializeprob, autodiff)
    end
    if alg === nothing && cache isa AbstractNonlinearSolveCache
        alg = cache.alg
    end
    u0, p, success = SciMLBase.get_initial_values(
        prob, cache, prob.f, initalg, Val(isinplace); nlsolve_alg = alg,
        abstol = get_abstol(cache), reltol = get_reltol(cache)
    )
    cache = update_initial_values!(cache, u0, p)
    if cache isa AbstractNonlinearSolveCache && isdefined(cache, :retcode) && !success
        cache.retcode = ReturnCode.InitialFailure
    end

    return cache, success
end

function get_abstol(prob::AbstractNonlinearProblem)
    return get_tolerance(get(prob.kwargs, :abstol, nothing), eltype(SII.state_values(prob)))
end
function get_reltol(prob::AbstractNonlinearProblem)
    return get_tolerance(get(prob.kwargs, :reltol, nothing), eltype(SII.state_values(prob)))
end

"""
    initialization_alg(initprob, autodiff)

Select a nonlinear algorithm for the auxiliary problem in `OverrideInitData`.
Solver packages may extend this hook for supported problem types and should preserve
`initprob`'s constraints while forwarding the requested differentiation backend.

Return `nothing` to leave the algorithm unspecified. When initialization is running on
an existing nonlinear solver cache, this falls back to that cache's algorithm.
"""
initialization_alg(initprob, autodiff) = nothing

function update_initial_values!(cache::AbstractNonlinearSolveCache, u0, p)
    InternalAPI.reinit!(cache; u = get_u(cache), u0, p)
    cache.prob = SciMLBase.remake(cache.prob; u0, p)
    return cache
end

function update_initial_values!(prob::AbstractNonlinearProblem, u0, p)
    return SciMLBase.remake(prob; u0, p)
end

function _run_initialization!(
        cache::Union{AbstractNonlinearSolveCache, AbstractNonlinearProblem}, ::SciMLBase.NoInit, prob, isinplace
    )
    return cache, true
end
