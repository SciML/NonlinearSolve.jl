struct NonlinearSolveDefaultInit <: SciMLBase.DAEInitializationAlgorithm end

function run_initialization!(
        cache, initializealg = cache.initializealg, prob = cache.prob;
        abstol = nothing, reltol = nothing
    )
    return _run_initialization!(
        cache, initializealg, prob, SciMLBase.isinplace(cache); abstol, reltol
    )
end

function _run_initialization!(
        cache, ::NonlinearSolveDefaultInit, prob, isinplace::Bool;
        abstol = nothing, reltol = nothing
    )
    if SciMLBase.has_initialization_data(prob.f) &&
            prob.f.initialization_data isa SciMLBase.OverrideInitData
        return _run_initialization!(
            cache, SciMLBase.OverrideInit(), prob, isinplace; abstol, reltol
        )
    end
    return cache, true
end

function _run_initialization!(
        cache, initalg::SciMLBase.OverrideInit, prob,
        isinplace::Bool; abstol = nothing, reltol = nothing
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
    tol_T = cache isa AbstractNonlinearProblem ?
        _primal_real_type(eltype(SII.state_values(cache))) : nothing
    init_abstol = _primal_real_value(
        abstol === nothing ? get_abstol(cache) :
            (tol_T === nothing ? abstol : get_tolerance(_primal_real_value(abstol), tol_T))
    )
    init_reltol = _primal_real_value(
        reltol === nothing ? get_reltol(cache) :
            (tol_T === nothing ? reltol : get_tolerance(_primal_real_value(reltol), tol_T))
    )
    u0, p, success = SciMLBase.get_initial_values(
        prob, cache, prob.f, initalg, Val(isinplace); nlsolve_alg = alg,
        abstol = init_abstol, reltol = init_reltol
    )
    cache = update_initial_values!(cache, u0, p)
    if cache isa AbstractNonlinearSolveCache && isdefined(cache, :retcode) && !success
        cache.retcode = ReturnCode.InitialFailure
    end

    return cache, success
end

function _primal_real_type(::Type{T}) where {T}
    R = real(T)
    V = Utils.value(R)
    return V === R ? R : _primal_real_type(V)
end

function _primal_real_value(x::Number)
    r = real(x)
    v = Utils.value(r)
    return v === r ? r : _primal_real_value(v)
end
_primal_real_value(x) = x

function get_abstol(prob::AbstractNonlinearProblem)
    return get_tolerance(
        _primal_real_value(get(prob.kwargs, :abstol, nothing)),
        _primal_real_type(eltype(SII.state_values(prob))),
    )
end
function get_reltol(prob::AbstractNonlinearProblem)
    return get_tolerance(
        _primal_real_value(get(prob.kwargs, :reltol, nothing)),
        _primal_real_type(eltype(SII.state_values(prob))),
    )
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
    cache.prob = SciMLBase.remake(
        cache.prob; u0, p,
        interpret_symbolicmap = !(p isa AbstractDict && cache.prob.p isa AbstractDict),
    )
    return cache
end

function update_initial_values!(prob::AbstractNonlinearProblem, u0, p)
    return SciMLBase.remake(
        prob; u0, p,
        interpret_symbolicmap = !(p isa AbstractDict && prob.p isa AbstractDict),
    )
end

function _run_initialization!(
        cache::Union{AbstractNonlinearSolveCache, AbstractNonlinearProblem},
        ::SciMLBase.NoInit, prob, isinplace; abstol = nothing, reltol = nothing
    )
    return cache, true
end
