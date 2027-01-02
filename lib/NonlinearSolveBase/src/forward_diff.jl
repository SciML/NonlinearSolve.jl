@concrete mutable struct NonlinearSolveForwardDiffCache <: AbstractNonlinearSolveCache
    cache
    prob
    alg
    p
    values_p
    partials_p
    # Zero of the solution's Dual type.
    dual
    native <: Union{Val{false}, Val{true}}
    alias_u0::Bool
    postcondition
    u0_dual
    p_has_dual::Bool
end

_default_u0_dual(prob) = hasfield(typeof(prob), :u0) ? prob.u0 : nothing

function NonlinearSolveForwardDiffCache(cache, prob, alg, p, values_p, partials_p, dual)
    return NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual, Val(false), false, nothing,
        _default_u0_dual(prob), p !== values_p,
    )
end
function NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual, native::Union{Val{false}, Val{true}}
    )
    return NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual, native, false, nothing,
        _default_u0_dual(prob), p !== values_p,
    )
end
function NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual,
        native::Union{Val{false}, Val{true}}, alias_u0::Bool
    )
    return NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual, native, alias_u0, nothing,
        _default_u0_dual(prob), p !== values_p,
    )
end
function NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual,
        native::Union{Val{false}, Val{true}}, alias_u0::Bool, postcondition
    )
    return NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual, native, alias_u0, postcondition,
        _default_u0_dual(prob), p !== values_p,
    )
end
function NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual,
        native::Union{Val{false}, Val{true}}, alias_u0::Bool, postcondition, u0_dual
    )
    return NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, dual, native, alias_u0, postcondition,
        u0_dual, p !== values_p,
    )
end

_dual_prototype(p::AbstractArray) = zero(eltype(p))
_dual_prototype(p) = zero(p)

function NonlinearSolveForwardDiffCache(cache, prob, alg, p, values_p, partials_p)
    return NonlinearSolveForwardDiffCache(
        cache, prob, alg, p, values_p, partials_p, _dual_prototype(p)
    )
end

get_u(cache::NonlinearSolveForwardDiffCache) = get_u(cache.cache)
get_fu(cache::NonlinearSolveForwardDiffCache) = get_fu(cache.cache)
get_nsteps(cache::NonlinearSolveForwardDiffCache) = get_nsteps(cache.cache)
get_trace(cache::NonlinearSolveForwardDiffCache) = get_trace(cache.cache)
get_termination_cache(cache::NonlinearSolveForwardDiffCache) = get_termination_cache(cache.cache)
not_terminated(cache::NonlinearSolveForwardDiffCache) = not_terminated(cache.cache)
function CommonSolve.step!(cache::NonlinearSolveForwardDiffCache, args...; kwargs...)
    return CommonSolve.step!(cache.cache, args...; kwargs...)
end
function solve_cache!(cache::NonlinearSolveForwardDiffCache; step_observer = nothing)
    return solve_cache!(cache.cache; step_observer)
end
set_fu!(cache::NonlinearSolveForwardDiffCache, fu) = set_fu!(cache.cache, fu)
SciMLBase.set_u!(cache::NonlinearSolveForwardDiffCache, u) = SciMLBase.set_u!(cache.cache, u)
function _solve_without_solution!(cache::NonlinearSolveForwardDiffCache)
    return CommonSolve.solve!(cache)
end
function NonlinearSolveBase.get_abstol(cache::NonlinearSolveForwardDiffCache)
    return NonlinearSolveBase.get_abstol(cache.cache)
end
function NonlinearSolveBase.get_reltol(cache::NonlinearSolveForwardDiffCache)
    return NonlinearSolveBase.get_reltol(cache.cache)
end
