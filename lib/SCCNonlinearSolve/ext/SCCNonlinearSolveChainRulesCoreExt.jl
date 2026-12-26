module SCCNonlinearSolveChainRulesCoreExt

import CommonSolve: solve!
import SCCNonlinearSolve: SCCNonlinearSolve, SCCAlg, SCCNonlinearCache, scc_solve_up
using SciMLBase: SCCNonlinearProblem, AbstractSensitivityAlgorithm, ChainRulesOriginator,
    _concrete_solve_adjoint, step!

import ChainRulesCore
using ChainRulesCore: HasReverseMode, NoTangent, RuleConfig

function ChainRulesCore.rrule(::typeof(solve!), cache::SCCNonlinearCache)
    SCCNonlinearSolve._has_recorded_sols(cache) && SCCNonlinearSolve._solve_ad_error()
    return nothing
end

# Opts out with this exact signature so engines such as Zygote trace `solve!` (or select
# a more specific downstream rule) without calling the diagnostic. `@opt_out` cannot be
# used: it also defines an `rrule` returning `nothing` that would replace the diagnostic.
ChainRulesCore.no_rrule(::typeof(solve!), ::SCCNonlinearCache) = nothing

# `config` holds the engine's context, which is unique to each trace.
function ChainRulesCore.rrule(
        config::RuleConfig{>:HasReverseMode}, ::typeof(SCCNonlinearSolve._check_solve_ad),
        cache::SCCNonlinearCache
    )
    SCCNonlinearSolve._check_solve_ad(cache, config)
    return nothing, _ -> (NoTangent(), NoTangent())
end

function check_step_ad(cache)
    if cache.prob.probs isa AbstractVector || SCCNonlinearSolve._has_recorded_sols(cache)
        SCCNonlinearSolve._step_ad_error()
    end
    return nothing
end

function ChainRulesCore.rrule(::typeof(step!), cache::SCCNonlinearCache, args...; kwargs...)
    return check_step_ad(cache)
end

# Run the cache check at the internal hook when tracing step!.
ChainRulesCore.no_rrule(::typeof(step!), ::SCCNonlinearCache, args...) = nothing

function ChainRulesCore.rrule(
        config::RuleConfig{>:HasReverseMode}, ::typeof(SCCNonlinearSolve._check_step_ad),
        cache::SCCNonlinearCache
    )
    check_step_ad(cache)
    cache.ad_trace = config
    return nothing, _ -> (NoTangent(), NoTangent())
end

function ChainRulesCore.frule(::Tuple, ::typeof(step!), cache::SCCNonlinearCache, args...; kwargs...)
    return check_step_ad(cache)
end

function ChainRulesCore.rrule(
        ::typeof(scc_solve_up), prob::SCCNonlinearProblem,
        sensealg::Union{Nothing, AbstractSensitivityAlgorithm},
        u0, p, alg::SCCAlg; kwargs...
    )
    p = p === nothing || p === missing ? prob.p : p
    return _concrete_solve_adjoint(prob, alg, sensealg, u0, p, ChainRulesOriginator(); kwargs...)
end

end
