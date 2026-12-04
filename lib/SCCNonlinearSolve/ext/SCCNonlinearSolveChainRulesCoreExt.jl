module SCCNonlinearSolveChainRulesCoreExt

import CommonSolve: solve!
import SCCNonlinearSolve: SCCAlg, SCCNonlinearCache, _scc_cache_isfresh, _scc_reverse_error,
    _scc_solve_primal!, _scc_step_primal!, scc_solve_up
using SciMLBase: SCCNonlinearProblem, AbstractSensitivityAlgorithm, ChainRulesOriginator,
    _concrete_solve_adjoint, step!

import ChainRulesCore

function ChainRulesCore.rrule(
        ::Union{typeof(solve!), typeof(step!)}, cache::SCCNonlinearCache, args...; kwargs...
    )
    _scc_cache_isfresh(cache) || _scc_reverse_error()
    return nothing
end

function ChainRulesCore.rrule(
        config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
        ::typeof(solve!), cache::SCCNonlinearCache, args...; kwargs...
    )
    _scc_cache_isfresh(cache) || _scc_reverse_error()
    return ChainRulesCore.rrule_via_ad(config, _scc_solve_primal!, cache, args...; kwargs...)
end

function ChainRulesCore.rrule(
        config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
        ::typeof(step!), cache::SCCNonlinearCache, args...; kwargs...
    )
    _scc_cache_isfresh(cache) || _scc_reverse_error()
    return ChainRulesCore.rrule_via_ad(config, _scc_step_primal!, cache, args...; kwargs...)
end

function ChainRulesCore.rrule(
        ::typeof(scc_solve_up), prob::SCCNonlinearProblem,
        sensealg::Union{Nothing, AbstractSensitivityAlgorithm},
        u0, p, alg::SCCAlg; kwargs...
    )
    return _concrete_solve_adjoint(prob, alg, sensealg, u0, p, ChainRulesOriginator(); kwargs...)
end

end
