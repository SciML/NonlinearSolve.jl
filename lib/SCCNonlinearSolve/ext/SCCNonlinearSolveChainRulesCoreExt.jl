module SCCNonlinearSolveChainRulesCoreExt

import CommonSolve: solve!
import SCCNonlinearSolve: SCCAlg, SCCNonlinearCache, _scc_cache_isfresh, _scc_reverse_error,
    _scc_start_idx, scc_solve_up
using SciMLBase: SCCNonlinearProblem, AbstractSensitivityAlgorithm, ChainRulesOriginator,
    _concrete_solve_adjoint, step!

import ChainRulesCore

function ChainRulesCore.rrule(
        ::Union{typeof(solve!), typeof(step!)}, cache::SCCNonlinearCache, args...; kwargs...
    )
    _scc_cache_isfresh(cache) || _scc_reverse_error()
    return nothing
end

function ChainRulesCore.rrule(::typeof(_scc_start_idx), cache::SCCNonlinearCache)
    _scc_cache_isfresh(cache) || _scc_reverse_error()
    return _scc_start_idx(cache), _ -> (ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent())
end

ChainRulesCore.@opt_out ChainRulesCore.rrule(
    ::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
    ::typeof(solve!), ::SCCNonlinearCache
)

ChainRulesCore.@opt_out ChainRulesCore.rrule(
    ::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
    ::typeof(step!), ::SCCNonlinearCache, args...; kwargs...
)

function ChainRulesCore.rrule(
        ::typeof(scc_solve_up), prob::SCCNonlinearProblem,
        sensealg::Union{Nothing, AbstractSensitivityAlgorithm},
        u0, p, alg::SCCAlg; kwargs...
    )
    return _concrete_solve_adjoint(prob, alg, sensealg, u0, p, ChainRulesOriginator(); kwargs...)
end

end
