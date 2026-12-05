module SCCNonlinearSolveChainRulesCoreExt

import CommonSolve: solve!
import SCCNonlinearSolve: SCCAlg, SCCNonlinearCache, scc_solve_up
using SciMLBase: SCCNonlinearProblem, AbstractSensitivityAlgorithm, ChainRulesOriginator,
    _concrete_solve_adjoint, step!

import ChainRulesCore

function ChainRulesCore.rrule(
        ::Union{typeof(solve!), typeof(step!)}, cache::SCCNonlinearCache, args...; kwargs...
    )
    if cache.idx != 1 || !isempty(cache.sols)
        throw(ArgumentError("Reverse-mode differentiation of a partly stepped SCCNonlinearCache is unsupported, including a completed cache. Use solve(prob, alg) for reverse-mode differentiation."))
    end
    return nothing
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
