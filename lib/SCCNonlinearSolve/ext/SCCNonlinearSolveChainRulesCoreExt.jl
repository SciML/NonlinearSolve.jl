module SCCNonlinearSolveChainRulesCoreExt

import SCCNonlinearSolve: SCCNonlinearSolve, SCCAlg, SCCNonlinearCache, scc_solve_up
using SciMLBase: SCCNonlinearProblem, AbstractSensitivityAlgorithm, ChainRulesOriginator,
    _concrete_solve_adjoint, step!

import ChainRulesCore

function ChainRulesCore.rrule(
        ::Union{typeof(step!), typeof(SCCNonlinearSolve._check_step_ad)},
        ::SCCNonlinearCache, args...; kwargs...
    )
    return SCCNonlinearSolve._step_ad_error()
end

function ChainRulesCore.frule(::Tuple, ::typeof(step!), ::SCCNonlinearCache, args...; kwargs...)
    return SCCNonlinearSolve._step_ad_error()
end

function ChainRulesCore.rrule(
        ::typeof(scc_solve_up), prob::SCCNonlinearProblem,
        sensealg::Union{Nothing, AbstractSensitivityAlgorithm},
        u0, p, alg::SCCAlg; kwargs...
    )
    return _concrete_solve_adjoint(prob, alg, sensealg, u0, p, ChainRulesOriginator(); kwargs...)
end

end
