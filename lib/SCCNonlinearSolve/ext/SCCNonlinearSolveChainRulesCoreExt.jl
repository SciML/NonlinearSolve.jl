module SCCNonlinearSolveChainRulesCoreExt

import CommonSolve: solve!
import SCCNonlinearSolve: SCCNonlinearSolve, SCCAlg, SCCNonlinearCache, scc_solve_up
using SciMLBase: SCCNonlinearProblem, AbstractSensitivityAlgorithm, ChainRulesOriginator,
    _concrete_solve_adjoint, step!

import ChainRulesCore

function ChainRulesCore.rrule(::typeof(solve!), cache::SCCNonlinearCache)
    if cache.idx != 1 || !isempty(cache.sols)
        throw(ArgumentError("Reverse-mode differentiation of solve! on an SCCNonlinearCache with recorded block solutions is unsupported, including a completed cache. Call reinit!(cache) and differentiate solve! on the fresh cache."))
    end
    return nothing
end

# Opts out with this exact signature so engines such as Zygote trace `solve!` (or select
# a more specific downstream rule) without calling the diagnostic. `@opt_out` cannot be
# used: it also defines an `rrule` returning `nothing` that would replace the diagnostic.
ChainRulesCore.no_rrule(::typeof(solve!), ::SCCNonlinearCache) = nothing

function check_step_ad(cache)
    if cache.prob.probs isa AbstractVector || cache.idx != 1 || !isempty(cache.sols)
        SCCNonlinearSolve._step_ad_error()
    end
    return nothing
end

function ChainRulesCore.rrule(::typeof(step!), cache::SCCNonlinearCache, args...; kwargs...)
    return check_step_ad(cache)
end

# Run the cache check at the internal hook when tracing step!.
ChainRulesCore.no_rrule(::typeof(step!), ::SCCNonlinearCache, args...) = nothing

function ChainRulesCore.rrule(::typeof(SCCNonlinearSolve._check_step_ad), cache::SCCNonlinearCache)
    check_step_ad(cache)
    return nothing, _ -> (ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent())
end

function ChainRulesCore.frule(::Tuple, ::typeof(step!), cache::SCCNonlinearCache, args...; kwargs...)
    return check_step_ad(cache)
end

function ChainRulesCore.rrule(
        ::typeof(scc_solve_up), prob::SCCNonlinearProblem,
        sensealg::Union{Nothing, AbstractSensitivityAlgorithm},
        u0, p, alg::SCCAlg; kwargs...
    )
    return _concrete_solve_adjoint(prob, alg, sensealg, u0, p, ChainRulesOriginator(); kwargs...)
end

end
