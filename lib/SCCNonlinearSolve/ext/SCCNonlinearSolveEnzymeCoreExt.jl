module SCCNonlinearSolveEnzymeCoreExt

using EnzymeCore: within_autodiff
import EnzymeCore
import SCCNonlinearSolve
import SCCNonlinearSolve: SCCNonlinearCache

function SCCNonlinearSolve._check_step_ad(::SCCNonlinearCache)
    within_autodiff() && SCCNonlinearSolve._step_ad_error()
    return nothing
end

function EnzymeCore.EnzymeRules.augmented_primal(
        config, func::EnzymeCore.Const{typeof(SCCNonlinearSolve._scc_solve_stepped!)},
        ::Type{RT}, cache, prob
    ) where {RT}
    res = func.val(cache.val, prob.val)
    primal = EnzymeCore.EnzymeRules.needs_primal(config) ? res : nothing
    shadow = if EnzymeCore.EnzymeRules.needs_shadow(config)
        if EnzymeCore.EnzymeRules.width(config) == 1
            EnzymeCore.make_zero(res)
        else
            ntuple(_ -> EnzymeCore.make_zero(res), EnzymeCore.EnzymeRules.width(config))
        end
    else
        nothing
    end
    return EnzymeCore.EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeCore.EnzymeRules.reverse(
        config, func::EnzymeCore.Const{typeof(SCCNonlinearSolve._scc_solve_stepped!)},
        ::Type{RT}, tape, cache, prob
    ) where {RT}
    return SCCNonlinearSolve._scc_stepped_reverse_ad_error()
end

end
