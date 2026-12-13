module SCCNonlinearSolveEnzymeCoreExt

using EnzymeCore: within_autodiff
import SCCNonlinearSolve: SCCNonlinearSolve, SCCNonlinearCache

function SCCNonlinearSolve._check_step_ad(::SCCNonlinearCache)
    within_autodiff() && SCCNonlinearSolve._step_ad_error()
    return nothing
end

end
