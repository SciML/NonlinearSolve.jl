module SCCNonlinearSolveEnzymeCoreExt

using EnzymeCore: Annotation, Const, within_autodiff
using EnzymeCore.EnzymeRules: AugmentedReturn, RevConfig, runtime_activity
import EnzymeCore
import SCCNonlinearSolve: SCCNonlinearSolve, SCCNonlinearCache

function SCCNonlinearSolve._check_step_ad(::SCCNonlinearCache)
    within_autodiff() && SCCNonlinearSolve._step_ad_error()
    return nothing
end

function EnzymeCore.EnzymeRules.augmented_primal(
        config::RevConfig, ::Const{typeof(SCCNonlinearSolve._check_scc_resume_ad)},
        ::Type{<:Const}, cache::Annotation{<:SCCNonlinearCache}
    )
    if !(cache isa Const)
        shadow = cache.dval
        # A dynamically inactive cache uses its primal as the shadow in every lane.
        inactive = runtime_activity(config) &&
            (shadow isa Tuple ? all(s -> s === cache.val, shadow) : shadow === cache.val)
        inactive || throw(ArgumentError("Enzyme reverse-mode differentiation of solve! on an active SCCNonlinearCache with unfinished blocks and recorded solutions is unsupported. Call reinit!(cache) first."))
    end
    return AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeCore.EnzymeRules.reverse(
        ::RevConfig, ::Const{typeof(SCCNonlinearSolve._check_scc_resume_ad)},
        ::Type{<:Const}, ::Nothing, ::Annotation{<:SCCNonlinearCache}
    )
    return (nothing,)
end

end
