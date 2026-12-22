module SCCNonlinearSolveEnzymeCoreExt

using EnzymeCore: Annotation, Const, EnzymeRules, within_autodiff
import SCCNonlinearSolve: SCCNonlinearSolve, SCCNonlinearCache

function SCCNonlinearSolve._check_step_ad(::SCCNonlinearCache)
    within_autodiff() && SCCNonlinearSolve._step_ad_error()
    return nothing
end

# With runtime activity, a constant is annotated with itself as its shadow.
function is_active(config, cache)
    cache isa Const && return false
    EnzymeRules.runtime_activity(config) || return true
    shadows = EnzymeRules.width(config) == 1 ? (cache.dval,) : cache.dval
    return any(shadow -> shadow !== cache.val, shadows)
end

# In forward mode the shadow holds the tangents of the recorded solutions.
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(SCCNonlinearSolve._check_solve_ad)},
        ::Type{<:Annotation}, cache::Annotation{<:SCCNonlinearCache}
    )
    is_active(config, cache) && SCCNonlinearSolve._check_solve_ad(cache.val, cache.dval)
    return nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(SCCNonlinearSolve._check_solve_ad)},
        ::Type{<:Annotation}, cache::Annotation{<:SCCNonlinearCache}
    )
    is_active(config, cache) && SCCNonlinearSolve._check_solve_ad(cache.val, :reverse)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

# The reverse pass ends the trace, so later traces reject the solutions it recorded.
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(SCCNonlinearSolve._check_solve_ad)},
        ::Type{<:Annotation}, tape, cache::Annotation{<:SCCNonlinearCache}
    )
    cache.val.ad_trace = nothing
    return (nothing,)
end

end
