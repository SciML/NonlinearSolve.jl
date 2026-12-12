module SCCNonlinearSolveForwardDiffExt

using ForwardDiff: Dual
using SciMLBase: DespecializedParameters, unwrap_parameters
import SCCNonlinearSolve: SCCNonlinearSolve

function SCCNonlinearSolve._check_step_duals(::Union{Dual, AbstractArray{<:Dual}})
    return SCCNonlinearSolve._step_ad_error()
end

SCCNonlinearSolve._check_step_duals(x::Tuple) = foreach(SCCNonlinearSolve._check_step_duals, x)
SCCNonlinearSolve._check_step_duals(x::NamedTuple) = SCCNonlinearSolve._check_step_duals(values(x))
SCCNonlinearSolve._check_step_duals(x::DespecializedParameters) = SCCNonlinearSolve._check_step_duals(unwrap_parameters(x))

end
