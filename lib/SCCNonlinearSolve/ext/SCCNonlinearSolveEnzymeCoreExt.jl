module SCCNonlinearSolveEnzymeCoreExt

using EnzymeCore: Active, Annotation, Const
using EnzymeCore.EnzymeRules: AugmentedReturn, needs_primal
import EnzymeCore.EnzymeRules: RevConfig, augmented_primal, reverse
using SCCNonlinearSolve: SCCNonlinearCache, _scc_resume!, _scc_reverse_error

function augmented_primal(
        config::RevConfig, func::Const{typeof(_scc_resume!)}, ::Type{<:Const},
        f::Const, cache::Const{<:SCCNonlinearCache}, prob::Const, kwargs::Const
    )
    result = func.val(f.val, cache.val, prob.val, kwargs.val)
    return AugmentedReturn(needs_primal(config) ? result : nothing, nothing, nothing)
end

function reverse(
        ::RevConfig, ::Const{typeof(_scc_resume!)}, ::Type{<:Const},
        ::Nothing, ::Const, ::Const{<:SCCNonlinearCache}, ::Const, ::Const
    )
    return (nothing, nothing, nothing, nothing)
end

function augmented_primal(
        ::RevConfig, ::Const{typeof(_scc_resume!)}, ::Type{<:Annotation},
        f::Annotation, cache::Annotation{<:SCCNonlinearCache}, prob::Annotation,
        kwargs::Annotation
    )
    return _scc_reverse_error()
end

function reverse(
        ::RevConfig, ::Const{typeof(_scc_resume!)}, ::Union{Active, Type{<:Annotation}},
        tape, f::Annotation, cache::Annotation{<:SCCNonlinearCache}, prob::Annotation,
        kwargs::Annotation
    )
    return _scc_reverse_error()
end

end
