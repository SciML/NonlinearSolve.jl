module SCCNonlinearSolveEnzymeCoreExt

using EnzymeCore: Active, Annotation, Const
import EnzymeCore.EnzymeRules: RevConfig, augmented_primal, reverse
using SCCNonlinearSolve: SCCNonlinearCache, _scc_resume!, _scc_reverse_error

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
