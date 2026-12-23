# Co-located SciMLBase.alg_spec metadata for NonlinearSolveSpectralMethods algorithms.

SciMLBase.alg_spec(::Type{<:GeneralizedDFSane}) = SciMLBase.NonlinearAlgSpec(
    id = :dfsane,
    name = "DFSane",
    provider = :nonlinearsolve,
    families = (:spectral,),
    domains = (:nonlinear,),
    coverage = :recommended,
    static = true,
    autodiff = false,
    constructor = () -> DFSane(),
)
