# Co-located SciMLBase.alg_spec metadata for BracketingNonlinearSolve algorithms.

SciMLBase.alg_spec(::Type{<:Alefeld}) = SciMLBase.NonlinearAlgSpec(
    id = :alefeld,
    name = "Alefeld",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :recommended,
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:Bisection}) = SciMLBase.NonlinearAlgSpec(
    id = :bisection,
    name = "Bisection",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :core,
    roles = (:reference,),
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:Brent}) = SciMLBase.NonlinearAlgSpec(
    id = :brent,
    name = "Brent",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :core,
    roles = (:reference,),
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:Falsi}) = SciMLBase.NonlinearAlgSpec(
    id = :falsi,
    name = "Falsi",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :recommended,
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:ITP}) = SciMLBase.NonlinearAlgSpec(
    id = :itp,
    name = "ITP",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :core,
    roles = (:reference,),
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:ModAB}) = SciMLBase.NonlinearAlgSpec(
    id = :modab,
    name = "ModAB",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :recommended,
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:Ridder}) = SciMLBase.NonlinearAlgSpec(
    id = :ridder,
    name = "Ridder",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :recommended,
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:Muller}) = SciMLBase.NonlinearAlgSpec(
    id = :muller,
    name = "Muller",
    provider = :bracketingnonlinearsolve,
    families = (:secant,),
    domains = (:interval_nonlinear,),
    coverage = :comprehensive,
    bracketing = false,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{NewtonBisection}) = SciMLBase.NonlinearAlgSpec(
    id = :newton_bisection,
    name = "NewtonBisection",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :comprehensive,
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:NewtonBracket}) = SciMLBase.NonlinearAlgSpec(
    id = :newton_bracket,
    name = "NewtonBracket",
    provider = :bracketingnonlinearsolve,
    families = (:bracketing,),
    domains = (:interval_nonlinear,),
    coverage = :comprehensive,
    bracketing = true,
    inplace = false,
    static = true,
    autodiff = false,
)
