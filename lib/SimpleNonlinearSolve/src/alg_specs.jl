# Co-located SciMLBase.alg_spec metadata for SimpleNonlinearSolve algorithms.

SciMLBase.alg_spec(::Type{<:SimpleNewtonRaphson}) = SciMLBase.NonlinearAlgSpec(
    id = :simple_newton_raphson,
    name = "SimpleNewtonRaphson",
    provider = :simplenonlinearsolve,
    families = (:newton,),
    domains = (:nonlinear, :nlls),
    coverage = :recommended,
    roles = (:reference,),
    nlls = true,
    static = true,
    autodiff = true,
)

SciMLBase.alg_spec(::Type{<:SimpleTrustRegion}) = SciMLBase.NonlinearAlgSpec(
    id = :simple_trust_region,
    name = "SimpleTrustRegion",
    provider = :simplenonlinearsolve,
    families = (:trust_region,),
    domains = (:nonlinear, :nlls),
    coverage = :recommended,
    nlls = true,
    static = true,
    autodiff = true,
)

SciMLBase.alg_spec(::Type{<:SimpleDFSane}) = SciMLBase.NonlinearAlgSpec(
    id = :simple_dfsane,
    name = "SimpleDFSane",
    provider = :simplenonlinearsolve,
    families = (:spectral,),
    domains = (:nonlinear,),
    coverage = :recommended,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:SimpleBroyden}) = SciMLBase.NonlinearAlgSpec(
    id = :simple_broyden,
    name = "SimpleBroyden",
    provider = :simplenonlinearsolve,
    families = (:quasi_newton,),
    domains = (:nonlinear,),
    coverage = :recommended,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:SimpleLimitedMemoryBroyden}) = SciMLBase.NonlinearAlgSpec(
    id = :simple_limited_memory_broyden,
    name = "SimpleLimitedMemoryBroyden",
    provider = :simplenonlinearsolve,
    families = (:quasi_newton,),
    domains = (:nonlinear,),
    coverage = :comprehensive,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:SimpleKlement}) = SciMLBase.NonlinearAlgSpec(
    id = :simple_klement,
    name = "SimpleKlement",
    provider = :simplenonlinearsolve,
    families = (:quasi_newton,),
    domains = (:nonlinear,),
    coverage = :recommended,
    static = true,
    autodiff = false,
)

SciMLBase.alg_spec(::Type{<:SimpleHalley}) = SciMLBase.NonlinearAlgSpec(
    id = :simple_halley,
    name = "SimpleHalley",
    provider = :simplenonlinearsolve,
    families = (:higher_order,),
    domains = (:nonlinear,),
    coverage = :comprehensive,
    static = true,
    autodiff = true,
)
