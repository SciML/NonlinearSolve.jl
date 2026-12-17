# Co-located SciMLBase.alg_spec metadata for NonlinearSolveFirstOrder algorithms.

const _FIRST_ORDER_SPECS = (
    SciMLBase.NonlinearAlgSpec(
        id = :newton_raphson,
        name = "NewtonRaphson",
        provider = :nonlinearsolve,
        families = (:newton,),
        domains = (:nonlinear,),
        coverage = :core,
        roles = (:reference,),
        nlls = false,
        sparse_jac = true,
        krylov = true,
        static = true,
        autodiff = true,
        constructor = () -> NewtonRaphson(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :trust_region,
        name = "TrustRegion",
        provider = :nonlinearsolve,
        families = (:trust_region,),
        domains = (:nonlinear, :nlls),
        coverage = :core,
        roles = (:reference,),
        nlls = true,
        sparse_jac = true,
        krylov = true,
        static = true,
        autodiff = true,
        constructor = () -> TrustRegion(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :levenberg_marquardt,
        name = "LevenbergMarquardt",
        provider = :nonlinearsolve,
        families = (:trust_region, :least_squares),
        domains = (:nonlinear, :nlls),
        coverage = :recommended,
        roles = (:reference,),
        nlls = true,
        sparse_jac = true,
        krylov = true,
        static = true,
        autodiff = true,
        constructor = () -> LevenbergMarquardt(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :gauss_newton,
        name = "GaussNewton",
        provider = :nonlinearsolve,
        families = (:newton, :least_squares),
        domains = (:nlls,),
        coverage = :recommended,
        nlls = true,
        sparse_jac = true,
        krylov = true,
        static = true,
        autodiff = true,
        constructor = () -> GaussNewton(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :bounded_trust_region,
        name = "BoundedTrustRegion",
        provider = :nonlinearsolve,
        families = (:trust_region, :bounded),
        domains = (:nonlinear, :nlls),
        coverage = :recommended,
        nlls = true,
        bounds = true,
        sparse_jac = true,
        krylov = true,
        autodiff = true,
        constructor = () -> BoundedTrustRegion(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :pseudo_transient,
        name = "PseudoTransient",
        provider = :nonlinearsolve,
        families = (:newton, :pseudo_transient),
        domains = (:nonlinear,),
        coverage = :comprehensive,
        sparse_jac = true,
        krylov = true,
        static = true,
        autodiff = true,
        constructor = () -> PseudoTransient(),
    ),
)

SciMLBase.alg_spec(::Type{<:GeneralizedFirstOrderAlgorithm}) = _FIRST_ORDER_SPECS

function SciMLBase.alg_spec(alg::GeneralizedFirstOrderAlgorithm)
    n = alg.name
    n === :NewtonRaphson && return _FIRST_ORDER_SPECS[1]
    n === :TrustRegion && return _FIRST_ORDER_SPECS[2]
    n === :LevenbergMarquardt && return _FIRST_ORDER_SPECS[3]
    n === :GaussNewton && return _FIRST_ORDER_SPECS[4]
    n === :BoundedTrustRegion && return _FIRST_ORDER_SPECS[5]
    n === :PseudoTransient && return _FIRST_ORDER_SPECS[6]
    return nothing
end

const _NATIVE_BOUNDED_SPECS = (
    SciMLBase.NonlinearAlgSpec(
        id = :bounded_gauss_newton,
        name = "BoundedGaussNewton",
        provider = :nonlinearsolve,
        families = (:newton, :least_squares, :bounded),
        domains = (:nonlinear, :nlls),
        coverage = :recommended,
        nlls = true,
        bounds = true,
        sparse_jac = true,
        krylov = true,
        autodiff = true,
        constructor = () -> BoundedGaussNewton(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :bounded_levenberg_marquardt,
        name = "BoundedLevenbergMarquardt",
        provider = :nonlinearsolve,
        families = (:trust_region, :least_squares, :bounded),
        domains = (:nonlinear, :nlls),
        coverage = :recommended,
        nlls = true,
        bounds = true,
        sparse_jac = true,
        krylov = true,
        autodiff = true,
        constructor = () -> BoundedLevenbergMarquardt(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :trust_region_reflective,
        name = "TrustRegionReflective",
        provider = :nonlinearsolve,
        families = (:trust_region, :bounded),
        domains = (:nonlinear, :nlls),
        coverage = :recommended,
        nlls = true,
        bounds = true,
        sparse_jac = true,
        krylov = true,
        autodiff = true,
        constructor = () -> TrustRegionReflective(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :dogbox,
        name = "Dogbox",
        provider = :nonlinearsolve,
        families = (:trust_region, :bounded),
        domains = (:nonlinear, :nlls),
        coverage = :comprehensive,
        nlls = true,
        bounds = true,
        sparse_jac = true,
        krylov = true,
        autodiff = true,
        constructor = () -> Dogbox(),
    ),
)

SciMLBase.alg_spec(::Type{<:NativeBoundedAlgorithm}) = _NATIVE_BOUNDED_SPECS

function SciMLBase.alg_spec(alg::NativeBoundedAlgorithm)
    m = alg.method
    m === Val(:gauss_newton) && return _NATIVE_BOUNDED_SPECS[1]
    m === Val(:lm) && return _NATIVE_BOUNDED_SPECS[2]
    m === Val(:reflective) && return _NATIVE_BOUNDED_SPECS[3]
    m === Val(:dogbox) && return _NATIVE_BOUNDED_SPECS[4]
    return nothing
end
