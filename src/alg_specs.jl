# Co-located SciMLBase.alg_spec metadata for NonlinearSolve external wrapper algorithms.

_nl_ext_loaded(name::Symbol) = () -> Base.get_extension(NonlinearSolve, name) !== nothing

const _NLSOLVE_SPECS = (
    SciMLBase.NonlinearAlgSpec(
        id = :nlsolve_newton,
        name = "NLsolveJL (Newton)",
        provider = :nlsolve,
        families = (:newton,),
        domains = (:nonlinear,),
        coverage = :recommended,
        tags = (:external, :nlsolve),
        static = false,
        autodiff = true,
        constructor = () -> NLsolveJL(; method = :newton, autodiff = ADTypes.AutoForwardDiff()),
        applicable = _nl_ext_loaded(:NonlinearSolveNLsolveExt),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :nlsolve_trust_region,
        name = "NLsolveJL (TrustRegion)",
        provider = :nlsolve,
        families = (:trust_region,),
        domains = (:nonlinear,),
        coverage = :recommended,
        tags = (:external, :nlsolve),
        static = false,
        autodiff = true,
        constructor = () -> NLsolveJL(; method = :trust_region, autodiff = ADTypes.AutoForwardDiff()),
        applicable = _nl_ext_loaded(:NonlinearSolveNLsolveExt),
    ),
)

SciMLBase.alg_spec(::Type{<:NLsolveJL}) = _NLSOLVE_SPECS

function SciMLBase.alg_spec(alg::NLsolveJL)
    m = alg.method
    m === :newton && return _NLSOLVE_SPECS[1]
    m === :trust_region && return _NLSOLVE_SPECS[2]
    return nothing
end

SciMLBase.alg_spec(::Type{<:CMINPACK}) = SciMLBase.NonlinearAlgSpec(
    id = :cminpack,
    name = "CMINPACK",
    provider = :minpack,
    families = (:trust_region, :least_squares),
    domains = (:nonlinear, :nlls),
    coverage = :recommended,
    tags = (:external, :minpack),
    nlls = true,
    static = false,
    applicable = _nl_ext_loaded(:NonlinearSolveMINPACKExt),
)

SciMLBase.alg_spec(::Type{<:SpeedMappingJL}) = SciMLBase.NonlinearAlgSpec(
    id = :speedmapping,
    name = "SpeedMappingJL",
    provider = :speedmapping,
    families = (:fixed_point,),
    domains = (:nonlinear,),
    coverage = :comprehensive,
    tags = (:external, :speedmapping),
    static = false,
    autodiff = false,
    applicable = _nl_ext_loaded(:NonlinearSolveSpeedMappingExt),
)

SciMLBase.alg_spec(::Type{<:FixedPointAccelerationJL}) = SciMLBase.NonlinearAlgSpec(
    id = :fixedpoint_acceleration,
    name = "FixedPointAccelerationJL",
    provider = :fixedpoint_acceleration,
    families = (:fixed_point,),
    domains = (:nonlinear,),
    coverage = :comprehensive,
    tags = (:external, :fixedpoint_acceleration),
    static = false,
    autodiff = false,
    applicable = _nl_ext_loaded(:NonlinearSolveFixedPointAccelerationExt),
)

SciMLBase.alg_spec(::Type{<:LeastSquaresOptimJL}) = SciMLBase.NonlinearAlgSpec(
    id = :leastsquaresoptim,
    name = "LeastSquaresOptimJL",
    provider = :leastsquaresoptim,
    families = (:least_squares,),
    domains = (:nlls,),
    coverage = :recommended,
    tags = (:external, :leastsquaresoptim),
    nlls = true,
    static = false,
    autodiff = true,
    applicable = _nl_ext_loaded(:NonlinearSolveLeastSquaresOptimExt),
)

SciMLBase.alg_spec(::Type{<:FastLevenbergMarquardtJL}) = SciMLBase.NonlinearAlgSpec(
    id = :fastlevenbergmarquardt,
    name = "FastLevenbergMarquardtJL",
    provider = :fastlevenbergmarquardt,
    families = (:trust_region, :least_squares),
    domains = (:nlls,),
    coverage = :recommended,
    tags = (:external, :fastlevenbergmarquardt),
    nlls = true,
    static = false,
    autodiff = true,
    applicable = _nl_ext_loaded(:NonlinearSolveFastLevenbergMarquardtExt),
)

SciMLBase.alg_spec(::Type{<:SIAMFANLEquationsJL}) = SciMLBase.NonlinearAlgSpec(
    id = :siamfanlequations,
    name = "SIAMFANLEquationsJL",
    provider = :siamfanlequations,
    families = (:newton, :krylov),
    domains = (:nonlinear,),
    coverage = :comprehensive,
    tags = (:external, :siamfanlequations),
    krylov = true,
    static = false,
    applicable = _nl_ext_loaded(:NonlinearSolveSIAMFANLEquationsExt),
)

const _PETSC_SPECS = (
    SciMLBase.NonlinearAlgSpec(
        id = :petsc_newtonls,
        name = "PETScSNES (newtonls)",
        provider = :petsc,
        families = (:newton,),
        domains = (:nonlinear,),
        coverage = :recommended,
        tags = (:external, :petsc),
        sparse_jac = true,
        krylov = true,
        static = false,
        constructor = () -> PETScSNES(; snes_type = "newtonls", snes_linesearch_type = "basic"),
        applicable = _nl_ext_loaded(:NonlinearSolvePETScExt),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :petsc_newtontr,
        name = "PETScSNES (newtontr)",
        provider = :petsc,
        families = (:trust_region,),
        domains = (:nonlinear,),
        coverage = :recommended,
        tags = (:external, :petsc),
        sparse_jac = true,
        krylov = true,
        static = false,
        constructor = () -> PETScSNES(; snes_type = "newtontr"),
        applicable = _nl_ext_loaded(:NonlinearSolvePETScExt),
    ),
)

SciMLBase.alg_spec(::Type{<:PETScSNES}) = _PETSC_SPECS

function SciMLBase.alg_spec(alg::PETScSNES)
    opts = alg.snes_options
    st = haskey(opts, :snes_type) ? string(opts[:snes_type]) : nothing
    st == "newtonls" && return _PETSC_SPECS[1]
    st == "newtontr" && return _PETSC_SPECS[2]
    return nothing
end
