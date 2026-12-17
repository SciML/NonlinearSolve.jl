# Co-located SciMLBase.alg_spec metadata for NonlinearSolveQuasiNewton algorithms.

const _QUASI_NEWTON_SPECS = (
    SciMLBase.NonlinearAlgSpec(
        id = :broyden,
        name = "Broyden",
        provider = :nonlinearsolve,
        families = (:quasi_newton,),
        domains = (:nonlinear,),
        coverage = :recommended,
        static = true,
        autodiff = false,
        constructor = () -> Broyden(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :limited_memory_broyden,
        name = "LimitedMemoryBroyden",
        provider = :nonlinearsolve,
        families = (:quasi_newton,),
        domains = (:nonlinear,),
        coverage = :comprehensive,
        static = true,
        autodiff = false,
        constructor = () -> LimitedMemoryBroyden(),
    ),
    SciMLBase.NonlinearAlgSpec(
        id = :klement,
        name = "Klement",
        provider = :nonlinearsolve,
        families = (:quasi_newton,),
        domains = (:nonlinear,),
        coverage = :recommended,
        static = true,
        autodiff = false,
        constructor = () -> Klement(),
    ),
)

SciMLBase.alg_spec(::Type{<:QuasiNewtonAlgorithm}) = _QUASI_NEWTON_SPECS

function SciMLBase.alg_spec(alg::QuasiNewtonAlgorithm)
    n = alg.name
    n === :Broyden && return _QUASI_NEWTON_SPECS[1]
    n === :LimitedMemoryBroyden && return _QUASI_NEWTON_SPECS[2]
    n === :Klement && return _QUASI_NEWTON_SPECS[3]
    return _QUASI_NEWTON_SPECS
end
