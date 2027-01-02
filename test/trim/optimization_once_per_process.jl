module TestModuleTrimmable
using NonlinearSolveFirstOrder
using DiffEqBase
using ADTypes: AutoForwardDiff
using ForwardDiff
using LinearAlgebra
using StaticArrays
using LinearSolve
import SciMLBase
const LS = LinearSolve

function f(u, p)
    L, U = cholesky(p.Σ)
    rhs = (u .* u .- p.λ)
    # there are some issues currently with LinearSolve and triangular matrices,
    # so we just make `L` dense here.
    linprob = LinearProblem(Matrix(L), rhs)
    alg = LS.GenericLUFactorization()
    sol = LinearSolve.solve(linprob, alg)
    return sol.u
end

struct MyParams{T, M}
    λ::T
    Σ::M
end

const cache = OncePerProcess() do
    autodiff = AutoForwardDiff(; chunksize = 1)
    alg = TrustRegion(; autodiff, linsolve = LS.CholeskyFactorization())
    prob = NonlinearLeastSquaresProblem{false}(
        f,
        [0.25, 0.75],
        MyParams(0.5, hermitianpart([2.5 0.25; 0.25 2.75]))
    )
    init(prob, alg)
end

function minimize(x)
    ps = MyParams(x, hermitianpart([2.75 0.5; 0.5 2.5]))
    reinit!(cache(), [0.75, 0.25]; p = ps)
    solve!(cache())
    return cache
end
end
