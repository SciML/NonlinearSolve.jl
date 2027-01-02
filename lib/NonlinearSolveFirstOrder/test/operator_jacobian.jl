using NonlinearSolveFirstOrder, LinearSolve, SciMLOperators, SciMLBase
using LinearAlgebra, SparseArrays, Test
using SciMLOperators: AbstractSciMLOperator, isconvertible
using StaticArrays: SMatrix, SVector

# A `jac_prototype` that is an `AbstractSciMLOperator` is handed to the solver as the
# Jacobian directly: an iterative solver applies it matrix-free via `mul!`, while a
# factorization materializes it lazily via `convert(AbstractMatrix, ·)`. The choice is
# routed by `needs_concrete_A(linsolve)` (like NLNewton); `isconvertible(op)` guards the
# factorization path.

const N = 40
const Wmat = sparse(Tridiagonal(fill(-1.0, N - 1), fill(4.0, N), fill(-1.0, N - 1)))
const bvec = collect(1.0:N)
resid!(F, z, p) = (mul!(F, Wmat, z); F .-= bvec; return nothing)
const xref = Wmat \ bvec

@testset "convertible operator (MatrixOperator): matrix-free Krylov, materialized direct" begin
    mop = MatrixOperator(copy(Wmat))
    @test isconvertible(mop)
    prob = NonlinearProblem(NonlinearFunction(resid!; jac_prototype = mop), zeros(N))

    for ls in (KrylovJL_GMRES(), LUFactorization(), KLUFactorization())
        cache = init(prob, NewtonRaphson(linsolve = ls))
        # The cache holds the operator itself, never a residual-derived JacobianOperator.
        @test cache.jac_cache.J isa AbstractSciMLOperator
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ xref
    end
end

@testset "non-convertible operator: Krylov ok, factorization guarded" begin
    fop = FunctionOperator(
        (w, v, u, p, t) -> mul!(w, Wmat, v), zeros(N), zeros(N);
        islinear = true
    )
    @test !isconvertible(fop)
    prob = NonlinearProblem(NonlinearFunction(resid!; jac_prototype = fop), zeros(N))

    # A concrete-A solver on a non-convertible operator errors clearly at construction
    # (rather than deep in LinearSolve's `convert`).
    @test_throws ArgumentError init(prob, NewtonRaphson(linsolve = LUFactorization()))
end

@testset "operator-free problems are unaffected" begin
    f!(F, z, p) = (@. F = z^2 - 2; nothing)
    sol = solve(NonlinearProblem(NonlinearFunction(f!), ones(3)), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test all(x -> abs(x - sqrt(2)) < 1.0e-8, sol.u)
end

@testset "damped solvers accept a MatrixOperator" begin
    f!(F, z, p) = (F[1] = z[1]^2 + z[2] - 3; F[2] = z[2]^2 - z[1] - 3; nothing)
    jac!(J::MatrixOperator, z, p) = jac!(J.A, z, p)
    jac!(J, z, p) = (J[1, 1] = 2z[1]; J[1, 2] = 1; J[2, 1] = -1; J[2, 2] = 2z[2]; nothing)
    algs = (
        LevenbergMarquardt(), LevenbergMarquardt(linsolve = QRFactorization()),
        LevenbergMarquardt(linsolve = CholeskyFactorization()),
        LevenbergMarquardt(linsolve = KrylovJL_GMRES()),
        PseudoTransient(alpha_initial = 10.0),
        PseudoTransient(alpha_initial = 10.0, linsolve = QRFactorization()),
        PseudoTransient(alpha_initial = 10.0, linsolve = KrylovJL_GMRES()),
    )
    for alg in algs
        op_prob, mat_prob = map((MatrixOperator(zeros(2, 2)), zeros(2, 2))) do jac_prototype
            NonlinearProblem(NonlinearFunction(f!; jac = jac!, jac_prototype), [2.0, 3.0])
        end
        mat_sol = solve(mat_prob, alg)
        for _ in 1:2
            op_sol = solve(op_prob, alg)
            @test SciMLBase.successful_retcode(op_sol)
            @test op_sol.u ≈ [1.0, 2.0]
            @test op_sol.stats.nsteps == mat_sol.stats.nsteps
        end
    end
end

@testset "PseudoTransient damping that does not fit the matrix of the operator" begin
    f!(F, u, A) = (mul!(F, A, u); F .-= 1; nothing)
    A = Tridiagonal([-1.0, -1.0], [4.0, 4.0, 4.0], [-1.0, -1.0])
    M = [2.0 0 1; 0 2 0; 1 0 2]
    function solve_damped(A, linsolve; kwargs...)
        f = NonlinearFunction(f!; jac_prototype = MatrixOperator(copy(A)), kwargs...)
        alg = PseudoTransient(; alpha_initial = 10.0, linsolve)
        return solve(NonlinearProblem(f, zeros(3), A), alg)
    end

    for (B, linsolve, kwargs) in (
            (Int.(Matrix(A)), KrylovJL_GMRES(), (;)),
            (Int.(sparse(A)), KLUFactorization(), (;)),
            (UnitLowerTriangular(Matrix(A)), KrylovJL_GMRES(), (;)),
            (Symmetric(SMatrix{3, 3}(A)), KrylovJL_GMRES(), (;)),
            (Diagonal(SVector(4.0, 5.0, 6.0)), KrylovJL_GMRES(), (;)),
            (A, KrylovJL_GMRES(), (; mass_matrix = M)),
            (Symmetric(sparse(A)), KLUFactorization(), (; mass_matrix = sparse(M))),
        )
        sol = solve_damped(B, linsolve; kwargs...)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ Matrix(B) \ ones(3)
    end

    for B in ([1.0 0.5; 2.0 1.0; 3.0 -1.0], sparse([1.0 0.5; 2.0 1.0; 3.0 -1.0]))
        f = NonlinearFunction(
            f!; jac_prototype = MatrixOperator(B), resid_prototype = zeros(3)
        )
        prob = NonlinearLeastSquaresProblem(f, zeros(2), B)
        @test_throws DimensionMismatch solve(prob, PseudoTransient(alpha_initial = 10.0))
    end
end
