using NonlinearSolveFirstOrder, LinearSolve, SciMLOperators, SciMLBase
using NonlinearSolveBase: NonlinearSolveBase
using Enzyme # Activate the preferred reverse-mode backend before checking cache inference.
using LinearAlgebra, SparseArrays, Test
using SciMLOperators: AbstractSciMLOperator, isconvertible

# A `jac_prototype` that is an `AbstractSciMLOperator` is handed to the solver as the
# Jacobian directly: an iterative solver applies it matrix-free via `mul!`, while a
# factorization materializes it via `convert(AbstractMatrix, ·)`. The choice is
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

    cache = @inferred init(prob, TrustRegion())
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ xref

    for ls in (KrylovJL_GMRES(), LUFactorization(), KLUFactorization())
        cache = init(prob, NewtonRaphson(linsolve = ls))
        # The cache holds the operator itself, never a residual-derived JacobianOperator.
        @test cache.jac_cache.J isa AbstractSciMLOperator
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ xref
    end
end

const Adense = Matrix(Wmat)
cubic!(F, z, p) = (mul!(F, Adense, z); @.(F = F + z^3 - bvec); nothing)
cubic_jac(z) = Adense + Diagonal(3 .* z .^ 2)

@testset "factorizations leave the operator storage intact: $(name)" for (name, op, update!) in (
        ("MatrixOperator", MatrixOperator(copy(Adense)), (L, z) -> L.A .= cubic_jac(z)),
        (
            "AddedOperator", MatrixOperator(copy(Adense)) + MatrixOperator(Diagonal(zeros(N))),
            (L, z) -> L.ops[2].A.diag .= 3 .* z .^ 2,
        ),
    )
    f = NonlinearFunction(
        cubic!; jac_prototype = op, jac = (L, z, p) -> (update!(L, z); nothing)
    )
    prob = NonlinearProblem(f, zeros(N))

    for alg in (
            NewtonRaphson(), NewtonRaphson(linsolve = LUFactorization()), TrustRegion(),
            TrustRegion(subproblem = TrustRegionSubproblem.Dogleg),
        )
        cache = init(prob, alg; abstol = 1.0e-10)
        step!(cache)
        @test convert(AbstractMatrix, cache.jac_cache.J) == Adense
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test norm(sol.resid, Inf) < 1.0e-8
    end
end

@testset "matrix-free operators are not materialized" begin
    fop = FunctionOperator(
        (w, v, u, p, t) -> mul!(w, Wmat, v), zeros(N), zeros(N);
        islinear = true
    )
    stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
    lincache = NonlinearSolveBase.construct_linear_solver(
        nothing, nothing, fop, copy(bvec), zeros(N), nothing; stats
    )
    @test NonlinearSolveBase.get_linear_cache(lincache).A isa FunctionOperator

    mop = MatrixOperator(copy(Wmat))
    prob = NonlinearProblem(NonlinearFunction(resid!; jac_prototype = mop), zeros(N))
    cache = init(prob, TrustRegion(linsolve = KrylovJL_GMRES()))
    @test NonlinearSolveBase.get_linear_cache(cache).A isa AbstractSciMLOperator
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ xref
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
