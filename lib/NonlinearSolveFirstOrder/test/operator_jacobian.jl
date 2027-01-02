using NonlinearSolveFirstOrder, NonlinearSolveBase, LinearSolve, SciMLOperators, SciMLBase
using LinearAlgebra, SparseArrays, Test
using SciMLOperators: AbstractSciMLOperator, isconvertible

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

@testset "the linear solver does not write into the operator" begin
    A = [4.0 1.0; 1.0 3.0]
    f!(F, z, p) = (mul!(F, A, z); F .-= p; nothing)
    for ls in (nothing, LUFactorization(), QRFactorization(), KrylovJL_GMRES())
        op = MatrixOperator(copy(A))
        prob = NonlinearProblem(NonlinearFunction(f!; jac_prototype = op), zeros(2), 1.0)
        for _ in 1:2
            sol = solve(prob, NewtonRaphson(linsolve = ls))
            @test sol.stats.nsteps == 1
            @test A * sol.u ≈ ones(2)
            @test op.A == A
        end
    end

    # Switching operators must not copy one into the other.
    gmres = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES)
    b = [1.0, 2.0]
    for ls in (nothing, gmres)
        op1, op2 = MatrixOperator(copy(A)), MatrixOperator(2A)
        cache = NonlinearSolveBase.construct_linear_solver(
            nothing, ls, op1, b, zeros(2), nothing; stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
        for (op, M) in ((op1, A), (op2, 2A), (op1, A))
            @test M * cache(; A = op, b).u ≈ b
        end
        @test op1.A == A
        @test op2.A == 2A
    end
end

@testset "the copy for the linear solver keeps the matrix type" begin
    A = [4.0 1.0 0.0; 1.0 4.0 1.0; 0.0 1.0 4.0]
    f!(F, z, p) = (mul!(F, A, z); F .-= 1; nothing)
    for (J, ls) in (
            (view(copy(A), 1:3, 1:3), nothing),
            (view(copy(A), 1:3, 1:3), GenericLUFactorization()),
            (transpose(sparse(A)), GenericLUFactorization()),
            (adjoint(sparse(A)), GenericLUFactorization()),
        )
        prob = NonlinearProblem(
            NonlinearFunction(f!; jac_prototype = MatrixOperator(J)), zeros(3)
        )
        cache = init(prob, NewtonRaphson(linsolve = ls))
        @test cache.descent_cache.lincache.lincache.A.A isa typeof(J)
        for _ in 1:2
            sol = solve(prob, NewtonRaphson(linsolve = ls))
            @test SciMLBase.successful_retcode(sol)
            @test A * sol.u ≈ ones(3)
            @test J == A
        end
    end
end

# An external algorithm whose alias choice reads the right-hand side.
struct RHSChecked <: LinearSolve.AbstractKrylovSubspaceMethod end
LinearSolve.default_alias_A(::RHSChecked, A, b) = size(A, 1) == size(b, 1)
LinearSolve.init_cacheval(::RHSChecked, args...; kwargs...) = nothing
function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::RHSChecked; kwargs...)
    cache.u .= convert(AbstractMatrix, cache.A) \ cache.b
    return SciMLBase.build_linear_solution(
        alg, cache.u, nothing, cache; retcode = SciMLBase.ReturnCode.Success
    )
end

@testset "the alias choice of an algorithm sees the right-hand side" begin
    A = [4.0 1.0; 1.0 3.0]
    b = [1.0, 2.0]
    f!(F, z, p) = (mul!(F, A, z); F .-= b; nothing)
    op = MatrixOperator(copy(A))
    prob = NonlinearProblem(NonlinearFunction(f!; jac_prototype = op), zeros(2))
    sol = solve(prob, NewtonRaphson(linsolve = RHSChecked()))
    @test SciMLBase.successful_retcode(sol)
    @test A * sol.u ≈ b
    @test op.A == A
end

@testset "a refreshed operator Jacobian is used after reinit!" begin
    A = [4.0 1.0; 1.0 3.0]
    b = [1.0, 2.0]
    f!(F, z, p) = (mul!(F, A, z, p, false); F .-= b; nothing)
    jac!(J, z, p) = (J.A .= p .* A; nothing)
    for ls in (nothing, LUFactorization(), QRFactorization(), KrylovJL_GMRES())
        op = MatrixOperator(copy(A))
        prob = NonlinearProblem(
            NonlinearFunction(f!; jac = jac!, jac_prototype = op), zeros(2), 1.0
        )
        cache = init(prob, NewtonRaphson(linsolve = ls))
        for p in (1.0, 2.0, 0.5)
            SciMLBase.reinit!(cache, zeros(2); p)
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test p * A * sol.u ≈ b
            @test cache.jac_cache.J.A == p * A
            fresh = solve(remake(prob; p), NewtonRaphson(linsolve = ls))
            @test sol.u ≈ fresh.u
        end
    end
end

@testset "operator-free problems are unaffected" begin
    f!(F, z, p) = (@. F = z^2 - 2; nothing)
    sol = solve(NonlinearProblem(NonlinearFunction(f!), ones(3)), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test all(x -> abs(x - sqrt(2)) < 1.0e-8, sol.u)
end
