using LinearAlgebra, LinearSolve, NonlinearSolveBase, NonlinearSolveFirstOrder, SciMLBase,
    SparseArrays, Test

@testset "Singular Jacobian surfaces ReturnCode.Singular" begin
    f_sing(u, p) = [u[1] - 1.0, u[1] - 2.0]
    prob = NonlinearProblem(f_sing, [0.5, 0.5])

    sol_lu = solve(prob, NewtonRaphson(; linsolve = LUFactorization()))
    @test sol_lu.retcode === ReturnCode.Singular

    sol_sparse = solve(
        NonlinearProblem(
            NonlinearFunction(
                f_sing; jac_prototype = sparse([1, 2], [1, 1], [1.0, 1.0], 2, 2)
            ),
            [0.5, 0.5]
        ),
        NewtonRaphson(; linsolve = KLUFactorization())
    )
    @test sol_sparse.retcode === ReturnCode.Singular

    prob_bounded = NonlinearProblem(
        f_sing, [0.5, 0.5]; lb = [-1.0, -1.0], ub = [3.0, 3.0]
    )
    sol_dogbox = solve(prob_bounded, Dogbox(; linsolve = LUFactorization()))
    @test sol_dogbox.retcode === ReturnCode.Singular

    # Inference stays intact on the failure path
    sol_inferred = @inferred solve(prob, NewtonRaphson(; linsolve = LUFactorization()))
    @test sol_inferred.retcode === ReturnCode.Singular
end

struct MockFailingLinearSolver <: LinearSolve.SciMLLinearSolveAlgorithm end
LinearSolve.needs_concrete_A(::MockFailingLinearSolver) = true
function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::MockFailingLinearSolver; kwargs...)
    return SciMLBase.build_linear_solution(
        alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
    )
end

@testset "Non-singular linear solve failure preserves InternalLinearSolveFailed" begin
    prob = NonlinearProblem((u, p) -> [u[1] - 1.0, u[2] - 2.0], [0.5, 0.5])
    sol = solve(prob, NewtonRaphson(; linsolve = MockFailingLinearSolver()))
    @test sol.retcode === ReturnCode.InternalLinearSolveFailed
end
