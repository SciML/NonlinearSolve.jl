using LinearSolve, NonlinearSolveFirstOrder, SciMLBase, SparseArrays, Test

# Matched by name: not every supported SciMLBase version has `ReturnCode.Singular`
expected_retcode(code) =
    Symbol(code) === :Singular ? code : ReturnCode.InternalLinearSolveFailed

f_sing(u, p) = [u[1] - 1.0, u[1] - 2.0]
prob = NonlinearProblem(f_sing, [0.5, 0.5])
prob_bounded = NonlinearProblem(f_sing, [0.5, 0.5]; lb = [-1.0, -1.0], ub = [3.0, 3.0])

@testset "Singular Jacobian follows the linear solver's retcode" begin
    J = [1.0 0.0; 1.0 0.0]
    expected = expected_retcode(solve(LinearProblem(J, [0.5, 1.5]), LUFactorization()).retcode)

    sol_lu = solve(prob, NewtonRaphson(; linsolve = LUFactorization()))
    @test sol_lu.retcode === expected

    J_sparse = sparse(J)
    expected_sparse = expected_retcode(
        solve(LinearProblem(J_sparse, [0.5, 1.5]), KLUFactorization()).retcode
    )
    sol_sparse = solve(
        NonlinearProblem(NonlinearFunction(f_sing; jac_prototype = J_sparse), [0.5, 0.5]),
        NewtonRaphson(; linsolve = KLUFactorization())
    )
    @test sol_sparse.retcode === expected_sparse

    sol_dogbox = solve(prob_bounded, Dogbox(; linsolve = LUFactorization()))
    @test sol_dogbox.retcode === expected

    # Inference stays intact on the failure path
    sol_inferred = @inferred solve(prob, NewtonRaphson(; linsolve = LUFactorization()))
    @test sol_inferred.retcode === expected
end

struct FailingLinearSolver <: LinearSolve.SciMLLinearSolveAlgorithm
    retcode::ReturnCode.T
end
LinearSolve.needs_concrete_A(::FailingLinearSolver) = true
function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::FailingLinearSolver; kwargs...)
    return SciMLBase.build_linear_solution(alg, cache.u, nothing, nothing; alg.retcode)
end

const LINEAR_FAILURES = filter(
    code -> Symbol(code) in (:Failure, :Infeasible, :APosterioriSafetyFailure, :Singular),
    collect(instances(ReturnCode.T))
)

@testset "Linear solve failure: $(code)" for code in LINEAR_FAILURES
    linsolve = FailingLinearSolver(code)
    @test solve(prob, NewtonRaphson(; linsolve)).retcode === expected_retcode(code)
    @test solve(prob_bounded, Dogbox(; linsolve)).retcode === expected_retcode(code)
end

@testset "Newton can use a partial SimpleGMRES direction" begin
    f(u, p) = [u[1] - 1, u[1] * u[2] - 1]
    jac(u, p) = [1.0 0.0; u[2] u[1]]
    problem = NonlinearProblem(NonlinearFunction(f; jac), [0.0, 0.0])
    for concrete_jac in (true, false)
        alg = NewtonRaphson(; linsolve = SimpleGMRES(), concrete_jac)
        sol = solve(problem, alg; abstol = 1.0e-10, reltol = 1.0e-10, maxiters = 20)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [1.0, 1.0]
        @test maximum(abs, sol.resid) < 1.0e-10
    end
end
