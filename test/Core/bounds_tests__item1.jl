using NonlinearSolve

using SciMLBase, NonlinearSolveBase

# Test out-of-place version
f(u, p) = u .- p
u0 = [5.0, 5.0]
p = [1.0, 2.0]
nf = NonlinearFunction(f; resid_prototype = zeros(2))
alg = LevenbergMarquardt()

@test !SciMLBase.allowsbounds(alg)

@testset "solution within bounds ($T)" for T in (Float64, Float32)
    nf_T = NonlinearFunction(f; resid_prototype = zeros(T, 2))
    prob = NonlinearLeastSquaresProblem(
        nf_T, T.(u0), T.(p); lb = T[0.0, 0.0], ub = T[10.0, 10.0]
    )
    sol = solve(prob, alg)

    @test SciMLBase.successful_retcode(sol)
    @test eltype(sol.u) == T
    @test sol.u ≈ [1.0, 2.0] atol = (T == Float64 ? 1.0e-6 : 1.0e-4)
    @test all(sol.u .>= 0.0)
    @test all(sol.u .<= 10.0)
end

@testset "solution clamped to bounds" begin
    prob = NonlinearLeastSquaresProblem(nf, u0, p; lb = [3.0, 3.0], ub = [10.0, 10.0])
    sol = solve(prob, alg)
    @test all(sol.u .>= 3.0)
    @test all(sol.u .<= 10.0)

    # Test init + solve! path
    cache = init(prob, alg)
    sol = solve!(cache)
    @test all(sol.u .>= 3.0)
    @test all(sol.u .<= 10.0)

    cache = init(prob, alg)
    sol = NonlinearSolveBase._solve_without_solution!(cache)
    @test !(sol isa NonlinearSolveBase.AbstractNonlinearSolveCache)
    @test all(sol.u .>= 3.0)
    @test all(sol.u .<= 10.0)
end

@testset "reinit! takes u0 in bounded coordinates" begin
    rosenbrock(u, p) = [10 * (u[2] - u[1]^2), 1 - u[1]]
    prob = NonlinearLeastSquaresProblem(
        NonlinearFunction(rosenbrock; resid_prototype = zeros(2)), [0.0, 0.0];
        lb = [-2.0, -2.0], ub = [2.0, 2.0]
    )
    new_u0 = [-1.2, 1.0]
    for alg in (LevenbergMarquardt(), FastShortcutNLLSPolyalg())
        # Stop early so the result still depends on where the solve started
        fresh = solve(remake(prob; u0 = new_u0), alg; maxiters = 3)

        cache = init(prob, alg; maxiters = 3)
        reinit!(cache, new_u0)
        @test solve!(cache).u ≈ fresh.u

        cache = init(prob, alg; maxiters = 3)
        reinit!(cache; u0 = new_u0)
        @test solve!(cache).u ≈ fresh.u
    end
end

# Test in-place version — use FullSpecialize for bounds compatibility
f!(resid, u, p) = resid .= u .- p
u0 = [5.0, 5.0]
p = [1.0, 2.0]
nf = NonlinearFunction{true, SciMLBase.FullSpecialize}(f!)
lb = [0.0, 0.0]
ub = [10.0, 10.0]

prob = NonlinearLeastSquaresProblem(nf, u0, p; lb, ub)
sol = solve(prob, alg)
@test SciMLBase.successful_retcode(sol)
@test sol.u ≈ [1.0, 2.0] atol = 1.0e-6

# FullSpecialize preserves function identity
@test sol.prob.f.f === f!

# Default (AutoSpecialize) also works with bounds — bounds transform
# unwraps AutoSpecializeCallable before wrapping in BoundedWrapper
prob_as = NonlinearLeastSquaresProblem(NonlinearFunction(f!), u0, p; lb, ub)
sol_as = solve(prob_as, alg)
@test SciMLBase.successful_retcode(sol_as)
@test sol_as.u ≈ [1.0, 2.0] atol = 1.0e-6
@test sol.prob.lb == lb
@test sol.prob.ub == ub
@test sol.prob.u0 == prob.u0
