using NonlinearSolve
using Test

@testset "cache solve escalates after StalledSuccess" begin
    x = 1.0:10.0
    expected = [3.0, 2.0, 0.7]
    y = @. expected[1] + expected[2] * x^expected[3]
    residual(u, p) = @. y - (u[1] + u[2] * x^u[3])
    prob = NonlinearLeastSquaresProblem(
        residual, [0.5, 0.5, 0.5];
        lb = zeros(3), ub = [10.0, 10.0, 1.0]
    )

    direct_sol = solve(prob)
    cached_sol = solve!(init(prob))

    @test direct_sol.u ≈ expected atol = 1.0e-7
    @test cached_sol.u ≈ direct_sol.u atol = 1.0e-7
    @test cached_sol.resid ≈ direct_sol.resid atol = 1.0e-7
    @test cached_sol.retcode == direct_sol.retcode
end

@testset "rounding does not hide a stage that succeeded" begin
    # Misra1a with its first starting point. Data and certified values:
    # https://www.itl.nist.gov/div898/strd/nls/data/misra1a.shtml
    # Gauss-Newton hovers at the minimum until `maxiters`, with a residual that is lower
    # than that of the converged Levenberg-Marquardt stage by rounding only.
    x = [
        77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1,
        689.1, 760.0,
    ]
    y = [
        10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.4,
        75.47, 81.78,
    ]
    residual(u, p) = @. y - u[1] * (1 - exp(-u[2] * x))
    prob = NonlinearLeastSquaresProblem(residual, [500.0, 0.0001])

    for sol in (solve(prob), solve!(init(prob)))
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [238.94212918, 0.00055015643181] rtol = 1.0e-8
        @test sum(abs2, sol.resid) ≈ 0.12455138894 rtol = 1.0e-9
    end
end
