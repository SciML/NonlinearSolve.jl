using NonlinearSolveFirstOrder

using NonlinearSolveFirstOrder, LinearAlgebra, StaticArrays, LinearSolve

# Overdetermined: 4 residuals, 2 unknowns (issue #560)
function f_static(u, p)
    x, y = u
    return SA[
        sin(x) + y^2 - 1.0,
        x^2 + y - 2.0,
        exp(x) + x * y - 3.0,
        x + y - 1.0,
    ]
end
f_vec(u, p) = collect(f_static(u, p))

prob_static = NonlinearLeastSquaresProblem(NonlinearFunction(f_static), SA[0.0, 0.0])
prob_vec = NonlinearLeastSquaresProblem(NonlinearFunction(f_vec), [0.0, 0.0])

# Cholesky selects the normal equations for Levenberg-Marquardt.
for solver in (
        GaussNewton(), LevenbergMarquardt(), TrustRegion(),
        LevenbergMarquardt(; linsolve = CholeskyFactorization()),
    )
    sol_static = solve(prob_static, solver; maxiters = 10000, abstol = 1.0e-6)
    sol_vec = solve(prob_vec, solver; maxiters = 10000, abstol = 1.0e-6)
    @test SciMLBase.successful_retcode(sol_static)

    # We don't test the residuals themselves because they're quite large for
    # an overdetermined system. Instead we just check the results between
    # Vector/StaticArray match.
    @test norm(collect(sol_static.u) - sol_vec.u) < 1.0e-6
end

prob_square = NonlinearLeastSquaresProblem((u, p) -> u .^ 2 .- 1, @SVector(fill(0.5, 8)))
sol = solve(prob_square, LevenbergMarquardt(; linsolve = CholeskyFactorization()))
@test SciMLBase.successful_retcode(sol)
@test sol.u ≈ ones(8)

@testset "Tiny static Levenberg–Marquardt" begin
    f(u, p) = vcat(u .* u .- p, sum(u .* u .- p))
    function check_static_lm(prob, root)
        lm = LevenbergMarquardt()
        sol = solve(prob, lm)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ root
        reference = solve(prob, LevenbergMarquardt(; linsolve = (\)))
        @test SciMLBase.successful_retcode(reference)
        @test sol.u ≈ reference.u
        @test (@allocated solve(prob, lm)) < (@allocated solve(prob, LevenbergMarquardt(; linsolve = (\))))
    end
    for T in (Float32, Float64)
        root = SVector{3, T}(1, 2, 3)
        prob = NonlinearLeastSquaresProblem(f, root .+ T(0.2), root .* root)
        check_static_lm(prob, root)
    end
end
