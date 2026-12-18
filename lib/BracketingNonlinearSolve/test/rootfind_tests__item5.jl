using BracketingNonlinearSolve

# Issue #860
a, b, c = 0.28299683548569865, 0.23110561490429102, -0.04293615418571393
f = (x, _) -> a * x^2 + b * x + c
tspan = (-18.26561304888476, -0.8216404439033063)

prob = IntervalNonlinearProblem{false}(f, tspan)
sol = solve(prob, ModAB(); abstol = 0.0, reltol = 0.0)

@test sol.retcode == ReturnCode.FloatingPointLimit
@test sol.left == -0.9726263117443217
@test sol.right == -0.9726263117443216

@testset "Anderson-Bjork halves the residual without shrinking the bracket" begin
    # Every Anderson-Bjork step lands left of the root and halves the residual. Without a
    # limit on residual-only progress the right end never moves and `-x * x` underflows to
    # an exact zero instead of the bracket closing on the root.
    xs = Float64[]
    f = (x, _) -> (push!(xs, x); x < 0 ? -x * x : 7 * x * x)
    abstol = 1.0e-12
    sol = solve(IntervalNonlinearProblem(f, (-Float64(π), 1.0)), ModAB(); abstol)

    @test SciMLBase.successful_retcode(sol)
    @test sol.left < 0 < sol.right # A real bracket, not an underflowed exact zero
    @test sol.right - sol.left < 2abstol
    @test count(>(0), xs) > 1 # The right end of the bracket moves
    @test length(xs) ≤ 100
end

@testset "Anderson-Bjork keeps a few residual-only steps while the bracket lags" begin
    # A skewed monotone function with its root at 0.3: A&B steps reduce the residual more than
    # fourfold but less than 42 times without shrinking the bracket enough. They should not
    # fall back to bisection straight away.
    g(x, p) = (q = x - oftype(x, 0.3); q < 0 ? oftype(x, 0.001) * q : q * (1 + 10000q^4))
    @testset "$T" for (T, abstol) in ((Float32, 1.0f-6), (Float64, 1.0e-12))
        sol = solve(IntervalNonlinearProblem(g, (zero(T), one(T))), ModAB(); maxiters = 20, abstol)
        @test SciMLBase.successful_retcode(sol)
        @test sol.left ≤ T(0.3) ≤ sol.right
        @test abs(sol.u - T(0.3)) ≤ abstol
    end
end

@testset "Kinked and flat roots converge within a tight budget" begin
    # The root sits on a kink or where the slope vanishes, so no smooth model holds across the
    # bracket and A&B phases fall back to bisection. Each fallback halves the margin of the
    # switching test, which costs some steps on the kinks (bisection alone needs ~40 steps to
    # reach 1e-12) and keeps the flat roots from returning to one-sided A&B phases that move
    # only one end of the bracket (110 evaluations without it). A one-sided phase whose steps
    # halve is kept, as at 0.25 (34 evaluations instead of 45).
    sqrt_kink = (x, _) -> x < 0.3 ? 100 * (x - 0.3) : sqrt(x - 0.3)
    linear_kink = (x, _) -> x < 0.3 ? x - 0.3 : 25 * (x - 0.3)
    flat(r) = (x, _) -> copysign(abs(x - r)^1.4, x - r)
    @testset "$name" for (name, f, r, maxiters) in (
            ("square root", sqrt_kink, 0.3, 60), ("piecewise linear", linear_kink, 0.3, 40),
            ("flat at 0.25", flat(0.25), 0.25, 40), ("flat at 0.3", flat(0.3), 0.3, 60),
        )
        sol = solve(IntervalNonlinearProblem(f, (0.0, 1.0)), ModAB(); abstol = 1.0e-12, maxiters)
        @test SciMLBase.successful_retcode(sol)
        @test sol.left ≤ r ≤ sol.right
        @test abs(sol.u - r) ≤ 1.0e-12
    end
end

@testset "4-point rational step is exact for its model" begin
    using BracketingNonlinearSolve: rational_step, rational_step4
    # f(x) = (x - r) / (p*x^2 + q*x + s) through the bracket (0, 1) and dropped endpoints on
    # both sides. The step lands inside the clamp, so it gives the root exactly.
    r = 0.3
    f = x -> (x - r) / (x^2 + 0.5x + 1)
    x1, x2, xl, xr = 0.0, 1.0, -0.5, 1.75
    @test rational_step4(x1, f(x1), x2, f(x2), xl, f(xl), xr, f(xr)) ≈ r rtol = 1.0e-14
    # The 3-point model is the special case p = 0
    g = x -> (x - r) / (0.5x + 1)
    @test rational_step4(x1, g(x1), x2, g(x2), xl, g(xl), xr, g(xr)) ≈ r rtol = 1.0e-14
    @test rational_step(x1, g(x1), x2, g(x2), xl, g(xl)) ≈ r rtol = 1.0e-14
    # Units: the step depends only on ratios of residuals and of distances
    @test rational_step4(
        1.0e-9x1, 1.0e7f(x1), 1.0e-9x2, 1.0e7f(x2), 1.0e-9xl, 1.0e7f(xl),
        1.0e-9xr, 1.0e7f(xr)
    ) ≈ 1.0e-9r rtol = 1.0e-12
    # A zero y2 falls back to the secant, with no NaN
    @test rational_step4(x1, -1.0, x2, 0.0, xl, -2.0, xr, 1.0) == x2
end
