using BracketingNonlinearSolve, Mooncake

# ODE event times are found with `ModAB`. The bracket depends on `p` and is given in both orders.
@testset "Mooncake through ModAB, bracket $(order)" for order in (identity, reverse)
    root(p) = solve(
        IntervalNonlinearProblem{false}((u, p) -> u^2 - p[1], order((p[2], 5.0)), p),
        ModAB(); abstol = 1.0e-12
    ).u
    p = [2.0, 1.0]
    cache = Mooncake.prepare_gradient_cache(root, p)
    u, (_, g) = Mooncake.value_and_gradient!!(cache, root, p)
    @test u ≈ sqrt(2)
    @test g ≈ [1 / (2 * sqrt(2)), 0] atol = 1.0e-8
end
