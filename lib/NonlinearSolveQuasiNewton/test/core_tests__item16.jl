using CommonSolve, LinearAlgebra, LineSearch, NonlinearSolveQuasiNewton, SciMLBase

# On a linear residual one secant fixes the slope along the step, whatever share of the
# quasi-Newton step the line search takes.
A = [4.0 1.0; 0.0 3.0]
prob = NonlinearProblem((u, p) -> A * u .- [8.0, 5.0], zeros(2))

@testset "$(rule) share $(share)" for rule in (Val(:good_broyden), Val(:bad_broyden)),
        share in (1.0, 0.3)

    alg = Broyden(; alpha = 2.0, update_rule = rule, linesearch = NoLineSearch(; alpha = share))
    cache = init(prob, alg; abstol = 1.0e-12)
    u_prev, fu_prev = copy(cache.u), copy(cache.fu)
    step!(cache)
    @test cache.J * (cache.fu - fu_prev) ≈ cache.u - u_prev
end

@testset "Klement share $(share)" for share in (1.0, 0.3)
    diagonal = NonlinearProblem((u, p) -> [4.0, 3.0] .* u .- [8.0, 5.0], zeros(2))
    alg = Klement(; alpha = 2.0, linesearch = NoLineSearch(; alpha = share))
    sol = solve(diagonal, alg; abstol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [2.0, 5 / 3]
end
