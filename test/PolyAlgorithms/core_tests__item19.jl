using NonlinearSolve

f(u, p) = [u[1]^2 - 2u[1] + 1, sum(u)]
prob = NonlinearProblem(f, [1.0, 1.0])
sol = solve(prob)
@test SciMLBase.successful_retcode(sol)

@testset "Polyalgorithm falls back when Klement hits singular reset (#1528)" begin
    f_tanh(u, p) = [tanh(u[1]) - 0.5 * tanh(u[2]) - 0.2, 2.4 * tanh(u[1] - u[2]) - 0.3]
    u0 = [4.9, 1.6]
    sol_tanh = solve(NonlinearProblem(f_tanh, u0), FastShortcutNonlinearPolyalg())
    @test SciMLBase.successful_retcode(sol_tanh)
    @test maximum(abs, sol_tanh.resid) < 1.0e-8

    f26(u, p) = reduce(vcat, [f_tanh(u[(2i - 1):(2i)], p) for i in 1:13])
    sol26 = solve(NonlinearProblem(f26, repeat(u0, 13)))
    @test SciMLBase.successful_retcode(sol26)
    @test maximum(abs, sol26.resid) < 1.0e-8

    sol_atan = solve(
        NonlinearProblem((u, p) -> atan.(u) .+ 2, [1.0e155]),
        FastShortcutNonlinearPolyalg()
    )
    @test !SciMLBase.successful_retcode(sol_atan)
end
