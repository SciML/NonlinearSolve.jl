using NonlinearSolve

using SciMLBase

H(u, p, λ) = u^2 - 1 - λ
prob = HomotopyProblem(H, 1.0; λspan = (0.0, 1.0))

for alg in (
        nothing, HomotopySweep(), ArcLengthContinuation(),
        ArcLengthContinuation(; predictor = :tangent),
    )
    sol = alg === nothing ? solve(prob) : solve(prob, alg)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u isa Number
    @test sol.u ≈ sqrt(2) atol = 1.0e-6
end

fjac = NonlinearFunction{false}(H; jac = (u, p, λ) -> 2u, lambda_extended = true)
sol = solve(HomotopyProblem(fjac, 1.0; λspan = (0.0, 1.0)), ArcLengthContinuation())
@test SciMLBase.successful_retcode(sol)
@test sol.u ≈ sqrt(2) atol = 1.0e-6
