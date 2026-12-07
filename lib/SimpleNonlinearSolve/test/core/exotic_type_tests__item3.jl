using SimpleNonlinearSolve, SciMLBase, StaticArrays

@testset "$T" for T in (ComplexF32, ComplexF64)
    p = SVector{2, T}(1 + 2im, 2 - im)
    prob = NonlinearProblem{false}((u, p) -> u .- p, zero(p), p)
    sol = solve(prob, SimpleLimitedMemoryBroyden(; alpha = 1))
    @test SciMLBase.successful_retcode(sol.retcode)
    @test sol.u isa SVector{2, T}
    @test sol.u ≈ p
end
