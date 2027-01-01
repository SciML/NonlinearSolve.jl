using SimpleNonlinearSolve
include("setup_rootfindtestsnippet.jl")

shifted_f(u, p) = u .- p

@testset "$(nameof(typeof(alg))) u0: $(typeof(p))" for alg in (
            SimpleBroyden(), SimpleLimitedMemoryBroyden(),
        ),
        p in (
            ComplexF64[1 + 2im, 2 - im], ComplexF32[1 + 2im, 2 - im],
            1.0 + 2.0im, SA[1.0 + 2.0im, 2.0 - 1.0im],
        )

    sol = solve(NonlinearProblem{false}(shifted_f, zero(p), p), alg)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u isa typeof(p)
    @test sol.u ≈ p
end
