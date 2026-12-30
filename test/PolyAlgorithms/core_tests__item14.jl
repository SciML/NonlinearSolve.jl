using NonlinearSolve

using StableRNGs

ff(u, p) = u .* u .- p
u0 = rand(StableRNG(0), 2, 2)
p = 2.0
vecprob = NonlinearProblem(ff, vec(u0), p)
prob = NonlinearProblem(ff, u0, p)

for alg in (
        NewtonRaphson(), TrustRegion(), LevenbergMarquardt(),
        PseudoTransient(), RobustMultiNewton(), FastShortcutNonlinearPolyalg(),
        Broyden(), Klement(), LimitedMemoryBroyden(; threshold = 2),
    )
    @test vec(solve(prob, alg).u) == solve(vecprob, alg).u
end

@testset "Default solve uses the Broyden identity seed for vector states" begin
    prob = NonlinearProblem(ff, ones(50), 2.0)
    sol = solve(prob)
    explicit = solve(prob, Broyden())
    @test SciMLBase.successful_retcode(sol)
    @test sol.stats.njacs == 0
    @test sol.stats.nsteps == explicit.stats.nsteps
    @test sol.u ≈ fill(sqrt(2.0), 50)
    @test sol.resid ≈ explicit.resid
end
