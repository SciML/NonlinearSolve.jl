using SimpleNonlinearSolve, StaticArrays, AllocCheck, LineSearch
using SciMLBase

quadratic_f(u, p) = u .* u .- p
quadratic_f!(du, u, p) = (du .= u .* u .- p)

@testset "$(nameof(typeof(alg)))" for alg in (
        SimpleNewtonRaphson(),
        SimpleTrustRegion(),
        SimpleTrustRegion(; nlsolve_update_rule = Val(true)),
        SimpleTrustRegion(; curvature_scaling = Val(true)),
        SimpleTrustRegion(; nlsolve_update_rule = Val(true), curvature_scaling = Val(true)),
        SimpleBroyden(),
        SimpleLimitedMemoryBroyden(),
        SimpleKlement(),
        SimpleHalley(),
        SimpleBroyden(; linesearch = LiFukushimaLineSearch(; nan_maxiters = nothing)),
        SimpleLimitedMemoryBroyden(;
            linesearch = LiFukushimaLineSearch(; nan_maxiters = nothing)
        ),
    )
    @check_allocs nlsolve(prob, alg) = SciMLBase.solve(prob, alg; abstol = 1.0e-9)

    nlprob_scalar = NonlinearProblem{false}(quadratic_f, 1.0, 2.0)
    nlprob_sa = NonlinearProblem{false}(quadratic_f, @SVector[1.0, 1.0], 2.0)

    try
        nlsolve(nlprob_scalar, alg)
        @test true
    catch e
        @error e
        @test false
    end

    # ForwardDiff allocates for hessian since we don't propagate the chunksize
    try
        nlsolve(nlprob_sa, alg)
        @test true
    catch e
        @error e
        @test false broken = (alg isa SimpleHalley)
    end
end

@testset "Limited-memory Broyden rollover allocations" begin
    @check_allocs rollout(prob, alg) = SciMLBase.solve(prob, alg; abstol = 1.0e-8)
    u0 = @SVector[1.5931459992967048, 0.5629489409468937, 1.5867473814408304, 0.31593019059258665]
    prob = NonlinearProblem{false}((u, p) -> sin.(u) .- p, u0, 0.2)
    @test SciMLBase.successful_retcode(rollout(prob, SimpleLimitedMemoryBroyden(; threshold = 2)))
end
