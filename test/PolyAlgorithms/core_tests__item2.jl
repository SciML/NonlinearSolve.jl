using NonlinearSolve

f(u, p) = u .* u .- 2
u0 = [1.0, 1.0]

prob = NonlinearProblem(f, u0)

polyalgs = (
    RobustMultiNewton(), FastShortcutNonlinearPolyalg(), nothing, missing,
    NonlinearSolvePolyAlgorithm((Broyden(), LimitedMemoryBroyden())),
)

@testset "Direct Solve" begin
    @testset for alg in polyalgs
        alg = alg === missing ? () : (alg,)
        sol = solve(prob, alg...; abstol = 1.0e-9)
        @test SciMLBase.successful_retcode(sol)
        err = maximum(abs, f(sol.u, 2.0))
        @test err < 1.0e-9
    end
end

@testset "Default primary and fallback stages" begin
    for n in (2, 26)
        sol = @inferred solve(NonlinearProblem(f, ones(n)))
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ fill(sqrt(2.0), n)
    end

    residual(u, p) = atan.(u)
    alg = FastShortcutNonlinearPolyalg(Float64; u0_len = 2)
    alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = true)
    for maxiters in (30, 0)
        prob = NonlinearProblem(residual, fill(2.0, 2))
        ref = solve(prob, alg; maxiters)
        sol = @inferred solve(prob; maxiters, alias)

        @test SciMLBase.successful_retcode(sol) == (maxiters == 30)
        @test sol.retcode == ref.retcode
        @test sol.u === prob.u0
        @test sol.u ≈ ref.u
        @test sol.resid ≈ ref.resid
    end
end

@testset "Aliased all-stage failure selects the minimum residual" begin
    no_root(u, p) = u .* u .+ 1
    u0 = fill(2.0, 2)
    alg = FastShortcutNonlinearPolyalg(Float64; u0_len = length(u0))
    alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = true)
    maxiters = 2
    stage_residuals = map(alg.algs[alg.start_index:end]) do stage
        stage_prob = NonlinearProblem(no_root, copy(u0))
        stage_sol = solve(stage_prob, stage; maxiters, alias)
        @test !SciMLBase.successful_retcode(stage_sol)
        return maximum(abs, no_root(stage_sol.u, nothing))
    end

    prob = NonlinearProblem(no_root, u0)
    sol = @inferred solve(prob; maxiters, alias)
    @test !SciMLBase.successful_retcode(sol)
    @test sol.u === prob.u0
    @test maximum(abs, no_root(sol.u, nothing)) ≈ minimum(stage_residuals)
    @test sol.resid ≈ no_root(sol.u, nothing)
end

world_age_resid(u, p) = atan.(u)

@testset "Default fallback preserves caller world age" begin
    ready, resume = Channel{Nothing}(1), Channel{Nothing}(1)
    worker = @async begin
        prob = NonlinearProblem{false}(
            NonlinearFunction{false, SciMLBase.FullSpecialize}(world_age_resid),
            fill(2.0, 2)
        )
        put!(ready, nothing)
        take!(resume)

        sol = solve(prob; maxiters = 30, abstol = 1.0e-8)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ zeros(2) atol = 1.0e-6
        @test sol.resid ≈ world_age_resid(sol.u, nothing)
    end
    bind(ready, worker)
    take!(ready)
    @eval world_age_resid(u, p) = u .- 5
    put!(resume, nothing)
    fetch(worker)
end

@testset "Caching Interface" begin
    @testset for alg in polyalgs
        alg = alg === missing ? () : (alg,)
        cache = init(prob, alg...; abstol = 1.0e-9)
        solver = solve!(cache)
        @test SciMLBase.successful_retcode(solver)
        SciMLBase.reinit!(cache, u0)
    end
end

@testset "Step Interface" begin
    @testset for alg in polyalgs
        alg = alg === missing ? () : (alg,)
        cache = init(prob, alg...; abstol = 1.0e-9)
        for i in 1:10000
            step!(cache)
            cache.force_stop && break
        end
        @test SciMLBase.successful_retcode(cache.retcode)
    end
end

@testset "Jacobian reuse forwarding" begin
    policy = JacobianReuse(max_age = 3)
    alg = FastShortcutNonlinearPolyalg(jacobian_reuse = policy)
    first_order_algs = filter(subalg -> hasproperty(subalg, :jacobian_reuse), alg.algs)

    @test length(first_order_algs) == 4
    @test all(subalg -> subalg.jacobian_reuse === policy, first_order_algs)

    sol = solve(
        prob,
        FastShortcutNonlinearPolyalg(
            must_use_jacobian = Val(true), jacobian_reuse = policy
        );
        abstol = 1.0e-9
    )
    @test SciMLBase.successful_retcode(sol)
    @test maximum(abs, f(sol.u, 2.0)) < 1.0e-9
end
