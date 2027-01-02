using NonlinearSolveSpectralMethods, SciMLBase, Test

@test_throws ArgumentError DFSane(; acceleration_history = 0)
@test_throws ArgumentError DFSane(; acceleration_history = -1)

@testset "Exponential Function 2 (in-place = $iip)" for iip in (false, true)
    # Birgin et al., section 3. The equations give the zero root by induction.
    n = 10
    calls = Ref(0)
    f! = function (r, x, p)
        calls[] += 1
        r[1] = expm1(x[1])
        for i in 2:length(x)
            r[i] = (i / 10) * (expm1(x[i]) + x[i - 1])
        end
        return r
    end
    f = (x, p) -> f!(similar(x), x, p)
    prob = NonlinearProblem{iip}(iip ? f! : f, fill(1 / n^2, n))
    # Exercise a full history and its rollover. Do not pin LAPACK-dependent counts.
    alg = DFSane(; acceleration_history = n)
    cache = init(prob, alg; abstol = 1.0e-10, reltol = 0.0)
    before = calls[]
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test calls[] - before == sol.stats.nf
    @test maximum(abs, sol.u) < 1.0e-8
    @test maximum(abs, f(sol.u, nothing)) < 1.0e-10
end

@testset "Sequential secants ($T, in-place = $iip)" for T in (Float32, Float64),
        iip in (false, true)
    calls = Ref(0)
    f = function (u, p)
        calls[] += 1
        return [u[1] / 2 - p, u[2] - p]
    end
    f! = (du, u, p) -> (du .= f(u, p))
    prob = NonlinearProblem{iip}(iip ? f! : f, zeros(T, 2), one(T))
    alg = DFSane(; acceleration_history = 2)
    cache = init(prob, alg)
    before = calls[]
    step!(cache)
    # The unit trial is (1, 1). Projecting (-1, -1) onto (1/2, 1) gives -6/5.
    @test cache.u ≈ fill(T(6 / 5), 2)
    @test cache.fu ≈ T[-0.4, 0.2]
    @test cache.stats.nf == calls[] - before
    @test eltype(cache.u) == T

    # Two independent secants recover the exact solution of this affine system.
    step!(cache)
    @test cache.u ≈ T[2, 1]
    @test cache.stats.nf == calls[] - before
    @test iszero(prob.u0)

    reinit!(cache; u0 = zeros(T, 2), p = T(2))
    step!(cache)
    @test cache.u ≈ fill(T(12 / 5), 2)
    @test cache.fu ≈ T[-0.8, 0.4]
end

@testset "Accepted pairs and rank-deficient history" begin
    # First step: t = 1, a = 2. The next trial is 3, so S = [2 1], Y = [2/3 1/12].
    # With a single slot only the second column survives.
    for (p, expected) in ((2, 198 / 65), (1, 6))
        prob = NonlinearProblem((u, p) -> -1 / (1 + u), 0.0)
        cache = init(prob, DFSane(; acceleration_history = p))
        step!(cache)
        @test cache.u ≈ 2
        step!(cache)
        @test cache.u ≈ expected
    end

    # The first trial (1, 1) beats (2, 2). At the next trial (5, 3) the
    # nonzero row of Y is (1/2, 3/2), giving minimum-norm weights (-0.1, -0.3).
    f = (u, p) -> [-1.0, u ≈ [2, 2] ? 1.0 : sum(u) / 4 - 1]
    cache = init(NonlinearProblem(f, zeros(2)), DFSane(; acceleration_history = 2))
    step!(cache)
    @test cache.u == ones(2)
    step!(cache)
    @test cache.u ≈ [2.3, 1.7]
    @test cache.fu ≈ [-1, 0]
end

@testset "Residual norms and stagnation" begin
    for scale in (1.0e-200, 1.0e200)
        prob = NonlinearProblem((u, p) -> u ./ 2 .- p, [0.0], scale)
        alg = GeneralizedDFSane(;
            linesearch = DFSane(; n_exp = 1).linesearch, sigma_min = 1.0e-10,
            sigma_max = 1.0e10, sigma_1 = 1, acceleration_history = 5
        )
        cache = init(prob, alg)
        step!(cache)
        @test cache.u[1] / scale ≈ 2
        @test iszero(cache.fu)
    end

    # The trial (0, 0) gives a residual difference almost orthogonal to (1, 1).
    # Projecting almost back to the current point would stall.
    f = (u, p) -> [2 - u[1], u[2] + 1.0e-10 * (1 - u[2])]
    cache = init(NonlinearProblem(f, ones(2)), DFSane(; acceleration_history = 2))
    step!(cache)
    @test iszero(cache.u)
end

@testset "Correct only the winner" begin
    observations = Tuple{Float64, Float64}[]
    function limit!(u, prev, p, cache)
        if cache !== nothing
            push!(observations, (u[1], NonlinearSolveBase.get_fu(cache)[1]))
            u[1] = min(u[1], prev[1] + p)
        end
        return nothing
    end
    prob = NonlinearProblem((du, u, p) -> (du .= u ./ 2 .- 1), [0.0], 1.5)
    cache = init(prob, DFSane(; acceleration_history = 2); postcondition = limit!)
    step!(cache)
    @test observations == [(2.0, -1.0)]
    @test cache.u == [1.5]
    @test cache.fu == [-0.25]
    reinit!(cache; u0 = [0.0], p = 0.75)
    step!(cache)
    @test cache.u == [0.75]
    @test cache.fu == [-0.625]

    view_prob = NonlinearProblem((u, p) -> view(u ./ 2 .- 1, :), [0.0])
    limit = (u, prev, p, cache) -> min.(u, prev .+ 1.5)
    view_cache = init(view_prob, DFSane(; acceleration_history = 2); postcondition = limit)
    step!(view_cache)
    @test view_cache.u == [1.5]
    @test view_cache.fu == [-0.25]
end

@testset "Rejected candidates and failed search" begin
    # An out-of-place residual may alias its input. Updating du must not corrupt it.
    identity_prob = NonlinearProblem((u, p) -> u, [1.0])
    identity_sol = solve(identity_prob, DFSane(; sigma_1 = 0.5, acceleration_history = 2))
    @test SciMLBase.successful_retcode(identity_sol)
    @test identity_sol.u == identity_sol.resid == [0.0]

    for value in (3.0, 0.75, Inf, NaN)
        calls = Ref(0)
        f = function (u, p)
            calls[] += 1
            return u > 2 ? value : u / 4 - 1
        end
        prob = NonlinearProblem(f, 0.0)
        plain = init(prob, DFSane())
        step!(plain)
        cache = init(prob, DFSane(; acceleration_history = 1))
        before = calls[]
        step!(cache)
        @test cache.u == plain.u == 1
        @test cache.fu == plain.fu == -0.75
        @test cache.stats.nf == calls[] - before == plain.stats.nf + 1
    end
    prob = NonlinearProblem((u, p) -> ones(2), zeros(2))
    sol = solve(prob, DFSane(; acceleration_history = 3); maxiters = 2)
    @test !SciMLBase.successful_retcode(sol)
    @test sol.resid == ones(2)
    alg = DFSane(; acceleration_history = 3, max_inner_iterations = 0)
    failed = solve(prob, alg)
    @test failed.retcode == ReturnCode.InternalLineSearchFailed
    @test failed.u == prob.u0
end
