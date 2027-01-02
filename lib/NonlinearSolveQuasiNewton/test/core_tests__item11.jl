using NonlinearSolveQuasiNewton, SciMLBase, Test

# Started at the root of a nearby parameter value the residual is tiny, so the seeded
# `alpha * I` inverse Jacobian sets the whole first step. Seeded with the wrong sign that
# step walks away from the root the solve started at.
quadratic_f!(du, u, p) = (du .= u .^ 2 .- p; nothing)

p_range = range(0.01, 2, length = 200)
failures = map(2:length(p_range)) do i
    prob = NonlinearProblem{true}(quadratic_f!, [sqrt(p_range[i - 1])], p_range[i])
    sol = solve(prob, LimitedMemoryBroyden(); maxiters = 100, abstol = 1.0e-10)
    converged = SciMLBase.successful_retcode(sol) &&
        isapprox(sol.u[1], sqrt(p_range[i]); rtol = 1.0e-6)
    return converged ? nothing : (; i, p = p_range[i], u = sol.u[1], sol.retcode)
end
@test isempty(filter(!isnothing, failures))

@testset "LimitedMemoryBroyden rank reduction" begin
    @test LimitedMemoryBroyden() === LimitedMemoryBroyden(; reduction_method = Val(:simple))
    @testset "Scalar fallback with threshold = $m" for m in (1, 0, Val(Int32(2)))
        prob = NonlinearProblem((u, p) -> u^2 - p, 1.5, 2.0)
        sol = solve(prob, LimitedMemoryBroyden(; threshold = m))
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ sqrt(2.0)
    end
    for method in (:restart, :svd)
        @test_throws ArgumentError LimitedMemoryBroyden(;
            threshold = 0, reduction_method = Val(method)
        )
    end
    @test_throws ArgumentError LimitedMemoryBroyden(; reduction_method = Val(:unknown))
    @test_throws ArgumentError LimitedMemoryBroyden(; to_retain = 1)
    for r in (-1, 3)
        @test_throws ArgumentError LimitedMemoryBroyden(;
            threshold = 3, reduction_method = Val(:svd), to_retain = r
        )
    end

    @testset "$T, $method" for T in (Float32, Float64), method in (:restart, :svd)
        alg = LimitedMemoryBroyden(;
            threshold = Val(3), reduction_method = Val(method), max_resets = 1, alpha = T(3)
        )
        p = T[2, 3, 4, 5]
        prob = NonlinearProblem(quadratic_f!, ones(T, 4), p)
        cache = init(prob, alg; abstol = eps(T)^(T(2) / 3))
        for i in 1:4
            SciMLBase.step!(cache)
            @test cache.J.idx == (i < 4 ? i : (method === :restart ? 1 : 2))
        end
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test cache.nresets == 0
        @test eltype(cache.J.U) == eltype(cache.J.Vᵀ) == eltype(sol.u) == T
        @test sol.u ≈ sqrt.(p)
    end
end
