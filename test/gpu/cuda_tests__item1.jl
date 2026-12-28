using NonlinearSolve

using CUDA, NonlinearSolve, LinearSolve, StableRNGs, ADTypes
using LinearAlgebra: norm

if CUDA.functional()
    CUDA.allowscalar(false)

    A = cu(rand(StableRNG(0), 4, 4))
    u0 = cu(rand(StableRNG(0), 4))
    b = cu(rand(StableRNG(0), 4))

    linear_f(du, u, p) = (du .= A * u .+ b)

    prob = NonlinearProblem(linear_f, u0)
    iip_prob = prob

    # ForwardDiff uses scalar indexing which doesn't work on GPU
    # Use AutoFiniteDiff for GPU-compatible Jacobian computation
    fd_autodiff = AutoFiniteDiff()

    SOLVERS = (
        NewtonRaphson(; autodiff = fd_autodiff),
        LevenbergMarquardt(; linsolve = QRFactorization(), autodiff = fd_autodiff),
        LevenbergMarquardt(; linsolve = KrylovJL_GMRES(), autodiff = fd_autodiff),
        PseudoTransient(; autodiff = fd_autodiff),
        Klement(),
        Broyden(; linesearch = LiFukushimaLineSearch()),
        LimitedMemoryBroyden(; threshold = 2, linesearch = LiFukushimaLineSearch()),
        DFSane(),
        TrustRegion(; linsolve = QRFactorization(), autodiff = fd_autodiff),
        TrustRegion(; linsolve = KrylovJL_GMRES(), concrete_jac = true, autodiff = fd_autodiff),  # Needed if Zygote not loaded
    )

    @testset "[IIP] GPU Solvers" begin
        @testset "$(nameof(typeof(alg)))" for alg in SOLVERS
            @test_nowarn sol = solve(prob, alg; abstol = 1.0f-5, reltol = 1.0f-5)
        end
    end

    linear_f(u, p) = A * u .+ b

    prob = NonlinearProblem{false}(linear_f, u0)
    oop_prob = prob

    @testset "[OOP] GPU Solvers" begin
        @testset "$(nameof(typeof(alg)))" for alg in SOLVERS
            @test_nowarn sol = solve(prob, alg; abstol = 1.0f-5, reltol = 1.0f-5)
        end
    end

    @testset "Broyden inverse initialization" begin
        for prob in (iip_prob, oop_prob)
            sol = solve(
                prob, Broyden(; linesearch = LiFukushimaLineSearch());
                abstol = 1.0f-5, reltol = 1.0f-5
            )
            @test norm(A * sol.u + b) < 1.0f-4
        end
    end

    @testset "LimitedMemoryBroyden SVD at capacity" begin
        p = [2.0, 3.0, 4.0, 5.0]
        prob = NonlinearProblem((u, p) -> u .^ 2 .- p, CUDA.ones(Float64, 4), CuArray(p))
        alg = LimitedMemoryBroyden(;
            threshold = 2, reduction_method = Val(:svd), to_retain = 1, alpha = 3.0
        )
        cache = init(prob, alg; abstol = 1.0e-10)
        for rank in (1, 2, 2)
            SciMLBase.step!(cache)
            @test cache.J.idx == rank
        end
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test Array(sol.u) ≈ sqrt.(p)
    end
end
