using JLArrays, NonlinearSolveFirstOrder, LinearSolve
using ADTypes: AutoFiniteDiff, AutoForwardDiff, AutoPolyesterForwardDiff
using ForwardDiff: value
using GPUArraysCore: allowscalar
using LinearAlgebra: I

allowscalar(false)

quadratic(u, p) = u .^ 2 .- p
quadratic!(du, u, p) = (du .= u .^ 2 .- p; nothing)
u0 = JLArray([1.0, 2.0])
@test_throws ErrorException u0[1]

function test_quadratic(f, u0, alg)
    cache = init(NonlinearProblem(f, u0, 4.0), alg)
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u isa JLArray
    @test Array(sol.u) ≈ [2.0, 2.0]
    @test !(sol.alg.jvp_autodiff isa AutoFiniteDiff)

    reinit!(cache, u0; p = 9.0)
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    return @test Array(sol.u) ≈ [3.0, 3.0]
end

@testset "$(nameof(f)), $(name)" for f in (quadratic, quadratic!), (name, alg) in (
            "NewtonRaphson" => NewtonRaphson(),
            "NewtonRaphson, ForwardDiff" => NewtonRaphson(autodiff = AutoForwardDiff()),
            "NewtonRaphson, GMRES" => NewtonRaphson(linsolve = KrylovJL_GMRES()),
            "TrustRegion" => TrustRegion(),
            "TrustRegion, GMRES" => TrustRegion(
                linsolve = KrylovJL_GMRES(), vjp_autodiff = AutoFiniteDiff()
            ),
            "TrustRegion, Yuan" => TrustRegion(
                radius_update_scheme = RadiusUpdateSchemes.Yuan,
                vjp_autodiff = AutoFiniteDiff()
            ),
            "TrustRegion, Bastin" => TrustRegion(
                radius_update_scheme = RadiusUpdateSchemes.Bastin,
                vjp_autodiff = AutoFiniteDiff()
            ),
        )
    test_quadratic(f, u0, alg)
end

@testset "Strided JLArray view" begin
    u = view(JLArray([1.0, 7.0, 2.0]), 1:2:3)
    sol = solve(NonlinearProblem(quadratic, u, 4.0), NewtonRaphson())
    @test sol.retcode == ReturnCode.Success
    @test Array(sol.u) ≈ [2.0, 2.0]
end

coupled(u, p) = u .^ 2 .+ p[1] * sum(u) / length(u) .- p[2]

function warmed_jacobian_bytes(cache)
    cache.jac_cache(cache.u)
    return @allocated cache.jac_cache(cache.u)
end

@testset "Coupled JLArray Newton Jacobian" begin
    n = 512
    u = JLArray(ones(n))
    cache = init(NonlinearProblem(coupled, u, (1.0, 6.0)), NewtonRaphson())
    @test cache.jac_cache.autodiff isa AutoForwardDiff
    @test Array(cache.jac_cache(cache.u)) ≈ fill(1 / n, n, n) + 2I
    @test allowscalar(() -> warmed_jacobian_bytes(cache)) < 96 * 2^20
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test Array(sol.u) ≈ fill(2.0, n)

    reinit!(cache, u; p = (2.0, 15.0))
    @test Array(cache.jac_cache(cache.u)) ≈ fill(2 / n, n, n) + 2I
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test Array(sol.u) ≈ fill(3.0, n)
end

steep(u, p) = atan.(p .* (u .- 1))
@testset "Steep residual, autodiff = $(ad), scalar indexing = $(scalar)" for
    ad in (nothing, AutoForwardDiff()), scalar in (false, true)

    prob = NonlinearProblem(steep, JLArray([1 + 2.0^-42, 1 - 2.0^-42]), 2.0^40)
    alg = NewtonRaphson(autodiff = ad)
    sol = scalar ? allowscalar(() -> solve(prob, alg)) : solve(prob, alg)
    @test sol.retcode == ReturnCode.Success
    @test maximum(abs, sol.resid) < 1.0e-10
end

function guarded(u, p)
    all(x -> 0 <= x <= 1, value.(Array(u))) || error("residual evaluated outside [0, 1]")
    return u .- 0.5
end
@testset "Bounded trust region, autodiff = $(ad)" for ad in (nothing, AutoForwardDiff())
    prob = NonlinearProblem(guarded, JLArray([1.0, 0.9]); lb = zeros(2), ub = ones(2))
    sol = allowscalar(() -> solve(prob, BoundedTrustRegion(; autodiff = ad)))
    @test sol.retcode == ReturnCode.Success
    @test Array(sol.u) ≈ [0.5, 0.5]
end

line_residual(u, p) = p.A * u .- p.b
@testset "Nonzero-residual least squares, $(name)" for (name, alg) in (
        "GaussNewton" => GaussNewton(),
        "LevenbergMarquardt" => LevenbergMarquardt(),
        "TrustRegion" => TrustRegion(),
    )
    A = JLArray([ones(5) 0.0:4.0])
    b = JLArray([1.0, 3.0, 2.0, 5.0, 4.0])
    cache = init(NonlinearLeastSquaresProblem(line_residual, JLArray(zeros(2)), (; A, b)), alg)
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u isa JLArray
    @test Array(sol.u) ≈ [1.4, 0.8]

    reinit!(cache, JLArray(zeros(2)); p = (; A, b = 2 .* b))
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test Array(sol.u) ≈ [2.8, 1.6]
end

using PolyesterForwardDiff: PolyesterForwardDiff

@testset "$(nameof(f)), NewtonRaphson, PolyesterForwardDiff" for f in (quadratic, quadratic!)
    test_quadratic(f, u0, NewtonRaphson(autodiff = AutoPolyesterForwardDiff()))
end
