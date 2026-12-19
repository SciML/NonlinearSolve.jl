using SimpleNonlinearSolve, SciMLBase, StaticArrays, Test

f(u, p) = u .- p
f!(du, u, p) = (du .= u .- p)
jac(u, p) = [1.0 + 0im 0; 0 1]

p = ComplexF64[1 + 2im, 2 - im]

@testset "SimpleTrustRegion complex problems" begin
    @testset "complex u0 is rejected: $(name)" for (name, prob) in (
            "scalar" => NonlinearProblem{false}(f, 0.0im, 1.0 + 2.0im),
            "ComplexF32 scalar" => NonlinearProblem{false}(f, 0.0f0im, 1.0f0 + 2.0f0im),
            "Vector" => NonlinearProblem{false}(f, zeros(ComplexF64, 2), p),
            "in-place Vector" => NonlinearProblem{true}(f!, zeros(ComplexF64, 2), p),
            "SVector" => NonlinearProblem{false}(
                f, zero(SVector{2, ComplexF64}), SVector{2}(p)
            ),
            "analytic jac" => NonlinearProblem(
                NonlinearFunction{false}(f; jac), zeros(ComplexF64, 2), p
            ),
            "least squares" => NonlinearLeastSquaresProblem(
                NonlinearFunction{false}(f; jac), zeros(ComplexF64, 2), p
            ),
        )
        for alg in (
                SimpleTrustRegion(),
                SimpleTrustRegion(; initial_trust_radius = 2.0, max_trust_radius = 4.0),
                SimpleTrustRegion(; nlsolve_update_rule = Val(true)),
            )
            err = try
                solve(prob, alg)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test err isa ArgumentError && occursin("real and imaginary parts", err.msg)
        end
    end

    @testset "complex warm starts with explicit max_trust_radius" begin
        alg = SimpleTrustRegion(; initial_trust_radius = 2.0, max_trust_radius = 4.0)
        for u0 in (copy(p), p .+ 1.0e-8im)
            prob = NonlinearProblem{false}(f, u0, p)
            sol = solve(prob, alg; abstol = 1.0e-6)
            @test SciMLBase.successful_retcode(sol)
            @test sol.u == u0
            @test sol.resid ≈ u0 .- p
        end

        prob = NonlinearProblem{false}(f, copy(p), p)
        for alg in (
                SimpleTrustRegion(),
                SimpleTrustRegion(; nlsolve_update_rule = Val(true)),
            )
            err = try
                solve(prob, alg)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test err isa ArgumentError && occursin("real and imaginary parts", err.msg)
        end
    end

    @testset "zero iteration budget with explicit max_trust_radius" begin
        alg = SimpleTrustRegion(; initial_trust_radius = 2.0, max_trust_radius = 4.0)
        u0 = zeros(ComplexF64, 2)
        prob = NonlinearProblem{false}(f, u0, p)
        sol = solve(prob, alg; maxiters = 0)
        @test sol.retcode == SciMLBase.ReturnCode.MaxIters
        @test sol.u == u0
        @test sol.resid ≈ u0 .- p
    end

    @testset "stacked real and imaginary formulation" begin
        p_stacked = [real(p); imag(p)]
        prob = NonlinearProblem{false}(f, zeros(4), p_stacked)
        sol = solve(prob, SimpleTrustRegion())
        @test SciMLBase.successful_retcode(sol)
        @test complex.(sol.u[1:2], sol.u[3:4]) ≈ p
    end
end

@testset "Complex SVector default tolerance" begin
    for T in (ComplexF32, ComplexF64)
        p = SVector{2, T}(1 + 2im, 2 - im)
        prob = NonlinearProblem{false}((u, p) -> u .- p, zero(p), p)
        sol = solve(prob, SimpleLimitedMemoryBroyden(; alpha = 1))
        @test SciMLBase.successful_retcode(sol.retcode)
        @test sol.u isa SVector{2, T}
        @test sol.u ≈ p
    end
end
