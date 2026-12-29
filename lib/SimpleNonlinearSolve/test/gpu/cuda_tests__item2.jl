using SimpleNonlinearSolve
using SciMLBase

using StaticArrays, CUDA, SimpleNonlinearSolve, ADTypes, LineSearch
using NonlinearSolveBase: ImmutableNonlinearProblem

include("trust_region_float32.jl")

if CUDA.functional()
    CUDA.allowscalar(false)

    f(u, p) = u .* u .- p

    function kernel_function(prob, alg)
        solve(prob, alg)
        return nothing
    end

    limited_memory_broyden_for_kernel(::Type{<:Number}; linesearch = nothing) =
        SimpleLimitedMemoryBroyden(; linesearch)

    function limited_memory_broyden_for_kernel(::Type{<:StaticArray}; linesearch = nothing)
        # The StaticArray path unrolls one generated block per threshold. Keep the
        # kernel smoke test small enough for 16 GiB CI GPUs; scalar coverage keeps
        # the default threshold.
        return SimpleLimitedMemoryBroyden(; threshold = Val(2), linesearch)
    end

    @testset for u0 in (1.0f0, @SVector[1.0f0, 1.0f0])
        u0_type = typeof(u0)
        prob = convert(ImmutableNonlinearProblem, NonlinearProblem{false}(f, u0, 2.0f0))

        # Note: SimpleHalley is excluded from kernel tests due to dynamic dispatch issues
        # (requires LU factorization, second derivatives, and complex type-dependent operations)
        @testset "$(nameof(typeof(alg)))" for alg in (
                SimpleNewtonRaphson(; autodiff = AutoForwardDiff()),
                SimpleDFSane(),
                SimpleTrustRegion(; autodiff = AutoForwardDiff()),
                SimpleTrustRegion(;
                    nlsolve_update_rule = Val(true), autodiff = AutoForwardDiff()
                ),
                SimpleBroyden(),
                limited_memory_broyden_for_kernel(u0_type),
                SimpleKlement(),
                # SimpleHalley(; autodiff = AutoForwardDiff()),
                SimpleBroyden(; linesearch = LiFukushimaLineSearch(; nan_maxiters = nothing)),
                limited_memory_broyden_for_kernel(
                    u0_type;
                    linesearch = LiFukushimaLineSearch(; nan_maxiters = nothing)
                ),
            )
            @test begin
                @cuda kernel_function(prob, alg)
                @info "Successfully launched kernel for $(alg)."
                true
            end
        end
    end

    function limited_memory_kernel!(out, prob, alg)
        sol = solve(prob, alg; abstol = 1.0f-5)
        for i in 1:4
            out[i] = sol.u[i]
        end
        out[5] = maximum(abs, sol.resid)
        return nothing
    end

    @testset "Static limited-memory Broyden result" begin
        u0 = @SVector[0.99f0, 1.01f0, 0.98f0, 1.02f0]
        prob = convert(ImmutableNonlinearProblem, NonlinearProblem{false}(f, u0, 2.0f0))
        for linesearch in (nothing, LiFukushimaLineSearch(; nan_maxiters = nothing))
            alg = SimpleLimitedMemoryBroyden(; threshold = 2, linesearch)
            out = CUDA.zeros(Float32, 5)
            @cuda limited_memory_kernel!(out, prob, alg)
            result = Array(out)
            @test result[1:4] ≈ fill(sqrt(2.0f0), 4) rtol = 1.0f-5
            @test result[5] ≤ 1.0f-5
        end
    end

    function trust_region_kernel!(out, prob, alg)
        out[1] = solve(prob, alg).u[1]
        return nothing
    end

    test_trust_region_float32() do prob, alg
        out = CUDA.zeros(Float32, 1)
        io = IOBuffer()
        CUDA.@device_code_llvm io = io dump_module = true @cuda trust_region_kernel!(
            out, prob, alg
        )
        return Array(out), String(take!(io))
    end

    @testset "Immutable problem without parameters" begin
        prob = convert(
            SciMLBase.ImmutableNonlinearProblem,
            NonlinearProblem{false}((u, p) -> u .- 1.0f0, SVector(0.0f0))
        )
        function parameterless_kernel!(out, prob)
            sol = solve(prob, SimpleNewtonRaphson())
            out[1] = sol.u[1]
            return nothing
        end
        out = CUDA.zeros(Float32, 1)
        @cuda parameterless_kernel!(out, prob)
        @test Array(out) ≈ [1.0f0]
    end
end
