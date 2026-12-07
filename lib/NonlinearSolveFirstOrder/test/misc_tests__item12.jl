using ADTypes, BandedMatrices, LinearAlgebra, LinearSolve, NonlinearSolveBase,
    NonlinearSolveFirstOrder, SciMLBase, SciMLOperators, SparseArrays, Test

function _rosen_sys!(du, u, p)
    du[1] = u[1]^2 - 4.0
    du[2] = u[1] * u[2] - 2.0
    return nothing
end

function _rosen_jac!(J, u, p)
    J[1, 1] = 2 * u[1]
    J[1, 2] = 0.0
    J[2, 1] = u[2]
    J[2, 2] = u[1]
    return nothing
end

@testset "TraceWithJacobianConditionNumber and TraceAll on GeneralizedFirstOrderAlgorithm" begin
    for alg in (NewtonRaphson(), TrustRegion(), RobustMultiNewton())
        for tl in (
                NonlinearSolveBase.TraceWithJacobianConditionNumber(),
                NonlinearSolveBase.TraceAll(),
            )
            @testset "$(nameof(typeof(alg))) + $(typeof(tl.trace_mode)) with jac_prototype" begin
                prob_dense = NonlinearProblem(
                    NonlinearFunction(_rosen_sys!; jac_prototype = zeros(2, 2)),
                    [1.0, 1.0]
                )
                sol = solve(prob_dense, alg; store_trace = Val(true), trace_level = tl)
                @test SciMLBase.successful_retcode(sol)
                hist = sol.trace.history
                @test length(hist) >= 2
                J0_expected = [2.0 0.0; 1.0 1.0]
                @test hist[1].condJ ≈ cond(J0_expected)
                @test all(e -> isfinite(e.condJ) && e.condJ > 0, hist)
                if tl.trace_mode isa Val{:all}
                    @test hist[1].J ≈ J0_expected
                    @test all(e -> e.J !== nothing, hist)
                end

                # Singular initial guess should report condJ == Inf at iteration 0
                prob_sing = NonlinearProblem(
                    NonlinearFunction(_rosen_sys!; jac_prototype = zeros(2, 2)),
                    [0.0, 0.0]
                )
                sol_sing = solve(
                    prob_sing, alg;
                    maxiters = 2, store_trace = Val(true), trace_level = tl
                )
                @test sol_sing.trace.history[1].condJ == Inf
            end

            @testset "$(nameof(typeof(alg))) + $(typeof(tl.trace_mode)) with analytic jac" begin
                prob_analytic = NonlinearProblem(
                    NonlinearFunction(_rosen_sys!; jac = _rosen_jac!),
                    [1.0, 1.0]
                )
                sol = solve(prob_analytic, alg; store_trace = Val(true), trace_level = tl)
                @test SciMLBase.successful_retcode(sol)
                hist = sol.trace.history
                @test length(hist) >= 2
                @test hist[1].condJ ≈ cond([2.0 0.0; 1.0 1.0])
                @test all(e -> isfinite(e.condJ) && e.condJ > 0, hist)
                if tl.trace_mode isa Val{:all}
                    @test all(e -> e.J !== nothing, hist)
                end
            end

            @testset "$(nameof(typeof(alg))) + $(typeof(tl.trace_mode)) with Banded and Sparse prototypes" begin
                f_tridiag!(du, u, p) = (du .= [u[1]^2 - 1, u[2]^2 + u[1] - 4, u[3]^2 + u[2] - 9]; nothing)
                J0_tridiag = [2.0 0.0 0.0; 1.0 2.0 0.0; 0.0 1.0 2.0]
                for proto in (
                        BandedMatrix(Zeros(3, 3), (1, 0)),
                        sparse([1.0 0.0 0.0; 1.0 1.0 0.0; 0.0 1.0 1.0]),
                    )
                    prob_s = NonlinearProblem(
                        NonlinearFunction(f_tridiag!; jac_prototype = copy(proto)),
                        [1.0, 1.0, 1.0]
                    )
                    sol = solve(prob_s, alg; store_trace = Val(true), trace_level = tl)
                    @test SciMLBase.successful_retcode(sol)
                    @test sol.trace.history[1].condJ ≈ cond(J0_tridiag)
                    @test all(e -> isfinite(e.condJ) && e.condJ > 0, sol.trace.history)
                    if tl.trace_mode isa Val{:all}
                        @test Matrix(sol.trace.history[1].J) ≈ J0_tridiag
                    end
                end
            end

            @testset "$(nameof(typeof(alg))) + $(typeof(tl.trace_mode)) scalar Number problem" begin
                prob_scalar = NonlinearProblem((u, p) -> u^2 - 2.0, 1.0)
                sol = solve(prob_scalar, alg; store_trace = Val(true), trace_level = tl)
                @test SciMLBase.successful_retcode(sol)
                hist = sol.trace.history
                @test length(hist) >= 2
                @test hist[1].condJ == 1.0
                @test all(e -> e.condJ == 1.0, hist)
                if tl.trace_mode isa Val{:all}
                    @test hist[1].J ≈ 2.0
                end

                prob_scalar_sing = NonlinearProblem((u, p) -> u^2 - 2.0, 0.0)
                sol_sing = solve(
                    prob_scalar_sing, alg;
                    maxiters = 2, store_trace = Val(true), trace_level = tl
                )
                @test sol_sing.trace.history[1].condJ == Inf
            end
        end
    end
end

@testset "Matrix-free Jacobian tracing does not error" begin
    prob = NonlinearProblem((du, u, p) -> (du .= u .^ 2 .- 2.0; nothing), [1.0, 1.5])
    sol = solve(
        prob, NewtonRaphson(; linsolve = KrylovJL_GMRES());
        store_trace = Val(true), trace_level = NonlinearSolveBase.TraceAll()
    )
    @test SciMLBase.successful_retcode(sol)
    @test length(sol.trace.history) >= 2
    @test all(e -> e.condJ == -1, sol.trace.history)
end

@testset "NativeBoundedAlgorithm Jacobian tracing" begin
    prob = NonlinearLeastSquaresProblem(
        NonlinearFunction((u, p) -> [u[1]^2 - 4.0, u[2] - 1.0, u[1] + u[2] - 3.0]),
        [1.0, 1.0]; lb = [0.0, 0.0], ub = [5.0, 5.0]
    )
    J0 = [2.0 0.0; 0.0 1.0; 1.0 1.0]
    for alg in (TrustRegionReflective(), BoundedGaussNewton())
        sol = solve(
            prob, alg;
            store_trace = Val(true), trace_level = NonlinearSolveBase.TraceAll()
        )
        @test SciMLBase.successful_retcode(sol)
        hist = sol.trace.history
        @test length(hist) >= 2
        @test hist[1].condJ ≈ cond(J0)
        @test hist[1].J ≈ J0
        @test all(e -> e.J !== nothing && isfinite(e.condJ) && e.condJ > 0, hist)
    end
end

@testset "TraceMinimal and inactive tracing do not evaluate J at init" begin
    prob_proto = NonlinearProblem(
        NonlinearFunction(_rosen_sys!; jac_prototype = zeros(2, 2)),
        [1.0, 1.0]
    )
    prob_jac = NonlinearProblem(
        NonlinearFunction(_rosen_sys!; jac = _rosen_jac!),
        [1.0, 1.0]
    )
    c_off_proto = init(prob_proto, NewtonRaphson())
    @test c_off_proto.stats.njacs == 0
    c_min_proto = init(
        prob_proto, NewtonRaphson();
        store_trace = Val(true), trace_level = NonlinearSolveBase.TraceMinimal()
    )
    @test c_min_proto.stats.njacs == 0
    c_all_proto = init(
        prob_proto, NewtonRaphson();
        store_trace = Val(true), trace_level = NonlinearSolveBase.TraceAll()
    )
    @test c_all_proto.stats.njacs == 1

    c_off_jac = init(prob_jac, NewtonRaphson())
    c_min_jac = init(
        prob_jac, NewtonRaphson();
        store_trace = Val(true), trace_level = NonlinearSolveBase.TraceMinimal()
    )
    @test c_min_jac.stats.njacs == c_off_jac.stats.njacs
    c_all_jac = init(
        prob_jac, NewtonRaphson();
        store_trace = Val(true), trace_level = NonlinearSolveBase.TraceAll()
    )
    @test c_all_jac.stats.njacs == c_off_jac.stats.njacs + 1
end
