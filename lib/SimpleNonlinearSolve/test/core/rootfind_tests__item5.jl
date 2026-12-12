using SimpleNonlinearSolve, ForwardDiff
include("setup_rootfindtestsnippet.jl")

prob = NonlinearProblem(quadratic_f, ones(4), 2.0; maxiters = 2)
sol = solve(prob, SimpleNewtonRaphson())
@test sol.retcode === ReturnCode.MaxIters

@testset "Initial state and parameter overrides" begin
    for make_prob in (identity, prob -> convert(SciMLBase.ImmutableNonlinearProblem, prob))
        prob = make_prob(NonlinearProblem{false}((u, p) -> u .* u .- p, 1.0, 1.0))
        for (u0, p, expected) in (
                (nothing, nothing, 1.0), (-1.0, nothing, -1.0),
                (nothing, 4.0, 2.0), (-1.0, 4.0, -2.0),
            )
            sol = solve(prob, SimpleNewtonRaphson(); u0, p)
            @test sol.u ≈ expected
        end
    end
end

@testset "AutoSpecialize wrapping in SimpleNewtonRaphson" begin
    sq!(du, u, p) = (du .= u .^ 2 .- p; nothing)
    sq2!(du, u, p) = (du .= u .* u .- p; nothing)

    # Distinct residuals share one wrapped function type.
    sol1 = solve(NonlinearProblem(sq!, [1.0, 1.0], 4.0), SimpleNewtonRaphson())
    sol2 = solve(NonlinearProblem(sq2!, [1.0, 1.0], 9.0), SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(sol1) && sol1.u ≈ [2.0, 2.0]
    @test SciMLBase.successful_retcode(sol2) && sol2.u ≈ [3.0, 3.0]
    @test typeof(sol1.prob.f) === typeof(sol2.prob.f)

    wrapped = solve(NonlinearProblem(sq!, ones(8), 4.0), SimpleNewtonRaphson())
    for alg in (
            SimpleNewtonRaphson(; autodiff = AutoForwardDiff(; tag = ForwardDiff.Tag(identity, Float64))),
            SimpleNewtonRaphson(; autodiff = AutoForwardDiff(; chunksize = 4)),
            SimpleTrustRegion(),
        )
        reused = solve(wrapped.prob, alg)
        @test SciMLBase.successful_retcode(reused) && reused.u ≈ fill(2.0, 8)
    end
    matrix_f = SciMLBase.remake(sol1.prob.f; resid_prototype = zeros(2, 1))
    matrix_prob = NonlinearLeastSquaresProblem(matrix_f, [1.0, 1.0], 4.0)
    matrix_sol = solve(matrix_prob, SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(matrix_sol) && matrix_sol.u ≈ [2.0, 2.0]

    # Type-changing solve-time overrides are wrapped for the effective types.
    prob = NonlinearProblem(sq!, [1.0, 1.0], 4.0)
    sol = solve(prob, SimpleNewtonRaphson(); p = 9.0f0)
    @test SciMLBase.successful_retcode(sol) && sol.u ≈ [3.0, 3.0]
    sol = solve(prob, SimpleNewtonRaphson(); u0 = Float32[-1, -1])
    @test SciMLBase.successful_retcode(sol) && sol.u ≈ [-2.0, -2.0]
    @test eltype(sol.u) === Float32

    # The solver copies a view `u0` into an `Array`.
    sol = solve(NonlinearProblem(sq!, view([1.0, 1.0, 3.0], 1:2), 4.0), SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(sol) && sol.u ≈ [2.0, 2.0]

    # Other specialization modes keep the raw path.
    jac!(J, u, p) = (J .= 0; J[1, 1] = 2u[1]; J[2, 2] = 2u[2]; nothing)
    f_dep = NonlinearFunction{true, SciMLBase.AutoDePSpecialize}(sq!; jac = jac!)
    sol = solve(NonlinearProblem(f_dep, [1.0, 1.0], 4.0), SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(sol) && sol.u ≈ [2.0, 2.0]
    f_desp = NonlinearFunction{true, SciMLBase.AutoDespecialize}(sq!)
    sol = solve(NonlinearProblem(f_desp, [1.0, 1.0], 4.0), SimpleNewtonRaphson(); p = 9.0)
    @test SciMLBase.successful_retcode(sol) && sol.u ≈ [3.0, 3.0]

    # An explicit ForwardDiff chunk size is honored.
    npartials = Int[]
    function sq_record!(du, u, p)
        eltype(u) <: ForwardDiff.Dual && push!(npartials, ForwardDiff.npartials(eltype(u)))
        du .= u .^ 2 .- p
        return nothing
    end
    sol = solve(
        NonlinearProblem(sq_record!, ones(8), 4.0),
        SimpleNewtonRaphson(; autodiff = AutoForwardDiff(; chunksize = 4))
    )
    @test SciMLBase.successful_retcode(sol) && sol.u ≈ fill(2.0, 8)
    @test !isempty(npartials) && all(==(4), npartials)

    empty!(npartials)
    wrapped = solve(NonlinearProblem(sq_record!, ones(8), 4.0), SimpleNewtonRaphson())
    empty!(npartials)
    reused = solve(wrapped.prob, SimpleNewtonRaphson(; autodiff = AutoForwardDiff(; chunksize = 4)))
    @test SciMLBase.successful_retcode(reused) && reused.u ≈ fill(2.0, 8)
    @test !isempty(npartials) && all(==(4), npartials)
end
