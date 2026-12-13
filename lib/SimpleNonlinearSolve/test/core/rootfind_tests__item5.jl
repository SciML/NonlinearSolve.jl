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
    function prepare(prob)
        prob = convert(SciMLBase.ImmutableNonlinearProblem, prob)
        alg = SimpleNonlinearSolve.configure_autodiff(prob, SimpleNewtonRaphson())
        return first(SimpleNonlinearSolve.maybe_autospecialize(prob, alg))
    end

    prob1 = NonlinearProblem(sq!, [1.0, 1.0], 4.0)
    prob2 = NonlinearProblem(sq2!, [1.0, 1.0], 9.0)
    sol1 = solve(prob1, SimpleNewtonRaphson())
    sol2 = solve(prob2, SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(sol1) && sol1.u ≈ [2.0, 2.0]
    @test SciMLBase.successful_retcode(sol2) && sol2.u ≈ [3.0, 3.0]
    prepared1 = prepare(prob1)
    @test typeof(prepared1.f) === typeof(prepare(prob2).f)

    wrapped = prepare(NonlinearProblem(sq!, ones(8), 4.0))
    for alg in (
            SimpleNewtonRaphson(; autodiff = AutoForwardDiff(; tag = ForwardDiff.Tag(identity, Float64))),
            SimpleNewtonRaphson(; autodiff = AutoForwardDiff(; chunksize = 4)),
            SimpleTrustRegion(),
        )
        reused = solve(wrapped, alg)
        @test SciMLBase.successful_retcode(reused) && reused.u ≈ fill(2.0, 8)
    end
    matrix_f = SciMLBase.remake(prepared1.f; resid_prototype = zeros(2, 1))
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
    wrapped = prepare(NonlinearProblem(sq_record!, ones(8), 4.0))
    reused = solve(wrapped, SimpleNewtonRaphson(; autodiff = AutoForwardDiff(; chunksize = 4)))
    @test SciMLBase.successful_retcode(reused) && reused.u ≈ fill(2.0, 8)
    @test !isempty(npartials) && all(==(4), npartials)
end

@testset "SimpleNewtonRaphson returns the original residual" begin
    sq!(du, u, p) = (du .= u .^ 2 .- p; nothing)
    prob = NonlinearProblem(sq!, ones(2), [1.0, 1.0])
    p = [4.0, 9.0]
    sol = solve(prob, SimpleNewtonRaphson(); p)
    @test SciMLBase.successful_retcode(sol)
    @test sol.prob.p === p
    @test ForwardDiff.jacobian((r, u) -> sol.prob.f(r, u, sol.prob.p), zeros(2), sol.u) ≈
        [4.0 0.0; 0.0 6.0]

    remade = SciMLBase.remake(sol.prob; p = Float32[9, 16])
    resid = zeros(2)
    remade.f(resid, sol.u, remade.p)
    @test resid ≈ [-5.0, -7.0]
end

@testset "SimpleNewtonRaphson returns the original residual after initialization failure" begin
    sq!(du, u, p) = (du .= u .^ 2 .- p; nothing)
    aux = NonlinearLeastSquaresProblem((u, p) -> [u[1] - 1, u[1] + 1], [1.0])
    initdata = SciMLBase.OverrideInitData(aux, nothing, nothing, nothing)
    f = NonlinearFunction(sq!; initialization_data = initdata)
    prob = NonlinearProblem(f, ones(2), [4.0, 9.0])
    sol = solve(prob, SimpleNewtonRaphson(); initializealg = SciMLBase.OverrideInit(; nlsolve = SimpleGaussNewton()))
    @test sol.retcode === ReturnCode.InitialFailure
    @test ForwardDiff.jacobian((r, u) -> sol.prob.f(r, u, sol.prob.p), zeros(2), sol.u) ==
        [2.0 0.0; 0.0 2.0]
end
