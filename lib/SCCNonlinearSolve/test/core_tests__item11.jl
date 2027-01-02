using ADTypes, NonlinearSolve, SCCNonlinearSolve, SciMLBase, Test
using NonlinearSolve: NonlinearSolveBase

circle(u, p) = [u[1]^2 + u[2]^2 - 2, u[1] - u[2]]
circle_jac(u, p) = [2 * u[1] 2 * u[2]; 1.0 -1.0]
float64_only(u::Vector{Float64}, p) = u .- p

struct CountingAD{AD} <: ADTypes.AbstractADType
    inner::AD
    calls::Base.RefValue{Int}
end

function NonlinearSolveBase.initialization_alg(prob::NonlinearProblem, ad::CountingAD)
    ad.calls[] += 1
    return NonlinearSolveBase.initialization_alg(prob, ad.inner)
end

function NonlinearSolveBase.initialization_alg(prob::SciMLBase.HomotopyProblem, ad::CountingAD)
    ad.calls[] += 1
    return NonlinearSolveBase.initialization_alg(prob, ad.inner)
end

function make_init_problem(blocks, explicitfuns; p = nothing, parameters_alias = false)
    initprob = p === nothing ? SCCNonlinearProblem(blocks, explicitfuns) :
        SCCNonlinearProblem(blocks, explicitfuns, p, parameters_alias)
    n = sum(block -> length(block isa LinearProblem ? block.b : block.u0), blocks)
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    f = NonlinearFunction((u, p) -> u .- 7; initialization_data)
    return NonlinearProblem(f, zeros(n))
end

@testset "Float64-only SCC initialization stays derivative-free" begin
    block() = NonlinearProblem(float64_only, [0.0], [2.0])
    for container in (Tuple, collect)
        for (main_alg, check_solve) in (
                (NewtonRaphson(; autodiff = AutoForwardDiff()), true),
                (NewtonRaphson(; autodiff = AutoFiniteDiff()), false),
                (Broyden(), false),
            )
            prob = make_init_problem(container((block(),)), (Returns(nothing),))
            cache = init(prob, main_alg)
            @test cache.u ≈ [2.0]
            if check_solve
                sol = solve(prob, main_alg)
                @test SciMLBase.successful_retcode(sol)
                @test sol.u ≈ [7.0]
            end
        end
    end
end

@testset "Coupled SCC blocks honor per-block Jacobian and stationary fallback" begin
    @test solve(NonlinearProblem(circle, [1.0, 0.2]), Broyden()).u ≈ [-1.0, -1.0]
    @test solve(NonlinearProblem(circle, [1.0, 0.2]), NewtonRaphson()).u ≈ [1.0, 1.0]

    couple!(p, sols) = (p .= 4 .+ sols[1].u[1]; nothing)
    small_jac() = NonlinearProblem(NonlinearFunction(circle; jac = circle_jac), [1.0, 0.2])
    large() = NonlinearProblem(float64_only, zeros(30), zeros(30))
    for container in (Tuple, collect)
        prob = make_init_problem(container((small_jac(), large())), (Returns(nothing), couple!))
        @test init(prob, NewtonRaphson(; autodiff = AutoForwardDiff())).u ≈ [1.0; 1.0; fill(5.0, 30)]
    end

    explicit_prob = make_init_problem((NonlinearProblem(circle, [1.0, 0.2]),), (Returns(nothing),))
    explicit = SciMLBase.OverrideInit(; nlsolve = NewtonRaphson())
    @test init(explicit_prob, NewtonRaphson(); initializealg = explicit).u ≈ [1.0, 1.0]

    cubic(u, p) = [u[1]^3 - 1]
    cubic_jac(u, p) = [3 * u[1]^2;;]
    for fn in (cubic, NonlinearFunction(cubic; jac = cubic_jac))
        prob = make_init_problem((NonlinearProblem(fn, [0.0]),), (Returns(nothing),))
        cache = init(prob, NewtonRaphson())
        @test cache.retcode !== ReturnCode.InitialFailure
        @test cache.u ≈ [1.0]
        sol = solve(prob, NewtonRaphson())
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [7.0]
    end
end

@testset "SCC selector runs once per nonlinear block across cache reuse" begin
    couple!(p, sols) = (p[1] = sols[1].u[1] + 1.0; nothing)
    for container in (Tuple, collect)
        b1 = NonlinearProblem((u, p) -> u .- p, [0.0], [2.0])
        b2 = NonlinearProblem((u, p) -> u .- p, [0.0], [0.0])
        sccprob = SCCNonlinearProblem(container((b1, b2)), (Returns(nothing), couple!))
        counting_ad = CountingAD(AutoForwardDiff(), Ref(0))
        direct_alg = NonlinearSolveBase.initialization_alg(sccprob, counting_ad)
        @test counting_ad.calls[] == 2
        @test solve(sccprob, direct_alg).u ≈ [2.0, 3.0]
        @test counting_ad.calls[] == 2

        lin = LinearProblem([1.0;;], [1.0], [0.0])
        lb1 = NonlinearProblem((u, p) -> u .- p, [0.0], [2.0])
        lb2 = NonlinearProblem((u, p) -> u .- p, [0.0], [0.0])
        lcouple!(p, sols) = (p[1] = sols[2].u[1] + sols[1].u[1]; nothing)
        lin_scc = SCCNonlinearProblem(
            container((lin, lb1, lb2)), (Returns(nothing), Returns(nothing), lcouple!)
        )
        lin_ad = CountingAD(AutoForwardDiff(), Ref(0))
        lin_alg = NonlinearSolveBase.initialization_alg(lin_scc, lin_ad)
        @test lin_ad.calls[] == 2
        @test solve(lin_scc, lin_alg).u ≈ [1.0, 2.0, 3.0]
        @test lin_ad.calls[] == 2

        p_shared = [2.0, 0.0]
        pb1 = NonlinearProblem((u, p) -> [u[1] - p[1]], [0.0], p_shared)
        pb2 = NonlinearProblem((u, p) -> [u[1] - p[2]], [0.0], p_shared)
        pcouple!(p, sols) = (p[2] = sols[1].u[1] + 1.0; nothing)
        pscc = SCCNonlinearProblem(container((pb1, pb2)), (Returns(nothing), pcouple!), p_shared, true)
        ad2 = CountingAD(AutoForwardDiff(), Ref(0))
        alg = NonlinearSolveBase.initialization_alg(pscc, ad2)
        @test ad2.calls[] == 2
        cache = init(pscc, alg)
        sol1 = solve!(cache)
        @test sol1.u ≈ [2.0, 3.0]
        @test ad2.calls[] == 2

        SciMLBase.reinit!(cache; p = [4.0, 0.0])
        step!(cache)
        @test length(cache.sols) == 1
        sol2 = solve!(cache)
        fresh = solve(SciMLBase.remake(pscc; p = [4.0, 0.0]), alg)
        @test sol2.u ≈ [4.0, 5.0]
        @test sol2.u ≈ fresh.u
        @test solve!(cache).u == sol2.u
        @test ad2.calls[] == 2
    end
end

@testset "Homotopy block selects continuation hook once and honors autodiff" begin
    actual(u) = (u + 2) * (u - 1) * (u - 1.5)
    H(u, p, λ) = [λ * actual(u[1]) + (1 - λ) * (u[1] - 2)]
    @test solve(NonlinearProblem((u, p) -> H(u, p, 1.0), [-3.0]), NewtonRaphson()).u ≈ [-2.0]

    for container in (Tuple, collect)
        ad = CountingAD(AutoForwardDiff(), Ref(0))
        sccprob = SCCNonlinearProblem(
            container((SciMLBase.HomotopyProblem(H, [-3.0]),)), (Returns(nothing),)
        )
        alg = NonlinearSolveBase.initialization_alg(sccprob, ad)
        @test ad.calls[] == 1
        @test alg.nlalg.block_algs[1] isa NonlinearSolveBase.HomotopyPolyAlgorithm
        @test solve(sccprob, alg).u ≈ [1.5]
        @test ad.calls[] == 1

        prob = make_init_problem(container((SciMLBase.HomotopyProblem(H, [-3.0]),)), (Returns(nothing),))
        @test init(prob, NewtonRaphson(; autodiff = AutoForwardDiff())).u ≈ [1.5]
    end

    badf(x::Float64) = actual(x)
    badf(x) = throw(ArgumentError("dual seen"))
    Hbad(u, p, λ) = [λ * badf(u[1]) + (1 - λ) * (u[1] - 2)]
    bad_prob = make_init_problem((SciMLBase.HomotopyProblem(Hbad, [-3.0]),), (Returns(nothing),))
    @test init(bad_prob, NewtonRaphson(; autodiff = AutoFiniteDiff())).u ≈ [1.5]
    @test init(bad_prob, NewtonRaphson(; autodiff = AutoForwardDiff())).u ≈ [1.5]

    # One step on a negative-slope linear residual forces a Jacobian-based corrector.
    bad_linear(x::Float64) = -2 * (x - 1.5)
    bad_linear(x) = throw(ArgumentError("dual seen"))
    Hlinear(u, p, λ) = [bad_linear(u[1])]
    block = SciMLBase.HomotopyProblem(Hlinear, [-3.0]; λspan = (0.0, 0.0), maxiters = 1)
    linear_prob = make_init_problem((block,), (Returns(nothing),))
    @test init(linear_prob, NewtonRaphson(; autodiff = AutoFiniteDiff())).u ≈ [1.5]
    @test_throws ArgumentError("dual seen") init(linear_prob, NewtonRaphson(; autodiff = AutoForwardDiff()))
end

@testset "Linear plus bounded coupled SCC initialization" begin
    couple!(p, sols) = (p[1] = sols[1].u[1]; nothing)
    for container in (Tuple, collect)
        linblock = LinearProblem([1.0;;], [2.0], [0.0])
        bblock = NonlinearProblem(
            (u, p) -> [(u[1] - p[1]) * (u[1] - (p[1] + 1.0))],
            [2.9], [0.0]; lb = [0.0], ub = [2.2]
        )
        sccprob = SCCNonlinearProblem(container((linblock, bblock)), (Returns(nothing), couple!))
        alg = NonlinearSolveBase.initialization_alg(sccprob, AutoForwardDiff())
        @test alg.nlalg.block_algs[2] isa SobolMultistart
        prob = make_init_problem(container((linblock, bblock)), (Returns(nothing), couple!))
        @test init(prob, NewtonRaphson(; autodiff = AutoForwardDiff())).u ≈ [2.0, 2.0]
    end
end

@testset "Without NonlinearSolve, the blocks use the algorithm of the main solve" begin
    script = """
    using NonlinearSolveFirstOrder, SCCNonlinearSolve, SciMLBase
    block = NonlinearProblem((u, p) -> u .- 2, [0.0])
    initprob = SCCNonlinearProblem((block,), (Returns(nothing),))
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    f = NonlinearFunction((u, p) -> u .- 7; initialization_data)
    print(init(NonlinearProblem(f, zeros(1)), NewtonRaphson()).u)
    """
    project = Base.active_project()
    @test read(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $script`, String) ==
        "[2.0]"
end
