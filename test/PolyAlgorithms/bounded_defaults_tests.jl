using NonlinearSolve, NonlinearSolveBase, SciMLBase, StaticArrays, SparseArrays
using LinearSolve, SciMLOperators, LinearAlgebra, ForwardDiff

@testset "Bounded defaults preserve physical coordinates" begin
    for constructor in (NonlinearProblem, NonlinearLeastSquaresProblem),
            u0 in (0.0, [0.0, 1.0], @SVector([0.0, 1.0]), zeros(2, 2), Float32[0, 1])
        target = zero(u0) .+ eltype(u0)(0.75)
        prob = constructor((u, p) -> u .- p, u0, target; lb = 0, ub = 1)
        for cached in (false, true)
            if cached
                cache = init(prob; abstol = 1.0e-7, reltol = 1.0e-7)
                @test cache.alg isa SobolMultistart
                @test cache.alg.alg isa NonlinearSolvePolyAlgorithm
                @test SciMLBase.allowsbounds(cache.alg)
                polyalg_cache = init(prob, FastShortcutBoundedPolyalg())
                @test all(c -> c.prob.lb == 0 && c.prob.ub == 1, polyalg_cache.caches)
                sol = solve!(cache)
            else
                sol = solve(prob; abstol = 1.0e-7, reltol = 1.0e-7)
            end
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ target atol = 1.0e-6
            @test typeof(sol.u) == typeof(u0)
        end
    end
end

@testset "Bounded defaults with mixed scalar and array shapes" begin
    problems = (
        NonlinearLeastSquaresProblem((u, p) -> [u - p, 1.0], 0.5, 2.0; lb = 0.0, ub = 1.0),
        NonlinearLeastSquaresProblem((u, p) -> sum(u) - p, [0.25, 0.25], 1.0; lb = 0.0, ub = 1.0),
    )
    for prob in problems, cached in (false, true)
        sol = cached ? solve!(init(prob)) : solve(prob)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ (prob.u0 isa Number ? 1.0 : [0.5, 0.5])
        @test typeof(sol.u) == typeof(prob.u0)
    end
end

@testset "Bounded defaults restart after a throwing first start" begin
    prob = NonlinearLeastSquaresProblem(
        (u, p) -> [sqrt(u[1] - 0.25) - 0.5], [0.0]; lb = 0.0, ub = 1.0
    )
    for cached in (false, true)
        sol = cached ? solve!(init(prob)) : solve(prob)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [0.5]
    end
end

@testset "Mixed-shape defaults recover from a domain error" begin
    prob = NonlinearLeastSquaresProblem(
        (u, p) -> [sqrt(u - 0.25) - 0.5, 1.0], 0.0; lb = 0.0, ub = 1.0
    )
    for cached in (false, true)
        sol = cached ? solve!(init(prob)) : solve(prob)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ 0.5
    end
end

@testset "Mixed-shape recovery preserves compatible nested stages" begin
    f(u, p) = [u - 0.75]
    jac(u, p) = u < 0.25 ? throw(DomainError(u)) : reshape([1.0], 1, 1)
    prob = NonlinearProblem(NonlinearFunction{false}(f; jac), 0.0; lb = 0.0, ub = 1.0)
    preferred = NonlinearSolvePolyAlgorithm((BoundedGaussNewton(),))
    slow = BoundedGaussNewton(;
        globalization = :trustregion, initial_trust_radius = 0.01, max_trust_radius = 0.01
    )
    alg = SobolMultistart(
        NonlinearSolvePolyAlgorithm((preferred, slow)); nstarts = 2, restoration = false
    )
    for cached in (false, true)
        sol = cached ? solve!(init(prob, alg; maxiters = 1)) : solve(prob, alg; maxiters = 1)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u == 0.75
        @test sol.resid == [0.0]
    end
end

@testset "Mixed-shape recovery filters nested doglegs" begin
    prob = NonlinearProblem((u, p) -> [u - 0.75], 0.25; lb = 0.0, ub = 1.0)
    dogleg = BoundedTrustRegion()
    gauss_newton = BoundedGaussNewton()
    direct_alg = solve(prob, gauss_newton).alg
    dogleg_only = NonlinearSolvePolyAlgorithm((dogleg,))
    excluded = NonlinearSolvePolyAlgorithm((gauss_newton, dogleg); start_index = 2)
    nested = NonlinearSolvePolyAlgorithm((dogleg, gauss_newton); store_original = Val(true))
    cases = (
        drop_nested = (dogleg_only, gauss_newton),
        drop_direct_and_nested = (dogleg, dogleg_only, gauss_newton),
        skip_ineligible = (excluded, gauss_newton),
        keep_nested = (nested, gauss_newton),
    )
    for (name, stages) in pairs(cases), cached in (false, true)
        @testset "$name (cached = $cached)" begin
            local_alg = NonlinearSolvePolyAlgorithm(stages; store_original = Val(true))
            alg = SobolMultistart(local_alg; nstarts = 2, restoration = false)
            sol = cached ? solve!(init(prob, alg)) : solve(prob, alg)
            @test SciMLBase.successful_retcode(sol)
            @test sol.u == 0.75
            @test sol.resid == [0.0]
            winner = sol.original.original
            if name === :keep_nested
                @test winner.alg isa NonlinearSolvePolyAlgorithm
                winner = winner.original
            end
            @test winner.alg === direct_alg
        end
    end
end

@testset "Mixed-shape recovery filters nested restoration doglegs" begin
    prob = NonlinearProblem((u, p) -> [u - 0.75], 0.0; lb = 0.0, ub = 1.0)
    dogleg = BoundedTrustRegion()
    local_alg = NonlinearSolvePolyAlgorithm((dogleg, BoundedGaussNewton(; gtol = 10.0)))
    nested = NonlinearSolvePolyAlgorithm((dogleg,))
    restoration_alg = NonlinearSolvePolyAlgorithm((nested, BoundedGaussNewton()))
    alg = SobolMultistart(local_alg; nstarts = 1, restoration_alg)
    for cached in (false, true)
        sol = cached ? solve!(init(prob, alg)) : solve(prob, alg)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u == 0.75
        @test sol.resid == [0.0]
    end
end

@testset "One-sided bounds never accept infeasible restoration roots" begin
    residuals = (
        matching = ((u, p) -> u .- p, [0.5]),
        scalar_state = ((u, p) -> [u - p], 0.5),
        scalar_residual = ((u, p) -> sum(u) - p, [0.5]),
    )
    for (bounds, target, bound) in (((; ub = 1.0), 2.0, 1.0), ((; lb = 0.0), -1.0, 0.0)),
            (f, u0) in residuals,
            constructor in (NonlinearProblem, NonlinearLeastSquaresProblem),
            cached in (false, true)

        prob = constructor(f, u0, target; bounds...)
        sol = cached ? solve!(init(prob)) : solve(prob)
        @test SciMLBase.successful_retcode(sol) == (constructor === NonlinearLeastSquaresProblem)
        @test all(sol.u .≈ bound)
        @test typeof(sol.u) == typeof(u0)
    end
end

@testset "Mixed-shape fallback keeps polyalgorithm options" begin
    prob = NonlinearLeastSquaresProblem((u, p) -> [u - p, 1.0], 0.5, 2.0; lb = 0.0, ub = 1.0)
    for cached in (false, true)
        excluded = SobolMultistart(
            NonlinearSolvePolyAlgorithm(
                (BoundedGaussNewton(), BoundedTrustRegion()); start_index = 2
            );
            nstarts = 1
        )
        @test_throws MethodError cached ? solve!(init(prob, excluded)) : solve(prob, excluded)
        stored = SobolMultistart(
            NonlinearSolvePolyAlgorithm(
                (BoundedTrustRegion(), BoundedGaussNewton()); store_original = Val(true)
            );
            nstarts = 1
        )
        sol = cached ? solve!(init(prob, stored)) : solve(prob, stored)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ 1.0
        @test sol.original.original !== nothing
    end
end

@testset "Boundary stationarity and root failure" begin
    for bounds in ((; lb = 0.0), (; ub = 1.0), (; lb = 0.0, ub = 1.0), (; lb = 1.0, ub = 1.0))
        target = haskey(bounds, :ub) ? 2.0 : -1.0
        optimum = haskey(bounds, :ub) ? 1.0 : 0.0
        for constructor in (NonlinearProblem, NonlinearLeastSquaresProblem)
            prob = constructor((u, p) -> u .- p, [optimum], target; bounds...)
            for cached in (false, true)
                sol = cached ? solve!(init(prob; maxiters = 30)) : solve(prob; maxiters = 30)
                @test SciMLBase.successful_retcode(sol) == (constructor === NonlinearLeastSquaresProblem)
                @test sol.u ≈ [optimum]
                @test sol.resid ≈ [optimum - target]
            end
        end
    end
end

@testset "Bounded polyalgorithm traits and explicit transformations" begin
    bounded = FastShortcutBoundedPolyalg()
    mixed = NonlinearSolvePolyAlgorithm((NewtonRaphson(), BoundedGaussNewton()))
    @test SciMLBase.allowsbounds(bounded)
    @test !SciMLBase.allowsbounds(mixed)
    prob = NonlinearProblem((u, p) -> u .- p, [0.25], 0.75; lb = 0.0, ub = 1.0)
    for alg in (NewtonRaphson(), mixed)
        cache = init(prob, alg)
        @test cache.prob.lb === nothing
        @test cache.prob.ub === nothing
        @test solve!(cache).u ≈ [0.75]
    end
    unbounded = SciMLBase.remake(prob; lb = nothing, ub = nothing)
    @test !SciMLBase.allowsbounds(init(unbounded).alg)
    @test NonlinearSolveBase.initialization_alg(prob, AutoForwardDiff()).alg.algs ==
        FastShortcutBoundedPolyalg(autodiff = AutoForwardDiff()).algs
end

@testset "Bounded caches reinitialize parameters and retain stages" begin
    prob = NonlinearLeastSquaresProblem((u, p) -> u .- p, [0.5, 0.5], [2.0, -1.0]; lb = 0.0, ub = 1.0)
    cache = init(prob, FastShortcutBoundedPolyalg())
    @test solve!(cache).u ≈ [1.0, 0.0]
    caches = cache.caches
    reinit!(cache; u0 = [0.5, 0.5], p = [-1.0, 2.0], retain_best = true)
    @test cache.caches === caches
    @test solve!(cache).u ≈ [0.0, 1.0]
    reinit!(cache; u0 = [0.5, 0.5], p = [0.3, 0.7])
    for _ in 1:100
        step!(cache)
        cache.force_stop && break
    end
    @test SciMLBase.successful_retcode(cache.retcode)
    @test NonlinearSolveBase.get_u(cache) ≈ [0.3, 0.7]
end

@testset "Sparse and operator Jacobians" begin
    n = 20
    A = spdiagm(-1 => fill(-0.1, n - 1), 0 => fill(2.0, n), 1 => fill(-0.1, n - 1))
    target = fill(0.75, n)
    f!(r, u, p) = mul!(r, A, u - p)
    jac!(J, u, p) = copyto!(J, A)
    jvp!(w, v, u, p) = mul!(w, A, v)
    vjp!(w, v, u, p) = mul!(w, transpose(A), v)
    for matrix_free in (false, true)
        nf = NonlinearFunction(f!; jac = jac!, jac_prototype = copy(A), jvp = jvp!, vjp = vjp!)
        prob = NonlinearLeastSquaresProblem(nf, fill(0.1, n), target; lb = 0.0, ub = 1.0)
        alg = FastShortcutBoundedPolyalg(linsolve = matrix_free ? KrylovJL_LSMR() : nothing)
        cache = init(prob, alg; abstol = 1.0e-9)
        for child in cache.caches
            J = NonlinearSolveBase.reused_jacobian(child.jac_cache, child.u)
            @test matrix_free ? J isa SciMLOperators.AbstractSciMLOperator : J isa SparseMatrixCSC
        end
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ target atol = 1.0e-7
    end
end

@testset "Default initial guesses are projected without mutation" begin
    for constructor in (NonlinearProblem, NonlinearLeastSquaresProblem), cached in (false, true),
            alg in (nothing, FastShortcutBoundedPolyalg())
        u0 = [-2.0, 3.0]
        prob = constructor((u, p) -> u .- p, u0, [0.25, 0.75]; lb = 0.0, ub = 1.0)
        sol = cached ? solve!(init(prob, alg)) : solve(prob, alg)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [0.25, 0.75]
        @test u0 == [-2.0, 3.0]
        @test_throws ArgumentError init(prob, BoundedTrustRegion())
    end
end

@testset "Default bounded active-set sensitivities" begin
    solution(p) = solve(
        NonlinearLeastSquaresProblem(
            (u, p) -> u .- p,
            [0.5, 0.5], p; lb = 0.0, ub = 1.0
        )
    ).u
    @test ForwardDiff.jacobian(solution, [2.0, 0.25]) ≈ [0.0 0.0; 0.0 1.0]
end

@testset "Bounded default fallback and retained winner" begin
    for constructor in (NonlinearProblem, NonlinearLeastSquaresProblem)
        prob = constructor((u, p) -> u .- 5, zeros(2); lb = 0.0, ub = 10.0)
        alg = FastShortcutBoundedPolyalg()
        @test !SciMLBase.successful_retcode(solve(prob, alg.algs[1]; maxiters = 1))
        sol = solve(prob; maxiters = 1)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [5.0, 5.0]
        cache = init(prob, alg; maxiters = 1)
        @test SciMLBase.successful_retcode(solve!(cache))
        @test cache.best == 2
        reinit!(cache; u0 = zeros(2), retain_best = true)
        @test cache.current == 2
        @test SciMLBase.successful_retcode(solve!(cache))
    end
end

@testset "Initialize bounded default in physical coordinates" begin
    initprob = NonlinearProblem((u, p) -> u .- 0.75, [0.5]; lb = 0.0, ub = 1.0)
    calls = Ref(0)
    update_init! = (prob, context) -> (calls[] += 1; nothing)
    initdata = SciMLBase.OverrideInitData(initprob, update_init!, sol -> sol.u, (_, sol) -> 0.75)
    residual(u, p) = (p == 0.75 || error("initializer has not run"); u .- p)
    nf = NonlinearFunction(residual; initialization_data = initdata)
    for constructor in (NonlinearProblem, NonlinearLeastSquaresProblem), cached in (false, true)
        prob = constructor(nf, [0.1], 0.0; lb = 0.0, ub = 1.0)
        before = calls[]
        sol = cached ? solve!(init(prob)) : solve(prob)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [0.75]
        @test calls[] == before + 1
    end
end

@testset "Bounded auxiliary initialization projects updated guesses" begin
    for constructor in (NonlinearProblem, NonlinearLeastSquaresProblem),
            start in (-0.5, 1.5), cached in (false, true)
        initprob = constructor((u, p) -> u .- 0.75, [0.5]; lb = 0.0, ub = 1.0)
        update_init! = (prob, context) -> (prob.u0 .= start; nothing)
        initdata = SciMLBase.OverrideInitData(initprob, update_init!, sol -> sol.u, (_, sol) -> 0.75)
        nf = NonlinearFunction((u, p) -> u .- p; initialization_data = initdata)
        prob = constructor(nf, [0.1], 0.0; lb = 0.0, ub = 1.0)
        sol = cached ? solve!(init(prob)) : solve(prob)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [0.75]
        @test initprob.u0 == [start]
    end
end

@testset "Bounded default finite differences" begin
    lb, ub = [0.0, 0.0, 0.5], [1.0, 1.0, 0.5]
    f! = function (r, u, p)
        @test all(lb .<= u .<= ub)
        r .= u .- p
    end
    for representation in (:dense, :sparse, :operator)
        prototype = representation === :sparse ? spdiagm(0 => ones(3)) : nothing
        nf = NonlinearFunction(f!; jac_prototype = prototype)
        prob = NonlinearLeastSquaresProblem(nf, [1.0, 0.0, 0.5], [2.0, 0.25, -1.0]; lb, ub)
        alg = FastShortcutBoundedPolyalg(
            autodiff = AutoFiniteDiff(),
            linsolve = representation === :operator ? KrylovJL_LSMR() : nothing
        )
        for cached in (false, true)
            sol = cached ? solve!(init(prob, alg)) : solve(prob, alg)
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ [1.0, 0.25, 0.5]
        end
    end
end

@testset "Default bounded correctors use compatible stages" begin
    H(u, previous, p, cache) = u
    local_alg = FastShortcutBoundedPolyalg(; must_support_postcondition = true)
    for constructor in (NonlinearProblem, NonlinearLeastSquaresProblem)
        prob = constructor((u, p) -> u .- 5, zeros(2); lb = 0.0, ub = 10.0)
        cache = init(prob; postcondition = H, maxiters = 1)
        @test length(cache.alg.alg.algs) == 1
        @test NonlinearSolveBase.supports_postcondition(cache.alg)
        local_cache = init(prob, local_alg; postcondition = H, maxiters = 1)
        @test !SciMLBase.successful_retcode(solve!(local_cache))
        @test !SciMLBase.successful_retcode(
            solve(prob, local_alg; postcondition = H, maxiters = 1)
        )
        @test_throws ErrorException init(prob, BoundedGaussNewton(); postcondition = H)
    end
end

@testset "Bounded default respects NoInit" begin
    initprob = NonlinearProblem((u, p) -> u .- 0.75, [0.5]; lb = 0.0, ub = 1.0)
    initdata = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, (_, sol) -> 0.75)
    nf = NonlinearFunction((u, p) -> u .- p; initialization_data = initdata)
    for constructor in (NonlinearProblem, NonlinearLeastSquaresProblem), cached in (false, true)
        prob = constructor(nf, [0.1], 0.25; lb = 0.0, ub = 1.0)
        sol = cached ? solve!(init(prob; initializealg = SciMLBase.NoInit())) :
            solve(prob; initializealg = SciMLBase.NoInit())
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [0.25]
    end
end
