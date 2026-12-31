using NonlinearSolve, NonlinearSolveBase, SciMLBase, SciMLStructures
using ForwardDiff, LinearAlgebra, PolyesterForwardDiff, SparseArrays, StaticArrays
using Test

@testset "Heterogeneous and cyclic Dict lifting during reinit!" begin
    D = ForwardDiff.Dual{ForwardDiff.Tag{:lift_het, Float64}, Float64, 1}
    d = D(3.0, ForwardDiff.Partials((1.0,)))

    tmpl_het = Dict{Symbol, Union{String, D}}(:a => d, :label => "hello")
    prob_het = NonlinearProblem{false}((u, p) -> [u[1] - p[:a]], [1.0], tmpl_het)
    cache_het = init(prob_het, Broyden())
    solve!(cache_het)
    reinit!(cache_het; p = Dict{Symbol, Union{String, Float64}}(:a => 4.0, :extra => "world"))
    sol_het = solve!(cache_het)
    @test ForwardDiff.value(sol_het.u[1]) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_het.u[1], 1) == 0.0

    tmpl_sym = Dict{Symbol, Union{String, D}}(:label => "hello", :a => d)
    prob_sym = NonlinearProblem{false}((u, p) -> [u[1] - (haskey(p, :b) ? p[:b] : p[:a])], [1.0], tmpl_sym)
    cache_sym = init(prob_sym, Broyden())
    solve!(cache_sym)
    reinit!(cache_sym; p = Dict{Symbol, Union{String, Float64}}(:label => "hi", :b => 5.0))
    sol_sym = solve!(cache_sym)
    @test ForwardDiff.value(sol_sym.u[1]) ≈ 5.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sym.u[1], 1) == 0.0

    # `SciMLBase.anyeltypedual(::AbstractDict)` has no cycle guard upstream, so test cyclic
    # Dict lifting directly through `_lift_to_dual_p` rather than `init`.
    fd_ext = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    cyc_d = Dict{Symbol, Union{Float64, D, AbstractDict}}(:a => d)
    cyc_d[:self] = cyc_d
    cyc_p = Dict{Symbol, Union{Float64, AbstractDict}}(:a => 4.0)
    cyc_p[:self] = cyc_p
    lifted_cyc = fd_ext._lift_to_dual_p(cyc_d, cyc_p)
    @test lifted_cyc isa typeof(cyc_d)
    @test ForwardDiff.value(lifted_cyc[:a]) === 4.0
    @test ForwardDiff.partials(lifted_cyc[:a], 1) === 0.0
    @test lifted_cyc[:self] === lifted_cyc
end

@testset "Flat Dual parameters fall back cleanly without legacy hijack" begin
    # Repro A: captured Dual with flat p = [x]
    for run in (
            p -> only(solve(p).u),
            p -> only(solve!(init(p)).u),
            p -> only(solve(p, FastShortcutNonlinearPolyalg()).u),
            p -> only(solve(p, NewtonRaphson()).u),
            p -> only(solve!(init(p, NewtonRaphson())).u),
            p -> only(solve(p, Broyden()).u),
            p -> only(solve(p, DFSane()).u),
            p -> only(solve(p, SimpleNewtonRaphson()).u),
        )
        d = ForwardDiff.derivative(2.0) do x
            f(u, p) = u .^ 2 .- p .- x
            prob = NonlinearProblem{false}(f, [1.0 + zero(x)], [x])
            return run(prob)
        end
        @test d ≈ 0.5 atol = 1.0e-10
    end

    # Repro B: complex state with analytic Jacobian and flat p = [x]
    f_c(u, p) = [u[1] - p[1]]
    jac_c(u, p) = reshape([one(u[1])], 1, 1)
    for run in (
            p -> real(only(solve(p).u)),
            p -> real(only(solve!(init(p)).u)),
            p -> real(only(solve(p, NewtonRaphson()).u)),
            p -> real(only(solve!(init(p, NewtonRaphson())).u)),
        )
        d = ForwardDiff.derivative(2.0) do x
            prob = NonlinearProblem(NonlinearFunction(f_c; jac = jac_c), [1.0 + 1.0im], [x])
            return run(prob)
        end
        @test d ≈ 1.0 atol = 1.0e-10
    end

    # Repro C: postcondition capturing Dual with flat p = [x]
    d_post = ForwardDiff.derivative(2.0) do x
        f(u, p) = u .- p
        post(u_new, u_old, p, cache) = u_new .+ x
        prob = NonlinearProblem{false}(f, [1.0], [x]; postcondition = post)
        return only(solve(prob).u)
    end
    @test d_post isa Float64
    @test d_post ≈ 2.0 atol = 1.0e-10
end

@testset "Postcondition sensitivities honor cache, Transformed bounds, and support" begin
    # Case 3a: cache === nothing (initial guess) vs cache !== nothing (iterate commit)
    f(u, p) = u .- p.a
    post_clamp(u_new, u_old, p, cache) =
        cache === nothing ? clamp.(u_new, 0.0, 1.0) : clamp.(u_new, 0.0, 10.0)
    for alg in (NewtonRaphson(), Broyden())
        for run in (
                prob -> only(solve(prob, alg; postcondition = post_clamp).u),
                prob -> only(solve!(init(prob, alg; postcondition = post_clamp)).u),
            )
            d = ForwardDiff.derivative(3.0) do x
                return run(NonlinearProblem{false}(f, [5.0], (; a = [x])))
            end
            @test d ≈ 1.0 atol = 1.0e-10
        end
    end

    # Verify documented cache accessors work on the postcondition sensitivity cache
    saw_cache = Ref(false)
    function post_access(u_new, u_old, p, cache)
        if cache !== nothing
            @test NonlinearSolveBase.get_u(cache) !== nothing
            @test NonlinearSolveBase.get_fu(cache) !== nothing
            @test NonlinearSolveBase.get_nsteps(cache) >= 0
            @test NonlinearSolveBase.get_abstol(cache) !== nothing
            @test NonlinearSolveBase.get_reltol(cache) !== nothing
            saw_cache[] = true
        end
        return u_new
    end
    d_acc = ForwardDiff.derivative(3.0) do x
        return only(
            solve(
                NonlinearProblem{false}(f, [1.0], (; a = [x])),
                NewtonRaphson(); postcondition = post_access,
            ).u
        )
    end
    @test saw_cache[]
    @test d_acc ≈ 1.0 atol = 1.0e-10

    # Case 3b: PostconditionSpace.Transformed with native-bounded BoundedTrustRegion()
    f_rd(u, p) = [u[1] - p.a, 0.0]
    jac_rd(u, p) = [1.0 0.0; 0.0 0.0]
    post_tr = NonlinearSolveBase.PostconditionSpecifier(
        (u_new, u_old, p, cache) -> [u_new[1], 2 * p.a];
        space = NonlinearSolveBase.PostconditionSpace.Transformed,
    )
    d_btr = ForwardDiff.derivative(3.0) do x
        prob = NonlinearProblem(
            NonlinearFunction(f_rd; jac = jac_rd), [1.0, 1.0], (; a = x);
            lb = [0.0, 0.0], ub = [10.0, 10.0],
        )
        return solve(prob, BoundedTrustRegion(); postcondition = post_tr).u[2]
    end
    @test d_btr ≈ 2.0 atol = 1.0e-10

    # Case 3c: Unsupported postcondition with Silent verbosity leaves sensitivity untouched
    post_shift(u_new, u_old, p, cache) = [u_new[1] + 5 * p.a]
    v_silent = NonlinearVerbosity(
        unsupported_postcondition = NonlinearSolveBase.SciMLLogging.Silent()
    )
    d_s = ForwardDiff.derivative(3.0) do x
        return only(
            solve(
                NonlinearProblem{false}((u, p) -> [u[1] - p.a], [1.0], (; a = x)),
                SimpleNewtonRaphson(); postcondition = post_shift, verbose = v_silent,
            ).u
        )
    end
    @test d_s ≈ 1.0 atol = 1.0e-10
end

@testset "reinit! lifts plain arrays into SubArray and PermutedDimsArray templates" begin
    d = ForwardDiff.Dual{:lift_view}(3.0, 1.0)
    for (a_tmpl, p_plain, f_view) in (
            (view([d], 1:1), (; a = [4.0]), (u, p) -> u .- p.a),
            (view([d, d], :), (; a = [4.0, 5.0]), (u, p) -> u .- p.a),
            (view([d d; d d], 1, :), (; a = [4.0, 5.0]), (u, p) -> u .- p.a),
            (PermutedDimsArray([d d], (2, 1)), (; a = reshape([4.0, 5.0], 2, 1)), (u, p) -> u .- vec(p.a)),
        )
        u0 = fill(1.0, length(a_tmpl))
        prob = NonlinearProblem{false}(f_view, u0, (; a = a_tmpl))
        cache = init(prob, Broyden())
        solve!(cache)
        reinit!(cache; p = p_plain)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test ForwardDiff.value.(sol.u) ≈ vec(p_plain.a) atol = 1.0e-10
        @test all(iszero, ForwardDiff.partials.(sol.u, 1))
        @test typeof(cache.p.a) === typeof(a_tmpl)

        reinit!(cache; p = cache.values_p)
        sol2 = solve!(cache)
        @test SciMLBase.successful_retcode(sol2)
        @test typeof(cache.p.a) === typeof(a_tmpl)
    end
end

@testset "BigFloat SVector Dual parameters preserve StaticArray type" begin
    deriv = ForwardDiff.derivative(big(2.0)) do x
        p = SVector{2}(x, 2x)
        function f_sv(u, p)
            p isa SVector || error("expected SVector, got $(typeof(p))")
            return u .- p
        end
        return solve(
            NonlinearProblem{false}(f_sv, SVector{2}(big(1.0), big(1.0)), p),
            SimpleNewtonRaphson(),
        ).u
    end
    @test deriv isa SVector{2, BigFloat}
    @test deriv ≈ SVector{2, BigFloat}(big(1.0), big(2.0)) atol = big(1.0e-30)
end

@testset "Dual u0 with untyped Symbol-tagged Dual container in p" begin
    D_u = ForwardDiff.Dual{ForwardDiff.Tag{:u0_untyped, Float64}, Float64, 1}
    d_sym = ForwardDiff.Dual{:sym_untyped}(2.0, 1.0)
    p = Any[d_sym]
    prob = NonlinearProblem{false}((u, p) -> [u[1] - p[1]], [D_u(1.0, ForwardDiff.Partials((1.0,)))], p)
    sol = solve(prob, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test ForwardDiff.value(ForwardDiff.value(sol.u[1])) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(sol.u[1], 1)) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(sol.u[1]), 1) ≈ 0.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(sol.u[1], 1), 1) ≈ 0.0 atol = 1.0e-10
end

@testset "Nested Dual u0 kernel partials preserve vanishing-primal inner derivatives" begin
    f_rd(u, p) = [u[1] - p, 0.0]
    f_rd_nt(u, p) = [u[1] - p.a, 0.0]
    jac_rd(u, p) = [1.0 0.0; 0.0 0.0]

    for (fn, wrap) in ((f_rd, identity), (f_rd_nt, x -> (; a = x)))
        for (alg, use_init) in (
                (NewtonRaphson(), false), (NewtonRaphson(), true), (Broyden(), false),
            )
            run_sol(prob) = use_init ? solve!(init(prob, alg)) : solve(prob, alg)
            g(x) = run_sol(
                NonlinearProblem(NonlinearFunction(fn; jac = jac_rd), [1.0, 0.5 * x^2], wrap(x))
            ).u[2]
            d2_single = ForwardDiff.derivative(a -> ForwardDiff.derivative(g, a), 0.0)
            @test d2_single ≈ 1.0 atol = 1.0e-10

            d2_mixed = ForwardDiff.derivative(0.0) do a
                ForwardDiff.derivative(1.0) do b
                    run_sol(
                        NonlinearProblem(NonlinearFunction(fn; jac = jac_rd), [b, a * b], wrap(b))
                    ).u[2]
                end
            end
            @test d2_mixed ≈ 1.0 atol = 1.0e-10
        end
    end
end

@testset "alias_u0 on native cache preserves initial u0 kernel partials" begin
    f_nlrd(u, p) = [u[1]^2 + u[2] - p.a, 0.0]
    jac_nlrd(u, p) = [2 * u[1] 1.0; 0.0 0.0]

    spec(v) = SciMLBase.NonlinearAliasSpecifier(alias_u0 = v)
    d_ref = ForwardDiff.derivative(0.0) do x
        u0 = [1.0 + 3.0 * x, 1.0 + 2.0 * x]
        prob = NonlinearProblem(NonlinearFunction(f_nlrd; jac = jac_nlrd), u0, (; a = 5.0 + x))
        return solve(prob, NewtonRaphson(); alias = spec(false)).u
    end
    for use_alias in (false, true)
        d_solve = ForwardDiff.derivative(0.0) do x
            u0 = [1.0 + 3.0 * x, 1.0 + 2.0 * x]
            prob = NonlinearProblem(NonlinearFunction(f_nlrd; jac = jac_nlrd), u0, (; a = 5.0 + x))
            sol = solve(prob, NewtonRaphson(); alias = spec(use_alias))
            use_alias && @test sol.u === u0
            return sol.u
        end
        d_init = ForwardDiff.derivative(0.0) do x
            u0 = [1.0 + 3.0 * x, 1.0 + 2.0 * x]
            prob = NonlinearProblem(NonlinearFunction(f_nlrd; jac = jac_nlrd), u0, (; a = 5.0 + x))
            sol = solve!(init(prob, NewtonRaphson(); alias = spec(use_alias)))
            use_alias && @test sol.u === u0
            return sol.u
        end
        @test d_solve ≈ d_ref atol = 1.0e-10
        @test d_init ≈ d_ref atol = 1.0e-10
    end
end

@testset "Postcondition cache accessors succeed when polyalgorithm hits MaxIters" begin
    function post_access(u_new, u_old, p, cache)
        if cache !== nothing
            @test NonlinearSolveBase.get_u(cache) !== nothing
            @test NonlinearSolveBase.get_fu(cache) !== nothing
            @test NonlinearSolveBase.get_nsteps(cache) >= 0
            @test NonlinearSolveBase.get_abstol(cache) !== nothing
            @test NonlinearSolveBase.get_reltol(cache) !== nothing
        end
        return clamp.(u_new, -10.0, 10.0)
    end
    prob = NonlinearProblem{false}(
        (u, p) -> u .^ 2 .+ p.a, [1.0], (; a = [ForwardDiff.Dual{:poly_post}(2.0, 1.0)])
    )
    sol_solve = solve(prob; maxiters = 2, postcondition = post_access)
    sol_init = solve!(init(prob; maxiters = 2, postcondition = post_access))
    @test sol_solve.retcode == SciMLBase.ReturnCode.MaxIters
    @test sol_init.retcode == SciMLBase.ReturnCode.MaxIters
    @test ForwardDiff.value.(sol_init.u) ≈ ForwardDiff.value.(sol_solve.u) atol = 1.0e-10
end

@testset "nonlinearsolve_forwarddiff_solve handles Interval errors and Dual-only bounds" begin
    struct UnstripIntervalParam{T}
        x::T
    end
    prob_iv = IntervalNonlinearProblem{false}(
        (t, p) -> t^2 - p.x, (0.0, 3.0), UnstripIntervalParam(ForwardDiff.Dual{:t}(2.0, 1.0))
    )
    @test_throws ArgumentError NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(prob_iv, Brent())

    prob_b = NonlinearProblem{false}(
        (u, p) -> u .- p, [1.0], [3.0]; lb = [0.0], ub = [ForwardDiff.Dual{:tb}(1.5, 1.0)]
    )
    sol, partials = NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(prob_b, BoundedTrustRegion())
    @test only(sol.u) ≈ 1.5 atol = 1.0e-10
    @test partials isa Vector{ForwardDiff.Partials{1, Float64}}
    @test partials[1][1] ≈ 1.0 atol = 1.0e-10
end

@testset "Native cache postcondition reading get_u and get_fu avoids tag mismatch" begin
    f_iip!(du, u, p) = (du[1] = u[1]^2 - p.a; nothing)
    function post_iip!(u_new, u_prev, p, cache)
        if cache !== nothing
            u_new .+= 0.0 .* NonlinearSolveBase.get_u(cache) .+
                0.0 .* NonlinearSolveBase.get_fu(cache)
        end
        return nothing
    end
    d_iip = ForwardDiff.derivative(4.0) do x
        prob = NonlinearProblem(f_iip!, [1.0], (; a = x))
        return solve!(init(prob, NewtonRaphson(); postcondition = post_iip!)).u[1]
    end
    @test d_iip isa Float64
    @test d_iip ≈ 0.25 atol = 1.0e-10

    f_oop(u, p) = [u[1]^2 - p.a]
    post_oop(u_in, u_old, p, cache) =
        cache === nothing ? u_in :
        u_in .+ 0.0 .* NonlinearSolveBase.get_u(cache) .+
        0.0 .* NonlinearSolveBase.get_fu(cache)
    d_oop_solve = ForwardDiff.derivative(4.0) do x
        return solve(NonlinearProblem{false}(f_oop, [1.0], (; a = x)), NewtonRaphson(); postcondition = post_oop).u[1]
    end
    d_oop_init = ForwardDiff.derivative(4.0) do x
        return solve!(init(NonlinearProblem{false}(f_oop, [1.0], (; a = x)), NewtonRaphson(); postcondition = post_oop)).u[1]
    end
    @test d_oop_solve isa Float64
    @test d_oop_init isa Float64
    @test d_oop_solve ≈ 0.25 atol = 1.0e-10
    @test d_oop_init ≈ 0.25 atol = 1.0e-10
end

using SparseArrays: sparse
using LinearSolve: KrylovJL_GMRES, KLUFactorization, UMFPACKFactorization

@testset "init+solve! disables native Dual stepping for custom linsolve and jac_prototype" begin

    f!(du, u, p) = (du[1] = u[1]^2 - p.a; du[2] = u[2]^2 - 2 * p.a; nothing)
    jac!(J, u, p) = (J[1, 1] = 2 * u[1]; J[2, 2] = 2 * u[2]; nothing)

    for alg in (
            NewtonRaphson(; linsolve = KrylovJL_GMRES()),
            TrustRegion(; linsolve = KrylovJL_GMRES()),
        )
        d = ForwardDiff.derivative(4.0) do x
            return solve!(init(NonlinearProblem(f!, [1.0, 1.0], (; a = x)), alg)).u[1]
        end
        @test d ≈ 0.25 atol = 1.0e-8
    end

    jproto = sparse([1.0 0.0; 0.0 1.0])
    for alg in (
            NewtonRaphson(; linsolve = KLUFactorization()),
            NewtonRaphson(; linsolve = UMFPACKFactorization()),
        )
        d = ForwardDiff.derivative(4.0) do x
            prob = NonlinearProblem(
                NonlinearFunction(f!; jac = jac!, jac_prototype = copy(jproto)),
                [1.0, 1.0], (; a = x),
            )
            return solve!(init(prob, alg)).u[1]
        end
        @test d ≈ 0.25 atol = 1.0e-10
    end

    d_dense = ForwardDiff.derivative(4.0) do x
        prob = NonlinearProblem(
            NonlinearFunction(f!; jac = jac!, jac_prototype = zeros(Float64, 2, 2)),
            [1.0, 1.0], (; a = x),
        )
        return solve!(init(prob, NewtonRaphson())).u[1]
    end
    @test d_dense ≈ 0.25 atol = 1.0e-10
end

@testset "Nested Symbol-tag postcondition reading get_u and get_fu avoids DualMismatchError" begin
    D_in = ForwardDiff.Dual{:inner_sym, Float64, 1}
    D_out = ForwardDiff.Dual{:outer_sym, D_in, 1}
    b = D_out(
        D_in(2.0, ForwardDiff.Partials((0.0,))),
        ForwardDiff.Partials((D_in(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    post_oop(u_new, u_old, p, cache) =
        cache === nothing ? u_new :
        u_new .+ 0.0 .* NonlinearSolveBase.get_u(cache) .+
        0.0 .* NonlinearSolveBase.get_fu(cache)
    function post_iip!(u_new, u_prev, p, cache)
        if cache !== nothing
            u_new .+= 0.0 .* NonlinearSolveBase.get_u(cache) .+
                0.0 .* NonlinearSolveBase.get_fu(cache)
        end
        return nothing
    end
    f_oop(u, p) = [u[1]^2 - p.b]
    f_iip!(du, u, p) = (du[1] = u[1]^2 - p.b; nothing)
    prob_oop = NonlinearProblem{false}(f_oop, [1.0], (; b))
    prob_iip = NonlinearProblem(f_iip!, [1.0], (; b))

    for (prob, post) in ((prob_oop, post_oop), (prob_iip, post_iip!))
        for run in (
                p -> solve(p, NewtonRaphson(); postcondition = post),
                p -> solve!(init(p, NewtonRaphson(); postcondition = post)),
            )
            sol = run(prob)
            @test SciMLBase.successful_retcode(sol)
            u1 = sol.u[1]
            @test ForwardDiff.value(ForwardDiff.value(u1)) ≈ sqrt(2.0) atol = 1.0e-10
            @test ForwardDiff.partials(ForwardDiff.value(u1), 1) ≈ 0.0 atol = 1.0e-10
            @test ForwardDiff.value(ForwardDiff.partials(u1, 1)) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
            @test ForwardDiff.partials(ForwardDiff.partials(u1, 1), 1) ≈ 0.0 atol = 1.0e-10
        end
    end
end

@testset "reinit! with Dual u0 on primal-u0-initialized cache" begin
    f_rd!(du, u, p) = (du[1] = u[1]^2 - p.a[1]; du[2] = zero(du[1]); nothing)
    T = typeof(ForwardDiff.Tag(identity, Float64))
    D = ForwardDiff.Dual{T, Float64, 1}
    d(x, v) = D(x, ForwardDiff.Partials((v,)))

    prob_init = NonlinearProblem(f_rd!, [1.5, 2.0], (; a = [d(4.0, 1.0)]))
    new_u0 = [d(1.5, 0.0), d(3.0, 7.0)]
    new_p = (; a = [d(9.0, 1.0)])
    primal_u0 = [1.5, 3.0]

    for alg in (NewtonRaphson(), Broyden(), Klement(), DFSane(), nothing)
        cache = init(prob_init, alg)
        solve!(cache)
        reinit!(cache, new_u0; p = new_p)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        u1_val = ForwardDiff.value(sol.u[1])
        @test abs(u1_val) ≈ 3.0 atol = 1.0e-10
        @test ForwardDiff.partials(sol.u[1], 1) ≈ 1 / (2 * u1_val) atol = 1.0e-10
        @test ForwardDiff.value(sol.u[2]) ≈ 3.0 atol = 1.0e-10
        @test ForwardDiff.partials(sol.u[2], 1) ≈ 7.0 atol = 1.0e-10

        reinit!(cache, primal_u0; p = new_p)
        sol_primal = solve!(cache)
        @test SciMLBase.successful_retcode(sol_primal)
        @test ForwardDiff.partials(sol_primal.u[2], 1) ≈ 0.0 atol = 1.0e-10
    end

    prob_sc = NonlinearProblem{false}((u, p) -> zero(u) + zero(p.a), 1.0, (; a = d(4.0, 1.0)))
    c_sc = init(prob_sc, NewtonRaphson())
    solve!(c_sc)
    reinit!(c_sc, d(2.0, 5.0); p = (; a = d(9.0, 1.0)))
    sol_sc = solve!(c_sc)
    @test SciMLBase.successful_retcode(sol_sc)
    @test ForwardDiff.value(sol_sc.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sc.u, 1) ≈ 5.0 atol = 1.0e-10
end

@testset "Complex{Dual} parameters" begin
    f_nt(u, p) = [u[1]^2 + u[2]^2 - real(p.c), u[1] - u[2] - imag(p.c)]
    f_nt!(du, u, p) = (du[1] = u[1]^2 + u[2]^2 - real(p.c); du[2] = u[1] - u[2] - imag(p.c); nothing)
    f_bare(u, p) = [u[1]^2 + u[2]^2 - real(p), u[1] - u[2] - imag(p)]
    f_ntv(u, p) = [u[1]^2 + u[2]^2 - real(p.c[1]), u[1] - u[2] - imag(p.c[1])]
    f_dict(u, p) = [u[1]^2 + u[2]^2 - real(p[:c]), u[1] - u[2] - imag(p[:c])]
    expected = [1 / 6, 1 / 6]

    for alg in (NewtonRaphson(), Broyden(), SimpleNewtonRaphson())
        g_nt = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_nt, [2.0, 1.0], (; c = Complex(x, one(x)))), alg).u
        end
        g_bare = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_bare, [2.0, 1.0], Complex(x, one(x))), alg).u
        end
        g_ntv = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_ntv, [2.0, 1.0], (; c = [Complex(x, one(x))])), alg).u
        end
        g_iip = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{true}(f_nt!, [2.0, 1.0], (; c = Complex(x, one(x)))), alg).u
        end
        g_svec = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_nt, SA[2.0, 1.0], (; c = Complex(x, one(x)))), alg).u
        end
        g_dict = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_dict, [2.0, 1.0], Dict(:c => Complex(x, one(x)))), alg).u
        end
        @test g_nt ≈ expected atol = 1.0e-10
        @test g_bare ≈ expected atol = 1.0e-10
        @test g_ntv ≈ expected atol = 1.0e-10
        @test g_iip ≈ expected atol = 1.0e-10
        @test g_svec ≈ expected atol = 1.0e-10
        @test g_dict ≈ expected atol = 1.0e-10
    end

    # Dict cache reinit! with primal ComplexF64 parameter lifts cleanly
    T = typeof(ForwardDiff.Tag(identity, Float64))
    D = ForwardDiff.Dual{T, Float64, 1}
    d_x = D(5.0, ForwardDiff.Partials((1.0,)))
    c_dict = init(NonlinearProblem{false}(f_dict, [2.0, 1.0], Dict(:c => Complex(d_x, one(d_x)))), NewtonRaphson())
    sol1 = solve!(c_dict)
    @test ForwardDiff.partials.(sol1.u, 1) ≈ expected atol = 1.0e-10
    reinit!(c_dict; p = Dict(:c => Complex(5.0, 1.0)))
    sol2 = solve!(c_dict)
    @test ForwardDiff.partials.(sol2.u, 1) ≈ [0.0, 0.0] atol = 1.0e-10

    # Nested AD through Complex{Dual}
    g_nested = ForwardDiff.derivative(5.0) do x
        ForwardDiff.derivative(1.0) do y
            solve(
                NonlinearProblem{false}(f_nt, [2.0, 1.0], (; c = Complex(x, y))),
                NewtonRaphson(),
            ).u[1]
        end
    end
    # u1 = (y + sqrt(2x - y^2))/2 => du1/dy = 1/2 - y / (2*sqrt(2x-y^2))
    # d/dx(du1/dy) = y / (2 * (2x - y^2)^(3/2))
    expected_nested = 1.0 / (2 * (2 * 5.0 - 1.0^2)^(3 / 2))
    @test g_nested ≈ expected_nested atol = 1.0e-10
end

@testset "SimpleNonlinearSolve NonlinearProblem conditioning with Dual p" begin
    H!(u_out, u, p, cache) = (u_out .= u .+ 0.0 .* p; u_out)
    f!(du, u, p) = (du .= u .^ 2 .- p; nothing)
    verb = NonlinearVerbosity(unsupported_postcondition = NonlinearSolveBase.SciMLLogging.Silent())

    d_imm = ForwardDiff.derivative(4.0) do a
        prob = SciMLBase.ImmutableNonlinearProblem{true}(f!, [1.0], [a])
        only(solve(prob, SimpleNewtonRaphson(); postcondition = H!, verbose = verb).u)
    end
    d_nl = ForwardDiff.derivative(4.0) do a
        prob = NonlinearProblem{true}(f!, [1.0], [a])
        only(solve(prob, SimpleNewtonRaphson(); postcondition = H!, verbose = verb).u)
    end
    @test d_imm ≈ 0.25 atol = 1.0e-10
    @test d_nl ≈ 0.25 atol = 1.0e-10
end

import SymbolicIndexingInterface
@testset "Symbolic Dict parameter override with Dual values" begin
    sc = SymbolicIndexingInterface.SymbolCache([:u], [:a, :b])
    fn = NonlinearFunction((u, p) -> [u[1]^2 - p[1] - p[2]]; sys = sc)
    prob = NonlinearProblem(fn, [1.0], [1.0, 2.0])
    expected = 1 / (2 * sqrt(5.0))

    for run in (
            p -> only(solve(prob, NewtonRaphson(); p).u),
            p -> only(solve!(init(prob, NewtonRaphson(); p)).u),
            p -> only(solve(prob, SimpleNewtonRaphson(); p).u),
            p -> only(solve(prob, Broyden(); p).u),
        )
        g = ForwardDiff.derivative(a -> run(Dict(:a => a)), 3.0)
        @test g ≈ expected atol = 1.0e-10
    end

    g_u0 = ForwardDiff.derivative(3.0) do a
        only(solve(prob, NewtonRaphson(); u0 = [2.0], p = Dict(:a => a)).u)
    end
    @test g_u0 ≈ expected atol = 1.0e-10

    # Non-symbolic Dict prob.p continues to replace by key
    prob_d = NonlinearProblem((u, p) -> [u[1]^2 - p[:a]], [1.0], Dict(:a => 2.0))
    g_d = ForwardDiff.derivative(4.0) do a
        only(solve(prob_d, NewtonRaphson(); p = Dict(:a => a)).u)
    end
    @test g_d ≈ 0.25 atol = 1.0e-10
end

@testset "Zero-partial Dual parameters and states" begin
    d0 = ForwardDiff.Dual{:z}(2.0)
    expected = sqrt(2.0)

    sol_sc_p = solve(NonlinearProblem((u, p) -> [u[1]^2 - p], [1.0], d0), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_sc_p)
    @test sol_sc_p.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_sc_p.u[1]) ≈ expected atol = 1.0e-10

    sol_vec_p = solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], [d0]), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_vec_p)
    @test sol_vec_p.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_vec_p.u[1]) ≈ expected atol = 1.0e-10

    sol_nt_p = solve(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (; a = d0)), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_nt_p)
    @test sol_nt_p.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_nt_p.u[1]) ≈ expected atol = 1.0e-10

    c_z = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (; a = d0)), NewtonRaphson())
    sol_init_z = solve!(c_z)
    @test SciMLBase.successful_retcode(sol_init_z)
    @test sol_init_z.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_init_z.u[1]) ≈ expected atol = 1.0e-10

    sol_simple = solve(NonlinearProblem((u, p) -> u^2 - p, 1.0, d0), SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(sol_simple)
    @test sol_simple.u isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_simple.u) ≈ expected atol = 1.0e-10

    sol_u0_only = solve(NonlinearProblem((u, p) -> [u[1]^2 - p], [d0], 2.0), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_u0_only)
    @test sol_u0_only.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_u0_only.u[1]) ≈ expected atol = 1.0e-10

    g_empty = ForwardDiff.gradient(Float64[]) do θ
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - 2.0], [1.0], θ), NewtonRaphson()).u)
    end
    @test g_empty == Float64[]
end

@testset "Symbolic u0 overrides and primal partial symbolic p overrides with Duals" begin
    sc = SymbolicIndexingInterface.SymbolCache([:x], [:a, :b])
    fn = NonlinearFunction{true}((du, u, p) -> (du[1] = u[1]^2 - p[1] - p[2]; nothing); sys = sc)
    prob = NonlinearProblem(fn, [1.0], [1.0, 1.0])
    expected_1a = 1 / (2 * sqrt(3.0))
    expected_1b = 1 / (2 * sqrt(5.0))

    # Symbolic u0 override with Dual p (solve & init)
    @test ForwardDiff.derivative(
        a -> only(solve(prob, NewtonRaphson(); u0 = [:x => 1.5], p = [a, 1.0]).u), 2.0
    ) ≈ expected_1a atol = 1.0e-10
    @test ForwardDiff.derivative(
        a -> only(solve(prob, Broyden(); u0 = Dict(:x => 1.5), p = Dict(:a => a)).u), 2.0
    ) ≈ expected_1a atol = 1.0e-10
    @test ForwardDiff.derivative(
        a -> only(solve!(init(prob, Broyden(); u0 = [:x => 1.5], p = [a, 1.0])).u), 2.0
    ) ≈ expected_1a atol = 1.0e-10

    # NLLS with symbolic u0 override and Dual p
    prob_nlls = NonlinearLeastSquaresProblem(fn, [1.0], [1.0, 1.0])
    @test ForwardDiff.derivative(
        a -> only(solve(prob_nlls, GaussNewton(); u0 = [:x => 1.5], p = [a, 1.0]).u), 2.0
    ) ≈ expected_1a atol = 1.0e-10

    # Symbolic u0 override with active Dual lower bound
    g_lb = ForwardDiff.derivative(2.0) do a
        prob_lb = NonlinearProblem(
            NonlinearFunction{false}((u, p) -> [u[1] - 1.0]; sys = sc),
            [1.0], [1.0, 1.0]; lb = [a],
        )
        only(solve(prob_lb, TrustRegion(); u0 = [:x => 2.5]).u)
    end
    @test g_lb ≈ 1.0 atol = 1.0e-10

    # Primal partial symbolic p override on Dual prob.p
    for (alg, p_ov) in (
            (NewtonRaphson(), Dict(:b => 3.0)),
            (Broyden(), Dict(:b => 3.0)),
            (Broyden(), [:b => 3.0]),
            (SimpleBroyden(), Dict(:b => 3.0)),
            (SimpleKlement(), Dict(:b => 3.0)),
            (SimpleDFSane(), Dict(:b => 3.0)),
        )
        g_s = ForwardDiff.derivative(2.0) do a
            prob_d = NonlinearProblem(fn, [1.0], [a, 1.0])
            only(solve(prob_d, alg; p = p_ov).u)
        end
        @test (alg isa SimpleDFSane ? abs(g_s) : g_s) ≈ expected_1b atol = 1.0e-10
    end
    g_i = ForwardDiff.derivative(2.0) do a
        prob_d = NonlinearProblem(fn, [1.0], [a, 1.0])
        only(solve!(init(prob_d, Broyden(); p = Dict(:b => 3.0))).u)
    end
    @test g_i ≈ expected_1b atol = 1.0e-10

    # Primal symbolic override replacing the only Dual parameter drops Dual cleanly
    g_replaced = ForwardDiff.derivative(2.0) do a
        prob_d = NonlinearProblem(fn, [1.0], [a, 1.0])
        only(solve(prob_d, NewtonRaphson(); p = Dict(:a => 3.0)).u)
    end
    @test g_replaced ≈ 0.0 atol = 1.0e-10
end

@testset "Nested Dual failing OverrideInitData preserves InitialFailure" begin
    Tag1 = typeof(ForwardDiff.Tag(:nested_init_1, Float64))
    Tag2 = typeof(ForwardDiff.Tag(:nested_init_2, Float64))
    d1 = ForwardDiff.Dual{Tag1}(2.0, 1.0)
    d2 = ForwardDiff.Dual{Tag2}(d1, ForwardDiff.Dual{Tag1}(1.0, 0.0))
    expected_u = ForwardDiff.Dual{Tag2}(
        ForwardDiff.Dual{Tag1}(1.0, 0.0), ForwardDiff.Dual{Tag1}(0.0, 0.0)
    )

    initprob = NonlinearProblem{false}((v, p) -> [v[1]^2 + 1.0], [1.0], (; a = d2))
    data = SciMLBase.OverrideInitData(
        initprob, (iprob, vp) -> remake(iprob; p = (; a = vp.p.a)), nothing,
        (vp, isol) -> (; a = vp.p.a),
    )

    fn_oop = NonlinearFunction{false}((u, p) -> [u[1]^2 - p.a]; initialization_data = data)
    prob_oop = NonlinearProblem(fn_oop, [1.0], (; a = d2))
    for alg in (NewtonRaphson(), Broyden(), DFSane(), nothing)
        sol_solve = solve(prob_oop, alg)
        @test sol_solve.retcode == SciMLBase.ReturnCode.InitialFailure
        @test sol_solve.u == [expected_u]
        sol_init = solve!(init(prob_oop, alg))
        @test sol_init.retcode == SciMLBase.ReturnCode.InitialFailure
        @test sol_init.u == [expected_u]
    end
    # SimpleNonlinearSolve defaults initializealg to NoInit(), so pass DefaultInit explicitly.
    sol_snr = solve(
        prob_oop, SimpleNewtonRaphson();
        initializealg = NonlinearSolveBase.NonlinearSolveDefaultInit(),
    )
    @test sol_snr.retcode == SciMLBase.ReturnCode.InitialFailure
    @test sol_snr.u == [expected_u]

    fn_iip = NonlinearFunction{true}(
        (du, u, p) -> (du[1] = u[1]^2 - p.a; nothing); initialization_data = data
    )
    prob_iip = NonlinearProblem(fn_iip, [1.0], (; a = d2))
    for alg in (NewtonRaphson(), Broyden())
        sol_solve = solve(prob_iip, alg)
        @test sol_solve.retcode == SciMLBase.ReturnCode.InitialFailure
        @test sol_solve.u == [expected_u]
        sol_init = solve!(init(prob_iip, alg))
        @test sol_init.retcode == SciMLBase.ReturnCode.InitialFailure
        @test sol_init.u == [expected_u]
    end
end

@testset "SteadyStateProblem explicit algorithms with Dual parameters" begin
    function rosen_ss!(du, u, p, t)
        a = p isa NamedTuple ? p.a : p[1]
        du[1] = a * (1 - u[1])
        du[2] = 10 * (u[2] - u[1]^2)
        return du
    end
    for pfn in (a -> [a], a -> (; a))
        for alg in (Broyden(), DFSane(), NewtonRaphson(), nothing)
            g = ForwardDiff.derivative(1.0) do a
                solve(SteadyStateProblem(rosen_ss!, [-1.2, 1.0], pfn(a)), alg; maxiters = 2000).u
            end
            @test g ≈ [0.0, 0.0] atol = 1.0e-10
        end
    end

    g_init = ForwardDiff.derivative(1.0) do a
        solve!(init(SteadyStateProblem(rosen_ss!, [-1.2, 1.0], (; a)), Broyden(); maxiters = 2000)).u
    end
    @test g_init ≈ [0.0, 0.0] atol = 1.0e-10

    f_ss!(du, u, p, t) = (du .= u .^ 3 .+ u .- p; nothing)
    u_star = only(solve(SteadyStateProblem(f_ss!, [1.0], [3.0]), NewtonRaphson()).u)
    expected_krylov = 1 / (3 * u_star^2 + 1)
    g_krylov = ForwardDiff.derivative(3.0) do a
        only(
            solve(
                SteadyStateProblem(f_ss!, [1.0], [a]),
                NewtonRaphson(; linsolve = KrylovJL_GMRES()),
            ).u,
        )
    end
    @test g_krylov ≈ expected_krylov atol = 1.0e-10

    sol_sym = solve(
        SteadyStateProblem(rosen_ss!, [-1.2, 1.0], [ForwardDiff.Dual{:testtag}(1.0, 1.0)]),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(sol_sym)
    @test ForwardDiff.partials.(sol_sym.u, 1) ≈ [0.0, 0.0] atol = 1.0e-10
end

@testset "init with primal resid_prototype and structured Dual p" begin
    f!(du, u, p) = (du .= u .^ 3 .+ u .- p.a; nothing)
    u_star = only(solve(NonlinearProblem(f!, [1.0], (; a = 3.0)), NewtonRaphson()).u)
    expected = 1 / (3 * u_star^2 + 1)

    for alg in (NewtonRaphson(), TrustRegion(), DFSane(), Broyden())
        g = ForwardDiff.derivative(3.0) do a
            fn = NonlinearFunction{true}(f!; resid_prototype = zeros(Float64, 1))
            only(solve!(init(NonlinearProblem(fn, [1.0], (; a)), alg)).u)
        end
        @test g ≈ expected atol = 1.0e-10
    end
end

struct _CustomNonstandardTag end
@testset "Non-Symbol custom ForwardDiff tags in u0 and nested p" begin
    expected_d1 = 1 / (2 * sqrt(2.0))
    expected_d2 = -1 / (4 * 2.0^(3 / 2))

    # u0 carrying Val{:x} tag while differentiating p
    r = ForwardDiff.derivative(2.0) do x
        d_u0 = ForwardDiff.Dual{Val{:x}}(1.5, 1.0)
        solve(NonlinearProblem{false}((u, p) -> [u[1]^2 - p], [d_u0], x), NewtonRaphson()).u[1]
    end
    @test ForwardDiff.value(r) ≈ expected_d1 atol = 1.0e-10
    @test ForwardDiff.partials(r, 1) ≈ 0.0 atol = 1.0e-10

    # Nested Dual{ForwardDiff.Tag}(Dual{T_custom}) for Val{:x}, custom struct, and Nothing
    T_outer = typeof(ForwardDiff.Tag(identity, Float64))
    for T_inner in (Val{:x}, _CustomNonstandardTag, Nothing)
        d_inner = ForwardDiff.Dual{T_inner}(2.0, 1.0)
        d_outer = ForwardDiff.Dual{T_outer}(d_inner, ForwardDiff.Dual{T_inner}(1.0, 0.0))
        sol = solve(
            NonlinearProblem{false}((u, p) -> [u[1]^2 - p], [1.0], d_outer), NewtonRaphson()
        )
        @test SciMLBase.successful_retcode(sol)
        u1 = sol.u[1]
        @test ForwardDiff.value(ForwardDiff.value(u1)) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.value(u1), 1) ≈ expected_d1 atol = 1.0e-10
        @test ForwardDiff.value(ForwardDiff.partials(u1, 1)) ≈ expected_d1 atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.partials(u1, 1), 1) ≈ expected_d2 atol = 1.0e-10
    end
end


mutable struct _CyclicSciMLParam{T}
    vals::Vector{T}
    self::Any
end
SciMLStructures.isscimlstructure(::_CyclicSciMLParam) = true
SciMLStructures.ismutablescimlstructure(::_CyclicSciMLParam) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_CyclicSciMLParam) =
    (p.vals, x -> _CyclicSciMLParam(x, p.self), false)
SciMLStructures.replace(::SciMLStructures.Tunable, p::_CyclicSciMLParam, x) =
    _CyclicSciMLParam(x, p.self)
SciMLStructures.canonicalize(::SciMLStructures.Constants, p::_CyclicSciMLParam) =
    (p.self, x -> _CyclicSciMLParam(p.vals, x), false)
SciMLStructures.replace(::SciMLStructures.Constants, p::_CyclicSciMLParam, x) =
    _CyclicSciMLParam(p.vals, x)

@testset "Dual resid_prototype and jac_prototype stripping" begin
    expected_d1 = 1 / (2 * sqrt(2.0))
    expected_d2 = -1 / (4 * 2.0^(3 / 2))

    # NonlinearProblem with Dual resid_prototype
    d_rp = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a);
            resid_prototype = zeros(typeof(a), 1),
        )
        solve(NonlinearProblem(fn, [one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_rp ≈ expected_d1 atol = 1.0e-10

    # init + solve! with Broyden and Dual resid_prototype
    d_broyden = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a);
            resid_prototype = zeros(typeof(a), 1),
        )
        c = init(NonlinearProblem(fn, [one(a)], (a = a,)), Broyden())
        solve!(c).u[1]
    end
    @test d_broyden ≈ expected_d1 atol = 1.0e-10

    # NonlinearProblem with dense Dual jac_prototype
    d_jp_dense = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a);
            jac_prototype = zeros(typeof(a), 1, 1),
        )
        solve(NonlinearProblem(fn, [one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_jp_dense ≈ expected_d1 atol = 1.0e-10

    # NonlinearProblem with sparse Dual jac_prototype
    d_jp_sparse = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; du[2] = u[2]^2 - p.a);
            jac_prototype = sparse(Matrix{typeof(a)}(I, 2, 2)),
        )
        solve(NonlinearProblem(fn, [one(a), one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_jp_sparse ≈ expected_d1 atol = 1.0e-10

    # NonlinearLeastSquaresProblem with Dual resid_prototype
    d_nlls = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; du[2] = u[1] - sqrt(p.a));
            resid_prototype = zeros(typeof(a), 2),
        )
        solve(NonlinearLeastSquaresProblem(fn, [one(a)], (a = a,)), GaussNewton()).u[1]
    end
    @test d_nlls ≈ expected_d1 atol = 1.0e-10

    # NonlinearProblem with explicit Dual sparsity matrix
    d_sp = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; du[2] = u[2]^2 - p.a);
            sparsity = sparse(Matrix{typeof(a)}(I, 2, 2)),
        )
        solve(NonlinearProblem(fn, [one(a), one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_sp ≈ expected_d1 atol = 1.0e-10

    # ImmutableNonlinearProblem with Dual resid_prototype
    d_imm = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a);
            resid_prototype = zeros(typeof(a), 1),
        )
        solve(SciMLBase.ImmutableNonlinearProblem(fn, [one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_imm ≈ expected_d1 atol = 1.0e-10

    # Nested ForwardDiff.derivative with Dual resid_prototype
    d2_rp = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(a) do b
            fn = NonlinearFunction(
                (du, u, p) -> (du[1] = u[1]^2 - p.b);
                resid_prototype = zeros(typeof(b), 1),
            )
            solve(NonlinearProblem(fn, [one(b)], (b = b,)), NewtonRaphson()).u[1]
        end
    end
    @test d2_rp ≈ expected_d2 atol = 1.0e-10
end

@testset "Nullspace u0-only partials with postcondition and non-standard inner tags" begin
    for T_inner in (:inner, Val{:inner})
        inner = ForwardDiff.Dual{T_inner}(2.0, 1.0)
        res = ForwardDiff.derivative(1.0) do x
            T_out = typeof(x).parameters[1]
            u_nested = ForwardDiff.Dual{T_out}(inner, ForwardDiff.partials(x))
            initprob = NonlinearProblem((u, p) -> u .- 1.0, [1.0], 0.0)
            data = SciMLBase.OverrideInitData(
                initprob, nothing,
                isol -> [u_nested],
                (prob, isol) -> (a = inner,),
            )
            fn = NonlinearFunction((u, p) -> [0.0 * u[1]]; initialization_data = data)
            prob = NonlinearProblem(fn, [1.0], (a = x,))
            post(u, u_prev, p, cache) = [u[1] * p.a]
            solve(prob, NewtonRaphson(); postcondition = post).u[1]
        end
        @test res isa ForwardDiff.Dual{T_inner, Float64, 1}
        @test ForwardDiff.value(res) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(res, 1) ≈ 1.0 atol = 1.0e-10

        # Outer-tag-only u0 with non-standard inner tag carried in values_p
        res_vp = ForwardDiff.derivative(1.0) do x
            initprob = NonlinearProblem((u, p) -> u .- 1.0, [1.0], 0.0)
            data = SciMLBase.OverrideInitData(
                initprob, nothing,
                isol -> [x],
                (prob, isol) -> (a = inner,),
            )
            fn = NonlinearFunction((u, p) -> [0.0 * u[1]]; initialization_data = data)
            prob = NonlinearProblem(fn, [1.0], (a = x,))
            post(u, u_prev, p, cache) = [u[1] * p.a]
            solve(prob, NewtonRaphson(); postcondition = post).u[1]
        end
        @test res_vp isa ForwardDiff.Dual{T_inner, Float64, 1}
        @test ForwardDiff.value(res_vp) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(res_vp, 1) ≈ 1.0 atol = 1.0e-10
    end
end

@testset "Cyclic mutable parametric SciMLStructures reinit" begin
    d = ForwardDiff.Dual{:t}(2.0, 1.0)
    p_dual = _CyclicSciMLParam([d], nothing)
    p_dual.self = p_dual
    p_primal = _CyclicSciMLParam([3.0], nothing)
    p_primal.self = p_primal

    prob = NonlinearProblem((u, p) -> [u[1]^2 - p.vals[1]], [1.0], p_dual)
    c = init(prob, Broyden())
    sol1 = solve!(c)
    @test SciMLBase.successful_retcode(sol1)
    SciMLBase.reinit!(c, [1.0]; p = p_primal)
    sol2 = solve!(c)
    @test SciMLBase.successful_retcode(sol2)
    @test sol2.u[1] isa ForwardDiff.Dual{:t, Float64, 1}
    @test ForwardDiff.value(sol2.u[1]) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol2.u[1], 1) ≈ 0.0 atol = 1.0e-10
    @test c.p.self === c.p
end

@testset "Unassigned leading array slots during reinit" begin
    d = ForwardDiff.Dual{:t}(2.0, 1.0)
    v_undef = Vector{Vector{typeof(d)}}(undef, 2)
    v_undef[2] = [d]
    # Wrap in a Dict to bypass SciMLBase's `should_warn_paramtype` traversal of `#undef` slots.
    prob = NonlinearProblem((u, p) -> [u[1]^2 - p[:v][2][1]], [1.0], Dict(:v => v_undef))
    c = init(prob, Broyden())
    sol1 = solve!(c)
    @test SciMLBase.successful_retcode(sol1)

    v_primal = Vector{Vector{Float64}}(undef, 2)
    v_primal[2] = [3.0]
    SciMLBase.reinit!(c, [1.0]; p = Dict(:v => v_primal))
    sol2 = solve!(c)
    @test SciMLBase.successful_retcode(sol2)
    @test sol2.u[1] isa ForwardDiff.Dual{:t, Float64, 1}
    @test ForwardDiff.value(sol2.u[1]) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol2.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # All-undef template array fallback
    v_all_undef = Vector{Vector{typeof(d)}}(undef, 2)
    prob_u = NonlinearProblem((u, p) -> [u[1]^2 - 2.0], [1.0], Dict(:v => v_all_undef))
    c_u = init(prob_u, Broyden())
    SciMLBase.reinit!(c_u, [1.0]; p = Dict(:v => v_primal))
    sol_u = solve!(c_u)
    @test SciMLBase.successful_retcode(sol_u)
    @test sol_u.u[1] isa ForwardDiff.Dual{:t, Float64, 1}
    @test ForwardDiff.value(sol_u.u[1]) ≈ sqrt(2.0) atol = 1.0e-10
end
