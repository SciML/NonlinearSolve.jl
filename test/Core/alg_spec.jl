using BracketingNonlinearSolve
using NonlinearSolve
using NonlinearSolveFirstOrder: GeneralizedFirstOrderAlgorithm, NativeBoundedAlgorithm
using NonlinearSolveQuasiNewton: QuasiNewtonAlgorithm
using NonlinearSolveSpectralMethods: GeneralizedDFSane
using SciMLBase
using SimpleNonlinearSolve
using StaticArrays
using Test

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :NonlinearAlgSpec)
    @testset "NonlinearSolve SciMLBase.alg_spec metadata" begin
        all_specs = SciMLBase.NonlinearAlgSpec[]
        for T in (
                GeneralizedFirstOrderAlgorithm, NativeBoundedAlgorithm, QuasiNewtonAlgorithm,
                GeneralizedDFSane, SimpleNewtonRaphson, SimpleTrustRegion, SimpleDFSane,
                SimpleBroyden, SimpleLimitedMemoryBroyden, SimpleKlement, SimpleHalley,
                Alefeld, Bisection, Brent, Falsi, ITP, ModAB, Ridder, Muller,
                NLsolveJL, CMINPACK, SpeedMappingJL, FixedPointAccelerationJL,
                LeastSquaresOptimJL, FastLevenbergMarquardtJL, SIAMFANLEquationsJL, PETScSNES,
            )
            res = SciMLBase.alg_spec(T)
            if res isa Tuple
                append!(all_specs, res)
            else
                push!(all_specs, res)
            end
        end
        @test length(all_specs) == length(unique(s.id for s in all_specs))

        # Instance dispatch on multi-variant structs
        @test SciMLBase.alg_spec(NewtonRaphson()).id === :newton_raphson
        @test SciMLBase.alg_spec(TrustRegion()).id === :trust_region
        @test SciMLBase.alg_spec(LevenbergMarquardt()).nlls === true
        @test SciMLBase.alg_spec(BoundedTrustRegion()).bounds === true
        @test SciMLBase.alg_spec(BoundedGaussNewton()).id === :bounded_gauss_newton
        @test SciMLBase.alg_spec(BoundedLevenbergMarquardt()).id === :bounded_levenberg_marquardt
        @test SciMLBase.alg_spec(TrustRegionReflective()).id === :trust_region_reflective
        @test SciMLBase.alg_spec(Dogbox()).id === :dogbox
        @test SciMLBase.alg_spec(Broyden()).id === :broyden
        @test SciMLBase.alg_spec(Klement()).id === :klement
        @test SciMLBase.alg_spec(DFSane()).id === :dfsane

        # Live solve: standard NonlinearProblem (in-place + StaticArrays)
        f_nl(u, p) = u .* u .- p
        prob_sa = NonlinearProblem{false}(f_nl, SA[1.5, 1.5], SA[2.0, 4.0])
        for s in all_specs
            (:nonlinear in s.domains && s.static && !s.bounds && s.applicable === nothing) || continue
            alg = s.constructor === nothing ? nothing : s.constructor()
            alg === nothing && continue
            sol = solve(prob_sa, alg; abstol = 1.0e-8, reltol = 1.0e-8)
            @test maximum(abs, f_nl(sol.u, SA[2.0, 4.0])) < 1.0e-5
        end
        for T in (SimpleNewtonRaphson, SimpleTrustRegion, SimpleDFSane, SimpleBroyden, SimpleLimitedMemoryBroyden, SimpleKlement, SimpleHalley)
            s = SciMLBase.alg_spec(T)
            @test s.static === true
            sol = solve(prob_sa, T(); abstol = 1.0e-8, reltol = 1.0e-8)
            @test maximum(abs, f_nl(sol.u, SA[2.0, 4.0])) < 1.0e-5
        end

        # Live solve: box-bounded NonlinearProblem (matches bounded_solvers.jmd)
        prob_bd = NonlinearProblem(f_nl, [1.5, 1.5], [2.0, 4.0]; lb = [0.0, 0.0], ub = [3.0, 3.0])
        bounded_specs = filter(s -> s.bounds, all_specs)
        @test length(bounded_specs) == 5
        for s in bounded_specs
            sol = solve(prob_bd, s.constructor(); abstol = 1.0e-8, reltol = 1.0e-8)
            @test sol.u ≈ [sqrt(2.0), 2.0] atol = 1.0e-5
        end

        # Live solve: IntervalNonlinearProblem (matches IntervalNonlinearProblem/suite.jmd)
        prob_iv = IntervalNonlinearProblem((u, p) -> u * u - p, (0.0, 2.0), 2.0)
        for T in (Alefeld, Bisection, Brent, Falsi, ITP, ModAB, Ridder)
            s = SciMLBase.alg_spec(T)
            @test s.domains == (:interval_nonlinear,)
            @test s.bracketing === true
            @test s.inplace === false
            sol = solve(prob_iv, T(); abstol = 1.0e-10)
            @test sol.u ≈ sqrt(2.0) atol = 1.0e-8
        end
        @test SciMLBase.alg_spec(Muller).bracketing === false
        @test SciMLBase.alg_spec(Muller).domains == (:interval_nonlinear,)

        # NLLS support on TrustRegion, SimpleNewtonRaphson, SimpleTrustRegion
        f_nlls(u, p) = SA[u[1] - 1.0, u[2] - 2.0, u[1] + u[2] - 3.0]
        prob_nlls = NonlinearLeastSquaresProblem{false}(f_nlls, SA[0.5, 0.5])
        for alg in (TrustRegion(), SimpleNewtonRaphson(), SimpleTrustRegion())
            s = SciMLBase.alg_spec(alg)
            @test s.nlls === true
            @test :nlls in s.domains
            sol = solve(prob_nlls, alg; abstol = 1.0e-8, reltol = 1.0e-8)
            @test sol.u ≈ SA[1.0, 2.0] atol = 1.0e-5
        end

        # Bounded first-order solvers declare krylov = true
        @test all(s -> s.krylov === true, bounded_specs)

        # External wrappers mark static = false, support instance dispatch, and return nothing on unmatched variants
        @test all(s -> s.static === false, SciMLBase.alg_spec(NLsolveJL))
        @test all(s -> s.applicable() === false, SciMLBase.alg_spec(NLsolveJL))
        _mk_nlsolve(m) = NLsolveJL(m, AutoForwardDiff(), missing, nothing, 1.0, true, 10, 1.0, :NLsolveJL)
        @test SciMLBase.alg_spec(_mk_nlsolve(:newton)).id === :nlsolve_newton
        @test SciMLBase.alg_spec(_mk_nlsolve(:trust_region)).id === :nlsolve_trust_region
        @test SciMLBase.alg_spec(_mk_nlsolve(:anderson)) === nothing
        @test SciMLBase.alg_spec(CMINPACK).nlls === true
        @test all(s -> s.krylov === true && s.sparse_jac === true, SciMLBase.alg_spec(PETScSNES))
        @test SciMLBase.alg_spec(PETScSNES(missing, missing, nothing, (; snes_type = "newtonls"))).id === :petsc_newtonls
        @test SciMLBase.alg_spec(PETScSNES(missing, missing, nothing, (; snes_type = "newtontr"))).id === :petsc_newtontr
        @test SciMLBase.alg_spec(PETScSNES(missing, missing, nothing, (; snes_type = "ngmres"))) === nothing
    end
else
    @testset "NonlinearSolve fallback without SciMLBase.alg_spec" begin
        prob = NonlinearProblem((u, p) -> u .* u .- p, [1.5, 1.5], [2.0, 4.0])
        sol = solve(prob, NewtonRaphson(); abstol = 1.0e-8, reltol = 1.0e-8)
        @test sol.u ≈ [sqrt(2.0), 2.0] atol = 1.0e-5
    end
end
