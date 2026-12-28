using Pkg, SciMLTesting, NonlinearSolveQuasiNewton, TOML, Test
@testset "NonlinearSolveBase compatibility" begin
    project = TOML.parsefile(pkgdir(NonlinearSolveQuasiNewton, "Project.toml"))
    base = "NonlinearSolveBase"
    active_project = dirname(Base.active_project())
    mktempdir() do environment
        open(joinpath(environment, "Project.toml"), "w") do io
            TOML.print(io, Dict(section => Dict(base => project[section][base]) for section in ("deps", "compat")))
        end
        try
            Pkg.activate(environment; io = devnull)
            @test_throws "empty intersection between NonlinearSolveBase@2.55.1 and project compatibility" Pkg.add(
                PackageSpec(; name = base, version = v"2.55.1"); io = devnull
            )
        finally
            Pkg.activate(active_project; io = devnull)
        end
    end
end

const QUASI_NEWTON_EXTERNAL_REEXPORTS = union(
    public_api_names(NonlinearSolveQuasiNewton.SciMLBase),
    public_api_names(NonlinearSolveQuasiNewton.NonlinearSolveBase),
    (:SciMLBase, :NonlinearSolveBase),
)

run_qa(
    NonlinearSolveQuasiNewton;
    explicit_imports = true,
    reexports_allow = QUASI_NEWTON_EXTERNAL_REEXPORTS,
    aqua_kwargs = (;
        stale_deps = (; ignore = [:SciMLJacobianOperators]),
        deps_compat = (; ignore = [:SciMLJacobianOperators]),
        ambiguities = (; recursive = false),
    ),
    ei_kwargs = (;
        # Still non-public in their owning packages (NonlinearSolveBase's own internal API;
        # the sublibrary builds on it by design). __init dropped: now public in SciMLBase.
        #   NonlinearSolveBase(.Utils/.InternalAPI): @internal_caches, callback_into_cache!,
        #     check_and_update!, condition_number, evaluate_f, evaluate_f!, get_abstol,
        #     get_fu, get_full_jacobian, get_linear_solver, get_reltol, get_u, init,
        #     init_nonlinearsolve_trace, init_termination_cache,
        #     initial_jacobian_scaling_alpha, linsolve_identity!!, linsolve_workspace,
        #     jacobian_initialized_preinverted, make_identity!!, maybe_unaliased,
        #     maybe_unwrap_prob_for_enzyme, NonlinearSolveDefaultInit, reinit!,
        #     reinit_common!, reinit_self!, reset!, reset_timer!, restructure,
        #     run_initialization!, safe_similar, safe_vec, solve!, standardize_forwarddiff_tag,
        #     step!, store_inverse_jacobian, stores_full_jacobian, unwrap_val
        #   LinearAlgebra: AdjOrTransAbsVec
        all_qualified_accesses_are_public = (;
            ignore = (
                Symbol("@internal_caches"), :AdjOrTransAbsVec,
                :NonlinearSolveDefaultInit, :callback_into_cache!,
                :check_and_update!, :condition_number, :evaluate_f, :evaluate_f!,
                :get_abstol, :get_fu, :get_full_jacobian, :get_linear_solver, :get_reltol,
                :get_u, :init, :init_nonlinearsolve_trace, :init_termination_cache,
                :initial_jacobian_scaling_alpha, Symbol("linsolve_identity!!"),
                :linsolve_workspace, :jacobian_initialized_preinverted,
                :make_identity!!,
                :maybe_unaliased, :maybe_unwrap_prob_for_enzyme, :reinit!, :reinit_common!,
                :reinit_self!, :reset!, :reset_timer!, :restructure, :run_initialization!,
                :safe_similar, :safe_vec, :solve!, :standardize_forwarddiff_tag, :step!,
                :store_inverse_jacobian, :stores_full_jacobian, :unwrap_val,
            ),
        ),
        # Still non-public in their owning packages. @SciMLMessage / AbstractVerbosityPreset
        # / None dropped: now imported directly from their owner SciMLLogging (public there).
        #   NonlinearSolveBase: @static_timeit,
        #     AbstractApproximateJacobianStructure, AbstractApproximateJacobianUpdateRule,
        #     AbstractApproximateJacobianUpdateRuleCache, AbstractDescentDirection,
        #     AbstractJacobianCache, AbstractJacobianInitialization,
        #     AbstractNonlinearSolveAlgorithm, AbstractNonlinearSolveCache,
        #     AbstractResetCondition, AbstractResetConditionCache, Utils, get_timer_output,
        #     update_trace!
        #   SciMLBase: NoSpecialize;  StaticArraysCore: StaticArray
        all_explicit_imports_are_public = (;
            ignore = (
                Symbol("@static_timeit"),
                :AbstractApproximateJacobianStructure, :AbstractApproximateJacobianUpdateRule,
                :AbstractApproximateJacobianUpdateRuleCache, :AbstractDescentDirection,
                :AbstractJacobianCache, :AbstractJacobianInitialization,
                :AbstractNonlinearSolveAlgorithm, :AbstractNonlinearSolveCache,
                :AbstractResetCondition, :AbstractResetConditionCache, :NoSpecialize,
                :StaticArray, :Utils, :get_timer_output, :update_trace!,
            ),
        ),
    ),
)

# Loading JET before run_qa would also enable package-wide JET analysis.
using AllocCheck, JET

@testset "LimitedMemoryBroyden rank reduction" begin
    QN = NonlinearSolveQuasiNewton
    H = QN.BroydenLowRankJacobian(zeros(4), zeros(4); threshold = 2)
    JET.@test_opt target_modules = (NonlinearSolveQuasiNewton,) QN.reduce_rank!(H, 1)
    for method in (Val(:simple), Val(:restart))
        @test isempty(AllocCheck.check_allocs(QN.reduce_rank!, (typeof(H), typeof(method))))
    end
end
