using SciMLTesting, SCCNonlinearSolve, Test


run_qa(
    SCCNonlinearSolve;
    explicit_imports = true,
    aqua_kwargs = (;
        stale_deps = (; ignore = [:SciMLJacobianOperators, :NonlinearSolveBase]),
        deps_compat = (; ignore = [:SciMLJacobianOperators, :NonlinearSolveBase]),
        piracies = (; treat_as_own = [SCCNonlinearSolve.SciMLBase.solve]),
        ambiguities = (; recursive = false),
    ),
    ei_kwargs = (;
        # Still non-public in their owning packages after the make-public round:
        #   SciMLBase: build_linear_solution, strip_solution;  Base: Cartesian
        all_qualified_accesses_are_public = (;
            # SCC extensions share private cache hooks with their parent package.
            ignore = (
                :Cartesian, :build_linear_solution, :strip_solution,
                :_check_step_ad, :_check_step_duals, :_step_ad_error,
                :_check_scc_resume_ad, :EnzymeRules, :augmented_primal, :inferencebarrier, :reverse,
            ),
        ),
        # ForwardDiff documents Dual but does not declare it public for dispatch.
        all_explicit_imports_are_public = (; ignore = (:Dual,)),
    ),
)
