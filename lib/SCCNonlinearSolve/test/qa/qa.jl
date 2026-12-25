using SciMLTesting, SCCNonlinearSolve, Test


run_qa(
    SCCNonlinearSolve;
    explicit_imports = true,
    aqua_kwargs = (;
        stale_deps = (; ignore = [:SciMLJacobianOperators, :NonlinearSolveBase]),
        deps_compat = (; ignore = [:SciMLJacobianOperators, :NonlinearSolveBase]),
        # `initialization_alg` is the hook NonlinearSolveBase leaves to its solver packages.
        piracies = (;
            treat_as_own = [
                SCCNonlinearSolve.SciMLBase.solve,
                SCCNonlinearSolve.NonlinearSolveBase.initialization_alg,
            ],
        ),
        ambiguities = (; recursive = false),
    ),
    ei_kwargs = (;
        # Still non-public in their owning packages after the make-public round:
        #   SciMLBase: build_linear_solution, strip_solution;  Base: Cartesian
        all_qualified_accesses_are_public = (;
            # SCC extensions share private step hooks with their parent package.
            ignore = (
                :Cartesian, :build_linear_solution, :strip_solution,
                :_check_step_ad, :_check_step_duals, :_step_ad_error,
                :_check_solve_ad, :_has_recorded_sols, :_solve_ad_error,
                # EnzymeCore documents its custom rule functions but does not declare them public.
                :forward, :augmented_primal, :reverse,
            ),
        ),
        # ForwardDiff documents Dual but does not declare it public for dispatch.
        # EnzymeCore documents EnzymeRules but does not declare it public.
        all_explicit_imports_are_public = (; ignore = (:Dual, :EnzymeRules)),
    ),
)
