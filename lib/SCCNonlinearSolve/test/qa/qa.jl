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
        # EnzymeCore documents these rule hooks without declaring them public.
        # SCC's private helpers are shared only with its own extensions.
        all_explicit_imports_are_public = (;
            ignore = (:_scc_cache_isfresh, :_scc_resume!, :_scc_reverse_error, :augmented_primal, :reverse),
        ),
        # Still non-public in their owning packages after the make-public round:
        #   SciMLBase: build_linear_solution, strip_solution;  Base: Cartesian
        all_qualified_accesses_are_public = (;
            ignore = (:Cartesian, :build_linear_solution, :strip_solution),
        ),
    ),
)
