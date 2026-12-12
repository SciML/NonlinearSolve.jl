# Internal Abstract Types

This section documents developer public API used by NonlinearSolve.jl subpackages and
downstream solver implementations. These names are versioned extension points, but they are
not the recommended user-facing API for solving nonlinear systems.

## Developer API Namespace

```@docs
NonlinearSolveBase
NonlinearSolveBase.InternalAPI
```

## Problem Concretization

```@docs
NonlinearSolveBase.get_concrete_problem
```

## SCC Interface

`init(prob::SCCNonlinearProblem, alg)`/`init(prob::SCCNonlinearProblem)` return an
`SCCNonlinearCache` instead of eagerly solving. `step!` solves one block at a time
(applying its `explicitfuns!` against every previously solved block's solution,
exactly as `solve` does); `solve!` solves every remaining block and returns the same
`NonlinearSolution` that `solve(prob, alg)` returns, whether called right after
`init`, after some number of `step!` calls, or after stepping to completion.
`SciMLBase.reinit!` discards every block's recorded solution and rewinds back to the
first block. This mirrors `SteadyStateDiffEq.jl`'s `SteadyStateSCCCache` for the
analogous case of a `SteadyStateProblem` whose `lowered_problem` is an
`SCCNonlinearProblem`.

Differentiating `step!` raises an `ArgumentError`. Differentiate `solve!` on a
fresh or reinitialized cache to include every block in the derivative: there,
`ChainRulesCore.rrule(solve!, cache)` returns `nothing`, so AD engines trace
`solve!` or use a more specific downstream rule. Once the cache has recorded
block solutions (after `step!` or a previous `solve!`), that `rrule` call throws
an `ArgumentError`; call `reinit!(cache)` first. Vector-backed caches require an
AD backend or rule that handles array mutation.

```jldoctest
julia> using NonlinearSolve, SCCNonlinearSolve, SciMLBase

julia> block = NonlinearProblem((u, p) -> u .- 2, [0.0]);

julia> prob = SciMLBase.SCCNonlinearProblem((block,), ((p, sols) -> nothing,));

julia> cache = init(prob, NewtonRaphson());

julia> cache isa SCCNonlinearSolve.SCCNonlinearCache
true

julia> solve!(cache).u ≈ [2.0]
true
```

```@docs
SCCNonlinearSolve.scc_solve_up
SCCNonlinearSolve.SCCNonlinearCache
SciMLBase.reinit!(::SCCNonlinearSolve.SCCNonlinearCache)
```

## Solvers

```@docs
NonlinearSolveBase.AbstractNonlinearSolveAlgorithm
NonlinearSolveBase.AbstractNonlinearSolveCache
NonlinearSolveBase.NonlinearSolveNoInitCache
```

## Nonlinear Preconditioning

Hooks backing the `precondition` and `postcondition` solve options described in
[Nonlinear Preconditioning](@ref nonlinear_preconditioning). `transform_conditioned_problem`
runs at the `solve`/`init` funnels, while `apply_postcondition!!` is called by each solver
family at its iterate-commit points.

```@docs
NonlinearSolveBase.get_precondition
NonlinearSolveBase.get_postcondition
NonlinearSolveBase.needs_conditioning
NonlinearSolveBase.transform_conditioned_problem
NonlinearSolveBase.apply_postcondition!!
NonlinearSolveBase.supports_postcondition
```

## Descent Directions

```@docs
NonlinearSolveBase.AbstractDescentDirection
NonlinearSolveBase.AbstractDescentCache
NonlinearSolveBase.supports_line_search
NonlinearSolveBase.supports_trust_region
NonlinearSolveBase.set_du!
NonlinearSolveBase.last_step_accepted
NonlinearSolveBase.preinverted_jacobian
NonlinearSolveBase.normal_form
```

### Descent Results

```@docs
NonlinearSolveBase.DescentResult
```

### Normal-Form Jacobian

Descent caches that solve the normal equations form `JᵀJ` through these two functions, so a
Jacobian type can supply an in-place kernel.

```@docs
NonlinearSolveBase.normal_form_workspace
NonlinearSolveBase.normal_form_jacobian!!
```

## Approximate Jacobian

```@docs
NonlinearSolveBase.AbstractApproximateJacobianStructure
NonlinearSolveBase.AbstractJacobianInitialization
NonlinearSolveBase.AbstractApproximateJacobianUpdateRule
NonlinearSolveBase.AbstractApproximateJacobianUpdateRuleCache
NonlinearSolveBase.reset_update_rule_state!
NonlinearSolveBase.AbstractResetCondition
NonlinearSolveBase.stores_full_jacobian
NonlinearSolveBase.get_full_jacobian
NonlinearSolveBase.jacobian_initialized_preinverted
NonlinearSolveBase.store_inverse_jacobian
```

## Damping Algorithms

```@docs
NonlinearSolveBase.AbstractDampingFunction
NonlinearSolveBase.AbstractDampingFunctionCache
NonlinearSolveBase.requires_normal_form_jacobian
NonlinearSolveBase.requires_normal_form_rhs
NonlinearSolveBase.returns_norm_form_damping
```

## Trust Region

```@docs
NonlinearSolveBase.AbstractTrustRegionMethod
NonlinearSolveBase.AbstractTrustRegionMethodCache
```

## Cache State

Accessors for the state of a running solve. These are the only cache accessors a
`postcondition` corrector should use on the cache it is handed.

```@docs
NonlinearSolveBase.get_u
NonlinearSolveBase.get_fu
NonlinearSolveBase.get_nsteps
```

## Cache Drivers

The stepping driver is used for iterative caches. `solve_cache!` is the allocation-sensitive
completion path; it is not available for `NonlinearSolveNoInitCache`.

The public stepping entry point is `CommonSolve.step!`, while the
allocation-sensitive completion entry point is `NonlinearSolveBase.solve_cache!`.

```@docs
NonlinearSolveBase.get_termination_cache
NonlinearSolveBase.get_trace
NonlinearSolveBase.solve_cache!
```

## Deferred Residual Evaluation

A solver whose step ends by evaluating the residual at the iterate it just produced spends
that evaluation on the *next* step's right-hand side. A driver that stops stepping — an
implicit ODE integrator taking one Newton iteration per outer iteration, say — throws the
last one away. These two let it ask for that evaluation to be skipped and take it later only
if it turns out to want it.

```@docs
NonlinearSolveBase.NonlinearSolveTrace
NonlinearSolveBase.supports_deferred_residual
NonlinearSolveBase.refresh_residual!
NonlinearSolveBase.residual_only_termination_mode
NonlinearSolveBase.trace_is_active
```

## Initialization Algorithm Selection

```@docs
NonlinearSolveBase.initialization_alg
```

## Sensitivity Helpers

Developer entry points used by SciMLSensitivity reverse-mode adjoints and by callers that
already hold a concrete problem and must re-solve without re-running
`get_concrete_problem`.

```@docs
NonlinearSolveBase.solve_call
NonlinearSolveBase.nlls_solve_adjoint_dp
```

## Cache Tolerances

```@docs
NonlinearSolveBase.get_abstol
NonlinearSolveBase.get_reltol
```

## Termination Mode Supertypes

```@docs
NonlinearSolveBase.AbstractNonlinearTerminationMode
NonlinearSolveBase.AbstractSafeNonlinearTerminationMode
```

## Gradient Stationarity

A local least-squares minimizer satisfies ``J^\top F = 0``, not ``F = 0``, so a residual
test alone cannot certify convergence on a problem whose residual is nonzero at the
optimum. The condition is first order, so saddle points and maxima of ``\|F\|^2`` satisfy
it too. These implement the scale-free stationarity criterion that can, and the hook a
solver package calls to apply it. The criterion is reached through the `gtol` option on the
safe termination modes: it is set by default for `NonlinearLeastSquaresProblem` and left
unset for `NonlinearProblem`.

```@docs
NonlinearSolveBase.gradient_stationarity_measure
NonlinearSolveBase.gradient_measure_supported
NonlinearSolveBase.gradient_stationarity_reached
NonlinearSolveBase.check_gradient_and_update!
NonlinearSolveBase.default_gradient_tolerance
```
