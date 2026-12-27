"""
    DFSane(;
        sigma_min = 1 // 10^10, sigma_max = 1.0e10, sigma_1 = 1, M::Int = 10,
        gamma = 1 // 10^4, tau_min = 1 // 10, tau_max = 1 // 2, n_exp::Int = 2,
        max_inner_iterations::Int = 100, eta_strategy = (fn_1, n, x_n, f_n) -> fn_1 / n^2,
        acceleration_history = nothing
    )

A derivative-free spectral residual method for large-scale nonlinear systems of
equations [la2006spectral](@citet). By default, no secant history is stored.

### Keyword Arguments

  - `sigma_min`: the minimum value of the spectral coefficient `σ` which is related to the
    step size in the algorithm. Defaults to `1e-10`.
  - `sigma_max`: the maximum value of the spectral coefficient `σₙ` which is related to the
    step size in the algorithm. Defaults to `1e10`.
  - `acceleration_history`: Set to a positive integer, e.g. `DFSane(acceleration_history = 5)`,
    to enable Accelerated DF-SANE [birgin2021accelerated](@cite), Algorithm 2.1.
    This is the number of secant pairs, including the current line-search trial,
    independent of the line-search memory `M`. The accelerated point must improve
    on the trial's residual 2-norm. If both the point and the norm are numerically
    unchanged from the previous iterate, the solver keeps the trial instead.
    A short history can slow convergence even when most proposals beat the trial.
    For small systems, try increasing the history up to the system size and compare
    residual evaluations with plain `DFSane()`.
    For a system of size `n` and history length `p`, acceleration stores two `n × p`
    matrices and uses a thin SVD. Dense `Float32` and `Float64` histories also cache
    an `n × p` work matrix. Acceleration can cost one extra residual evaluation per
    step. A `postcondition` acts on the winner and
    requires additional evaluations. Use real floating-point inputs with SVD support.

For other keyword arguments, see RobustNonMonotoneLineSearch in LineSearch.jl.
"""
function DFSane(;
        sigma_min = 1 // 10^10, sigma_max = 1.0e10, sigma_1 = 1, M::Int = 10,
        gamma = 1 // 10^4, tau_min = 1 // 10, tau_max = 1 // 2, n_exp::Int = 2,
        max_inner_iterations::Int = 100,
        eta_strategy = (fn_1, n, x_n, f_n) -> fn_1 / n^2, acceleration_history = nothing
    )
    linesearch = RobustNonMonotoneLineSearch(;
        gamma, sigma_1, M, tau_min, tau_max,
        n_exp, η_strategy = eta_strategy, maxiters = max_inner_iterations
    )
    return GeneralizedDFSane(;
        linesearch, sigma_min, sigma_max, sigma_1 = nothing, name = :DFSane,
        acceleration_history
    )
end
