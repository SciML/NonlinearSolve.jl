"""
    SimpleTrustRegion(;
        autodiff = AutoForwardDiff(), max_trust_radius = nothing,
        initial_trust_radius = nothing, step_threshold = nothing,
        shrink_threshold = nothing, expand_threshold = nothing,
        shrink_factor = nothing, expand_factor = nothing, max_shrink_times::Int = 32,
        nlsolve_update_rule = Val(false)
    )

A low-overhead implementation of a trust-region solver. This method is non-allocating on
scalar and static array problems.

The trust-region model is real-valued, so complex `u0` is not supported and `solve` throws
an `ArgumentError` when iteration is needed. As an exception, a complex `u0` that already
satisfies the initial termination criterion is returned unchanged when
`max_trust_radius` is explicitly set to a nonzero value, since that bypasses the
default-radius estimation. With a zero iteration budget, a nonconverged complex `u0` with
an explicit nonzero `max_trust_radius` returns the initial iterate with
`ReturnCode.MaxIters` instead of throwing. To solve a complex problem requiring iteration,
reformulate it in real variables by stacking the real and imaginary parts of both the
unknowns and the residual, e.g. `u = [real(z); imag(z)]` with residual
`[real(r); imag(r)]`.

### Keyword Arguments

  - `autodiff`: determines the backend used for the Jacobian. Defaults to `nothing` (i.e.
    automatic backend selection). Valid choices include jacobian backends from
    `DifferentiationInterface.jl`.
  - `max_trust_radius`: the maximum radius of the trust region. Defaults to
    `max(norm(f(u0)), maximum(u0) - minimum(u0))`.
  - `initial_trust_radius`: the initial trust region radius. Defaults to
    `max_trust_radius / 11`.
  - `step_threshold`: the threshold for taking a step. In every iteration, the threshold is
    compared with a value `r`, which is the actual reduction in the objective function
    divided by the predicted reduction. If `step_threshold > r` the model is not a good
    approximation, and the step is rejected. Defaults to `0.0001`. For more details, see
    [Rahpeymaii, F.](https://link.springer.com/article/10.1007/s40096-020-00339-4)
  - `shrink_threshold`: the threshold for shrinking the trust region radius. In every
    iteration, the threshold is compared with a value `r` which is the actual reduction in
    the objective function divided by the predicted reduction. If `shrink_threshold > r` the
    trust region radius is shrunk by `shrink_factor`. Defaults to `0.25`. For more details,
    see [Rahpeymaii, F.](https://link.springer.com/article/10.1007/s40096-020-00339-4)
  - `expand_threshold`: the threshold for expanding the trust region radius. If a step is
    taken, i.e `step_threshold < r` (with `r` defined in `shrink_threshold`), a check is
    also made to see if `expand_threshold < r`. If that is true, the trust region radius is
    expanded by `expand_factor`. Defaults to `0.75`.
  - `shrink_factor`: the factor to shrink the trust region radius with if
    `shrink_threshold > r` (with `r` defined in `shrink_threshold`). Defaults to `0.25`.
  - `expand_factor`: the factor to expand the trust region radius with if
    `expand_threshold < r` (with `r` defined in `shrink_threshold`). Defaults to `2.0`.
  - `max_shrink_times`: the maximum number of times to shrink the trust region radius in a
    row, `max_shrink_times` is exceeded, the algorithm returns. Defaults to `32`.
  - `nlsolve_update_rule`: If set to `Val(true)`, updates the trust region radius using the
    update rule from NLSolve.jl. Defaults to `Val(false)`. If set to `Val(true)`, few of the
    radius update parameters -- `step_threshold = 0.05`, `expand_threshold = 0.9`, and
    `shrink_factor = 0.5` -- have different defaults.
"""
@kwdef @concrete struct SimpleTrustRegion <: AbstractSimpleNonlinearSolveAlgorithm
    autodiff = nothing
    max_trust_radius = nothing
    initial_trust_radius = nothing
    step_threshold = nothing
    shrink_threshold = nothing
    expand_threshold = nothing
    shrink_factor = nothing
    expand_factor = nothing
    max_shrink_times::Int = 32
    nlsolve_update_rule = Val(false)
end

function SciMLBase.__solve(
        prob::Union{ImmutableNonlinearProblem, NonlinearLeastSquaresProblem},
        alg::SimpleTrustRegion, args...;
        abstol = nothing, reltol = nothing, maxiters = 1000,
        alias::Union{Nothing, SciMLBase.NonlinearAliasSpecifier} = nothing,
        alias_u0 = false,
        termination_condition = nothing, kwargs...
    )
    # Extract alias_u0: if alias struct provided, use it; otherwise use alias_u0 kwarg
    _alias_u0 = alias === nothing ? alias_u0 : Utils.get_alias_u0(alias, alias_u0)
    x = NLBUtils.maybe_unaliased(prob.u0, _alias_u0)
    T = eltype(x)
    if T <: Complex
        # An explicit nonzero `max_trust_radius` bypasses the default-radius estimation
        # (which orders complex values), so a warm start that already satisfies the
        # initial termination criterion can be returned before any dogleg step.
        if alg.max_trust_radius !== nothing && !iszero(alg.max_trust_radius)
            fx = NLBUtils.evaluate_f(prob, x)
            _, _, tc_cache = NonlinearSolveBase.init_termination_cache(
                prob, abstol, reltol, fx, x, termination_condition, Val(:simple)
            )
            @bb xo = copy(x)
            solved, retcode, fx_sol, x_sol = Utils.check_termination(
                tc_cache, fx, x, xo, prob
            )
            solved && return SciMLBase.build_solution(prob, alg, x_sol, fx_sol; retcode)
            if maxiters <= 0
                return SciMLBase.build_solution(
                    prob, alg, x, fx; retcode = ReturnCode.MaxIters
                )
            end
        end
        throw(
            ArgumentError(
                "SimpleTrustRegion does not support complex `u0` because its trust-region \
                model is real-valued. Reformulate the problem in real variables by stacking \
                the real and imaginary parts of the unknowns and of the residual, e.g. \
                `u = [real(z); imag(z)]` with residual `[real(r); imag(r)]`."
            )
        )
    end
    # `nothing` defaults become literals of type `T`, so a Float32 solve carries no
    # Float64 values (devices without fp64, e.g. oneAPI/Metal, reject any double).
    Δₘₐₓ = alg.max_trust_radius === nothing ? zero(T) : T(alg.max_trust_radius)
    Δ = alg.initial_trust_radius === nothing ? zero(T) : T(alg.initial_trust_radius)
    η₁ = alg.step_threshold === nothing ? T(0.0001) : T(alg.step_threshold)

    if alg.shrink_threshold === nothing
        η₂ = T(ifelse(NLBUtils.unwrap_val(alg.nlsolve_update_rule), 0.05, 0.25))
    else
        η₂ = T(alg.shrink_threshold)
    end

    if alg.expand_threshold === nothing
        η₃ = T(ifelse(NLBUtils.unwrap_val(alg.nlsolve_update_rule), 0.9, 0.75))
    else
        η₃ = T(alg.expand_threshold)
    end

    if alg.shrink_factor === nothing
        t₁ = T(ifelse(NLBUtils.unwrap_val(alg.nlsolve_update_rule), 0.5, 0.25))
    else
        t₁ = T(alg.shrink_factor)
    end

    t₂ = alg.expand_factor === nothing ? T(2) : T(alg.expand_factor)
    max_shrink_times = alg.max_shrink_times

    autodiff = SciMLBase.has_jac(prob.f) ? alg.autodiff :
        NonlinearSolveBase.select_jacobian_autodiff(prob, alg.autodiff)

    fx = NLBUtils.evaluate_f(prob, x)
    norm_fx = L2_NORM(fx)
    compiling = ReactantCore.within_compile()

    @bb xo = copy(x)
    fx_cache = Utils.should_cache_fx(prob, prob.f) ?
        NLBUtils.safe_similar(fx) : fx
    jac_cache = Utils.prepare_jacobian(prob, autodiff, fx_cache, x)
    J = Utils.compute_jacobian!!(nothing, prob, autodiff, fx_cache, x, jac_cache)

    abstol, reltol,
        tc_cache = NonlinearSolveBase.init_termination_cache(
        prob, abstol, reltol, fx, x, termination_condition, Val(:simple)
    )

    # Set default trust region radius if not specified by user (lazy on host so
    # explicit radii do not compute unused norms or extrema; traced select under compile).
    if compiling
        Δₘₐₓ = ifelse(iszero(Δₘₐₓ), max(L2_NORM(fx), maximum(x) - minimum(x)), Δₘₐₓ)
        default_radius = if NLBUtils.unwrap_val(alg.nlsolve_update_rule)
            norm_x = L2_NORM(x)
            ifelse(norm_x > 0, norm_x, one(T))
        else
            Δₘₐₓ / T(11)
        end
        Δ = ifelse(iszero(Δ), default_radius, Δ)
    else
        if iszero(Δₘₐₓ)
            Δₘₐₓ = max(L2_NORM(fx), maximum(x) - minimum(x))
        end
        if iszero(Δ)
            if NLBUtils.unwrap_val(alg.nlsolve_update_rule)
                norm_x = L2_NORM(x)
                Δ = norm_x > 0 ? norm_x : one(T)
            else
                Δ = Δₘₐₓ / T(11)
            end
        end
    end

    fₖ = norm_fx^2 / T(2)
    H = transpose(J) * J
    g = NLBUtils.restructure(x, J' * NLBUtils.safe_vec(fx))
    shrink_counter = 0

    if compiling
        workspace_type = promote_type(eltype(g), typeof(Δ))
        δsd = Utils.compiled_model_buffer(g, workspace_type)
        δN_δsd = Utils.compiled_model_buffer(g, workspace_type)
        δN = Utils.compiled_model_buffer(g, workspace_type)
        Hδ = Utils.compiled_model_buffer(g, workspace_type)
    else
        @bb δsd = copy(x)
        @bb δN_δsd = copy(x)
        @bb δN = copy(x)
        @bb Hδ = copy(x)
    end

    solved, retcode, fx_sol, x_sol = Utils.check_termination(
        tc_cache, fx, x, xo, prob
    )
    retcode, iterations, tc_cache, x, xo, fx, J, H, g, Hδ, δsd, δN_δsd,
        δN = Utils.init_loop_state(
        retcode, tc_cache, x, xo, fx, J, H, g, Hδ, δsd, δN_δsd, δN
    )
    dogleg_cache = (; δsd, δN_δsd, δN)
    fx_sol, x_sol = Utils.fresh(fx_sol), Utils.fresh(x_sol)
    shrink_counter = NonlinearSolveBase.maybe_traced(shrink_counter)

    ReactantCore.@trace track_numbers = false while (!solved) &
            (iterations < maxiters) & (shrink_counter ≤ max_shrink_times)
        # Solve the trust region subproblem.
        δ = dogleg_method!!(dogleg_cache, J, fx, g, Δ)
        if compiling
            x = oftype(x, xo + δ)
        else
            @bb @. x = xo + δ
        end
        fx = NLBUtils.evaluate_f!!(prob, fx, x)
        fₖ₊₁ = L2_NORM(fx)^2 / T(2)

        # Compute the ratio of the actual to predicted reduction.
        if compiling
            Hδ = oftype(Hδ, NLBUtils.restructure(Hδ, H * NLBUtils.safe_vec(δ)))
        else
            @bb Hδ = H × vec(δ)
        end
        r = (fₖ₊₁ - fₖ) / (dot(δ, g) + (dot(δ, Hδ) / T(2)))

        shrink = !(r ≥ η₂)
        shrink_counter = ifelse(shrink, shrink_counter + 1, 0)
        Δ = ifelse(shrink, t₁ * Δ, Δ)

        accepted = (r ≥ η₁) & (shrink_counter ≤ max_shrink_times)
        ReactantCore.@trace track_numbers = false if accepted
            solved, retcode, fx_sol, x_sol = Utils.check_termination(tc_cache, fx, x, xo, prob)
            fx_sol, x_sol = Utils.fresh(fx_sol), Utils.fresh(x_sol)
        end
        update_model = accepted & !solved
        ReactantCore.@trace track_numbers = false if update_model
            @bb copyto!(xo, x)
            xo = Utils.fresh(xo)
            J = Utils.compute_jacobian!!(J, prob, autodiff, fx_cache, x, jac_cache)
            fx = NLBUtils.evaluate_f!!(prob, fx, x)
            @bb H = transpose(J) × J
            @bb g = transpose(J) × vec(fx)
            fₖ = fₖ₊₁
            if !NLBUtils.unwrap_val(alg.nlsolve_update_rule)
                Δ = ifelse(r > η₃, min(t₂ * Δ, Δₘₐₓ), Δ)
            end
        end

        if NLBUtils.unwrap_val(alg.nlsolve_update_rule)
            expanded = t₂ * L2_NORM(δ)
            if compiling
                expanded = oftype(Δ, expanded)
            end
            Δ = ifelse(r > η₃, expanded, ifelse(r > T(0.5), max(Δ, expanded), Δ))
        end
        iterations += 1
    end

    failure_retcode = ifelse(
        shrink_counter > max_shrink_times, ReturnCode.ShrinkThresholdExceeded,
        ReturnCode.MaxIters
    )
    return Utils.simple_solution(
        prob, alg, x, fx, x_sol, fx_sol, retcode, solved; failure_retcode
    )
end

function dogleg_method!!(cache, J, f::F, g, Δ) where {F}
    (; δsd, δN_δsd, δN) = cache
    compiling = ReactantCore.within_compile()

    # Reactant tests triangularity on a materialized matrix during the linear solve.
    if compiling && J isa AbstractMatrix && !(J isa DenseMatrix)
        J = copy(J)
    end

    # Compute the Newton step
    δN_dir = if compiling
        Utils.compiled_linear_solve(J, NLBUtils.safe_vec(f))
    else
        J \ NLBUtils.safe_vec(f)
    end
    if compiling
        δN = oftype(δN, -NLBUtils.restructure(δN, δN_dir))
    else
        @bb δN .= NLBUtils.restructure(δN, δN_dir)
        @bb δN .*= -1
    end

    # Under Reactant no branch can be taken on the traced norms, so every candidate step is
    # formed and the result selected at the end; on the ordinary path the early returns
    # avoid the extra work.
    newton_step = L2_NORM(δN) ≤ Δ
    !compiling && newton_step && return δN

    # Calculate Cauchy point, optimum along the steepest descent direction
    if compiling
        δsd = oftype(δsd, -g)
    else
        @bb @. δsd = -g
    end
    norm_δsd = L2_NORM(δsd)
    cauchy_step = norm_δsd ≥ Δ
    if !compiling && cauchy_step
        @bb @. δsd *= Δ / norm_δsd
        return δsd
    end

    # Find the intersection point on the boundary
    @bb @. δN_δsd = δN - δsd
    dot_δN_δsd = dot(δN_δsd, δN_δsd)
    dot_δsd_δN_δsd = dot(δsd, δN_δsd)
    dot_δsd = dot(δsd, δsd)
    fact = dot_δsd_δN_δsd^2 - dot_δN_δsd * (dot_δsd - Δ^2)
    tau = (-dot_δsd_δN_δsd + sqrt(max(zero(fact), fact))) / dot_δN_δsd
    if compiling
        δN_δsd = oftype(δN_δsd, δsd + tau * δN_δsd)
        δC = oftype(δsd, δsd .* Δ ./ norm_δsd)
        return @. ifelse(newton_step, δN, ifelse(cauchy_step, δC, δN_δsd))
    end
    @bb @. δN_δsd = δsd + tau * δN_δsd
    @bb @. δN = ifelse(newton_step, δN, ifelse(cauchy_step, δsd * Δ / norm_δsd, δN_δsd))
    return δN
end
