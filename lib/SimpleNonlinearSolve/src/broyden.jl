"""
    SimpleBroyden(; linesearch = nothing, alpha = nothing)

A low-overhead implementation of Broyden. This method is non-allocating on scalar and static
array problems.

### Keyword Arguments

  - `linesearch`: `nothing` for no line search, or any `LineSearch.AbstractLineSearchAlgorithm`.
    Extra keyword arguments to `solve` are forwarded to `LineSearch.init`. For more options,
    use `Broyden` from `NonlinearSolve.jl`.
  - `alpha`: Scale the initial jacobian initialization with `alpha`. If it is `nothing`, we
    will compute the scaling using `2 * norm(fu) / max(norm(u), true)`.
"""
@concrete struct SimpleBroyden <: AbstractSimpleNonlinearSolveAlgorithm
    linesearch
    alpha
end

function SimpleBroyden(;
        linesearch::Union{Nothing, AbstractLineSearchAlgorithm} = nothing, alpha = nothing
    )
    return SimpleBroyden(linesearch, alpha)
end

function _linesearch_cache(prob, linesearch, fx, x; kwargs...)
    linesearch === nothing && return nothing
    return init(prob, linesearch, fx, x; kwargs...)
end

function SciMLBase.__solve(
        prob::ImmutableNonlinearProblem, alg::SimpleBroyden, args...;
        abstol = nothing, reltol = nothing, maxiters = 1000,
        alias::Union{Nothing, SciMLBase.NonlinearAliasSpecifier} = nothing,
        alias_u0 = false,
        termination_condition = nothing, kwargs...
    )
    # Extract alias_u0: if alias struct provided, use it; otherwise use alias_u0 kwarg
    _alias_u0 = alias === nothing ? alias_u0 : Utils.get_alias_u0(alias, alias_u0)
    x = NLBUtils.maybe_unaliased(prob.u0, _alias_u0)
    fx = NLBUtils.evaluate_f(prob, x)
    T = promote_type(eltype(fx), eltype(x))

    solved = iszero(fx)
    if !ReactantCore.within_compile() && solved
        return SciMLBase.build_solution(prob, alg, x, fx; retcode = ReturnCode.Success)
    end

    @bb xo = copy(x)
    @bb δx = similar(x)
    @bb δf = copy(fx)
    @bb fprev = copy(fx)

    if alg.alpha === nothing
        fx_norm = L2_NORM(fx)
        x_norm = L2_NORM(x)
        init_α = T(ifelse(fx_norm ≥ 1.0e-5, max(x_norm, one(x_norm)) / (2 * fx_norm), one(x_norm)))
    else
        init_α = inv(alg.alpha)
    end

    J⁻¹ = Utils.identity_jacobian(fx, x, init_α)
    @bb J⁻¹δf = copy(x)
    @bb xᵀJ⁻¹ = copy(x)
    @bb δJ⁻¹n = copy(x)
    @bb δJ⁻¹ = copy(J⁻¹)

    abstol, reltol,
        tc_cache = NonlinearSolveBase.init_termination_cache(
        prob, abstol, reltol, fx, x, termination_condition, Val(:simple)
    )

    ls_cache = _linesearch_cache(prob, alg.linesearch, fx, x; kwargs...)
    use_linesearch = ls_cache !== nothing

    retcode, iterations, tc_cache, x, xo, δx, δf, fprev, J⁻¹, J⁻¹δf, xᵀJ⁻¹, δJ⁻¹n,
        δJ⁻¹ = Utils.init_loop_state(
        ReturnCode.Default, tc_cache, x, xo, δx, δf, fprev, J⁻¹, J⁻¹δf, xᵀJ⁻¹, δJ⁻¹n, δJ⁻¹
    )
    ReactantCore.@trace track_numbers = false while (!solved) & (iterations < maxiters)
        @bb δx = J⁻¹ × vec(fprev)
        @bb δx .*= -1

        if use_linesearch
            ls_sol = solve!(ls_cache, xo, δx)
            α = ls_sol.step_size # Ignores the return code for now
        else
            α = true
        end

        @bb @. x = xo + α * δx
        fx = NLBUtils.evaluate_f!!(prob, fx, x)
        @bb @. δf = fx - fprev

        # Termination Checks
        solved, retcode, fx, x = Utils.check_termination(tc_cache, fx, x, xo, prob)
        fx, x = Utils.fresh(fx), Utils.fresh(x)

        ReactantCore.@trace track_numbers = false if !solved
            J⁻¹, J⁻¹δf, xᵀJ⁻¹, δJ⁻¹n, δJ⁻¹ = broyden_inverse_update!!(
                J⁻¹, J⁻¹δf, xᵀJ⁻¹, δJ⁻¹n, δJ⁻¹, δx, δf
            )

            @bb copyto!(xo, x)
            @bb copyto!(fprev, fx)
            xo, fprev = Utils.fresh(xo), Utils.fresh(fprev)
        end
        iterations += 1
    end

    return Utils.simple_solution(prob, alg, x, fx, x, fx, retcode, solved)
end

# Kept out of the traced branch above, whose host expansion boxes the `@bb` temporaries.
function broyden_inverse_update!!(J⁻¹, J⁻¹δf, xᵀJ⁻¹, δJ⁻¹n, δJ⁻¹, δx, δf)
    @bb J⁻¹δf = J⁻¹ × vec(δf)
    d = dot(δx, J⁻¹δf)
    if eltype(δx) <: Real
        @bb xᵀJ⁻¹ = transpose(J⁻¹) × vec(δx)
    else
        @bb @. δJ⁻¹n = conj(δx)
        @bb xᵀJ⁻¹ = transpose(J⁻¹) × vec(δJ⁻¹n)
    end

    @bb @. δJ⁻¹n = (δx - J⁻¹δf) / d

    δJ⁻¹n_ = NLBUtils.safe_vec(δJ⁻¹n)
    xᵀJ⁻¹_ = NLBUtils.safe_vec(xᵀJ⁻¹)
    if ReactantCore.within_compile() && δJ⁻¹ isa AbstractMatrix
        @bb @. δJ⁻¹ = δJ⁻¹n_ * transpose(xᵀJ⁻¹_)
    else
        @bb δJ⁻¹ = δJ⁻¹n_ × transpose(xᵀJ⁻¹_)
    end
    @bb J⁻¹ .+= δJ⁻¹
    return J⁻¹, J⁻¹δf, xᵀJ⁻¹, δJ⁻¹n, δJ⁻¹
end
