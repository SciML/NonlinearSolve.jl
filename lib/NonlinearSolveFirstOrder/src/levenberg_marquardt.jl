"""
    LevenbergMarquardt(;
        linsolve = nothing,
        damping_initial::Real = 1.0, α_geodesic::Real = 0.75, disable_geodesic = Val(false),
        damping_increase_factor::Real = 2.0, damping_decrease_factor::Real = 3.0,
        finite_diff_step_geodesic = 0.1, b_uphill::Real = 1.0, min_damping_D::Real = 1e-8,
        autodiff = nothing, vjp_autodiff = nothing, jvp_autodiff = nothing,
        jacobian_reuse = nothing
    )

An advanced Levenberg-Marquardt implementation with the improvements suggested in
[transtrum2012improvements](@citet). Designed for large-scale and numerically-difficult
nonlinear systems.

### Keyword Arguments

  - `damping_initial`: the starting value for the damping factor. The damping factor is
    inversely proportional to the step size. The damping factor is adjusted during each
    iteration. Defaults to `1.0`. See Section 2.1 of [transtrum2012improvements](@citet).
  - `damping_increase_factor`: the factor by which the damping is increased if a step is
    rejected. Defaults to `2.0`. See Section 2.1 of [transtrum2012improvements](@citet).
  - `damping_decrease_factor`: the factor by which the damping is decreased if a step is
    accepted. Defaults to `3.0`. See Section 2.1 of [transtrum2012improvements](@citet).
  - `min_damping_D`: the minimum value of the damping terms in the diagonal damping matrix
    `DᵀD`, where `DᵀD` is given by the largest diagonal entries of `JᵀJ` yet encountered,
    where `J` is the Jacobian. It is suggested by [transtrum2012improvements](@citet) to use
    a minimum value of the elements in `DᵀD` to prevent the damping from being too small.
    Defaults to `1e-8`.
  - `disable_geodesic`: Disables Geodesic Acceleration if set to `Val(true)`. It provides
    a way to trade-off robustness for speed, though in most situations Geodesic Acceleration
    should not be disabled.
  - `jacobian_reuse`: a [`JacobianReuse`](@ref) policy, `true` to force the default policy
    on, or `false` to force it off. Defaults to `nothing`, which reuses the Jacobian when
    `length(u0) ≥ $(JACOBIAN_REUSE_SIZE_CUTOFF)`.

For the remaining arguments, see [`GeodesicAcceleration`](@ref) and
[`NonlinearSolveFirstOrder.LevenbergMarquardtTrustRegion`](@ref) documentations.
"""
function LevenbergMarquardt(;
        linsolve = nothing,
        damping_initial::Real = 1.0, α_geodesic::Real = 0.75, disable_geodesic = Val(false),
        damping_increase_factor::Real = 2.0, damping_decrease_factor::Real = 3.0,
        finite_diff_step_geodesic = 0.1, b_uphill::Real = 1.0, min_damping_D::Real = 1.0e-8,
        autodiff = nothing, vjp_autodiff = nothing, jvp_autodiff = nothing,
        jacobian_reuse = nothing
    )
    descent = DampedNewtonDescent(;
        linsolve,
        initial_damping = damping_initial,
        damping_fn = LevenbergMarquardtDampingFunction(
            damping_increase_factor, damping_decrease_factor, min_damping_D
        )
    )
    if disable_geodesic isa Val{false}
        descent = GeodesicAcceleration(descent, finite_diff_step_geodesic, α_geodesic)
    end
    trustregion = LevenbergMarquardtTrustRegion(b_uphill)
    return GeneralizedFirstOrderAlgorithm(;
        trustregion,
        descent,
        autodiff,
        vjp_autodiff,
        jvp_autodiff,
        jacobian_reuse,
        name = :LevenbergMarquardt,
        concrete_jac = Val(true)
    )
end

@concrete struct LevenbergMarquardtDampingFunction <: AbstractDampingFunction
    increase_factor
    decrease_factor
    min_damping
end

function InternalAPI.init(
        prob::AbstractNonlinearProblem, f::LevenbergMarquardtDampingFunction,
        initial_damping, J, fu, u, normal_form::Val; kwargs...
    )
    T = promote_type(eltype(u), eltype(fu))
    DᵀD = init_levenberg_marquardt_diagonal(u, T(f.min_damping))
    if normal_form isa Val{true}
        J_diag_cache = nothing
    else
        @bb J_diag_cache = similar(u)
    end
    J_damped = scale_levenberg_marquardt_diagonal(T(initial_damping), DᵀD)
    return LevenbergMarquardtDampingCache(
        T(f.increase_factor), T(f.decrease_factor), T(f.min_damping),
        T(f.increase_factor), T(initial_damping), DᵀD, J_diag_cache, J_damped, f,
        T(initial_damping)
    )
end

@concrete mutable struct LevenbergMarquardtDampingCache <: AbstractDampingFunctionCache
    increase_factor
    decrease_factor
    min_damping
    λ_factor
    λ
    DᵀD
    J_diag_cache
    J_damped
    damping_f
    initial_damping
end

function InternalAPI.reinit!(cache::LevenbergMarquardtDampingCache, args...; kwargs...)
    cache.λ = cache.initial_damping
    cache.λ_factor = cache.damping_f.increase_factor
    if !(cache.DᵀD isa Number)
        if ArrayInterface.can_setindex(cache.DᵀD.diag)
            cache.DᵀD.diag .= cache.min_damping
        else
            cache.DᵀD = Diagonal(ones(typeof(cache.DᵀD.diag)) * cache.min_damping)
        end
    end
    _scale_levenberg_marquardt_damping!(cache)
    return
end

function NonlinearSolveBase.requires_normal_form_jacobian(
        ::Union{
            LevenbergMarquardtDampingFunction, LevenbergMarquardtDampingCache,
        }
    )
    return false
end
function NonlinearSolveBase.requires_normal_form_rhs(
        ::Union{
            LevenbergMarquardtDampingFunction, LevenbergMarquardtDampingCache,
        }
    )
    return false
end
function NonlinearSolveBase.returns_norm_form_damping(
        ::Union{
            LevenbergMarquardtDampingFunction, LevenbergMarquardtDampingCache,
        }
    )
    return true
end

(damping::LevenbergMarquardtDampingCache)(::Nothing) = damping.J_damped

function InternalAPI.solve!(
        cache::LevenbergMarquardtDampingCache, J, fu, ::Val{false}; kwargs...
    )
    if cache.J_diag_cache isa Number
        cache.J_diag_cache = abs2(J)
    elseif ArrayInterface.can_setindex(cache.J_diag_cache)
        sum!(abs2, Utils.safe_vec(cache.J_diag_cache), J')
    else
        cache.J_diag_cache = vec(sum(abs2, J; dims = 1))
    end
    cache.DᵀD = update_levenberg_marquardt_diagonal!!(
        cache.DᵀD, Utils.safe_vec(cache.J_diag_cache)
    )
    _scale_levenberg_marquardt_damping!(cache)
    return cache.J_damped
end

function InternalAPI.solve!(
        cache::LevenbergMarquardtDampingCache, JᵀJ, fu, ::Val{true}; kwargs...
    )
    cache.DᵀD = update_levenberg_marquardt_diagonal!!(cache.DᵀD, JᵀJ)
    _scale_levenberg_marquardt_damping!(cache)
    return cache.J_damped
end

function NonlinearSolveBase.callback_into_cache!(
        topcache, cache::LevenbergMarquardtDampingCache, args...
    )
    accepted = NonlinearSolveBase.last_step_accepted(topcache.trustregion_cache) &
        NonlinearSolveBase.last_step_accepted(topcache.descent_cache)
    cache.λ_factor = ifelse(accepted, 1 / cache.decrease_factor, cache.λ_factor)
    cache.λ *= cache.λ_factor
    return cache.λ_factor = cache.increase_factor
end

"""
    LevenbergMarquardtTrustRegion(b_uphill)

Trust Region method for [`LevenbergMarquardt`](@ref). This method is tightly coupled with
the Levenberg-Marquardt method and works by directly updating the damping parameter instead
of specifying a trust region radius.

### Arguments

  - `b_uphill`: a factor that determines if a step is accepted or rejected. The standard
    choice in the Levenberg-Marquardt method is to accept all steps that decrease the cost
    and reject all steps that increase the cost. Although this is a natural and safe choice,
    it is often not the most efficient. Finite downhill moves are always accepted. A finite
    equal-cost step is accepted if it changes the iterate and the velocity alignment is
    nonnegative, with no previous velocity or a zero velocity treated as neutral. To decide
    whether an uphill move will be accepted at each iteration ``i``, we compute
    ``\\beta_i = \\cos(v_{\\text{new}}, v_{\\text{old}})``, which denotes the cosine angle
    between the proposed velocity ``v_{\\text{new}}`` and the velocity of the last accepted
    step ``v_{\\text{old}}`` using the Euclidean norm, independent of the residual norm.
    Finite uphill moves are accepted only if ``\\beta_i > 0``, ``b_{\\text{uphill}} > 0``,
    and ``(1-\\beta_i)^{b_{\\text{uphill}}} C_{i+1} < C_i``, where ``C_i`` is the cost at
    iteration ``i``. Reasonable choices for `b_uphill` are `1.0` or `2.0`, with
    `b_uphill = 2.0` allowing higher uphill moves than `b_uphill = 1.0`. When
    `b_uphill = 0.0`, no uphill moves will be accepted. Defaults to `1.0`. See Section 4 of
    [transtrum2012improvements](@citet).
"""
@concrete struct LevenbergMarquardtTrustRegion <: AbstractTrustRegionMethod
    β_uphill
end

function InternalAPI.init(
        prob::AbstractNonlinearProblem, alg::LevenbergMarquardtTrustRegion,
        f::NonlinearFunction, fu, u, p, args...;
        stats, internalnorm::F = L2_NORM, kwargs...
    ) where {F}
    T = promote_type(eltype(u), eltype(fu))
    @bb v = copy(u)
    @bb u_cache = similar(u)
    @bb fu_cache = similar(fu)
    last_step_accepted = NonlinearSolveBase.maybe_traced(false)
    return LevenbergMarquardtTrustRegionCache(
        f, p, v, real(zero(T)), internalnorm, real(T(alg.β_uphill)), last_step_accepted,
        u_cache, fu_cache, stats
    )
end

@concrete mutable struct LevenbergMarquardtTrustRegionCache <:
    AbstractTrustRegionMethodCache
    f
    p
    v_cache
    velocity_scale_old
    internalnorm
    β_uphill
    last_step_accepted
    u_cache
    fu_cache
    stats::NLStats
end

function InternalAPI.reinit!(
        cache::LevenbergMarquardtTrustRegionCache; p = cache.p, u0 = cache.v_cache, kwargs...
    )
    cache.p = p
    @bb copyto!(cache.v_cache, u0)
    cache.velocity_scale_old = zero(cache.velocity_scale_old)
    return cache.last_step_accepted = false
end

function InternalAPI.solve!(
        cache::LevenbergMarquardtTrustRegionCache, J, fu, u, δu, descent_stats
    )
    # This should be true if Geodesic Acceleration is being used
    v = hasfield(typeof(descent_stats), :v) ? descent_stats.v : δu
    velocity_scale = if eltype(v) <: Complex
        maximum(x -> max(abs(real(x)), abs(imag(x))), v; init = real(zero(eltype(v))))
    else
        LinearAlgebra.norm(v, Inf)
    end

    if ReactantCore.within_compile()
        return _solve_levenberg_marquardt_trust_region_traced!(
            cache, fu, u, δu, v, velocity_scale
        )
    end

    cache.last_step_accepted = false
    @bb @. cache.u_cache = u + δu
    finite_iterate = cache.u_cache isa Number ? isfinite(cache.u_cache) :
        all(isfinite, cache.u_cache)
    if !finite_iterate || !isfinite(velocity_scale)
        return false, cache.u_cache, fu
    end

    cache.fu_cache = Utils.evaluate_f!!(cache.f, cache.fu_cache, cache.u_cache, cache.p)
    cache.stats.nf += 1
    finite_residual = cache.fu_cache isa Number ? isfinite(cache.fu_cache) :
        all(isfinite, cache.fu_cache)
    finite_residual || return false, cache.u_cache, cache.fu_cache

    loss = cache.internalnorm(cache.fu_cache)
    loss_old = cache.internalnorm(fu)

    cache.last_step_accepted = if !isfinite(loss)
        false
    elseif loss < loss_old
        true
    else
        velocity_scale_old = cache.velocity_scale_old
        β = if iszero(velocity_scale_old) || iszero(velocity_scale)
            zero(velocity_scale)
        else
            # Scale first so the Euclidean lengths are representable before normalization.
            v_unit = v ./ velocity_scale
            v_old_unit = cache.v_cache ./ velocity_scale_old
            norm_v = LinearAlgebra.norm(v_unit)
            norm_v_old = LinearAlgebra.norm(v_old_unit)
            @bb @. v_unit = v_unit / norm_v
            @bb @. v_old_unit = v_old_unit / norm_v_old
            clamp(real(dot(v_unit, v_old_unit)), -1, 1)
        end
        if loss == loss_old
            β ≥ 0 && cache.u_cache != u
        else
            β > 0 && cache.β_uphill > 0 && (1 - β)^cache.β_uphill * loss < loss_old
        end
    end
    if cache.last_step_accepted
        cache.velocity_scale_old = velocity_scale
        @bb copyto!(cache.v_cache, v)
    end

    return cache.last_step_accepted, cache.u_cache, cache.fu_cache
end

function _solve_levenberg_marquardt_trust_region_traced!(
        cache::LevenbergMarquardtTrustRegionCache, fu, u, δu, v, velocity_scale
    )
    cache.u_cache = _trial_iterate!!(cache.u_cache, u, δu)
    finite_iterate = cache.u_cache isa Number ? isfinite(cache.u_cache) :
        all(isfinite, cache.u_cache)
    finite_velocity = isfinite(velocity_scale)
    cache.fu_cache = Utils.evaluate_f!!(cache.f, cache.fu_cache, cache.u_cache, cache.p)
    finite_residual = cache.fu_cache isa Number ? isfinite(cache.fu_cache) :
        all(isfinite, cache.fu_cache)
    loss = cache.internalnorm(cache.fu_cache)
    loss_old = cache.internalnorm(fu)
    accepted = _lm_traced_step_accepted(
        cache, v, velocity_scale, u, loss, loss_old,
        finite_iterate & finite_velocity & finite_residual
    )
    cache.last_step_accepted = accepted
    cache.velocity_scale_old = ifelse(accepted, velocity_scale, cache.velocity_scale_old)
    cache.v_cache = _accept_trial!!(cache.v_cache, v, accepted)
    return accepted, cache.u_cache, cache.fu_cache
end

function _lm_traced_step_accepted(
        cache, v, velocity_scale, u, loss, loss_old, finite_trial
    )
    velocity_scale_old = cache.velocity_scale_old
    scales_nonzero = !iszero(velocity_scale_old) & !iszero(velocity_scale)
    β = _lm_traced_alignment(v, cache.v_cache, velocity_scale, velocity_scale_old, scales_nonzero)
    moved = _lm_iterate_moved(cache.u_cache, u)
    downhill = loss < loss_old
    equal_cost = loss == loss_old
    equal_ok = (β ≥ 0) & moved
    uphill_ok = (β > 0) & (cache.β_uphill > 0) &
        ((1 - β)^cache.β_uphill * loss < loss_old)
    return finite_trial & isfinite(loss) & (downhill | ifelse(equal_cost, equal_ok, uphill_ok))
end

# Scale before normalizing so the Euclidean lengths stay representable.
function _lm_traced_alignment(v, v_old, velocity_scale, velocity_scale_old, scales_nonzero)
    safe_scale = ifelse(scales_nonzero, velocity_scale, one(velocity_scale))
    safe_scale_old = ifelse(scales_nonzero, velocity_scale_old, one(velocity_scale))
    v_unit = _lm_unit_velocity(v, safe_scale)
    v_old_unit = _lm_unit_velocity(v_old, safe_scale_old)
    β = clamp(real(dot(v_unit, v_old_unit)), -1, 1)
    return ifelse(scales_nonzero, β, zero(velocity_scale))
end

function _lm_unit_velocity(v, scale)
    scaled = _lm_divide_velocity(v, scale)
    magnitude = LinearAlgebra.norm(scaled)
    return _lm_divide_velocity(scaled, ifelse(iszero(magnitude), one(magnitude), magnitude))
end

_lm_divide_velocity(v::Number, scale) = v / scale
_lm_divide_velocity(v, scale) = v ./ scale

_lm_iterate_moved(u_new::Number, u) = u_new != u
_lm_iterate_moved(u_new, u) = !all(u_new .== u)

update_levenberg_marquardt_diagonal!!(y::Number, x::Number) = max(y, x)
function update_levenberg_marquardt_diagonal!!(y::Diagonal, x::AbstractVecOrMat)
    if ArrayInterface.can_setindex(y.diag)
        if ArrayInterface.fast_scalar_indexing(y.diag)
            if ndims(x) == 1
                @simd ivdep for i in axes(x, 1)
                    @inbounds y.diag[i] = max(y.diag[i], x[i])
                end
            else
                @simd ivdep for i in axes(x, 1)
                    @inbounds y.diag[i] = max(y.diag[i], x[i, i])
                end
            end
        else
            if ndims(x) == 1
                @. y.diag = max(y.diag, x)
            else
                y.diag .= max.(y.diag, @view(x[diagind(x)]))
            end
        end
        return y
    end
    ndims(x) == 1 && return Diagonal(max.(y.diag, x))
    return Diagonal(max.(y.diag, diag(x)))
end

init_levenberg_marquardt_diagonal(u::Number, v) = oftype(u, v)
init_levenberg_marquardt_diagonal(u::SArray, v) = Diagonal(ones(typeof(vec(u))) * v)
function init_levenberg_marquardt_diagonal(u, v)
    d = similar(vec(u))
    d .= v
    return Diagonal(d)
end

scale_levenberg_marquardt_diagonal(λ, DᵀD::Number) = λ * DᵀD
function scale_levenberg_marquardt_diagonal(λ, DᵀD::Diagonal)
    return Diagonal(λ .* DᵀD.diag)
end

# Host reuses `J_damped`. Under Reactant compilation the
# allocating scale is used so traced buffers are not mutated through aliases.
function _scale_levenberg_marquardt_damping!(cache::LevenbergMarquardtDampingCache)
    if ReactantCore.within_compile() || cache.J_damped isa Number ||
            !(cache.J_damped isa Diagonal) ||
            !ArrayInterface.can_setindex(cache.J_damped.diag)
        cache.J_damped = scale_levenberg_marquardt_diagonal(cache.λ, cache.DᵀD)
        return cache.J_damped
    end
    @bb @. cache.J_damped = cache.λ * cache.DᵀD
    return cache.J_damped
end
