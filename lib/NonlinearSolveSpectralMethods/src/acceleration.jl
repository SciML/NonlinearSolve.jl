init_acceleration(::Nothing, u, fu, prob) = nothing
function init_acceleration(p::Int, u, fu, prob)
    T = promote_type(eltype(u), eltype(fu))
    S = u isa Number ? Matrix{T}(undef, 1, p) : similar(u, T, length(u), p)
    Y = similar(S)
    work = Y isa Matrix{<:Union{Float32, Float64}} ? similar(Y) : nothing
    @bb candidate = similar(u)
    residual = SciMLBase.isinplace(prob) ? similar(fu) : nothing
    return (; S, Y, work, candidate, residual)
end

function store_pair!(history, i, cache)
    if cache.u isa Number
        history.S[1, i] = cache.u - cache.u_cache
        history.Y[1, i] = cache.fu - cache.fu_cache
    else
        s = reshape(view(history.S, :, i), size(cache.u))
        y = reshape(view(history.Y, :, i), size(cache.fu))
        map!(-, s, cache.u, cache.u_cache)
        map!(-, y, cache.fu, cache.fu_cache)
    end
    return
end

function set_residual!(cache, fu)
    if SciMLBase.isinplace(cache.prob)
        copyto!(cache.fu, fu)
    else
        cache.fu = fu
    end
    return
end

# Algorithm 2.1, steps 4–5 of Birgin et al. (arXiv:2104.13447).
function accelerate!(cache, history)
    # A common column permutation of S and Y leaves S * pinv(Y) unchanged.
    p = size(history.S, 2)
    i = mod1(cache.nsteps + 1, p)
    store_pair!(history, i, cache)
    accepted = try_secant_step!(cache, history, 1:min(cache.nsteps + 1, p))
    if NonlinearSolveBase.get_postcondition(cache) !== nothing
        # Correct only the winner. The corrector sees the previous accepted residual.
        if SciMLBase.isinplace(cache.prob) || cache.fu_cache isa typeof(cache.fu)
            set_residual!(cache, cache.fu_cache)
        else
            # A copy of an out-of-place residual view need not be a view.
            Utils.evaluate_f!(cache, cache.u_cache, cache.p)
        end
        cache.u = NonlinearSolveBase.apply_postcondition!!(cache.u, cache.u_cache, cache)
        Utils.evaluate_f!(cache, cache.u, cache.p)
        store_pair!(history, i, cache)
    elseif accepted
        store_pair!(history, i, cache)
    end
    return
end

# Keep the minimum-norm solve for square, rank-deficient histories too.
secant_step!(::Nothing, S, Y, rhs) = S * (svd(Y) \ rhs)
function secant_step!(work, S, Y, rhs)
    # Factor only the active columns, preserving the accepted pairs. After the
    # solve the factorization's input can double as the step buffer.
    A = view(work, :, axes(Y, 2))
    weights = svd!(copyto!(A, Y)) \ rhs
    return mul!(view(work, :, 1), S, weights)
end

function try_secant_step!(cache, history, cols)
    S = view(history.S, :, cols)
    Y = view(history.Y, :, cols)
    trial_norm = norm(cache.fu)
    iszero(trial_norm) && return false
    all(isfinite, Y) && all(isfinite, S) && !iszero(Y) || return false

    rhs = cache.fu_cache isa Number ? [cache.fu_cache] : vec(cache.fu_cache)
    step = secant_step!(history.work, S, Y, rhs)
    δ = cache.u isa Number ? only(step) : reshape(step, size(cache.u))
    u = history.candidate
    @bb @. u = cache.u_cache - δ
    all(isfinite, u) && u != cache.u && u != cache.u_cache || return false

    # Keep the line-search trial intact until the candidate wins.
    cache.stats.nf += 1
    fu = if SciMLBase.isinplace(cache.prob)
        cache.prob.f(history.residual, u, cache.p)
        history.residual
    else
        cache.prob.f(u, cache.p)
    end
    candidate_norm = norm(fu)
    candidate_norm < trial_norm || return false
    # A nearly stationary projection can keep winning against a nonmonotone
    # trial without making progress. Retain the trial in that case.
    if candidate_norm ≈ norm(cache.fu_cache) && u ≈ cache.u_cache
        return false
    end
    @bb copyto!(cache.u, u)
    set_residual!(cache, fu)
    return true
end
