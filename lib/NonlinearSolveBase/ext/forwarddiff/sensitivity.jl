function _dual_abs2(x::Dual)
    acc = _dual_abs2(ForwardDiff.value(x))
    ps = Tuple(ForwardDiff.partials(x))
    return isempty(ps) ? acc : acc + sum(_dual_abs2, ps)
end
_dual_abs2(x) = abs2(x)
function _dual_leaf_norm(A)
    if isempty(A)
        E = eltype(A)
        return _is_concrete_num_type(E) ? zero(real(_strip_all_duals(zero(E)))) : 0.0
    end
    return sqrt(sum(_dual_abs2, A))
end

function _nullspace_projection(Jᵤ, Jᵤ_U0, U0ₚ)
    return U0ₚ - NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jᵤ_U0)
end

# Compute `(I - J⁺ J) U0ₚ` via a primal-SVD row-space basis and the saddle-point
# system `[I Jᵣ'; Jᵣ 0] [w; λ] = [U0ₚ; 0]`, which stays exact to all nested Dual
# orders for constant-rank `Jᵤ` (even with varying column space) because an
# invertible left factor cancels in the row-space orthogonal projector.
function _nullspace_projection(Jᵤ::AbstractMatrix{<:Dual}, Jᵤ_U0, U0ₚ)
    m, n = size(Jᵤ)
    J0 = float.(_strip_all_duals.(Array(Jᵤ)))
    all(isfinite, J0) ||
        return U0ₚ - NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jᵤ_U0)
    if eltype(J0) <: Union{Float32, Float64, ComplexF32, ComplexF64}
        F = LinearAlgebra.svd(J0)
        isempty(F.S) && return U0ₚ
        smax = F.S[1]
        iszero(smax) && return U0ₚ
        tol = max(m, n) * eps(typeof(smax)) * smax
        r = count(>(tol), F.S)
        r == 0 && return U0ₚ
        r == n && return nothing
        scale = inv(smax)
        Jr = if r == m
            scale .* Array(Jᵤ)
        else
            Ur = @view F.U[:, 1:r]
            (scale .* Ur') * Array(Jᵤ)
        end
    else
        k = min(m, n)
        k == 0 && return U0ₚ
        F = LinearAlgebra.qr(J0, LinearAlgebra.ColumnNorm())
        R = F.R
        smax = abs(R[1, 1])
        iszero(smax) && return U0ₚ
        tol = max(m, n) * eps(typeof(smax)) * smax
        r = count(i -> abs(R[i, i]) > tol, 1:k)
        r == 0 && return U0ₚ
        r == n && return nothing
        scale = inv(smax)
        Jr = if r == m
            scale .* Array(Jᵤ)
        else
            Ur = @view Matrix(F.Q)[:, 1:r]
            (scale .* Ur') * Array(Jᵤ)
        end
    end
    T = _safe_promote_val_type(eltype(Jr), eltype(U0ₚ))
    K = zeros(T, n + r, n + r)
    for i in 1:n
        K[i, i] = one(T)
    end
    K[1:n, (n + 1):(n + r)] .= Jr'
    K[(n + 1):(n + r), 1:n] .= Jr
    rhs = zeros(T, n + r, size(U0ₚ, 2))
    rhs[1:n, :] .= U0ₚ
    sol = K \ rhs
    return sol[1:n, :]
end

@inline _all_same_col_eltype(cols::Tuple) = all(c -> eltype(c) === eltype(first(cols)), cols)
function _cols_promotable_eltype(cols::Tuple)
    return foldl(
        (acc, c) -> acc === _UnorderableDual ? _UnorderableDual :
            _safe_promote_type_or_unord(acc, eltype(c)),
        Base.tail(cols); init = eltype(first(cols)),
    )
end
function _tighten_leaf(x::Dual{T, V, N}) where {T, V, N}
    _is_concrete_num_type(Dual{T, V, N}) && return x
    v = _tighten_leaf(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(_tighten_leaf, Tuple(ForwardDiff.partials(x))))
    return _SafeDualPair{T}()(v, ps)
end
function _tighten_leaf(x::Complex{<:Dual})
    _is_concrete_num_type(typeof(x)) && return x
    return Complex(_tighten_leaf(real(x)), _tighten_leaf(imag(x)))
end
_tighten_leaf(x) = x

function _tighten_col(c::AbstractVector)
    (_is_concrete_num_type(eltype(c)) || isempty(c)) && return c
    ct = map(_tighten_leaf, c)
    _is_concrete_num_type(eltype(ct)) && return ct
    P = foldl(
        (acc, x) -> acc === _UnorderableDual ? _UnorderableDual :
            _safe_promote_type_or_unord(acc, typeof(x)),
        Iterators.drop(ct, 1); init = typeof(first(ct)),
    )
    if P !== _UnorderableDual && _is_concrete_num_type(P)
        return map(_ConvertEltype{P}(), ct)
    end
    return ct
end

@inline function _cols_safe_for_hcat(cols::Tuple)
    all(c -> _is_concrete_num_type(eltype(c)), cols) || return false
    _all_same_col_eltype(cols) && return true
    P = _cols_promotable_eltype(cols)
    return P !== _UnorderableDual && _is_concrete_num_type(P)
end

_is_exact_zero(x::Dual) =
    _is_exact_zero(ForwardDiff.value(x)) && all(_is_exact_zero, ForwardDiff.partials(x))
_is_exact_zero(x::Complex) = _is_exact_zero(real(x)) && _is_exact_zero(imag(x))
_is_exact_zero(x) = iszero(x)

function _to_one_based_mat(A::AbstractMatrix)
    all(ax -> first(ax) == 1, axes(A)) && return A
    m, n = size(A)
    out = Matrix{eltype(A)}(undef, m, n)
    for (oj, j) in enumerate(axes(A, 2)), (oi, i) in enumerate(axes(A, 1))
        out[oi, oj] = A[i, j]
    end
    return out
end

function _matvec_skip_zero(A::AbstractMatrix, v::AbstractVector)
    m = size(A, 1)
    E_z = _is_concrete_num_type(eltype(A)) ? eltype(A) : Float64
    out = Vector{Number}(undef, m)
    for (oi, i) in enumerate(axes(A, 1))
        acc = nothing
        for (k, vk_i) in zip(axes(A, 2), eachindex(v))
            aik = A[i, k]
            vk = v[vk_i]
            if !_is_exact_zero(aik) && !_is_exact_zero(vk)
                prod = aik * vk
                acc = acc === nothing ? prod : acc + prod
            end
        end
        out[oi] = acc === nothing ? zero(E_z) : acc
    end
    return out
end

function _solve_abstract_col(Jᵤ, cj)
    Jᵤ_1 = _to_one_based_mat(Jᵤ)
    m = size(Jᵤ_1, 1)
    E_j = _is_concrete_num_type(eltype(Jᵤ_1)) ? eltype(Jᵤ_1) : Float64
    Jinv = NonlinearSolveBase.implicit_sensitivity_solve(
        Jᵤ_1, Matrix{E_j}(LinearAlgebra.I, m, m)
    )
    return _matvec_skip_zero(Jinv, cj)
end

function _apply_u0_kernel_partials_mat(Jᵤ, z, d::Dual{T, V, N}, u0, u0_cols) where {T, V, N}
    nU0 = maximum(_dual_leaf_norm, u0_cols; init = 0.0)
    iszero(nU0) && return z
    z_rows = axes(z, 1)
    z_cols = axes(z, 2)
    rows = length(z_rows)
    out = Matrix{Number}(undef, rows, N)
    Jᵤ_1 = _to_one_based_mat(Jᵤ)
    for j in 1:N
        cj = u0_cols[j]
        n_cj = _dual_leaf_norm(cj)
        if iszero(n_cj)
            for i in 1:rows
                out[i, j] = z[z_rows[i], z_cols[j]]
            end
            continue
        end
        E_j = eltype(Jᵤ_1)
        E_u = eltype(cj)
        Jᵤ_j = Jᵤ_1
        cj_mat = if firstindex(cj) != 1
            m_cj = Matrix{E_u}(undef, length(cj), 1)
            for (oi, ik) in enumerate(eachindex(cj))
                m_cj[oi, 1] = cj[ik]
            end
            m_cj
        else
            reshape(cj, :, 1)
        end
        if E_j !== E_u
            E_raw = _safe_promote_type_or_unord(E_j, E_u)
            if E_raw !== _UnorderableDual
                E_c = _safe_promote_val_type(E_j, E_u)
                if _is_concrete_num_type(E_c)
                    Jᵤ_j = E_j === E_c ? Jᵤ_1 : map(_ConvertEltype{E_c}(), Jᵤ_1)
                    cj_mat = E_u === E_c ? cj_mat : map(_ConvertEltype{E_c}(), cj_mat)
                end
            end
        end
        corr = if !_is_concrete_num_type(eltype(cj))
            Jᵤ_c = _matvec_skip_zero(Jᵤ_1, cj)
            cj_first = firstindex(cj)
            if all(_is_exact_zero, Jᵤ_c)
                reshape(Number[cj[cj_first + i - 1] for i in 1:rows], :, 1)
            else
                proj = _solve_abstract_col(Jᵤ_1, Jᵤ_c)
                reshape(
                    Number[
                        let cj_i = cj[cj_first + i - 1], pi_v = proj[i]
                            _is_exact_zero(pi_v) ? cj_i : (_is_exact_zero(cj_i) ? -pi_v : cj_i - pi_v)
                        end
                            for i in 1:rows
                    ],
                    :, 1,
                )
            end
        else
            Jᵤ_U0 = Jᵤ_j * cj_mat
            all(_is_exact_zero, Jᵤ_U0) ? cj_mat : _nullspace_projection(Jᵤ_j, Jᵤ_U0, cj_mat)
        end
        if corr === nothing
            for i in 1:rows
                out[i, j] = z[z_rows[i], z_cols[j]]
            end
            continue
        end
        base_zero = (_is_concrete_num_type(eltype(corr))) ?
            _strip_all_duals(zero(eltype(corr))) : zero(n_cj)
        tol = sqrt(eps(float(real(base_zero))))
        if _dual_leaf_norm(corr) > tol * nU0
            for i in 1:rows
                zi = z[z_rows[i], z_cols[j]]
                ci = corr[i, 1]
                if _is_exact_zero(ci)
                    out[i, j] = zi
                elseif _is_exact_zero(zi)
                    out[i, j] = -ci
                else
                    if typeof(zi) !== typeof(ci) && (zi isa Dual || ci isa Dual)
                        E_zraw = _safe_promote_type_or_unord(typeof(zi), typeof(ci))
                        if E_zraw !== _UnorderableDual
                            E_z = _safe_promote_val_type(typeof(zi), typeof(ci))
                            if _is_concrete_num_type(E_z)
                                zi = zi isa E_z ? zi : _convert_dual_leaf(E_z, zi)
                                ci = ci isa E_z ? ci : _convert_dual_leaf(E_z, ci)
                            end
                        end
                    end
                    out[i, j] = zi - ci
                end
            end
        else
            for i in 1:rows
                out[i, j] = z[z_rows[i], z_cols[j]]
            end
        end
    end
    return out
end

function _apply_u0_kernel_partials(Jᵤ, z, d::Dual{T, V, N}, u0) where {T, V, N}
    (N == 0 || !_has_tag_duals(d, u0)) && return z
    u0_cols = ntuple(j -> _tighten_col(vec(map(x -> _partial_for_tag(d, x, j), u0))), Val(N))
    if !_cols_safe_for_hcat(u0_cols)
        return _apply_u0_kernel_partials_mat(Jᵤ, z, d, u0, u0_cols)
    end
    U0ₚ = hcat(u0_cols...)
    nU0 = _dual_leaf_norm(U0ₚ)
    iszero(nU0) && return z
    E_j = eltype(Jᵤ)
    E_u = eltype(U0ₚ)
    if E_j !== E_u
        E_c = _safe_promote_val_type(E_j, E_u)
        if _is_concrete_num_type(E_c)
            Jᵤ = E_j === E_c ? Jᵤ : map(_ConvertEltype{E_c}(), Jᵤ)
            U0ₚ = E_u === E_c ? U0ₚ : map(_ConvertEltype{E_c}(), U0ₚ)
        end
    end
    Jᵤ = _to_one_based_mat(Jᵤ)
    Jᵤ_U0 = Jᵤ * U0ₚ
    corr = all(_is_exact_zero, Jᵤ_U0) ? U0ₚ : _nullspace_projection(Jᵤ, Jᵤ_U0, U0ₚ)
    corr === nothing && return z
    base_zero = _is_concrete_num_type(eltype(corr)) ? _strip_all_duals(zero(eltype(corr))) : zero(nU0)
    tol = sqrt(eps(float(real(base_zero))))
    if _dual_leaf_norm(corr) > tol * nU0
        if eltype(z) !== eltype(corr) && (eltype(z) <: Dual || eltype(corr) <: Dual)
            E_z = _safe_promote_val_type(eltype(z), eltype(corr))
            z = eltype(z) === E_z ? z : map(_ConvertEltype{E_z}(), z)
            corr = eltype(corr) === E_z ? corr : map(_ConvertEltype{E_z}(), corr)
        end
        return z - corr
    end
    return z
end

struct _PostconditionSolutionCache{U, FU, A, R}
    u::U
    fu::FU
    nsteps::Int
    abstol::A
    reltol::R
end
NonlinearSolveBase.get_u(c::_PostconditionSolutionCache) = c.u
NonlinearSolveBase.get_fu(c::_PostconditionSolutionCache) = c.fu
NonlinearSolveBase.get_nsteps(c::_PostconditionSolutionCache) = c.nsteps
NonlinearSolveBase.get_abstol(c::_PostconditionSolutionCache) = c.abstol
NonlinearSolveBase.get_reltol(c::_PostconditionSolutionCache) = c.reltol

function _sanitize_post_cache(san, c)
    c === nothing && return nothing
    u_c = NonlinearSolveBase.get_u(c)
    fu_c = NonlinearSolveBase.get_fu(c)
    return _PostconditionSolutionCache(
        GC.@preserve(u_c, _map_duals(san, u_c)),
        GC.@preserve(fu_c, _map_duals(san, fu_c)),
        NonlinearSolveBase.get_nsteps(c),
        _primal_tol(NonlinearSolveBase.get_abstol(c)),
        _primal_tol(NonlinearSolveBase.get_reltol(c)),
    )
end

_restore_dual_type(::Type{Dual{ForwardDiff.Tag{_SafeTag{S}, W}, V, N}}) where {S, W, V, N} =
    Dual{S, _restore_dual_type(V), N}
_restore_dual_type(
    ::Type{Dual{ForwardDiff.Tag{_SafeTagAfter{S, W0}, W}, V, N}}
) where {S, W0, W, V, N} = Dual{S, _restore_dual_type(V), N}
_restore_dual_type(::Type{Dual{T, V, N}}) where {T, V, N} = Dual{T, _restore_dual_type(V), N}
_restore_dual_type(::Type{Complex{V}}) where {V} = Complex{_restore_dual_type(V)}
_restore_dual_type(::Type{V}) where {V} =
    V isa Union ? Union{_restore_dual_type(V.a), _restore_dual_type(V.b)} : V

function _restore_partials(rest, p::ForwardDiff.Partials{N, V}) where {N, V}
    V_rest = _restore_dual_type(V)
    N == 0 && return ForwardDiff.Partials{0, V_rest}(())
    return _make_partials(
        V_rest, map(x -> GC.@preserve(x, _map_duals(rest, x)), Tuple(p))
    )
end
_restore_partials(rest, ps::AbstractArray) = map(p -> _restore_partials(rest, p), ps)

function _apply_postcondition_dual(
        post, prob, alg, u, u_partials, dual, dual_p, post_cache
    )
    skip_transformed = post isa NonlinearSolveBase.PostconditionSpecifier{
        NonlinearSolveBase.PostconditionSpace.Transformed,
    } && hasfield(typeof(prob), :lb) && hasfield(typeof(prob), :ub) &&
        (prob.lb !== nothing || prob.ub !== nothing) &&
        NonlinearSolveBase.needs_bounds_transform(prob, alg)
    skip_transformed && return nothing
    u_dual = NonlinearSolveBase.nonlinearsolve_dual_solution(u, u_partials, dual)
    if SciMLBase.isinplace(prob)
        u_out = copy(u_dual)
        post(u_out, u_dual, dual_p, post_cache)
        return u_out
    else
        return post(u_dual, u_dual, dual_p, post_cache)
    end
end

_dual_tag(::Dual{T}) where {T} = T
_dual_npartials(::Dual{T, V, N}) where {T, V, N} = N
_dual_npartials_val(::Dual{T, V, N}) where {T, V, N} = Val(N)

@inline function _retag_value_type(::Type{V_work}, ::Type{U_el}, d_vp, san) where {V_work, U_el}
    V0 = U_el <: Dual ? (V_work <: Dual ? _safe_promote_val_type(V_work, U_el) : U_el) : V_work
    d_vp isa Dual || return V0
    d_vp_work = san === nothing ? d_vp : san(d_vp)
    return V0 <: Dual ? _safe_promote_val_type(V0, typeof(d_vp_work)) : typeof(d_vp_work)
end

@inline function _zero_retag_dual(::Type{T_retag}, ::Type{V_tag}, ::Val{N}) where {T_retag, V_tag, N}
    if _is_concrete_num_type(V_tag)
        z = zero(V_tag)
        return Dual{T_retag}(z, _make_partials(V_tag, ntuple(_ -> z, Val(N))))
    end
    ok, z = _materialize_zero(V_tag)
    zv = ok ? z : 0.0
    return Dual{T_retag, V_tag, N}(zv, _nonconcrete_partials(V_tag, Val(N), zv))
end

function _dual_zero_bounds(prob)
    hasfield(typeof(prob), :lb) || return false
    return _combine_dual(_dual_zero(prob.lb), _dual_zero(prob.ub))
end

# Partials of the root `sol.u` with respect to the Duals in `p` (or bounds), whose
# primal is `values_p`.
function _root_partials(
        prob, sol, p, values_p, u = sol.u, postcondition = nothing, d_hint = nothing,
        alg = sol.alg, post_cache = nothing, u0_ad = nothing
    )
    # ForwardDiff tags created here do not match the wrapper signatures.
    ad_prob = _unwrap_f(prob)
    d_p = _dual_zero(p)
    d = d_hint isa Dual ? _merge_outer_dual(d_hint, d_p) : d_p
    d = _merge_outer_dual(d, _dual_zero_bounds(ad_prob))
    _dual_npartials(d) == 0 && return _zero_partials(u, d)
    V = typeof(ForwardDiff.value(d))
    has_bounds = hasfield(typeof(ad_prob), :lb) &&
        (ad_prob.lb !== nothing || ad_prob.ub !== nothing)
    d_vp = _dual_zero(values_p)
    d_lb = has_bounds ? _dual_zero(ad_prob.lb) : false
    d_ub = has_bounds ? _dual_zero(ad_prob.ub) : false
    u0 = ad_prob isa IntervalNonlinearProblem ? nothing :
        (u0_ad === nothing ? ad_prob.u0 : u0_ad)
    need_san = _has_symbol_tag(V) || _has_symbol_tag(eltype(u)) ||
        (d_vp isa Dual && _has_symbol_tag(typeof(d_vp))) ||
        (d_lb isa Dual && _has_symbol_tag(typeof(d_lb))) ||
        (d_ub isa Dual && _has_symbol_tag(typeof(d_ub)))
    san = need_san ? _build_sanitizer(
            d, u, p, values_p,
            has_bounds ? ad_prob.lb : nothing,
            has_bounds ? ad_prob.ub : nothing,
            u0,
            post_cache === nothing ? nothing : NonlinearSolveBase.get_u(post_cache),
            post_cache === nothing ? nothing : NonlinearSolveBase.get_fu(post_cache),
        ) : nothing
    if need_san
        d_work = san(d)
        V_work = typeof(ForwardDiff.value(d_work))
        u_work = GC.@preserve u _map_duals(san, u)
        values_p_work = GC.@preserve values_p _map_duals(san, values_p)
    else
        d_work = d
        V_work = V
        u_work = u
        values_p_work = values_p
    end
    V_tag = _retag_value_type(V_work, eltype(u_work), d_vp, san)
    V_retag = need_san ? _retag_value_type(V, eltype(u), d_vp, nothing) : V_tag
    has_dual_bounds = has_bounds && (d_lb isa Dual || d_ub isa Dual)
    use_projected_vjp = ad_prob isa NonlinearLeastSquaresProblem || has_bounds
    lb_u = use_projected_vjp ? _strip_bound_for_tag(ad_prob.lb, d, san) : nothing
    ub_u = use_projected_vjp ? _strip_bound_for_tag(ad_prob.ub, d, san) : nothing
    d_lb_u = lb_u === nothing ? false : _dual_zero(lb_u)
    d_ub_u = ub_u === nothing ? false : _dual_zero(ub_u)
    if use_projected_vjp
        if d_lb_u isa Dual
            V_tag = V_tag <: Dual ? _safe_promote_val_type(V_tag, typeof(d_lb_u)) : typeof(d_lb_u)
        end
        if d_ub_u isa Dual
            V_tag = V_tag <: Dual ? _safe_promote_val_type(V_tag, typeof(d_ub_u)) : typeof(d_ub_u)
        end
        if need_san
            lb_u_raw = _strip_bound_for_tag(ad_prob.lb, d, nothing)
            ub_u_raw = _strip_bound_for_tag(ad_prob.ub, d, nothing)
            d_lb_u_raw = lb_u_raw === nothing ? false : _dual_zero(lb_u_raw)
            d_ub_u_raw = ub_u_raw === nothing ? false : _dual_zero(ub_u_raw)
            if d_lb_u_raw isa Dual
                V_retag = V_retag <: Dual ?
                    _safe_promote_val_type(V_retag, typeof(d_lb_u_raw)) : typeof(d_lb_u_raw)
            end
            if d_ub_u_raw isa Dual
                V_retag = V_retag <: Dual ?
                    _safe_promote_val_type(V_retag, typeof(d_ub_u_raw)) : typeof(d_ub_u_raw)
            end
        else
            V_retag = V_tag
        end
    end
    D_retag = V_retag === V ? typeof(d) :
        Dual{typeof(d).parameters[1], V_retag, _dual_npartials(d)}
    values_p_jac = values_p_work
    if V_tag <: Dual
        w_b = _WidenInnerDual{V_tag}()
        if _dual_zero(u_work) isa Dual
            u_work = GC.@preserve u_work _map_duals(w_b, u_work)
        end
        if _dual_zero(values_p_work) isa Dual
            values_p_jac = GC.@preserve values_p_work _map_duals(w_b, values_p_work)
        end
        if d_lb_u isa Dual
            lb_u = GC.@preserve lb_u _map_duals(w_b, lb_u)
        end
        if d_ub_u isa Dual
            ub_u = GC.@preserve ub_u _map_duals(w_b, ub_u)
        end
    end
    if use_projected_vjp
        vjp_prob_u = ad_prob isa NonlinearLeastSquaresProblem ?
            _with_bounds(ad_prob, lb_u, ub_u) :
            NonlinearLeastSquaresProblem(ad_prob.f, ad_prob.u0, ad_prob.p; lb = lb_u, ub = ub_u)
        fn_u = NonlinearSolveBase.nlls_generate_vjp_function(vjp_prob_u, sol, u_work)
        T_retag = _safe_retag_type(fn_u, V_tag)
        retag = need_san ? _SanitizeAndRetag{T_retag, D_retag}(san) : RetagDual{T_retag, D_retag}()
        if has_dual_bounds
            lb_raw = ad_prob.lb
            ub_raw = ad_prob.ub
            lb_p = d_lb isa Dual && _same_tag(d, d_lb) ?
                (GC.@preserve lb_raw _map_duals(retag, lb_raw)) :
                (need_san ? (GC.@preserve lb_raw _map_duals(san, lb_raw)) : lb_raw)
            ub_p = d_ub isa Dual && _same_tag(d, d_ub) ?
                (GC.@preserve ub_raw _map_duals(retag, ub_raw)) :
                (need_san ? (GC.@preserve ub_raw _map_duals(san, ub_raw)) : ub_raw)
            if V_tag <: Dual
                w_p = _WidenInnerDual{V_tag}()
                if !(d_lb isa Dual && _same_tag(d, d_lb)) && lb_p !== nothing &&
                        _dual_zero(lb_p) isa Dual
                    lb_p = GC.@preserve lb_p _map_duals(w_p, lb_p)
                end
                if !(d_ub isa Dual && _same_tag(d, d_ub)) && ub_p !== nothing &&
                        _dual_zero(ub_p) isa Dual
                    ub_p = GC.@preserve ub_p _map_duals(w_p, ub_p)
                end
            end
            vjp_prob_p = ad_prob isa NonlinearLeastSquaresProblem ?
                _with_bounds(ad_prob, lb_p, ub_p) :
                NonlinearLeastSquaresProblem(ad_prob.f, ad_prob.u0, ad_prob.p; lb = lb_p, ub = ub_p)
            fn_p = NonlinearSolveBase.nlls_generate_vjp_function(vjp_prob_p, sol, u_work)
        else
            fn_p = fn_u
        end
        prob_u = vjp_prob_u
    else
        prob_u = ad_prob
        fn_u = ad_prob.f
        fn_p = ad_prob.f
        T_retag = _safe_retag_type(fn_u, V_tag)
        retag = need_san ? _SanitizeAndRetag{T_retag, D_retag}(san) : RetagDual{T_retag, D_retag}()
    end
    dual = V_tag === V_work ? retag(d) :
        _zero_retag_dual(T_retag, V_tag, _dual_npartials_val(d))
    dual_p = _has_tag_in_container(d, p) ? (GC.@preserve p _map_duals(retag, p)) : values_p_jac
    resid = if SciMLBase.isinplace(ad_prob)
        du = Utils.safe_similar(u_work, _safe_promote_val_type(eltype(u_work), typeof(dual)))
        fn_p(du, u_work, dual_p)
        du
    else
        fn_p(u_work, dual_p)
    end
    Jᵤ = NonlinearSolveBase.nonlinearsolve_∂f_∂u(prob_u, fn_u, u_work, values_p_jac)
    if need_san
        rest = _RestoreSymbolTags()
        u0_work = u0 === nothing ? nothing : (GC.@preserve u0 _map_duals(san, u0))
        post_cache_work = postcondition === nothing ? nothing : _sanitize_post_cache(san, post_cache)
        ps_work = _implicit_partials(
            Jᵤ, resid, u_work, d_work, u0_work, dual, dual_p,
            ad_prob, alg, postcondition, post_cache_work
        )
        return _restore_partials(rest, ps_work)
    end
    return _implicit_partials(
        Jᵤ, resid, u_work, d, u0, dual, dual_p, ad_prob, alg, postcondition, post_cache
    )
end

function _implicit_partials(
        Jᵤ, resid, u::Number, d::Dual{T, V, N}, u0, dual, dual_p, prob, alg,
        postcondition, post_cache
    ) where {T, V, N}
    N == 0 && return _zero_partials(u, d)
    u_partials = if iszero(Jᵤ)
        _has_tag_duals(d, u0) ?
            _make_partials(typeof(u), ntuple(j -> _partial_for_tag(d, u0, j), Val(N))) :
            _zero_partials(u, d)
    else
        _make_partials(typeof(u), ntuple(j -> -(Jᵤ \ _partial_for_tag(dual, resid, j)), Val(N)))
    end
    if postcondition !== nothing
        u_post = _apply_postcondition_dual(
            postcondition, prob, alg, u, u_partials, dual, dual_p, post_cache
        )
        if u_post !== nothing
            return _make_partials(typeof(u), ntuple(j -> _partial_for_tag(dual, u_post, j), Val(N)))
        end
    end
    return u_partials
end

_partials_from_matrix(z, ::Val{0}) = fill(ForwardDiff.Partials{0, eltype(z)}(()), size(z, 1))
function _partials_from_matrix(z, ::Val{N}) where {N}
    col(j) = ArrayInterface.can_setindex(z) ? view(z, :, j) : z[:, j]
    return map((zs...) -> _make_partials(eltype(z), map(-, zs)), ntuple(col, Val(N))...)
end

function _implicit_partials_per_col(
        Jᵤ, cols::Tuple, u, d::Dual{T, V, N}, u0, dual, dual_p, prob, alg,
        postcondition, post_cache,
    ) where {T, V, N}
    rows = length(u)
    z = Matrix{Number}(undef, rows, N)
    for j in 1:N
        cj = cols[j]
        Jᵤ_j = Jᵤ
        if eltype(Jᵤ) !== eltype(cj) && Jᵤ isa AbstractArray && cj isa AbstractArray
            E_raw = _safe_promote_type_or_unord(eltype(Jᵤ), eltype(cj))
            if E_raw !== _UnorderableDual
                E_s = _safe_promote_val_type(eltype(Jᵤ), eltype(cj))
                if _is_concrete_num_type(E_s)
                    Jᵤ_j = eltype(Jᵤ) === E_s ? Jᵤ : map(_ConvertEltype{E_s}(), Jᵤ)
                    cj = eltype(cj) === E_s ? cj : map(_ConvertEltype{E_s}(), cj)
                end
            end
        end
        if !_is_concrete_num_type(eltype(cj))
            zj_vec = _solve_abstract_col(Jᵤ, cj)
            for i in 1:rows
                z[i, j] = zj_vec[i]
            end
        else
            zj = NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ_j, reshape(cj, :, 1))
            for i in 1:rows
                z[i, j] = zj[i, 1]
            end
        end
    end
    if !(N == 0 || !_has_tag_duals(d, u0))
        u0_cols = ntuple(j -> _tighten_col(vec(map(x -> _partial_for_tag(d, x, j), u0))), Val(N))
        z = _apply_u0_kernel_partials_mat(Jᵤ, z, d, u0, u0_cols)
    end
    if postcondition !== nothing
        u_partials = _partials_from_matrix(z, Val(N))
        u_post = _apply_postcondition_dual(
            postcondition, prob, alg, u, u_partials, dual, dual_p, post_cache
        )
        if u_post !== nothing
            return map(
                x -> _make_partials(eltype(u), ntuple(j -> _partial_for_tag(dual, x, j), Val(N))),
                vec(u_post),
            )
        end
    end
    return _partials_from_matrix(z, Val(N))
end

function _implicit_partials(
        Jᵤ, resid, u, d::Dual{T, V, N}, u0, dual, dual_p, prob, alg,
        postcondition, post_cache
    ) where {T, V, N}
    N == 0 && return _zero_partials(u, d)
    cols = ntuple(j -> _tighten_col(vec(map(r -> _partial_for_tag(dual, r, j), resid))), Val(N))
    if !_cols_safe_for_hcat(cols)
        return _implicit_partials_per_col(
            Jᵤ, cols, u, d, u0, dual, dual_p, prob, alg, postcondition, post_cache
        )
    end
    Jₚ = hcat(cols...)
    if eltype(Jᵤ) !== eltype(Jₚ) && Jᵤ isa AbstractArray && Jₚ isa AbstractArray
        E_s = _safe_promote_val_type(eltype(Jᵤ), eltype(Jₚ))
        if _is_concrete_num_type(E_s)
            Jᵤ = eltype(Jᵤ) === E_s ? Jᵤ : map(_ConvertEltype{E_s}(), Jᵤ)
            Jₚ = eltype(Jₚ) === E_s ? Jₚ : map(_ConvertEltype{E_s}(), Jₚ)
        end
    end
    z0 = NonlinearSolveBase.implicit_sensitivity_solve(Jᵤ, Jₚ)
    z = _apply_u0_kernel_partials(Jᵤ, z0, d, u0)
    if postcondition !== nothing
        u_partials = _partials_from_matrix(z, Val(N))
        u_post = _apply_postcondition_dual(
            postcondition, prob, alg, u, u_partials, dual, dual_p, post_cache
        )
        if u_post !== nothing
            return map(
                x -> _make_partials(eltype(u), ntuple(j -> _partial_for_tag(dual, x, j), Val(N))),
                vec(u_post),
            )
        end
    end
    return _partials_from_matrix(z, Val(N))
end

@inline function _zero_partials(u::Number, ::Dual{T, V, N}) where {T, V, N}
    return _is_concrete_num_type(V) ? _zero_partials_val(zero(V), Val(N)) :
        _zero_partials_val(_safe_zero_val(u), Val(N))
end
function _zero_partials(u, ::Dual{T, V, N}) where {T, V, N}
    if _is_concrete_num_type(V)
        z = _zero_partials_val(zero(V), Val(N))
        return map(_ -> z, vec(u))
    end
    return map(ui -> _zero_partials_val(_safe_zero_val(ui), Val(N)), vec(u))
end

function _u0_initial_failure_partials(u, u0_ad, d::Dual{T, V, N}) where {T, V, N}
    N == 0 && return _zero_partials(u, d)
    if u0_ad isa Number && u isa Number
        return _make_partials(typeof(u), ntuple(j -> _partial_for_tag(d, u0_ad, j), Val(N)))
    elseif u0_ad isa AbstractArray && u isa AbstractArray && length(u0_ad) == length(u)
        return map(
            x -> _make_partials(eltype(u), ntuple(j -> _partial_for_tag(d, x, j), Val(N))),
            vec(u0_ad),
        )
    end
    return _zero_partials(u, d)
end

_primal_tol(x::Dual) = _strip_all_duals(x)
_primal_tol(x) = x

function _resolve_primal_tols(prob, abstol, reltol)
    if abstol === nothing && prob !== nothing && has_kwargs(prob) &&
            haskey(prob.kwargs, :abstol) && prob.kwargs[:abstol] isa Dual
        abstol = _primal_tol(prob.kwargs[:abstol])
    else
        abstol = _primal_tol(abstol)
    end
    if reltol === nothing && prob !== nothing && has_kwargs(prob) &&
            haskey(prob.kwargs, :reltol) && prob.kwargs[:reltol] isa Dual
        reltol = _primal_tol(prob.kwargs[:reltol])
    else
        reltol = _primal_tol(reltol)
    end
    return abstol, reltol
end

function _invoke_with_tols(f::F, abstol, reltol, args...; kwargs...) where {F}
    if abstol === nothing && reltol === nothing
        return f(args...; kwargs...)
    elseif abstol !== nothing && reltol !== nothing
        return f(args...; abstol, reltol, kwargs...)
    elseif abstol !== nothing
        return f(args...; abstol, kwargs...)
    else
        return f(args...; reltol, kwargs...)
    end
end

function _call_primal_tols(
        f::F, prob, args...; sensealg = nothing, abstol = nothing, reltol = nothing, kwargs...
    ) where {F}
    a, r = _resolve_primal_tols(prob, abstol, reltol)
    return _invoke_with_tols(f, a, r, prob, args...; kwargs...)
end

# Nested Duals leave Duals in the stripped problem, which needs the full entry point again.
function _run_primal(
        primal::F, full::G, prob, args...;
        sensealg = nothing, abstol = nothing, reltol = nothing, kwargs...
    ) where {F, G}
    guess = prob isa IntervalNonlinearProblem ? prob.tspan : prob.u0
    if _has_duals(prob.p) || _has_duals(guess)
        return _invoke_with_tols(full, abstol, reltol, prob, args...; sensealg, kwargs...)
    end
    a, r = _resolve_primal_tols(prob, abstol, reltol)
    has_bound_duals = hasfield(typeof(prob), :lb) && (_has_duals(prob.lb) || _has_duals(prob.ub))
    if has_bound_duals
        res = if full === solve && prob isa InterceptedProblem
            _invoke_with_tols(InternalAPI.forwarddiff_solve, a, r, prob, args...; primal, kwargs...)
        elseif full === init && prob isa InterceptedProblem
            _invoke_with_tols(InternalAPI.forwarddiff_init, a, r, prob, args...; primal, kwargs...)
        else
            nothing
        end
        res !== nothing && return res
    end
    return _invoke_with_tols(primal, a, r, prob, args...; kwargs...)
end

function _alias_u0(prob, kwargs)
    alias = get(kwargs, :alias, has_kwargs(prob) ? get(prob.kwargs, :alias, nothing) : nothing)
    if alias isa SciMLBase.NonlinearAliasSpecifier
        return alias.alias_u0 === true
    elseif alias isa Bool
        return alias
    end
    alias_u0 = get(
        kwargs, :alias_u0, has_kwargs(prob) ? get(prob.kwargs, :alias_u0, false) : false
    )
    return alias_u0 === true
end

_dual_or_nothing(::Nothing, _, _) = nothing
function _dual_or_nothing(x, partials, proto)
    return NonlinearSolveBase.nonlinearsolve_dual_solution(x, partials, proto)
end

function _u0_only_partials(
        prob, sol, values_p, d::Dual{T, V, N}, u, postcondition,
        alg = sol.alg, post_cache = nothing, u0_ad = nothing
    ) where {T, V, N}
    N == 0 && return _zero_partials(u, d)
    ad_prob = _unwrap_f(prob)
    u0_val = u0_ad === nothing ? ad_prob.u0 : u0_ad
    d_vp = _dual_zero(values_p)
    has_bounds = hasfield(typeof(ad_prob), :lb) &&
        (ad_prob.lb !== nothing || ad_prob.ub !== nothing)
    d_lb = has_bounds ? _dual_zero(ad_prob.lb) : false
    d_ub = has_bounds ? _dual_zero(ad_prob.ub) : false
    need_san = _has_symbol_tag(typeof(d)) || _has_symbol_tag(eltype(u)) ||
        (d_vp isa Dual && _has_symbol_tag(typeof(d_vp))) ||
        (d_lb isa Dual && _has_symbol_tag(typeof(d_lb))) ||
        (d_ub isa Dual && _has_symbol_tag(typeof(d_ub)))
    san = need_san ? _build_sanitizer(
            d, u, values_p,
            has_bounds ? ad_prob.lb : nothing,
            has_bounds ? ad_prob.ub : nothing,
            u0_val,
            post_cache === nothing ? nothing : NonlinearSolveBase.get_u(post_cache),
            post_cache === nothing ? nothing : NonlinearSolveBase.get_fu(post_cache),
        ) : nothing
    u_work = need_san ? (GC.@preserve u _map_duals(san, u)) : u
    values_p_work = need_san ? (GC.@preserve values_p _map_duals(san, values_p)) : values_p
    lb_u = has_bounds ? _strip_bound_for_tag(ad_prob.lb, d, san) : nothing
    ub_u = has_bounds ? _strip_bound_for_tag(ad_prob.ub, d, san) : nothing
    d_vp_u0 = _dual_zero(values_p_work)
    d_lb_u0 = lb_u === nothing ? false : _dual_zero(lb_u)
    d_ub_u0 = ub_u === nothing ? false : _dual_zero(ub_u)
    V_u0_tag = eltype(u_work)
    if d_vp_u0 isa Dual
        V_u0_tag = V_u0_tag <: Dual ? _safe_promote_val_type(V_u0_tag, typeof(d_vp_u0)) : typeof(d_vp_u0)
    end
    if d_lb_u0 isa Dual
        V_u0_tag = V_u0_tag <: Dual ? _safe_promote_val_type(V_u0_tag, typeof(d_lb_u0)) : typeof(d_lb_u0)
    end
    if d_ub_u0 isa Dual
        V_u0_tag = V_u0_tag <: Dual ? _safe_promote_val_type(V_u0_tag, typeof(d_ub_u0)) : typeof(d_ub_u0)
    end
    values_p_jac = values_p_work
    if V_u0_tag <: Dual
        w_u0 = _WidenInnerDual{V_u0_tag}()
        if _dual_zero(u_work) isa Dual
            u_work = GC.@preserve u_work _map_duals(w_u0, u_work)
        end
        if d_vp_u0 isa Dual
            values_p_jac = GC.@preserve values_p_work _map_duals(w_u0, values_p_work)
        end
        if d_lb_u0 isa Dual
            lb_u = GC.@preserve lb_u _map_duals(w_u0, lb_u)
        end
        if d_ub_u0 isa Dual
            ub_u = GC.@preserve ub_u _map_duals(w_u0, ub_u)
        end
    end
    prob_u = if ad_prob isa NonlinearLeastSquaresProblem
        _with_bounds(ad_prob, lb_u, ub_u)
    elseif has_bounds
        NonlinearLeastSquaresProblem(ad_prob.f, ad_prob.u0, ad_prob.p; lb = lb_u, ub = ub_u)
    else
        ad_prob
    end
    fn = prob_u isa NonlinearLeastSquaresProblem ?
        NonlinearSolveBase.nlls_generate_vjp_function(prob_u, sol, u_work) : prob_u.f
    Jᵤ = NonlinearSolveBase.nonlinearsolve_∂f_∂u(prob_u, fn, u_work, values_p_jac)
    d_work = need_san ? san(d) : d
    u0_work = need_san ? (GC.@preserve u0_val _map_duals(san, u0_val)) : u0_val
    post_cache_work = (need_san && postcondition !== nothing) ?
        _sanitize_post_cache(san, post_cache) : post_cache
    dual_post = if postcondition !== nothing
        V_work = typeof(ForwardDiff.value(d_work))
        need_post_retag = need_san || V_work <: Dual || eltype(u_work) <: Dual || d_vp isa Dual
        if need_post_retag
            V_tag = _retag_value_type(V_work, eltype(u_work), d_vp, san)
            T_retag = _safe_retag_type(postcondition, V_tag)
            _zero_retag_dual(T_retag, V_tag, Val(N))
        else
            d_work
        end
    else
        d_work
    end
    ps_work = if u isa Number
        u_p = iszero(Jᵤ) ?
            _make_partials(typeof(u_work), ntuple(j -> _partial_for_tag(d_work, u0_work, j), Val(N))) :
            _zero_partials_val(_safe_zero_val(u_work), Val(N))
        if postcondition !== nothing
            u_post = _apply_postcondition_dual(
                postcondition, ad_prob, alg, u_work, u_p, dual_post, values_p_jac, post_cache_work
            )
            u_post !== nothing ?
                _make_partials(typeof(u_work), ntuple(j -> _partial_for_tag(dual_post, u_post, j), Val(N))) :
                u_p
        else
            u_p
        end
    else
        z0 = zeros(eltype(u_work), length(u_work), N)
        z = _apply_u0_kernel_partials(Jᵤ, z0, d_work, u0_work)
        u_partials = _partials_from_matrix(z, Val(N))
        if postcondition !== nothing
            u_post = _apply_postcondition_dual(
                postcondition, ad_prob, alg, u_work, u_partials, dual_post, values_p_jac, post_cache_work
            )
            u_post !== nothing ?
                map(
                    x -> _make_partials(eltype(u_work), ntuple(j -> _partial_for_tag(dual_post, x, j), Val(N))),
                    vec(u_post),
                ) : u_partials
        else
            u_partials
        end
    end
    return need_san ? _restore_partials(_RestoreSymbolTags(), ps_work) : ps_work
end

function _step_range_zero_partials(d::Dual{T, V, N}, r::StepRange) where {T, V, N}
    N == 0 && return true
    for x in (r.start, r.step, r.stop)
        for j in 1:N
            iszero(_partial_for_tag(d, x, j)) || return false
        end
    end
    return true
end

function _scan_sr_zero_partials(
        d::Dual, @nospecialize(x), has_sr::Ref{Bool}, seen::Base.IdSet{Any},
        imm_seen::Base.IdSet{Any}, imm_roots::Vector{Any},
        slot::Ref{Any}, intern::Base.IdDict{Any, Int},
    )
    if x isa Dual
        return !_same_tag(d, x) || iszero(ForwardDiff.partials(x))
    elseif x isa Complex{<:Dual}
        return _scan_sr_zero_partials(d, real(x), has_sr, seen, imm_seen, imm_roots, slot, intern) &&
            _scan_sr_zero_partials(d, imag(x), has_sr, seen, imm_seen, imm_roots, slot, intern)
    elseif x isa StepRange
        if _has_tag_in_container(d, x)
            has_sr[] = true
            return _step_range_zero_partials(d, x)
        end
        return true
    end
    _static_dual_type(x) === Nothing && return true
    if ismutable(x)
        x in seen && return true
        push!(seen, x)
    elseif !isbitstype(typeof(x))
        imm_key = _imm_key!(slot, x, intern)
        if imm_key !== nothing
            if imm_key in imm_seen
                slot[] = nothing
                return true
            end
            push!(imm_roots, slot[])
            slot[] = nothing
            push!(imm_seen, imm_key)
        end
    end
    if x isa AbstractArray && (_is_dense_indexable(x) || fieldcount(typeof(x)) == 0)
        for i in eachindex(x)
            isassigned(x, i) || continue
            _scan_sr_zero_partials(d, x[i], has_sr, seen, imm_seen, imm_roots, slot, intern) ||
                return false
        end
        return true
    elseif x isa AbstractDict
        for (k, v) in x
            _scan_sr_zero_partials(d, k, has_sr, seen, imm_seen, imm_roots, slot, intern) ||
                return false
            _scan_sr_zero_partials(d, v, has_sr, seen, imm_seen, imm_roots, slot, intern) ||
                return false
        end
        return true
    elseif x isa Core.SimpleVector
        for i in 1:length(x)
            isassigned(x, i) || continue
            _scan_sr_zero_partials(d, x[i], has_sr, seen, imm_seen, imm_roots, slot, intern) ||
                return false
        end
        return true
    end
    has_prev = false
    prev = nothing
    for i in 1:fieldcount(typeof(x))
        isdefined(x, i) || continue
        fv = getfield(x, i)
        if has_prev && fv === prev
            continue
        end
        prev = fv
        has_prev = true
        _scan_sr_zero_partials(
            d, fv, has_sr, seen, imm_seen, imm_roots, slot, intern,
        ) || return false
    end
    return true
end

function _may_contain_type(@nospecialize(target), @nospecialize(T), seen = Base.IdSet{Any}())
    T <: target && return true
    T <: Union{Number, String, Symbol, Type, Module} && return false
    isconcretetype(T) || return true
    T in seen && return false
    push!(seen, T)
    if T <: AbstractArray
        return _may_contain_type(target, eltype(T), seen) ||
            any(S -> _may_contain_type(target, S, seen), fieldtypes(T))
    elseif T <: AbstractDict
        return _may_contain_type(target, keytype(T), seen) ||
            _may_contain_type(target, valtype(T), seen)
    end
    return any(S -> _may_contain_type(target, S, seen), fieldtypes(T))
end

@generated function _may_contain_step_range(::Type{T}) where {T}
    return _may_contain_type(StepRange, T)
end

function _has_container_match(
        @nospecialize(x), ::Type{Target}, seen::Base.IdSet{Any},
        imm_seen::Base.IdSet{Any}, imm_roots::Vector{Any},
        slot::Ref{Any}, intern::Base.IdDict{Any, Int},
    ) where {Target}
    x isa Target && return true
    (x isa Number || x isa String || x isa Symbol || x isa Type || x isa Module) && return false
    if ismutable(x)
        x in seen && return false
        push!(seen, x)
    elseif !isbitstype(typeof(x))
        imm_key = _imm_key!(slot, x, intern)
        if imm_key !== nothing
            if imm_key in imm_seen
                slot[] = nothing
                return false
            end
            push!(imm_roots, slot[])
            slot[] = nothing
            push!(imm_seen, imm_key)
        end
    end
    if x isa AbstractArray && (_is_dense_indexable(x) || fieldcount(typeof(x)) == 0)
        for i in eachindex(x)
            isassigned(x, i) || continue
            _has_container_match(x[i], Target, seen, imm_seen, imm_roots, slot, intern) &&
                return true
        end
        return false
    elseif x isa AbstractDict
        for (k, v) in x
            _has_container_match(k, Target, seen, imm_seen, imm_roots, slot, intern) &&
                return true
            _has_container_match(v, Target, seen, imm_seen, imm_roots, slot, intern) &&
                return true
        end
        return false
    end
    has_prev = false
    prev = nothing
    for i in 1:fieldcount(typeof(x))
        isdefined(x, i) || continue
        fv = getfield(x, i)
        if has_prev && fv === prev
            continue
        end
        prev = fv
        has_prev = true
        _has_container_match(fv, Target, seen, imm_seen, imm_roots, slot, intern) &&
            return true
    end
    return false
end

@inline function _has_step_range(x)
    _may_contain_step_range(typeof(x)) || return false
    return GC.@preserve x _has_container_match(
        x, StepRange, Base.IdSet{Any}(), Base.IdSet{Any}(), Any[], Ref{Any}(nothing),
        Base.IdDict{Any, Int}(),
    )
end

@inline function _step_range_only_zero_partials(d::Dual, p)
    p isa StepRange && return _step_range_zero_partials(d, p)
    _may_contain_step_range(typeof(p)) || return false
    has_sr = Ref(false)
    ok = GC.@preserve p _scan_sr_zero_partials(
        d, p, has_sr, Base.IdSet{Any}(), Base.IdSet{Any}(), Any[], Ref{Any}(nothing),
        Base.IdDict{Any, Int}(),
    )
    return has_sr[] && ok
end

function _build_dual_solution(
        prob, alg, sol, p, values_p, d, u = sol.u;
        alias_u0::Bool = false, postcondition = nothing, post_cache = nothing,
        abstol = nothing, reltol = nothing,
        u0_ad = prob isa IntervalNonlinearProblem ? nothing : prob.u0
    )
    eff_alg = sol.alg === nothing ? alg : sol.alg
    eff_post = (postcondition !== nothing && NonlinearSolveBase.supports_postcondition(eff_alg)) ?
        postcondition : nothing
    eff_post_cache = if eff_post !== nothing && post_cache === nothing
        tol_prob = sol.prob isa SciMLBase.AbstractNonlinearProblem ? sol.prob : prob
        a = abstol === nothing ? NonlinearSolveBase.get_abstol(tol_prob) : abstol
        r = reltol === nothing ? NonlinearSolveBase.get_reltol(tol_prob) : reltol
        nsteps = sol.stats === nothing ? 0 : sol.stats.nsteps
        _PostconditionSolutionCache(
            u, u === sol.u ? sol.resid : _strip_duals(sol.resid), nsteps, a, r
        )
    else
        post_cache
    end
    has_p_tag = _has_tag_in_container(d, p) && !_step_range_only_zero_partials(d, p)
    has_bound_tag = hasfield(typeof(prob), :lb) && (
        _has_tag_in_container(d, prob.lb) || _has_tag_in_container(d, prob.ub)
    )
    partials = if sol.retcode == SciMLBase.ReturnCode.InitialFailure
        (!(prob isa IntervalNonlinearProblem) && _has_tag_duals(d, u0_ad)) ?
            _u0_initial_failure_partials(u, u0_ad, d) : _zero_partials(u, d)
    elseif has_p_tag || has_bound_tag
        _root_partials(prob, sol, p, values_p, u, eff_post, d, eff_alg, eff_post_cache, u0_ad)
    elseif !(prob isa IntervalNonlinearProblem) && _has_tag_duals(d, u0_ad)
        _u0_only_partials(prob, sol, values_p, d, u, eff_post, eff_alg, eff_post_cache, u0_ad)
    else
        _zero_partials(u, d)
    end
    dual_u = _dual_or_nothing(u, partials, d)
    if alias_u0 && !(prob isa IntervalNonlinearProblem) &&
            prob.u0 isa AbstractArray && ArrayInterface.can_setindex(prob.u0) &&
            eltype(prob.u0) === eltype(dual_u) && axes(prob.u0) == axes(dual_u)
        copyto!(prob.u0, dual_u)
        dual_u = prob.u0
    end
    # Bracketing endpoints approximate the root, so they share its partials.
    return SciMLBase.build_solution(
        prob, alg, dual_u, sol.resid; sol.retcode, sol.stats, sol.original, sol.trace,
        left = _dual_or_nothing(sol.left, partials, d),
        right = _dual_or_nothing(sol.right, partials, d)
    )
end

function NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(
        prob::Union{
            IntervalNonlinearProblem, NonlinearProblem,
            ImmutableNonlinearProblem, NonlinearLeastSquaresProblem,
        },
        alg, args...; kwargs...
    )
    newprob = _primal_problem(prob)
    if newprob === nothing
        if prob isa IntervalNonlinearProblem
            throw(
                ArgumentError(
                    lazy"cannot strip ForwardDiff Duals from problem with tspan::$(typeof(prob.tspan)) and p::$(typeof(prob.p))"
                )
            )
        end
        ForwardDiff.can_dual(eltype(prob.u0)) || throw(
            ArgumentError(lazy"Cannot create a dual over scalar type $(eltype(prob.u0))")
        )
        throw(
            ArgumentError(
                lazy"cannot strip ForwardDiff Duals from problem with u0::$(typeof(prob.u0)) and p::$(typeof(prob.p))"
            )
        )
    end
    sol = _run_primal(solve, solve, newprob, alg, args...; kwargs...)
    d = if prob isa IntervalNonlinearProblem
        _combine_dual(_dual_zero(prob.p), _dual_zero(prob.tspan))
    else
        _problem_outer_dual(prob)
    end
    has_p_tag = d isa Dual && _has_tag_in_container(d, prob.p) &&
        !_step_range_only_zero_partials(d, prob.p)
    has_bound_tag = d isa Dual && hasfield(typeof(prob), :lb) && (
        _has_tag_in_container(d, prob.lb) || _has_tag_in_container(d, prob.ub)
    )
    partials = if sol.retcode == SciMLBase.ReturnCode.InitialFailure
        (!(prob isa IntervalNonlinearProblem) && d isa Dual && _has_tag_duals(d, prob.u0)) ?
            _u0_initial_failure_partials(sol.u, prob.u0, d) : _zero_partials(sol.u, d)
    elseif has_p_tag || has_bound_tag
        _root_partials(prob, sol, prob.p, newprob.p, sol.u, nothing, d, alg)
    elseif !(prob isa IntervalNonlinearProblem) && d isa Dual && _has_tag_duals(d, prob.u0)
        _u0_only_partials(prob, sol, newprob.p, d, sol.u, nothing, alg)
    else
        _zero_partials(sol.u, d)
    end
    return sol, partials
end

function NonlinearSolveBase.nonlinearsolve_∂f_∂p(prob, f::F, u, p) where {F}
    if SciMLBase.isinplace(prob)
        f2 = @closure p -> begin
            du = Utils.safe_similar(u, promote_type(eltype(u), eltype(p)))
            f(du, u, p)
            return du
        end
    else
        f2 = Base.Fix1(f, u)
    end
    if p isa Number
        return Utils.safe_reshape(ForwardDiff.derivative(f2, p), :, 1)
    elseif u isa Number
        return Utils.safe_reshape(ForwardDiff.gradient(f2, p), 1, :)
    else
        return ForwardDiff.jacobian(f2, p)
    end
end

function NonlinearSolveBase.nonlinearsolve_∂f_∂u(prob, f::F, u, p) where {F}
    if SciMLBase.isinplace(prob)
        jac_f = @closure((du, u) -> f(du, u, p))
        du_cache = Utils.safe_similar(u)
        return ForwardDiff.jacobian(jac_f, du_cache, u)
    end
    g = Base.Fix2(f, p)
    u isa Number && return ForwardDiff.derivative(g, u)
    if u isa Array && eltype(u) <: AbstractFloat
        YT = Core.Compiler.return_type(g, Tuple{typeof(u)})
        if YT <: Array && isconcretetype(YT) && eltype(YT) === eltype(u)
            return ForwardDiff.jacobian(g, u)::Matrix{eltype(u)}
        end
    end
    return ForwardDiff.jacobian(g, u)
end

function NonlinearSolveBase.nonlinearsolve_dual_solution(
        u::Number, partials,
        ::Union{<:AbstractArray{<:Dual{T}}, Dual{T}}
    ) where {T}
    return _SafeDualPair{T}()(u, partials)
end

function NonlinearSolveBase.nonlinearsolve_dual_solution(
        u::AbstractArray, partials,
        ::Union{<:AbstractArray{<:Dual{T}}, Dual{T}}
    ) where {T}
    return map(_SafeDualPair{T}(), u, Utils.restructure(u, partials))
end

function NonlinearSolveBase.nonlinearsolve_dual_solution(u, partials, p)
    d = _dual_zero(p)
    d isa Dual || throw(
        MethodError(NonlinearSolveBase.nonlinearsolve_dual_solution, (u, partials, p))
    )
    return NonlinearSolveBase.nonlinearsolve_dual_solution(u, partials, d)
end
