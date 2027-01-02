_permuted_dims_perm(::PermutedDimsArray{T, N, perm}) where {T, N, perm} = perm

struct _LiftState
    memo::Base.IdDict{Any, Any}
    active::Base.IdSet{Any}
    imm_memo::Base.IdDict{Any, Any}
    imm_roots::Vector{Any}
    intern::Base.IdDict{Any, Int}
    slot::Ref{Any}
end
function _LiftState()
    return _LiftState(
        Base.IdDict{Any, Any}(), Base.IdSet{Any}(),
        Base.IdDict{Any, Any}(), Any[], Base.IdDict{Any, Int}(), Ref{Any}(nothing),
    )
end

function _alloc_cyclic_lift_placeholder(tbuf, pbuf, st::_LiftState, depth::Int = 0)
    depth > 4 && return pbuf
    if tbuf isa Dual && pbuf isa Real
        return _convert_dual_leaf(typeof(tbuf), pbuf)
    elseif tbuf isa Complex{<:Dual} && pbuf isa Number
        return _convert_dual_leaf(typeof(tbuf), pbuf)
    elseif tbuf isa AbstractArray && pbuf isa AbstractArray
        if ismutable(pbuf) && ArrayInterface.can_setindex(pbuf)
            E = eltype(tbuf)
            out = similar(pbuf, E)
            if E <: Number && !(_is_sparse_csc(pbuf) || _is_sparse_vec(pbuf))
                for i in eachindex(pbuf)
                    isassigned(pbuf, i) || continue
                    out[i] = _convert_leaf_target(E, pbuf[i])
                end
            elseif !(E <: Number) && size(tbuf) == size(pbuf) && !(
                    _is_sparse_csc(pbuf) || _is_sparse_vec(pbuf) ||
                        _is_sparse_csc(tbuf) || _is_sparse_vec(tbuf)
                )
                for (io, it, ip) in zip(eachindex(out), eachindex(tbuf), eachindex(pbuf))
                    isassigned(tbuf, it) && isassigned(pbuf, ip) || continue
                    tv = tbuf[it]
                    pv = pbuf[ip]
                    ismutable(pv) && (typeof(tv), pv) in st.active && continue
                    lv = _alloc_cyclic_lift_placeholder(tv, pv, st, depth + 1)
                    try
                        out[io] = lv
                    catch err
                        err isa InterruptException && rethrow()
                    end
                end
            end
            return out
        elseif eltype(tbuf) <: Number
            mapped = _safe_map_convert(eltype(tbuf), pbuf)
            return mapped isa typeof(tbuf) ? mapped : convert(typeof(tbuf), pbuf)
        end
    elseif tbuf isa AbstractDict && pbuf isa AbstractDict && ismutable(pbuf)
        return empty(tbuf, keytype(tbuf), valtype(tbuf))
    elseif tbuf isa Tuple && pbuf isa Tuple && length(tbuf) == length(pbuf)
        return map((tv, pv) -> _alloc_cyclic_lift_placeholder(tv, pv, st, depth + 1), tbuf, pbuf)
    elseif tbuf isa NamedTuple && pbuf isa NamedTuple && keys(tbuf) === keys(pbuf)
        return NamedTuple{keys(tbuf)}(
            map(
                (tv, pv) -> _alloc_cyclic_lift_placeholder(tv, pv, st, depth + 1),
                values(tbuf), values(pbuf),
            )
        )
    end
    return pbuf
end

function _alloc_cyclic_lift_sciml(template, p, st::_LiftState)
    shell = p
    for portion in FD_PORTIONS
        hasmethod(SciMLStructures.canonicalize, Tuple{typeof(portion), typeof(template)}) ||
            continue
        hasmethod(SciMLStructures.canonicalize, Tuple{typeof(portion), typeof(shell)}) || continue
        tbuf = SciMLStructures.canonicalize(portion, template)[1]
        pbuf = SciMLStructures.canonicalize(portion, shell)[1]
        (tbuf === nothing || pbuf === nothing) && continue
        (tbuf === template && pbuf === shell) && continue
        (pbuf === shell || pbuf === p) && continue
        lbuf = _alloc_cyclic_lift_placeholder(tbuf, pbuf, st)
        if hasmethod(SciMLStructures.replace, Tuple{typeof(portion), typeof(shell), typeof(lbuf)})
            cand = try
                SciMLStructures.replace(portion, shell, lbuf)
            catch err
                err isa InterruptException && rethrow()
                nothing
            end
            if cand !== nothing && cand !== shell && ismutable(cand) &&
                    typeof(cand).name.wrapper === typeof(template).name.wrapper
                shell = cand
                continue
            end
        end
        if shell === p && p isa AbstractArray && template isa AbstractArray &&
                ArrayInterface.can_setindex(p) &&
                typeof(p).name.wrapper === typeof(template).name.wrapper
            sim = try
                similar(p, eltype(template))
            catch err
                err isa InterruptException && rethrow()
                nothing
            end
            if sim !== nothing && typeof(sim) === typeof(template) && ismutable(sim)
                shell = sim
                continue
            end
        end
        if shell === p && lbuf !== pbuf &&
                hasmethod(SciMLStructures.replace, Tuple{typeof(portion), typeof(shell), typeof(pbuf)})
            cand2 = try
                SciMLStructures.replace(portion, shell, pbuf)
            catch err
                err isa InterruptException && rethrow()
                nothing
            end
            if cand2 !== nothing && cand2 !== shell && ismutable(cand2) &&
                    typeof(cand2).name.wrapper === typeof(template).name.wrapper
                shell = cand2
            end
        end
    end
    return shell
end

function _finish_mutable_lift_sciml!(::Type{T}, p, out, st::_LiftState) where {T}
    mkey = (T, p)
    if haskey(st.memo, mkey)
        shell = st.memo[mkey]
        if typeof(shell) === typeof(out) && ismutable(shell) && shell !== out
            ok = true
            for i in 1:fieldcount(typeof(out))
                isdefined(out, i) || continue
                v = getfield(out, i)
                if isconst(typeof(shell), i)
                    if !isdefined(shell, i)
                        ok = false
                        break
                    end
                    sf = getfield(shell, i)
                    sf === v && continue
                    if (isdefined(p, i) && sf === getfield(p, i)) || !_copy_const_field!(sf, v)
                        ok = false
                        break
                    end
                elseif !isdefined(shell, i) || getfield(shell, i) !== v
                    setfield!(shell, i, v)
                end
            end
            ok && return shell::typeof(out)
        end
        st.memo[mkey] = out
        return out
    end
    st.memo[mkey] = out
    return out
end

function _lift_subarray(template::SubArray, p::AbstractArray, st::_LiftState)
    pt0 = parent(template)
    if p isa SubArray && !(pt0 isa StaticArray && size(parent(p)) != size(pt0))
        same_inds = typeof(p.indices) === typeof(template.indices)
        same_la_wrapper = pt0 isa _LAStructuredParent &&
            parent(p) isa typeof(pt0).name.wrapper
        pp0 = parent(p)
        E_pt0 = eltype(pt0)
        E_pp0 = eltype(pp0)
        pp0_safe = (
            _is_concrete_num_type(E_pp0) &&
                (_dual_type(E_pp0) === Nothing || _dual_type(E_pp0) === _dual_type(E_pt0)) &&
                (!(_is_concrete_num_type(E_pt0)) || E_pp0 <: Real || E_pt0 <: Complex)
        ) || (same_la_wrapper && size(p) == size(pp0))
        same_offset = any(ax -> first(ax) != 1, axes(pt0)) ==
            any(ax -> first(ax) != 1, axes(pp0))
        if same_offset && (same_la_wrapper || (same_inds && !(pt0 isa _LAStructuredParent))) &&
                pp0_safe && (
                (_is_concrete_num_type(E_pt0)) || (
                    typeof(_dual_zero(pt0)) === typeof(_dual_zero(template)) &&
                        size(pp0) == size(pt0) && p.indices == template.indices
                )
            )
            lifted_p = _lift_to_dual_p(pt0, parent(p), st)
            use_inds = (
                    !same_inds && size(parent(p)) == size(pt0) &&
                    length(p.indices) == length(template.indices) &&
                    all(map(==, p.indices, template.indices))
                ) ? template.indices : p.indices
            checkbounds(Bool, lifted_p, use_inds...) && return view(lifted_p, use_inds...)
        end
    end
    parent_dims, new_inds = _subarray_shape(template, size(p))
    pt = parent(template)
    if pt isa Array && !(_is_concrete_num_type(eltype(pt)))
        collapsed_p = _collapse_ci0_output(template, p, parent_dims)
        out_parent = Array{eltype(pt)}(undef, parent_dims...)
        use_arr_inds = any(idx -> idx isa AbstractArray && _has_non_oneto_axes(idx), template.indices) ?
            _match_offset_view_inds(template, out_parent, p) : new_inds
        out = view(out_parent, use_arr_inds...)
        if ismutable(p)
            st.memo[(typeof(template), p)] = out
        elseif !isbitstype(typeof(p))
            imm_key = _imm_key!(st.slot, p, st.intern)
            if imm_key !== nothing
                push!(st.imm_roots, st.slot[])
                st.slot[] = nothing
                st.imm_memo[(typeof(template), imm_key)] = out
            end
        end
        if collapsed_p !== p
            same_psize = size(pt) == size(out_parent)
            t_iters = same_psize ? eachindex(pt) : Iterators.repeated(firstindex(pt))
            for (idx_t, idx_d, idx_p) in zip(t_iters, eachindex(out_parent), eachindex(collapsed_p))
                isassigned(collapsed_p, idx_p) || continue
                has_pos = same_psize && isassigned(pt, idx_t)
                out_parent[idx_d] = _lift_array_elem(
                    pt, idx_t, has_pos, collapsed_p[idx_p], eltype(pt), st
                )
            end
        else
            same_size = size(template) == size(p)
            t_iters = same_size ? eachindex(template) : Iterators.repeated(firstindex(template))
            for (idx_t, idx_out, idx_p) in zip(t_iters, eachindex(out), eachindex(p))
                isassigned(p, idx_p) || continue
                has_pos = same_size && isassigned(template, idx_t)
                out[idx_out] = _lift_array_elem(template, idx_t, has_pos, p[idx_p], eltype(pt), st)
            end
        end
        return out
    end
    if pt isa StaticArray && Tuple(parent_dims) != size(pt)
        fits_in_pt = length(parent_dims) == ndims(pt) &&
            all(map(<=, parent_dims, size(pt)))
        if fits_in_pt
            is_injective = all(
                idx -> idx isa Int || idx isa AbstractRange ||
                    nameof(typeof(idx)) === :Slice || allunique(idx),
                template.indices,
            )
            use_inds = (size(p) == size(template) && is_injective) ? template.indices : new_inds
            E_pt = eltype(pt)
            if _is_concrete_num_type(E_pt)
                buf = (_is_concrete_num_type(eltype(p))) ?
                    zeros(eltype(p), size(pt)...) : fill(zero(E_pt), size(pt)...)
                copyto!(view(buf, use_inds...), p)
                lifted_parent = _lift_to_dual_p(pt, buf, st)
                return view(lifted_parent, use_inds...)
            end
            # Non-concrete StaticArray parent: keep inactive slots free of foreign Dual tags.
            d_t = _dual_zero(template)
            ok_z, zv = _inactive_zero(E_pt)
            tmp_buf = Array{E_pt}(undef, size(pt)...)
            if d_t isa Dual && d_t isa E_pt
                fill!(tmp_buf, d_t)
            elseif ok_z
                fill!(tmp_buf, zv)
            else
                for j in eachindex(pt)
                    if isassigned(pt, j)
                        vj = pt[j]
                        if _dual_type(typeof(vj)) === Nothing ||
                                (d_t isa Dual && _same_tag(vj, d_t))
                            tmp_buf[j] = vj isa Number ? _safe_zero_val(vj) : _strip_duals(vj)
                        end
                    end
                end
            end
            out_v = view(tmp_buf, use_inds...)
            same_sz_t = size(p) == size(template)
            for (idx_o, idx_p) in zip(eachindex(out_v), eachindex(p))
                isassigned(p, idx_p) || continue
                pv = p[idx_p]
                if same_sz_t && isassigned(template, idx_o)
                    tv = template[idx_o]
                    out_v[idx_o] = (
                            _lift_compatible(tv, pv) &&
                            (
                                _dual_type(typeof(tv)) === Nothing ||
                                (d_t isa Dual && _has_tag_in_container(d_t, tv))
                            )
                        ) ? _lift_to_dual_p(tv, pv, st) : _convert_leaf_target(E_pt, pv)
                else
                    out_v[idx_o] = _convert_leaf_target(E_pt, pv)
                end
            end
            lifted_parent = typeof(pt)(Tuple(tmp_buf))
            return view(lifted_parent, use_inds...)
        end
        arr = reshape(_safe_materialize_array(p), parent_dims...)
        E_t = eltype(pt)
        lifted_arr = (_is_concrete_num_type(E_t)) ?
            _safe_convert_array(arr, E_t) : arr
        return view(lifted_arr, new_inds...)
    end
    mat_p = _safe_materialize_array(p)
    pt_has_offset = any(ax -> first(ax) != 1, axes(pt))
    p_has_offset = any(ax -> first(ax) != 1, axes(mat_p))
    tind_has_offset = any(idx -> idx isa AbstractArray && _has_non_oneto_axes(idx), template.indices)
    orig_mat_p = mat_p
    mat_p = _collapse_ci0_output(template, mat_p, parent_dims)
    if pt_has_offset && !(pt isa _LAStructuredParent) && ArrayInterface.can_setindex(pt)
        target_axes = _offset_target_axes(template, pt, orig_mat_p)
        lifted_parent = similar(pt, eltype(pt), target_axes)
        matched_inds = _match_offset_view_inds(template, lifted_parent, orig_mat_p)
        out = view(lifted_parent, matched_inds...)
        concrete_num = _is_concrete_num_type(eltype(pt))
        if !concrete_num
            _register_cyclic_lift_placeholder!(typeof(template), p, out, st)
        end
        same_size = size(template) == size(mat_p)
        t_iters = same_size ? eachindex(template) : Iterators.repeated(firstindex(template))
        for (ti, di, si) in zip(t_iters, eachindex(lifted_parent), eachindex(mat_p))
            isassigned(mat_p, si) || continue
            if concrete_num
                lifted_parent[di] = _convert_leaf_target(eltype(pt), mat_p[si])
            else
                has_pos = same_size && isassigned(template, ti)
                lifted_parent[di] = _lift_array_elem(
                    template, ti, has_pos, mat_p[si], eltype(pt), st
                )
            end
        end
        return out
    end
    keep_offset = false
    if p_has_offset
        arr = Array{eltype(mat_p)}(undef, parent_dims...)
        for (di, si) in zip(eachindex(arr), eachindex(mat_p))
            isassigned(mat_p, si) || continue
            arr[di] = mat_p[si]
        end
    else
        arr = reshape(mat_p, parent_dims...)
    end
    if pt isa _LAStructuredParent && !(arr isa typeof(pt).name.wrapper)
        if !keep_offset && _can_wrap_la_parent(pt, arr)
            if !(_is_concrete_num_type(eltype(pt))) &&
                    (ismutable(p) || !isbitstype(typeof(p)))
                empty_pt = _alloc_empty_container_like(pt, size(arr))
                if empty_pt !== nothing
                    ph_inds = tind_has_offset ?
                        _match_offset_view_inds(template, empty_pt, orig_mat_p) : new_inds
                    placeholder = view(empty_pt, ph_inds...)
                    if placeholder isa typeof(template)
                        _register_cyclic_lift_placeholder!(typeof(template), p, placeholder, st)
                        lifted_arr = _safe_lift_la_array(pt, arr, st)
                        wrapped = _rewrap_lifted_parent(pt, lifted_arr, st)
                        _fill_rewrapped_parent!(empty_pt, wrapped)
                        return placeholder
                    end
                end
            end
            lifted_arr = _safe_lift_la_array(pt, arr, st)
            wrapped = _rewrap_lifted_parent(pt, lifted_arr, st)
            wrap_inds = tind_has_offset ?
                _match_offset_view_inds(template, wrapped, orig_mat_p) : new_inds
            return view(wrapped, wrap_inds...)
        end
        E_t = eltype(pt)
        lifted_arr = (_is_concrete_num_type(E_t)) ?
            _safe_convert_array(arr, E_t) : arr
        if any(ax -> first(ax) != 1, axes(lifted_arr)) || tind_has_offset
            return view(lifted_arr, _match_offset_view_inds(template, lifted_arr, orig_mat_p)...)
        end
        return view(lifted_arr, new_inds...)
    end
    if (ismutable(p) || !isbitstype(typeof(p))) &&
            !(_is_concrete_num_type(eltype(pt)))
        empty_pt = _alloc_empty_container_like(pt, size(arr))
        if empty_pt !== nothing
            ph_inds = (any(ax -> first(ax) != 1, axes(empty_pt)) || tind_has_offset) ?
                _match_offset_view_inds(template, empty_pt, orig_mat_p) : new_inds
            placeholder = view(empty_pt, ph_inds...)
            if placeholder isa typeof(template)
                _register_cyclic_lift_placeholder!(typeof(template), p, placeholder, st)
                lifted_parent = _lift_to_dual_p(pt, arr, st)
                _fill_rewrapped_parent!(empty_pt, lifted_parent)
                return placeholder
            end
        end
        wkey = (:_wrap_lift, typeof(template), p)
        wkey in st.active && return p
        push!(st.active, wkey)
        lifted_parent = try
            _lift_to_dual_p(pt, arr, st)
        finally
            delete!(st.active, wkey)
        end
        if any(ax -> first(ax) != 1, axes(lifted_parent)) || tind_has_offset
            return view(lifted_parent, _match_offset_view_inds(template, lifted_parent, orig_mat_p)...)
        end
        return view(lifted_parent, new_inds...)
    end
    lifted_parent = _lift_to_dual_p(pt, arr, st)
    if any(ax -> first(ax) != 1, axes(lifted_parent)) || tind_has_offset
        return view(lifted_parent, _match_offset_view_inds(template, lifted_parent, orig_mat_p)...)
    end
    return view(lifted_parent, new_inds...)
end

function _is_structural_zero(v, ::Type{D_t}) where {D_t}
    v isa Number || return false
    if v isa Complex
        return _is_structural_zero(real(v), D_t) && _is_structural_zero(imag(v), D_t)
    elseif v isa Dual
        _dual_type(typeof(v)) === D_t || return false
        return _is_structural_zero(ForwardDiff.value(v), D_t) &&
            all(x -> _is_structural_zero(x, D_t), ForwardDiff.partials(v))
    end
    return iszero(v)
end

function _is_structural_one(v, ::Type{D_t}) where {D_t}
    v isa Number || return false
    if v isa Complex
        return _is_structural_one(real(v), D_t) && _is_structural_zero(imag(v), D_t)
    elseif v isa Dual
        _dual_type(typeof(v)) === D_t || return false
        return _is_structural_one(ForwardDiff.value(v), D_t) &&
            all(x -> _is_structural_zero(x, D_t), ForwardDiff.partials(v))
    end
    return isone(v)
end

function _exact_la_entry_eq(va, vi, ::Type{D_t}) where {D_t}
    if va isa Number && vi isa Number
        (_dual_type(typeof(va)) === Nothing || _dual_type(typeof(va)) === D_t) || return false
        (_dual_type(typeof(vi)) === Nothing || _dual_type(typeof(vi)) === D_t) || return false
        if va isa Dual || vi isa Dual || va isa Complex{<:Dual} || vi isa Complex{<:Dual}
            return _is_structural_zero(va - vi, D_t)
        end
        return va == vi
    end
    return va === vi
end

function _can_wrap_la_parent(pt::_LAStructuredParent, arr::AbstractArray)
    ndims(arr) == 2 && !any(ax -> first(ax) != 1, axes(arr)) || return false
    m, n = size(arr)
    if !(pt isa LinearAlgebra.UpperHessenberg) && m != n
        return false
    end
    arr = _has_union_sparse_or_la_parent(arr) ? _safe_materialize_array(arr) : arr
    D_t = _dual_type(eltype(pt))
    if pt isa LinearAlgebra.UpperTriangular
        for j in 1:n, i in (j + 1):m
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.LowerTriangular
        for j in 1:n, i in 1:min(j - 1, m)
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.UnitUpperTriangular
        for j in 1:n, i in (j + 1):m
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
        for i in 1:n
            (!isassigned(arr, i, i) || _is_structural_one(arr[i, i], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.UnitLowerTriangular
        for j in 1:n, i in 1:min(j - 1, m)
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
        for i in 1:n
            (!isassigned(arr, i, i) || _is_structural_one(arr[i, i], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.UpperHessenberg
        for j in 1:n, i in (j + 2):m
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.Symmetric
        for j in 2:n, i in 1:(j - 1)
            ai, aj = pt.uplo == 'U' ? (i, j) : (j, i)
            ii, ij = aj, ai
            if isassigned(arr, ii, ij)
                isassigned(arr, ai, aj) || return false
                vi = arr[ii, ij]
                (vi isa Number || vi isa AbstractMatrix) || return false
                vi_m = vi isa Number ? vi : transpose(vi)
                _exact_la_entry_eq(arr[ai, aj], vi_m, D_t) || return false
            end
        end
    elseif pt isa LinearAlgebra.Hermitian
        for i in 1:n
            if isassigned(arr, i, i)
                v = arr[i, i]
                (
                    v isa Number && _is_structural_zero(imag(v), D_t) &&
                        (_dual_type(typeof(v)) === Nothing || _dual_type(typeof(v)) === D_t)
                ) || return false
            end
        end
        for j in 2:n, i in 1:(j - 1)
            ai, aj = pt.uplo == 'U' ? (i, j) : (j, i)
            ii, ij = aj, ai
            if isassigned(arr, ii, ij)
                (
                    isassigned(arr, ai, aj) && arr[ii, ij] isa Number &&
                        _exact_la_entry_eq(arr[ai, aj], adjoint(arr[ii, ij]), D_t)
                ) || return false
            end
        end
    elseif pt isa LinearAlgebra.Diagonal
        for j in 1:n, i in 1:m
            i == j && continue
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.Bidiagonal
        is_u = pt.uplo == 'U'
        for j in 1:n, i in 1:m
            (i == j || (is_u ? j == i + 1 : i == j + 1)) && continue
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.Tridiagonal
        for j in 1:n, i in 1:m
            abs(i - j) <= 1 && continue
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
    elseif pt isa LinearAlgebra.SymTridiagonal
        for j in 1:n, i in 1:m
            abs(i - j) <= 1 && continue
            (!isassigned(arr, i, j) || _is_structural_zero(arr[i, j], D_t)) || return false
        end
        for k in 1:(n - 1)
            if isassigned(arr, k, k + 1) && isassigned(arr, k + 1, k)
                _exact_la_entry_eq(arr[k, k + 1], arr[k + 1, k], D_t) || return false
            end
        end
    else
        return false
    end
    return true
end

function _safe_lift_la_array(pt::_LAStructuredParent, arr::AbstractMatrix, st::_LiftState)
    E_t = eltype(pt)
    if _is_concrete_num_type(E_t)
        return _safe_convert_array(arr, E_t)
    end
    out = similar(Array{E_t}, axes(arr))
    ok_z, zv = _inactive_zero(E_t)
    m_t, n_t = size(pt)
    for j in axes(arr, 2), i in axes(arr, 1)
        if (pt isa _TriSymHessWrapper && !_is_active_entry(pt, i, j)) || !isassigned(arr, i, j)
            ok_z && (out[i, j] = zv)
            continue
        end
        pv = arr[i, j]
        if i <= m_t && j <= n_t
            st_t, tv = _safe_stored_entry(pt, i, j)
            if st_t == Int8(2) && _lift_compatible(tv, pv)
                out[i, j] = _lift_to_dual_p(tv, pv, st)
                continue
            end
        end
        out[i, j] = _convert_leaf_target(E_t, pv)
    end
    return out
end

function _safe_convert_array(arr::AbstractArray, ::Type{E_t}) where {E_t}
    out = similar(Array{E_t}, axes(arr))
    ok_z, zv = _inactive_zero(E_t)
    for i in eachindex(arr)
        if isassigned(arr, i)
            out[i] = _convert_leaf_target(E_t, arr[i])
        elseif ok_z
            out[i] = zv
        end
    end
    return out
end

@inline _safe_transpose_val(v) = v isa Number ? v : (v isa AbstractArray ? transpose(v) : v)
@inline _safe_adjoint_val(v) = v isa Number ? adjoint(v) : (v isa AbstractArray ? adjoint(v) : v)

function _offset_target_axes(
        template::SubArray, pt::AbstractArray, mat_p::AbstractArray
    )
    tinds = template.indices
    N = ndims(pt)
    target = Vector{UnitRange{Int}}(undef, N)
    k = 1
    d = 1
    for idx in tinds
        d > N && break
        if idx isa Int
            target[d] = idx:idx
            d += 1
        elseif idx isa AbstractArray{<:CartesianIndex}
            idx_ndims = ndims(idx)
            n_el = prod(ntuple(j -> size(mat_p, k + j - 1), idx_ndims))
            k += idx_ndims
            ci_N = length(eltype(idx))
            if ci_N >= 1
                f0 = first(axes(pt, d))
                target[d] = f0:(f0 + n_el - 1)
                d += 1
                for _ in 2:ci_N
                    d > N && break
                    f_j = first(axes(pt, d))
                    target[d] = f_j:f_j
                    d += 1
                end
            end
        else
            idx_ndims = ndims(idx)
            sz = prod(ntuple(j -> size(mat_p, k + j - 1), idx_ndims))
            if idx_ndims == 1
                p_ax = axes(mat_p, k)
                if first(p_ax) != 1 && (
                        nameof(typeof(idx)) === :Slice ||
                            nameof(typeof(idx)) === :IdOffsetRange
                    )
                    target[d] = first(p_ax):last(p_ax)
                elseif sz == length(axes(pt, d))
                    target[d] = first(axes(pt, d)):last(axes(pt, d))
                else
                    f0 = first(axes(pt, d))
                    target[d] = f0:(f0 + sz - 1)
                end
            else
                f0 = first(axes(pt, d))
                target[d] = f0:(f0 + sz - 1)
            end
            k += idx_ndims
            d += 1
        end
    end
    while d <= N
        target[d] = first(axes(pt, d)):last(axes(pt, d))
        d += 1
    end
    return Tuple(target)
end

function _match_idx_axis(i_ax, p_ax)
    if nameof(typeof(i_ax)) === :IdOffsetRange
        off = first(p_ax) == 1 ? (first(i_ax) - 1) : (first(p_ax) - 1)
        return typeof(i_ax).parameters[2] <: Base.OneTo ?
            typeof(i_ax)(Base.OneTo(length(p_ax)), off) :
            typeof(i_ax)(1:length(p_ax), off)
    elseif first(i_ax) != 1 && first(p_ax) == 1
        return first(i_ax):(first(i_ax) + length(p_ax) - 1)
    else
        return i_ax isa Base.OneTo ? Base.OneTo(length(p_ax)) : p_ax
    end
end

function _match_offset_view_inds(
        template::SubArray, lifted_parent::AbstractArray, p::AbstractArray
    )
    tinds = template.indices
    N = length(tinds)
    matched = Vector{Any}(undef, N)
    k = 1
    pd = 1
    for d in 1:N
        idx = tinds[d]
        ax = ndims(lifted_parent) == 0 ? Base.OneTo(1) :
            axes(lifted_parent, min(pd, ndims(lifted_parent)))
        if idx isa Int
            matched[d] = first(ax)
            pd += 1
        elseif nameof(typeof(idx)) === :Slice
            k += 1
            matched[d] = Colon()
            pd += 1
        elseif idx isa Base.OneTo
            k += 1
            matched[d] = convert(typeof(idx), Base.OneTo(length(ax)))
            pd += 1
        elseif idx isa UnitRange
            k += 1
            matched[d] = convert(typeof(idx), first(ax):last(ax))
            pd += 1
        elseif idx isa StepRange
            k += 1
            matched[d] = convert(typeof(idx), first(ax):1:last(ax))
            pd += 1
        elseif nameof(typeof(idx)) === :IdOffsetRange
            k += 1
            if length(idx) == length(ax) && first(idx) == first(ax)
                matched[d] = idx
            elseif typeof(idx).parameters[2] <: Base.OneTo
                matched[d] = typeof(idx)(Base.OneTo(length(ax)), first(ax) - 1)
            else
                matched[d] = typeof(idx)(1:length(ax), first(ax) - 1)
            end
            pd += 1
        elseif idx isa AbstractVector{<:Integer}
            i_ax = axes(idx, 1)
            p_ax = k <= ndims(p) ? axes(p, k) : i_ax
            k += 1
            if ArrayInterface.can_setindex(idx)
                t_ax = _match_idx_axis(i_ax, p_ax)
                out_idx = similar(idx, (t_ax,))
                for (di, v) in zip(eachindex(out_idx), ax)
                    out_idx[di] = v
                end
                matched[d] = out_idx
            else
                cand = collect(ax)
                matched[d] = (idx isa StaticArray && length(idx) == length(ax)) ?
                    convert(typeof(idx), cand) : cand
            end
            pd += 1
        elseif idx isa AbstractArray{<:CartesianIndex}
            idx_ndims = ndims(idx)
            ci_N = length(eltype(idx))
            p_axes_slice = ntuple(
                j -> (k + j - 1 <= ndims(p) ? axes(p, k + j - 1) : axes(idx, j)),
                idx_ndims,
            )
            k += idx_ndims
            if ci_N == 0
                if ArrayInterface.can_setindex(idx)
                    target_idx_axes = ntuple(idx_ndims) do j
                        i_ax = axes(idx, j)
                        p_ax = p_axes_slice[j]
                        _match_idx_axis(i_ax, p_ax)
                    end
                    out_idx = similar(idx, target_idx_axes)
                    fill!(out_idx, CartesianIndex())
                    matched[d] = out_idx
                else
                    cand = fill(CartesianIndex(), map(length, p_axes_slice))
                    matched[d] = (idx isa StaticArray && size(idx) == size(cand)) ?
                        convert(typeof(idx), cand) : cand
                end
            else
                tail_coords = ntuple(
                    j -> ndims(lifted_parent) == 0 ? 1 : first(axes(lifted_parent, min(pd + j, ndims(lifted_parent)))),
                    max(ci_N - 1, 0),
                )
                if ArrayInterface.can_setindex(idx)
                    target_idx_axes = ntuple(idx_ndims) do j
                        i_ax = axes(idx, j)
                        p_ax = p_axes_slice[j]
                        _match_idx_axis(i_ax, p_ax)
                    end
                    out_idx = similar(idx, target_idx_axes)
                    for (di, v) in zip(eachindex(out_idx), ax)
                        out_idx[di] = CartesianIndex(v, tail_coords...)
                    end
                    matched[d] = out_idx
                else
                    cand = reshape(
                        [CartesianIndex(v, tail_coords...) for v in ax],
                        map(length, p_axes_slice),
                    )
                    matched[d] = (idx isa StaticArray && size(idx) == size(cand)) ?
                        convert(typeof(idx), cand) : cand
                end
            end
            pd += ci_N
        elseif idx isa AbstractArray{<:Integer}
            idx_ndims = ndims(idx)
            p_axes_slice = ntuple(
                j -> (k + j - 1 <= ndims(p) ? axes(p, k + j - 1) : axes(idx, j)),
                idx_ndims,
            )
            k += idx_ndims
            if ArrayInterface.can_setindex(idx)
                target_idx_axes = ntuple(idx_ndims) do j
                    i_ax = axes(idx, j)
                    p_ax = p_axes_slice[j]
                    _match_idx_axis(i_ax, p_ax)
                end
                out_idx = similar(idx, target_idx_axes)
                for (di, v) in zip(eachindex(out_idx), ax)
                    out_idx[di] = v
                end
                matched[d] = out_idx
            else
                cand = reshape(collect(ax), map(length, p_axes_slice))
                matched[d] = (idx isa StaticArray && size(idx) == size(cand)) ?
                    convert(typeof(idx), cand) : cand
            end
            pd += 1
        else
            k += ndims(idx)
            matched[d] = first(ax):last(ax)
            pd += 1
        end
    end
    return Tuple(matched)
end

@inline function _unwrap_unionall_type(@nospecialize(T))
    while T isa UnionAll
        T = T.body
    end
    return T
end

function _materialize_zero(::Type{E}) where {E}
    if _is_concrete_num_type(E)
        return (true, zero(E))
    elseif E isa DataType && E <: Dual
        Td, Vt, N = E.parameters[1], E.parameters[2], E.parameters[3]
        ok, z = _materialize_zero(Vt)
        ok || return (false, nothing)
        return (true, Dual{Td, Vt, N}(z, _nonconcrete_partials(Vt, Val(N), z)))
    elseif E isa DataType && E <: Complex
        RE = real(E)
        ok, z = _materialize_zero(RE)
        ok || return (false, nothing)
        return (true, Complex{RE}(z, z))
    elseif E isa UnionAll
        if E <: Complex
            ComplexF64 <: E && return (true, ComplexF64(0.0, 0.0))
            ComplexF32 <: E && return (true, ComplexF32(0.0f0, 0.0f0))
            Complex{Int} <: E && return (true, Complex{Int}(0, 0))
            B = _unwrap_unionall_type(E)
            if B isa DataType && B <: Complex
                RE_p = B.parameters[1]
                RE = RE_p isa TypeVar ? RE_p.ub : RE_p
                ok, z = _materialize_zero(RE)
                if ok
                    c = Complex(z, z)
                    c isa E && return (true, c)
                end
            end
        elseif E <: Dual
            B = _unwrap_unionall_type(E)
            if B isa DataType && B <: Dual
                Td_p, Vt_p, N_p = B.parameters[1], B.parameters[2], B.parameters[3]
                Td = Td_p isa TypeVar ? (Td_p.lb !== Union{} ? Td_p.lb : (Td_p.ub === Any ? Nothing : Td_p.ub)) : Td_p
                Vt_t = Vt_p isa TypeVar ? (Vt_p.lb !== Union{} ? Vt_p.lb : Vt_p.ub) : Vt_p
                N = N_p isa TypeVar ? 0 : N_p
                ok, z = _materialize_zero(Vt_t)
                if ok
                    d = if Vt_p isa Type && !_is_concrete_num_type(Vt_p)
                        Dual{Td, Vt_p, N}(z, _nonconcrete_partials(Vt_p, Val(N), z))
                    else
                        Dual{Td}(z, _zero_partials_val(z, Val(N)))
                    end
                    d isa E && return (true, d)
                end
            end
        end
    elseif isconcretetype(E)
        applicable(zero, E) && return (true, zero(E))
        return (false, nothing)
    end
    Float64 <: E && return (true, 0.0)
    Float32 <: E && return (true, 0.0f0)
    Float16 <: E && return (true, Float16(0))
    Int <: E && return (true, 0)
    ComplexF64 <: E && return (true, ComplexF64(0.0, 0.0))
    ComplexF32 <: E && return (true, ComplexF32(0.0f0, 0.0f0))
    if E isa Union
        T = _first_concrete_num_type(E)
        T !== Nothing && return (true, zero(T))
        ok_a, za = _materialize_zero(E.a)
        ok_a && za isa E && return (true, za)
        ok_b, zb = _materialize_zero(E.b)
        ok_b && zb isa E && return (true, zb)
        return (false, nothing)
    end
    return 0.0 isa E ? (true, 0.0) : (false, nothing)
end

function _first_concrete_num_type(@nospecialize(U))
    if U isa Union
        t1 = _first_concrete_num_type(U.a)
        t1 !== Nothing && return t1
        return _first_concrete_num_type(U.b)
    end
    return (_is_concrete_num_type(U)) ? U : Nothing
end

function _materialize_one(::Type{E}) where {E}
    if _is_concrete_num_type(E)
        return (true, one(E))
    elseif E isa DataType && E <: Dual
        Td, Vt, N = E.parameters[1], E.parameters[2], E.parameters[3]
        ok_o, o = _materialize_one(Vt)
        ok_z, z = _materialize_zero(Vt)
        (ok_o && ok_z) || return (false, nothing)
        return (true, Dual{Td, Vt, N}(o, _nonconcrete_partials(Vt, Val(N), z)))
    elseif E isa DataType && E <: Complex
        RE = real(E)
        ok_o, o = _materialize_one(RE)
        ok_z, z = _materialize_zero(RE)
        (ok_o && ok_z) || return (false, nothing)
        return (true, Complex{RE}(o, z))
    elseif E isa UnionAll
        if E <: Complex
            ComplexF64 <: E && return (true, ComplexF64(1.0, 0.0))
            ComplexF32 <: E && return (true, ComplexF32(1.0f0, 0.0f0))
            Complex{Int} <: E && return (true, Complex{Int}(1, 0))
            B = _unwrap_unionall_type(E)
            if B isa DataType && B <: Complex
                RE_p = B.parameters[1]
                RE = RE_p isa TypeVar ? RE_p.ub : RE_p
                ok_o, o = _materialize_one(RE)
                ok_z, z = _materialize_zero(RE)
                if ok_o && ok_z
                    c = Complex(o, z)
                    c isa E && return (true, c)
                end
            end
        elseif E <: Dual
            B = _unwrap_unionall_type(E)
            if B isa DataType && B <: Dual
                Td_p, Vt_p, N_p = B.parameters[1], B.parameters[2], B.parameters[3]
                Td = Td_p isa TypeVar ? (Td_p.lb !== Union{} ? Td_p.lb : (Td_p.ub === Any ? Nothing : Td_p.ub)) : Td_p
                Vt_t = Vt_p isa TypeVar ? (Vt_p.lb !== Union{} ? Vt_p.lb : Vt_p.ub) : Vt_p
                N = N_p isa TypeVar ? 0 : N_p
                ok_o, o = _materialize_one(Vt_t)
                ok_z, z = _materialize_zero(Vt_t)
                if ok_o && ok_z
                    d = if Vt_p isa Type && !_is_concrete_num_type(Vt_p)
                        Dual{Td, Vt_p, N}(o, _nonconcrete_partials(Vt_p, Val(N), z))
                    else
                        Dual{Td}(o, _zero_partials_val(z, Val(N)))
                    end
                    d isa E && return (true, d)
                end
            end
        end
    elseif isconcretetype(E)
        applicable(one, E) && return (true, one(E))
        return (false, nothing)
    end
    Float64 <: E && return (true, 1.0)
    Float32 <: E && return (true, 1.0f0)
    Float16 <: E && return (true, Float16(1))
    Int <: E && return (true, 1)
    ComplexF64 <: E && return (true, ComplexF64(1.0, 0.0))
    ComplexF32 <: E && return (true, ComplexF32(1.0f0, 0.0f0))
    if E isa Union
        T = _first_concrete_num_type(E)
        T !== Nothing && return (true, one(T))
        ok_a, oa = _materialize_one(E.a)
        ok_a && oa isa E && return (true, oa)
        ok_b, ob = _materialize_one(E.b)
        ok_b && ob isa E && return (true, ob)
        return (false, nothing)
    end
    return 1.0 isa E ? (true, 1.0) : (false, nothing)
end

function _first_stored_sample(p::AbstractArray)
    if ndims(p) == 1
        for i in axes(p, 1)
            st_e, v = _safe_stored_1d(p, i)
            st_e == Int8(2) && return (true, v)
        end
    elseif ndims(p) == 2
        for j in axes(p, 2), i in axes(p, 1)
            st_e, v = _safe_stored_entry(p, i, j)
            st_e == Int8(2) && return (true, v)
        end
    else
        for I in CartesianIndices(axes(p))
            st_e, v = _safe_stored_coords(p, Tuple(I))
            st_e == Int8(2) && return (true, v)
        end
    end
    return (false, nothing)
end

function _safe_materialize_array(p::AbstractArray)
    if _is_sparse_csc(p) || _is_sparse_vec(p) || _has_union_sparse_or_la_parent(p)
        E_raw = eltype(p)
        E = isconcretetype(E_raw) ? E_raw : Any
        out = similar(Array{E}, axes(p))
        ok_z, zv = _materialize_zero(E_raw)
        ok_o, ov = _materialize_one(E_raw)
        if !ok_z || !ok_o
            has_s, sample = _first_stored_sample(p)
            if has_s
                if !ok_z
                    z_try = try
                        _safe_zero_val(sample)
                    catch err
                        err isa InterruptException && rethrow()
                        nothing
                    end
                    if z_try !== nothing && z_try isa E
                        ok_z = true
                        zv = z_try
                    end
                end
                if !ok_o
                    o_try = try
                        if _is_concrete_num_type(typeof(sample))
                            one(sample)
                        else
                            ok_s, vs = _materialize_one(typeof(sample))
                            ok_s ? vs : one(sample)
                        end
                    catch err
                        err isa InterruptException && rethrow()
                        nothing
                    end
                    if o_try !== nothing && o_try isa E
                        ok_o = true
                        ov = o_try
                    end
                end
            end
        end
        if ndims(p) == 1
            for i in axes(p, 1)
                st_e, v = _safe_stored_1d(p, i)
                st_e == Int8(-1) && continue
                if st_e == Int8(2)
                    out[i] = v
                elseif st_e == Int8(1)
                    ok_o && (out[i] = ov)
                elseif ok_z
                    out[i] = zv
                end
            end
        elseif ndims(p) == 2
            for j in axes(p, 2), i in axes(p, 1)
                st_e, v = _safe_stored_entry(p, i, j)
                st_e == Int8(-1) && continue
                if st_e == Int8(2)
                    out[i, j] = v
                elseif st_e == Int8(1)
                    ok_o && (out[i, j] = ov)
                elseif ok_z
                    out[i, j] = zv
                end
            end
        else
            for I in CartesianIndices(axes(p))
                st_e, v = _safe_stored_coords(p, Tuple(I))
                st_e == Int8(-1) && continue
                if st_e == Int8(2)
                    out[I] = v
                elseif st_e == Int8(1)
                    ok_o && (out[I] = ov)
                elseif ok_z
                    out[I] = zv
                end
            end
        end
        return out
    end
    if any(i -> !isassigned(p, i), eachindex(p))
        out = similar(Array{eltype(p)}, axes(p))
        for i in eachindex(p)
            isassigned(p, i) || continue
            out[i] = p[i]
        end
        return out
    end
    return any(ax -> first(ax) != 1, axes(p)) ? copy(p) : collect(p)
end

function _register_cyclic_lift_placeholder!(::Type{T}, p, placeholder, st::_LiftState) where {T}
    if ismutable(p)
        st.memo[(T, p)] = placeholder
    elseif !isbitstype(typeof(p))
        imm_key_cyc = _imm_key!(st.slot, p, st.intern)
        if imm_key_cyc !== nothing
            push!(st.imm_roots, st.slot[])
            st.slot[] = nothing
            st.imm_memo[(T, imm_key_cyc)] = placeholder
        end
    end
    return nothing
end

function _alloc_empty_container_like(pt, dims::Tuple)
    E_t = eltype(pt)
    if pt isa Array
        return Array{E_t, length(dims)}(undef, dims...)
    elseif pt isa SubArray
        parent_dims, new_inds = _subarray_shape(pt, dims)
        arr_p = _alloc_empty_container_like(parent(pt), Tuple(parent_dims))
        arr_p === nothing && return nothing
        out = if any(ax -> first(ax) != 1, axes(arr_p)) ||
                any(idx -> idx isa AbstractArray && _has_non_oneto_axes(idx), pt.indices)
            try
                view(arr_p, _match_offset_view_inds(pt, arr_p, Array{Int}(undef, dims...))...)
            catch
                return nothing
            end
        else
            view(arr_p, new_inds...)
        end
        return out isa typeof(pt) ? out : nothing
    elseif pt isa PermutedDimsArray
        perm = _permuted_dims_perm(pt)
        N = length(perm)
        length(dims) == N || return nothing
        iperm = ntuple(i -> findfirst(==(i), perm)::Int, Val(N))
        p_inv = _alloc_empty_container_like(parent(pt), ntuple(d -> dims[iperm[d]], Val(N)))
        p_inv === nothing && return nothing
        out = PermutedDimsArray(p_inv, perm)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa Base.ReshapedArray
        pt0 = parent(pt)
        len = prod(dims)
        p_dims = if ndims(pt0) == 1
            (len,)
        elseif len == length(pt0)
            size(pt0)
        else
            return nothing
        end
        p_out = _alloc_empty_container_like(pt0, p_dims)
        p_out === nothing && return nothing
        out = reshape(p_out, dims)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa LinearAlgebra.Transpose && length(dims) == 2
        m, n = dims
        tp_dims = if parent(pt) isa AbstractVector && m == 1
            (n,)
        elseif !(parent(pt) isa AbstractVector)
            (n, m)
        else
            return nothing
        end
        tp = _alloc_empty_container_like(parent(pt), tp_dims)
        tp === nothing && return nothing
        out = LinearAlgebra.Transpose(tp)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa LinearAlgebra.Adjoint && length(dims) == 2
        m, n = dims
        ap_dims = if parent(pt) isa AbstractVector && m == 1
            (n,)
        elseif !(parent(pt) isa AbstractVector)
            (n, m)
        else
            return nothing
        end
        ap = _alloc_empty_container_like(parent(pt), ap_dims)
        ap === nothing && return nothing
        out = LinearAlgebra.Adjoint(ap)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa _TriSymHessWrapper && length(dims) == 2
        inner = _alloc_empty_container_like(parent(pt), dims)
        inner === nothing && return nothing
        out = _wrap_tri_sym_hess(pt, inner)
        return out isa typeof(pt) ? out : nothing
    elseif _is_sparse_csc(pt) && length(dims) == 2
        m, n = dims
        Ti = eltype(getfield(pt, :colptr))
        out = typeof(pt).name.wrapper(m, n, fill(one(Ti), n + 1), Ti[], E_t[])
        return out isa typeof(pt) ? out : nothing
    elseif _is_sparse_vec(pt) && length(dims) == 1
        Ti = eltype(getfield(pt, :nzind))
        out = typeof(pt).name.wrapper(dims[1], Ti[], E_t[])
        return out isa typeof(pt) ? out : nothing
    elseif pt isa LinearAlgebra.Diagonal && length(dims) == 2
        dv = _alloc_empty_container_like(pt.diag, (min(dims[1], dims[2]),))
        dv === nothing && return nothing
        out = LinearAlgebra.Diagonal(dv)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa LinearAlgebra.Bidiagonal && length(dims) == 2
        d_len = min(dims[1], dims[2])
        dv = _alloc_empty_container_like(pt.dv, (d_len,))
        ev = _alloc_empty_container_like(pt.ev, (max(d_len - 1, 0),))
        (dv === nothing || ev === nothing) && return nothing
        out = LinearAlgebra.Bidiagonal(dv, ev, Symbol(pt.uplo))
        return out isa typeof(pt) ? out : nothing
    elseif pt isa LinearAlgebra.Tridiagonal && length(dims) == 2
        d_len = min(dims[1], dims[2])
        off_len = max(d_len - 1, 0)
        dl = _alloc_empty_container_like(pt.dl, (off_len,))
        d = _alloc_empty_container_like(pt.d, (d_len,))
        du = _alloc_empty_container_like(pt.du, (off_len,))
        (dl === nothing || d === nothing || du === nothing) && return nothing
        out = LinearAlgebra.Tridiagonal(dl, d, du)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa LinearAlgebra.SymTridiagonal && length(dims) == 2
        d_len = min(dims[1], dims[2])
        dv = _alloc_empty_container_like(pt.dv, (d_len,))
        ev = _alloc_empty_container_like(pt.ev, (max(d_len - 1, 0),))
        (dv === nothing || ev === nothing) && return nothing
        out = LinearAlgebra.SymTridiagonal(dv, ev)
        return out isa typeof(pt) ? out : nothing
    elseif pt isa AbstractArray && ArrayInterface.can_setindex(pt) &&
            !(
            _is_sparse_csc(pt) || _is_sparse_vec(pt) ||
                pt isa _LAStructuredParent ||
                pt isa Union{
                SubArray, Base.ReshapedArray, PermutedDimsArray,
                LinearAlgebra.Transpose, LinearAlgebra.Adjoint,
            }
        ) && length(dims) == ndims(pt)
        target_axes = ntuple(
            d -> first(axes(pt, d)):(first(axes(pt, d)) + dims[d] - 1), ndims(pt)
        )
        out = similar(pt, E_t, target_axes)
        return out isa typeof(pt) ? out : nothing
    end
    return nothing
end

function _fill_rewrapped_parent!(dst, out)
    dst === out && return dst
    if dst isa _TriSymHessWrapper
        out_p = (
                out isa _TriSymHessWrapper &&
                typeof(out).name.wrapper === typeof(dst).name.wrapper
            ) ? parent(out) : out
        _fill_rewrapped_parent!(parent(dst), out_p)
        return dst
    elseif _is_sparse_csc(dst)
        dcp = getfield(dst, :colptr)
        drv = getfield(dst, :rowval)
        dnz = getfield(dst, :nzval)
        if _is_sparse_csc(out)
            for (df, of) in (
                    (dcp, getfield(out, :colptr)),
                    (drv, getfield(out, :rowval)),
                    (dnz, getfield(out, :nzval)),
                )
                resize!(df, length(of))
                for i in eachindex(of)
                    isassigned(of, i) && (df[i] = of[i])
                end
            end
        elseif out isa AbstractMatrix
            Ti = eltype(dcp)
            m, n = size(out)
            resize!(dcp, n + 1)
            empty!(drv)
            empty!(dnz)
            safe_out = _is_sparse_csc(out) || _is_sparse_vec(out) ||
                out isa _LAStructuredParent || _has_union_sparse_or_la_parent(out)
            for j in 1:n
                dcp[j] = Ti(length(drv) + 1)
                for i in 1:m
                    if safe_out
                        st_o, v = _safe_stored_entry(out, i, j)
                        (st_o == Int8(-1) || st_o == Int8(0)) && continue
                        v = st_o == Int8(1) ? _convert_leaf_target(eltype(dnz), 1) : v
                    else
                        isassigned(out, i, j) || continue
                        v = out[i, j]
                    end
                    v isa Number && iszero(v) && continue
                    push!(drv, Ti(i))
                    push!(dnz, v)
                end
            end
            dcp[n + 1] = Ti(length(drv) + 1)
        end
        return dst
    elseif _is_sparse_vec(dst)
        dni = getfield(dst, :nzind)
        dnz = getfield(dst, :nzval)
        if _is_sparse_vec(out)
            for (df, of) in (
                    (dni, getfield(out, :nzind)),
                    (dnz, getfield(out, :nzval)),
                )
                resize!(df, length(of))
                for i in eachindex(of)
                    isassigned(of, i) && (df[i] = of[i])
                end
            end
        elseif out isa AbstractVector
            Ti = eltype(dni)
            empty!(dni)
            empty!(dnz)
            safe_out = _is_sparse_vec(out) || out isa _LAStructuredParent ||
                _has_union_sparse_or_la_parent(out)
            for i in 1:length(out)
                if safe_out
                    st_o, v = _safe_stored_1d(out, i)
                    (st_o == Int8(-1) || st_o == Int8(0)) && continue
                    v = st_o == Int8(1) ? _convert_leaf_target(eltype(dnz), 1) : v
                else
                    isassigned(out, i) || continue
                    v = out[i]
                end
                v isa Number && iszero(v) && continue
                push!(dni, Ti(i))
                push!(dnz, v)
            end
        end
        return dst
    elseif dst isa LinearAlgebra.Diagonal
        if out isa LinearAlgebra.Diagonal
            _fill_rewrapped_parent!(dst.diag, out.diag)
        elseif out isa AbstractMatrix
            ok_z, zv = _inactive_zero(eltype(dst.diag))
            for i in 1:length(dst.diag)
                if isassigned(out, i, i)
                    dst.diag[i] = out[i, i]
                elseif ok_z
                    dst.diag[i] = zv
                end
            end
        end
        return dst
    elseif dst isa LinearAlgebra.Bidiagonal
        if out isa LinearAlgebra.Bidiagonal
            _fill_rewrapped_parent!(dst.dv, out.dv)
            _fill_rewrapped_parent!(dst.ev, out.ev)
        elseif out isa AbstractMatrix
            ok_z, zv = _inactive_zero(eltype(dst.dv))
            for i in 1:length(dst.dv)
                if isassigned(out, i, i)
                    dst.dv[i] = out[i, i]
                elseif ok_z
                    dst.dv[i] = zv
                end
            end
            is_u = dst.uplo == 'U'
            ok_ze, zve = _inactive_zero(eltype(dst.ev))
            for k in 1:length(dst.ev)
                r, c = is_u ? (k, k + 1) : (k + 1, k)
                if isassigned(out, r, c)
                    dst.ev[k] = out[r, c]
                elseif ok_ze
                    dst.ev[k] = zve
                end
            end
        end
        return dst
    elseif dst isa LinearAlgebra.Tridiagonal
        if out isa LinearAlgebra.Tridiagonal
            _fill_rewrapped_parent!(dst.dl, out.dl)
            _fill_rewrapped_parent!(dst.d, out.d)
            _fill_rewrapped_parent!(dst.du, out.du)
        elseif out isa AbstractMatrix
            ok_zd, zvd = _inactive_zero(eltype(dst.d))
            for i in 1:length(dst.d)
                if isassigned(out, i, i)
                    dst.d[i] = out[i, i]
                elseif ok_zd
                    dst.d[i] = zvd
                end
            end
            ok_zl, zvl = _inactive_zero(eltype(dst.dl))
            for k in 1:length(dst.dl)
                if isassigned(out, k + 1, k)
                    dst.dl[k] = out[k + 1, k]
                elseif ok_zl
                    dst.dl[k] = zvl
                end
            end
            ok_zu, zvu = _inactive_zero(eltype(dst.du))
            for k in 1:length(dst.du)
                if isassigned(out, k, k + 1)
                    dst.du[k] = out[k, k + 1]
                elseif ok_zu
                    dst.du[k] = zvu
                end
            end
        end
        return dst
    elseif dst isa LinearAlgebra.SymTridiagonal
        if out isa LinearAlgebra.SymTridiagonal
            _fill_rewrapped_parent!(dst.dv, out.dv)
            _fill_rewrapped_parent!(dst.ev, out.ev)
        elseif out isa AbstractMatrix
            ok_zd, zvd = _inactive_zero(eltype(dst.dv))
            for i in 1:length(dst.dv)
                if isassigned(out, i, i)
                    dst.dv[i] = out[i, i]
                elseif ok_zd
                    dst.dv[i] = zvd
                end
            end
            ok_ze, zve = _inactive_zero(eltype(dst.ev))
            for k in 1:length(dst.ev)
                if isassigned(out, k, k + 1)
                    dst.ev[k] = out[k, k + 1]
                elseif isassigned(out, k + 1, k)
                    dst.ev[k] = out[k + 1, k]
                elseif ok_ze
                    dst.ev[k] = zve
                end
            end
        end
        return dst
    elseif dst isa LinearAlgebra.Transpose && out isa LinearAlgebra.Transpose
        _fill_rewrapped_parent!(parent(dst), parent(out))
        return dst
    elseif dst isa LinearAlgebra.Adjoint && out isa LinearAlgebra.Adjoint
        _fill_rewrapped_parent!(parent(dst), parent(out))
        return dst
    elseif dst isa PermutedDimsArray && out isa PermutedDimsArray &&
            _permuted_dims_perm(dst) == _permuted_dims_perm(out)
        _fill_rewrapped_parent!(parent(dst), parent(out))
        return dst
    elseif dst isa Base.ReshapedArray && out isa Base.ReshapedArray &&
            size(parent(dst)) == size(parent(out))
        _fill_rewrapped_parent!(parent(dst), parent(out))
        return dst
    elseif dst isa SubArray && ArrayInterface.can_setindex(parent(dst))
        ok_z, zv = _inactive_zero(eltype(parent(dst)))
        for (di, si) in zip(eachindex(dst), eachindex(out))
            if isassigned(out, si)
                dst[di] = out[si]
            elseif ok_z
                dst[di] = zv
            end
        end
        return dst
    elseif dst isa PermutedDimsArray && ArrayInterface.can_setindex(parent(dst))
        perm = _permuted_dims_perm(dst)
        N = length(perm)
        iperm = ntuple(i -> findfirst(==(i), perm)::Int, Val(N))
        pd = parent(dst)
        ok_z, zv = _inactive_zero(eltype(pd))
        for I in CartesianIndices(axes(out))
            tI = Tuple(I)
            dst_I = ntuple(d -> tI[iperm[d]], Val(N))
            if isassigned(out, I)
                pd[dst_I...] = out[I]
            elseif ok_z
                pd[dst_I...] = zv
            end
        end
        return dst
    elseif dst isa Base.ReshapedArray && parent(dst) isa Array
        pd = parent(dst)
        ok_z, zv = _inactive_zero(eltype(pd))
        for (di, si) in zip(eachindex(pd), eachindex(out))
            if isassigned(out, si)
                pd[di] = out[si]
            elseif ok_z
                pd[di] = zv
            end
        end
        return dst
    elseif dst isa LinearAlgebra.Transpose && parent(dst) isa Array
        m, n = size(out)
        pd = parent(dst)
        ok_z, zv = _inactive_zero(eltype(pd))
        if pd isa AbstractVector && m == 1
            for j in 1:n
                if isassigned(out, 1, j)
                    pd[j] = _safe_transpose_val(out[1, j])
                elseif ok_z
                    pd[j] = zv
                end
            end
        else
            for j in 1:n, i in 1:m
                if isassigned(out, i, j)
                    pd[j, i] = _safe_transpose_val(out[i, j])
                elseif ok_z
                    pd[j, i] = zv
                end
            end
        end
        return dst
    elseif dst isa LinearAlgebra.Adjoint && parent(dst) isa Array
        m, n = size(out)
        pd = parent(dst)
        ok_z, zv = _inactive_zero(eltype(pd))
        if pd isa AbstractVector && m == 1
            for j in 1:n
                if isassigned(out, 1, j)
                    pd[j] = _safe_adjoint_val(out[1, j])
                elseif ok_z
                    pd[j] = zv
                end
            end
        else
            for j in 1:n, i in 1:m
                if isassigned(out, i, j)
                    pd[j, i] = _safe_adjoint_val(out[i, j])
                elseif ok_z
                    pd[j, i] = zv
                end
            end
        end
        return dst
    elseif dst isa Array || (
            dst isa AbstractArray && ArrayInterface.can_setindex(dst) &&
                !(
                _is_sparse_csc(dst) || _is_sparse_vec(dst) ||
                    dst isa _LAStructuredParent || _has_union_sparse_or_la_parent(dst)
            )
        )
        ok_z, zv = _inactive_zero(eltype(dst))
        if _is_sparse_csc(out) || _is_sparse_vec(out) || out isa _LAStructuredParent ||
                _has_union_sparse_or_la_parent(out)
            for (di, si) in zip(eachindex(dst), eachindex(out))
                st_o, vo = si isa CartesianIndex ? _safe_stored_coords(out, Tuple(si)) : _safe_stored_1d(out, si)
                if st_o == Int8(2)
                    dst[di] = vo
                elseif st_o == Int8(1)
                    dst[di] = (_is_concrete_num_type(eltype(dst))) ?
                        one(eltype(dst)) : _convert_leaf_target(eltype(dst), 1)
                elseif ok_z
                    dst[di] = zv
                end
            end
        else
            for (di, si) in zip(eachindex(dst), eachindex(out))
                if isassigned(out, si)
                    dst[di] = out[si]
                elseif ok_z
                    dst[di] = zv
                end
            end
        end
        return dst
    end
    return dst
end

function _untranspose_for_lift(p::AbstractArray, is_adj::Bool, want_vec::Bool)
    mp = _safe_materialize_array(p)
    if want_vec && ndims(mp) == 2 && size(mp, 1) == 1
        n = size(mp, 2)
        out = Vector{Any}(undef, n)
        for (dst_j, j) in enumerate(axes(mp, 2))
            i1 = first(axes(mp, 1))
            isassigned(mp, i1, j) || continue
            v = mp[i1, j]
            out[dst_j] = is_adj ? _safe_adjoint_val(v) : _safe_transpose_val(v)
        end
        return out
    elseif ndims(mp) == 1
        n = length(mp)
        out = Matrix{Any}(undef, 1, n)
        for (dst_j, i) in enumerate(axes(mp, 1))
            isassigned(mp, i) || continue
            v = mp[i]
            out[1, dst_j] = is_adj ? _safe_adjoint_val(v) : _safe_transpose_val(v)
        end
        return out
    end
    m, n = size(mp)
    out = Matrix{Any}(undef, n, m)
    for (dst_j, j) in enumerate(axes(mp, 2)), (dst_i, i) in enumerate(axes(mp, 1))
        isassigned(mp, i, j) || continue
        v = mp[i, j]
        out[dst_j, dst_i] = is_adj ? _safe_adjoint_val(v) : _safe_transpose_val(v)
    end
    return out
end

function _lift_permuted_dims(template::PermutedDimsArray, p::AbstractArray, st::_LiftState)
    perm = _permuted_dims_perm(template)
    if p isa PermutedDimsArray && _permuted_dims_perm(p) == perm
        return PermutedDimsArray(_lift_to_dual_p(parent(template), parent(p), st), perm)
    end
    N = length(perm)
    iperm = ntuple(i -> findfirst(==(i), perm)::Int, Val(N))
    src = _has_union_sparse_or_la_parent(p) ? _safe_materialize_array(p) : p
    p_inv = similar(src, ntuple(d -> axes(src, iperm[d]), Val(N)))
    for I in CartesianIndices(axes(src))
        isassigned(src, I) || continue
        tI = Tuple(I)
        p_inv[ntuple(d -> tI[iperm[d]], Val(N))...] = src[I]
    end
    pt = parent(template)
    if ismutable(p) || !isbitstype(typeof(p))
        empty_pt = _alloc_empty_container_like(pt, size(p_inv))
        if empty_pt !== nothing
            placeholder = PermutedDimsArray(empty_pt, perm)
            if placeholder isa typeof(template)
                _register_cyclic_lift_placeholder!(typeof(template), p, placeholder, st)
                lifted_pt = _lift_to_dual_p(pt, p_inv, st)
                _fill_rewrapped_parent!(empty_pt, lifted_pt)
                return placeholder
            end
        end
        wkey = (:_wrap_lift, typeof(template), p)
        wkey in st.active && return p
        push!(st.active, wkey)
        try
            return PermutedDimsArray(_lift_to_dual_p(pt, p_inv, st), perm)
        finally
            delete!(st.active, wkey)
        end
    end
    return PermutedDimsArray(_lift_to_dual_p(pt, p_inv, st), perm)
end

function _lift_reshaped_array(template::Base.ReshapedArray, p::AbstractArray, st::_LiftState)
    pt = parent(template)
    if p isa Base.ReshapedArray && ndims(parent(p)) == ndims(pt)
        return reshape(_lift_to_dual_p(pt, parent(p), st), size(p))
    end
    flat = vec(_safe_materialize_array(p))
    N = ndims(pt)
    p_parent = if N == 0
        out0 = Array{eltype(flat), 0}(undef)
        isassigned(flat, 1) && (out0[] = flat[1])
        out0
    elseif N == 1
        flat
    elseif length(flat) == length(pt)
        reshape(flat, size(pt))
    else
        reshape(flat, (length(flat), ntuple(_ -> 1, N - 1)...))
    end
    if ismutable(p) || !isbitstype(typeof(p))
        empty_pt = _alloc_empty_container_like(pt, size(p_parent))
        if empty_pt !== nothing
            placeholder = reshape(empty_pt, size(p))
            if placeholder isa typeof(template)
                _register_cyclic_lift_placeholder!(typeof(template), p, placeholder, st)
                lifted_pt = _lift_to_dual_p(pt, p_parent, st)
                _fill_rewrapped_parent!(empty_pt, lifted_pt)
                return placeholder
            end
        end
        wkey = (:_wrap_lift, typeof(template), p)
        wkey in st.active && return p
        push!(st.active, wkey)
        try
            return reshape(_lift_to_dual_p(pt, p_parent, st), size(p))
        finally
            delete!(st.active, wkey)
        end
    end
    return reshape(_lift_to_dual_p(pt, p_parent, st), size(p))
end

function _dual_target_accepts(::Type{E}, ::Type{X}) where {E <: Dual, X <: Dual}
    E === X && return true
    (E isa DataType && X isa DataType) || return false
    P = _safe_promote_dual(E, X)
    P === E && return true
    P === _UnorderableDual && return false
    if !_is_concrete_dual_type(E) && P isa DataType &&
            P.parameters[1] === E.parameters[1] && P.parameters[3] == E.parameters[3]
        Ve, Vp = E.parameters[2], P.parameters[2]
        return Vp <: Ve || (Ve <: Dual && Vp <: Dual && _dual_target_accepts(Ve, Vp))
    end
    return false
end

@inline function _elem_pair_compatible(te, ve, seen)
    if te isa Number && !(te isa Dual || te isa Complex{<:Dual})
        return _val_branch_compat(typeof(te), ve)
    end
    return _lift_compatible(te, ve, seen)
end

function _sciml_buf_compatible(tbuf, vbuf, seen::Set{Tuple{UInt, UInt}})
    if tbuf isa AbstractArray && vbuf isa AbstractArray &&
            !_is_sparse_csc(tbuf) && !_is_sparse_vec(tbuf) && !_has_union_sparse_or_la_parent(tbuf) &&
            !_is_sparse_csc(vbuf) && !_is_sparse_vec(vbuf) && !_has_union_sparse_or_la_parent(vbuf) &&
            ndims(tbuf) == ndims(vbuf) && size(tbuf) == size(vbuf) &&
            !(_is_concrete_num_type(eltype(tbuf)) && _is_concrete_num_type(eltype(vbuf)))
        for (it, iv) in zip(eachindex(tbuf), eachindex(vbuf))
            (isassigned(tbuf, it) && isassigned(vbuf, iv)) || continue
            _elem_pair_compatible(tbuf[it], vbuf[iv], seen) || return false
        end
        return true
    end
    return _lift_compatible(tbuf, vbuf, seen)
end

function _sciml_lift_compatible(tv, v, seen::Union{Nothing, Set{Tuple{UInt, UInt}}} = nothing)
    typeof(tv).name.wrapper === typeof(v).name.wrapper || return false
    sc = seen === nothing ? Set{Tuple{UInt, UInt}}() : seen
    key = (objectid(tv), objectid(v))
    key in sc && return true
    push!(sc, key)
    for portion in FD_PORTIONS
        S = typeof(portion)
        has_t = hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(tv)})
        has_v = hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(v)})
        has_t == has_v || return false
        has_t || continue
        tbuf = SciMLStructures.canonicalize(portion, tv)[1]
        vbuf = SciMLStructures.canonicalize(portion, v)[1]
        (tbuf === nothing) == (vbuf === nothing) || return false
        tbuf === nothing && continue
        (tbuf === tv && vbuf === v) && continue
        _sciml_buf_compatible(tbuf, vbuf, sc) || return false
    end
    return true
end

function _array_struct_compatible(tv::AbstractArray, v::AbstractArray, seen)
    ndims(tv) == ndims(v) || return false
    _elem_branch_compat(eltype(tv), v) && return true
    if !(_is_concrete_num_type(eltype(tv)) && _is_concrete_num_type(eltype(v))) &&
            !_is_sparse_csc(tv) && !_is_sparse_vec(tv) && !_has_union_sparse_or_la_parent(tv) &&
            !_is_sparse_csc(v) && !_is_sparse_vec(v) && !_has_union_sparse_or_la_parent(v)
        sc = seen === nothing ? Set{Tuple{UInt, UInt}}() : seen
        key = (objectid(tv), objectid(v))
        key in sc && return true
        push!(sc, key)
        if size(tv) == size(v)
            for (it, iv) in zip(eachindex(tv), eachindex(v))
                (isassigned(tv, it) && isassigned(v, iv)) || continue
                _elem_pair_compatible(tv[it], v[iv], sc) || return false
            end
            return true
        elseif !isempty(tv) && _is_dense_indexable(tv) && _is_dense_indexable(v)
            found = false
            t0 = nothing
            for it in eachindex(tv)
                if isassigned(tv, it)
                    t0 = tv[it]
                    found = true
                    break
                end
            end
            found || return true
            for iv in eachindex(v)
                isassigned(v, iv) || continue
                _elem_pair_compatible(t0, v[iv], sc) || return false
            end
            return true
        end
    end
    return false
end

function _dict_struct_compatible(tv::AbstractDict, v::AbstractDict, seen)
    (isempty(v) || keytype(v) <: keytype(tv)) || return false
    all(val -> _val_branch_compat(valtype(tv), val), values(v)) && return true
    sc = seen === nothing ? Set{Tuple{UInt, UInt}}() : seen
    key = (objectid(tv), objectid(v))
    key in sc && return true
    push!(sc, key)
    for (k, val) in v
        if haskey(tv, k)
            _elem_pair_compatible(tv[k], val, sc) || return false
        else
            ok = _val_branch_compat(valtype(tv), val) ||
                any(tval -> _elem_pair_compatible(tval, val, sc), values(tv))
            ok || return false
        end
    end
    return true
end

function _lift_compatible(tv, v, seen::Union{Nothing, Set{Tuple{UInt, UInt}}} = nothing)
    return (tv isa Dual && v isa Real && _val_branch_compat(typeof(tv), v)) ||
        (tv isa Complex{<:Dual} && v isa Number && _val_branch_compat(typeof(tv), v)) ||
        (
        !_is_builtin_dict(tv) && !_is_builtin_array(tv) && !_is_structured_array(tv) &&
            SciMLStructures.isscimlstructure(tv) && SciMLStructures.isscimlstructure(v) &&
            _sciml_lift_compatible(tv, v, seen)
    ) ||
        (tv isa AbstractDict && v isa AbstractDict && _dict_struct_compatible(tv, v, seen)) ||
        (tv isa AbstractArray && v isa AbstractArray && _array_struct_compatible(tv, v, seen)) ||
        (
        tv isa NamedTuple && v isa NamedTuple && keys(tv) === keys(v) &&
            all(i -> _elem_pair_compatible(getfield(tv, i), getfield(v, i), seen), 1:nfields(tv))
    ) ||
        (
        tv isa Tuple && v isa Tuple && length(tv) == length(v) &&
            all(i -> _elem_pair_compatible(tv[i], v[i], seen), eachindex(v))
    ) ||
        (typeof(tv) === typeof(v) && !(v isa Number))
end

function _val_branch_compat(@nospecialize(EV), x)
    EV isa Union && return _val_branch_compat(EV.a, x) || _val_branch_compat(EV.b, x)
    if EV isa DataType && EV <: Tuple && all(S -> S isa Type, EV.parameters)
        x isa Tuple || return false
        length(EV.parameters) == length(x) || return false
        return all(i -> _val_branch_compat(EV.parameters[i], x[i]), eachindex(x))
    end
    if EV isa DataType && EV <: NamedTuple && EV.parameters[1] isa Tuple &&
            EV.parameters[2] isa DataType && EV.parameters[2] <: Tuple &&
            all(S -> S isa Type, EV.parameters[2].parameters)
        x isa NamedTuple && EV.parameters[1] === keys(x) || return false
        fts = EV.parameters[2].parameters
        return all(i -> _val_branch_compat(fts[i], getfield(x, i)), 1:length(fts))
    end
    isconcretetype(EV) || return true
    if x isa Number
        EV <: Number || return false
        x isa Complex && !(EV <: Complex) && return false
        if x isa Dual
            if EV <: Complex{<:Dual}
                return _dual_target_accepts(real(EV), typeof(x))
            end
            return EV <: Dual && _dual_target_accepts(EV, typeof(x))
        elseif x isa Complex{<:Dual}
            return EV <: Complex{<:Dual} &&
                _dual_target_accepts(real(EV), typeof(real(x)))
        end
        EV <: Integer && !(x isa Integer) && return false
        return true
    elseif x isa AbstractArray
        return EV <: AbstractArray && ndims(EV) == ndims(x) && _elem_branch_compat(eltype(EV), x)
    elseif x isa AbstractDict
        return EV <: AbstractDict && (isempty(x) || keytype(x) <: keytype(EV)) &&
            all(v -> _val_branch_compat(valtype(EV), v), values(x))
    elseif x isa Tuple
        EV <: Tuple || return false
        fts = fieldtypes(EV)
        length(fts) == length(x) || return false
        return all(i -> _val_branch_compat(fts[i], x[i]), eachindex(x))
    elseif x isa NamedTuple
        EV <: NamedTuple && fieldnames(EV) === keys(x) || return false
        fts = fieldtypes(EV)
        return all(i -> _val_branch_compat(fts[i], getfield(x, i)), 1:length(fts))
    end
    return x isa EV
end

function _elem_branch_compat(@nospecialize(EV), v::AbstractArray)
    isempty(v) && return true
    if !(EV isa Union) && !(EV isa DataType && (isconcretetype(EV) || EV <: Tuple || EV <: NamedTuple))
        return true
    end
    if _is_sparse_csc(v) || _is_sparse_vec(v) || v isa _LAStructuredParent ||
            _has_union_sparse_or_la_parent(v)
        if ndims(v) == 1
            for i in eachindex(v)
                st_e, val_e = _safe_stored_1d(v, i)
                st_e == Int8(2) || continue
                _val_branch_compat(EV, val_e) || return false
            end
        elseif ndims(v) == 2
            for j in axes(v, 2), i in axes(v, 1)
                st_e, val_e = _safe_stored_entry(v, i, j)
                st_e == Int8(2) || continue
                _val_branch_compat(EV, val_e) || return false
            end
        else
            for I in CartesianIndices(axes(v))
                st_e, val_e = _safe_stored_coords(v, Tuple(I))
                st_e == Int8(2) || continue
                _val_branch_compat(EV, val_e) || return false
            end
        end
        return true
    end
    if !_is_dense_indexable(v) && !_is_concrete_num_type(eltype(v))
        try
            for i in eachindex(v)
                isassigned(v, i) || continue
                _val_branch_compat(EV, v[i]) || return false
            end
            return true
        catch err
            err isa InterruptException && rethrow()
            return false
        end
    end
    for i in eachindex(v)
        isassigned(v, i) || continue
        _val_branch_compat(EV, v[i]) || return false
    end
    return true
end

function _find_union_dual_target_pass(
        ::Type{V}, v, allow_complex_for_real::Bool,
    ) where {V}
    if V isa Union
        t_a = _find_union_dual_target_pass(V.a, v, allow_complex_for_real)
        t_a !== Nothing && return t_a
        return _find_union_dual_target_pass(V.b, v, allow_complex_for_real)
    end
    is_tup_or_nt = V isa DataType && (
        (V <: Tuple && all(S -> S isa Type, V.parameters)) ||
            (
            V <: NamedTuple && V.parameters[1] isa Tuple &&
                V.parameters[2] isa DataType && V.parameters[2] <: Tuple &&
                all(S -> S isa Type, V.parameters[2].parameters)
        )
    )
    if isconcretetype(V) || is_tup_or_nt
        if v isa Number
            if isconcretetype(V)
                if v isa Complex{<:Dual}
                    V <: Complex{<:Dual} &&
                        _safe_promote_dual(real(V), typeof(real(v))) === real(V) &&
                        return V
                elseif v isa Complex
                    V <: Complex{<:Dual} && return V
                elseif allow_complex_for_real
                    v isa Dual && V <: Complex{<:Dual} &&
                        _safe_promote_dual(real(V), typeof(v)) === real(V) && return V
                    v isa Real && !(v isa Dual) && V <: Complex && return V
                else
                    v isa Dual && V <: Dual && _safe_promote_dual(V, typeof(v)) === V && return V
                    v isa Real && !(v isa Dual) && V <: Dual && return V
                end
            end
        elseif v isa AbstractArray && V <: AbstractArray && ndims(V) == ndims(v) &&
                _elem_branch_compat(eltype(V), v)
            return V
        elseif v isa AbstractDict && V <: AbstractDict &&
                (isempty(v) || keytype(v) <: keytype(V)) &&
                all(val -> _val_branch_compat(valtype(V), val), values(v))
            return V
        elseif v isa Tuple && V <: Tuple && _val_branch_compat(V, v)
            return V
        elseif v isa NamedTuple && V <: NamedTuple && _val_branch_compat(V, v)
            return V
        end
    end
    return Nothing
end

function _find_union_prom_branch(@nospecialize(U), v::Number, any_compat::Bool)
    if U isa Union
        t1 = _find_union_prom_branch(U.a, v, any_compat)
        t1 !== Nothing && return t1
        return _find_union_prom_branch(U.b, v, any_compat)
    end
    isconcretetype(U) || return Nothing
    U <: Number || return Nothing
    v isa Complex && !(U <: Complex) && return Nothing
    U <: Integer && !(v isa Integer) && return Nothing
    if any_compat
        return (U <: Real && v isa Real) || (U <: Complex && v isa Complex) ? U : Nothing
    end
    P = try
        promote_type(U, typeof(v))
    catch
        return Nothing
    end
    return P === U ? U : Nothing
end

function _find_union_num_target(@nospecialize(U), v::Number)
    F = float(typeof(v))
    F <: U && return F
    if v isa Real
        Float64 <: U && return Float64
        Float32 <: U && return Float32
    elseif v isa Complex
        ComplexF64 <: U && return ComplexF64
        ComplexF32 <: U && return ComplexF32
    end
    t = _find_union_prom_branch(U, v, false)
    t !== Nothing && return t
    return _find_union_prom_branch(U, v, true)
end

function _find_union_dual_target(::Type{V}, v) where {V}
    t = _find_union_dual_target_pass(V, v, false)
    t !== Nothing && return t
    if v isa Real && !(v isa Dual)
        t_num = _find_union_num_target(V, v)
        t_num !== Nothing && return t_num
        return _find_union_dual_target_pass(V, v, true)
    end
    return Nothing
end

function _has_union_target(@nospecialize(T))
    T isa Union && return true
    T isa DataType || return false
    if T <: Array && isconcretetype(T)
        return _has_union_target(eltype(T))
    elseif T <: Union{Dict, Base.ImmutableDict} && isconcretetype(T)
        return _has_union_target(valtype(T))
    elseif T <: Tuple && all(S -> S isa Type, T.parameters)
        return any(_has_union_target, T.parameters)
    elseif T <: NamedTuple && T.parameters[1] isa Tuple &&
            T.parameters[2] isa DataType && T.parameters[2] <: Tuple &&
            all(S -> S isa Type, T.parameters[2].parameters)
        return any(_has_union_target, T.parameters[2].parameters)
    end
    return false
end

function _try_convert_nonconcrete_val(::Type{Vt}, v) where {Vt}
    v isa Vt && return v
    if Vt isa Union
        D = _find_union_dual_target(Vt, v)
        D !== Nothing && return _convert_dual_leaf(D, v)
        if v isa Number && !(v isa Dual || v isa Complex{<:Dual})
            T_num = _find_union_num_target(Vt, v)
            T_num !== Nothing && return convert(T_num, v)
        end
    elseif Vt isa DataType && Vt <: Complex && !_is_concrete_num_type(Vt) && v isa Number
        return _convert_dual_leaf(Vt, v)
    end
    return nothing
end

function _lift_nonconcrete_component(tv, pv, ::Type{Vt}, st::_LiftState) where {Vt}
    if tv isa Dual && pv isa Real
        v = _lift_to_dual_p(tv, pv, st)
        return _try_convert_nonconcrete_val(Vt, v)
    end
    return _try_convert_nonconcrete_val(Vt, pv)
end

function _convert_dual_leaf(::Type{E}, x) where {E}
    if E isa DataType && E <: Dual
        Td_e = E.parameters[1]
        Vt_e = E.parameters[2]
        nt_e = E.parameters[3]
        if x isa Dual && _dual_tag(x) === Td_e
            np = _dual_npartials(x)
            if np == 0 && nt_e > 0
                if _is_concrete_num_type(Vt_e)
                    if !(Vt_e <: Dual) && ForwardDiff.value(x) isa Dual
                        throw(
                            ArgumentError(
                                lazy"cannot lift nested Dual of type $(typeof(x)) into type $(E)"
                            )
                        )
                    end
                    v_conv = _convert_dual_leaf(Vt_e, ForwardDiff.value(x))
                    return Dual{Td_e}(v_conv, _zero_partials_val(zero(Vt_e), Val(nt_e)))
                elseif Vt_e <: Dual
                    v_conv = _convert_dual_leaf(Vt_e, ForwardDiff.value(x))
                    return Dual{Td_e, Vt_e, nt_e}(
                        v_conv, _nonconcrete_partials(Vt_e, Val(nt_e), _safe_zero_val(v_conv))
                    )
                end
                v_try = _try_convert_nonconcrete_val(Vt_e, ForwardDiff.value(x))
                if v_try === nothing
                    ForwardDiff.value(x) isa Dual && throw(
                        ArgumentError(
                            lazy"cannot lift nested Dual of type $(typeof(x)) into type $(E)"
                        )
                    )
                    v_try = _convert_dual_leaf(Vt_e, ForwardDiff.value(x))
                end
                return Dual{Td_e, Vt_e, nt_e}(
                    v_try, _nonconcrete_partials(Vt_e, Val(nt_e), _safe_zero_val(v_try))
                )
            elseif np != nt_e
                throw(
                    ArgumentError(
                        lazy"cannot lift Dual of type $(typeof(x)) with $np partials into type $(E) with $nt_e partials"
                    )
                )
            elseif Vt_e <: Dual
                v_conv = _convert_dual_leaf(Vt_e, ForwardDiff.value(x))
                ps_conv = _make_partials(
                    typeof(v_conv),
                    ntuple(j -> _convert_dual_leaf(Vt_e, ForwardDiff.partials(x, j)), Val(nt_e)),
                )
                return _SafeDualPair{Td_e}()(v_conv, ps_conv)
            elseif ForwardDiff.value(x) isa Dual || any(pi -> pi isa Dual, ForwardDiff.partials(x))
                if !_is_concrete_num_type(Vt_e)
                    v_try = _try_convert_nonconcrete_val(Vt_e, ForwardDiff.value(x))
                    ps_try = ntuple(
                        j -> _try_convert_nonconcrete_val(Vt_e, ForwardDiff.partials(x, j)),
                        Val(nt_e),
                    )
                    if v_try !== nothing && all(!isnothing, ps_try)
                        return Dual{Td_e, Vt_e, nt_e}(v_try, ForwardDiff.Partials{nt_e, Vt_e}(ps_try))
                    end
                end
                throw(
                    ArgumentError(
                        lazy"cannot lift nested Dual of type $(typeof(x)) into type $(E)"
                    )
                )
            elseif !_is_concrete_dual_type(E)
                v_conv = _convert_dual_leaf(Vt_e, ForwardDiff.value(x))
                ps_conv = ntuple(j -> _convert_dual_leaf(Vt_e, ForwardDiff.partials(x, j)), Val(nt_e))
                return Dual{Td_e, Vt_e, nt_e}(v_conv, ForwardDiff.Partials{nt_e, Vt_e}(ps_conv))
            end
        elseif x isa Dual && Vt_e <: Dual && _has_dual_tag(typeof(x).parameters[1], Vt_e)
            v_sub = _convert_dual_leaf(Vt_e, x)
            if _is_concrete_num_type(Vt_e)
                return Dual{Td_e}(v_sub, _zero_partials_val(v_sub, Val(nt_e)))
            end
            return Dual{Td_e, Vt_e, nt_e}(
                v_sub, _nonconcrete_partials(Vt_e, Val(nt_e), _safe_zero_val(v_sub))
            )
        elseif x isa Dual && !_is_concrete_num_type(Vt_e)
            Tx = typeof(x).parameters[1]
            P_ord = _safe_promote_dual(Dual{Td_e, Float64, 1}, Dual{Tx, Float64, 1})
            if P_ord !== _UnorderableDual && P_ord.parameters[1] === Td_e
                v_sub = _try_convert_nonconcrete_val(Vt_e, x)
                v_sub === nothing && throw(
                    ArgumentError(
                        lazy"cannot lift nested Dual of type $(typeof(x)) into type $(E)"
                    )
                )
                return Dual{Td_e, Vt_e, nt_e}(
                    v_sub, _nonconcrete_partials(Vt_e, Val(nt_e), _safe_zero_val(v_sub))
                )
            end
        elseif !_is_concrete_dual_type(E) && !(x isa Dual)
            v_conv = _convert_dual_leaf(Vt_e, x)
            return Dual{Td_e, Vt_e, nt_e}(
                v_conv, _nonconcrete_partials(Vt_e, Val(nt_e), _safe_zero_val(v_conv))
            )
        end
    elseif E isa DataType && E <: Complex && x isa Number
        RE = real(E)
        if E <: Complex{<:Dual}
            if x isa Dual || (x isa Complex && (real(x) isa Dual || imag(x) isa Dual)) ||
                    !_is_concrete_dual_type(RE)
                return Complex{RE}(
                    _convert_dual_leaf(RE, real(x)), _convert_dual_leaf(RE, imag(x))
                )
            end
        elseif !_is_concrete_num_type(E)
            r = _convert_dual_leaf(RE, real(x))
            im_v = if x isa Complex
                _convert_dual_leaf(RE, imag(x))
            else
                ok_z, zv = _materialize_zero(RE)
                ok_z ? zv : _convert_dual_leaf(RE, zero(real(x)))
            end
            return Complex{RE}(r, im_v)
        end
    elseif E isa Union && x isa Number
        x isa E && return x
        D = _find_union_dual_target(E, x)
        D !== Nothing && return _convert_dual_leaf(D, x)
        if !(x isa Dual || x isa Complex{<:Dual})
            T_num = _find_union_num_target(E, x)
            T_num !== Nothing && return convert(T_num, x)
        end
    elseif E isa UnionAll && E <: Dual && x isa Real
        x isa E && return x
        B = _unwrap_unionall_type(E)
        if B isa DataType && B <: Dual
            Td_p, Vt_p, N_p = B.parameters[1], B.parameters[2], B.parameters[3]
            if !(Td_p isa TypeVar)
                N_t = N_p isa TypeVar ? (x isa Dual && _dual_tag(x) === Td_p ? _dual_npartials(x) : 0) : N_p
                Vt_fixed = !(Vt_p isa TypeVar)
                if x isa Dual && _dual_tag(x) === Td_p && _dual_npartials(x) == N_t
                    if Vt_fixed
                        v_c = _convert_dual_leaf(Vt_p, ForwardDiff.value(x))
                        ps_c = ntuple(j -> _convert_dual_leaf(Vt_p, ForwardDiff.partials(x, j)), Val(N_t))
                        d = Dual{Td_p, Vt_p, N_t}(v_c, ForwardDiff.Partials{N_t, Vt_p}(ps_c))
                        d isa E && return d
                    end
                elseif !(x isa Dual)
                    v_c = Vt_fixed ? _convert_dual_leaf(Vt_p, x) : x
                    d = if Vt_fixed && !_is_concrete_num_type(Vt_p)
                        Dual{Td_p, Vt_p, N_t}(v_c, _nonconcrete_partials(Vt_p, Val(N_t), _safe_zero_val(v_c)))
                    else
                        Dual{Td_p}(v_c, _zero_partials_val(v_c, Val(N_t)))
                    end
                    d isa E && return d
                end
            end
        end
    end
    if (x isa Dual || x isa Complex{<:Dual}) && !(x isa E)
        if !(
                E isa DataType && E <: Dual && x isa Dual &&
                    _is_concrete_dual_type(E) && !(E.parameters[2] <: Dual) &&
                    typeof(x).parameters[1] === E.parameters[1] &&
                    _dual_npartials(x) == E.parameters[3] &&
                    !(typeof(x).parameters[2] <: Dual)
            )
            throw(ArgumentError(lazy"cannot lift Dual of type $(typeof(x)) into type $(E)"))
        end
    end
    return convert(E, x)
end

function _convert_leaf_target(::Type{V}, v) where {V}
    if V isa Union
        D = _find_union_dual_target(V, v)
        D !== Nothing && return _convert_leaf_target(D, v)
    elseif V isa DataType && _has_union_target(V)
        if V <: Array && v isa AbstractArray && isconcretetype(V)
            out = Array{eltype(V), ndims(V)}(undef, size(v))
            for i in eachindex(v)
                isassigned(v, i) || continue
                out[i] = _convert_leaf_target(eltype(V), v[i])
            end
            return out
        elseif V <: Base.ImmutableDict && v isa AbstractDict && isconcretetype(V)
            K, VV = keytype(V), valtype(V)
            entries = [(convert(K, k), _convert_leaf_target(VV, val)) for (k, val) in v]
            return _build_immutable_dict(K, VV, entries)
        elseif V <: Dict && v isa AbstractDict && isconcretetype(V)
            K, VV = keytype(V), valtype(V)
            out = Dict{K, VV}()
            for (k, val) in v
                out[convert(K, k)] = _convert_leaf_target(VV, val)
            end
            return out
        elseif V <: Tuple && v isa Tuple && all(S -> S isa Type, V.parameters) &&
                length(V.parameters) == length(v)
            return ntuple(i -> _convert_leaf_target(V.parameters[i], v[i]), length(v))
        elseif V <: NamedTuple && v isa NamedTuple && V.parameters[1] isa Tuple &&
                V.parameters[1] === keys(v) && V.parameters[2] isa DataType &&
                V.parameters[2] <: Tuple && all(S -> S isa Type, V.parameters[2].parameters)
            fts = V.parameters[2].parameters
            return V(ntuple(i -> _convert_leaf_target(fts[i], getfield(v, i)), length(fts)))
        end
    end
    return _convert_dual_leaf(V, v)
end

function _is_noncomplex_array(v::AbstractArray)
    eltype(v) <: Real && return true
    eltype(v) <: Complex && return false
    if _is_dense_indexable(v)
        for i in eachindex(v)
            isassigned(v, i) || continue
            v[i] isa Complex && return false
        end
        return true
    end
    return false
end

@inline function _sibling_lift_compatible(tv, v, ::Type{V}) where {V}
    if v isa Real && tv isa Complex && !(V <: Complex)
        return false
    elseif v isa AbstractArray && tv isa AbstractArray &&
            eltype(tv) <: Complex && _is_noncomplex_array(v) &&
            !(V <: AbstractArray{<:Complex})
        return false
    elseif v isa AbstractDict && tv isa AbstractDict &&
            valtype(tv) <: Complex && valtype(v) <: Real &&
            !(V <: AbstractDict{<:Any, <:Complex})
        return false
    end
    return _has_duals(tv) && _lift_compatible(tv, v)
end

function _lift_dict_val(template, k, v, ::Type{V}, st::_LiftState) where {V}
    if v isa V && V isa Union && !(v isa Number) && _is_fixed_lift_type(typeof(v)) &&
            !(haskey(template, k) && typeof(v).name.wrapper === typeof(template[k]).name.wrapper && (_has_duals(template[k]) || !_has_duals(v)))
        return v
    end
    if haskey(template, k)
        tv = template[k]
        (v isa typeof(tv) || _lift_compatible(tv, v)) && return _lift_to_dual_p(tv, v, st)
    end
    if v isa V && (v isa Integer || _dual_type(V) === Nothing || (_is_fixed_lift_type(V) && !(v isa Number)))
        return v
    end
    for tv in values(template)
        _sibling_lift_compatible(tv, v, V) && return _lift_to_dual_p(tv, v, st)
    end
    v isa V && !(v isa Number) && return v
    return _convert_leaf_target(V, v)
end

function _lift_array_elem(
        template, i, has_pos::Bool, v, ::Type{V}, st::_LiftState,
    ) where {V}
    unsafe_t = template isa AbstractArray && (
        _is_sparse_csc(template) || _is_sparse_vec(template) ||
            template isa _LAStructuredParent || _has_union_sparse_or_la_parent(template)
    )
    if has_pos
        if unsafe_t
            st_t, tv = i isa CartesianIndex ?
                _safe_stored_coords(template, Tuple(i)) : _safe_stored_1d(template, i)
            st_t == Int8(2) && (v isa typeof(tv) || _lift_compatible(tv, v)) &&
                return _lift_to_dual_p(tv, v, st)
        else
            tv = template[i]
            (v isa typeof(tv) || _lift_compatible(tv, v)) && return _lift_to_dual_p(tv, v, st)
        end
    end
    if v isa V && (v isa Integer || _dual_type(V) === Nothing || (_is_fixed_lift_type(V) && !(v isa Number)))
        return v
    end
    if unsafe_t
        if ndims(template) == 1
            for j in eachindex(template)
                st_t, tv = _safe_stored_1d(template, j)
                st_t == Int8(2) || continue
                _sibling_lift_compatible(tv, v, V) && return _lift_to_dual_p(tv, v, st)
            end
        elseif ndims(template) == 2
            for col in axes(template, 2), row in axes(template, 1)
                st_t, tv = _safe_stored_entry(template, row, col)
                st_t == Int8(2) || continue
                _sibling_lift_compatible(tv, v, V) && return _lift_to_dual_p(tv, v, st)
            end
        else
            for I in CartesianIndices(axes(template))
                st_t, tv = _safe_stored_coords(template, Tuple(I))
                st_t == Int8(2) || continue
                _sibling_lift_compatible(tv, v, V) && return _lift_to_dual_p(tv, v, st)
            end
        end
    else
        for j in eachindex(template)
            isassigned(template, j) || continue
            tv = template[j]
            _sibling_lift_compatible(tv, v, V) && return _lift_to_dual_p(tv, v, st)
        end
    end
    v isa V && !(v isa Number) && return v
    return _convert_leaf_target(V, v)
end

function _is_fixed_lift_type(@nospecialize(T), depth::Int = 0)
    isbitstype(T) && return true
    depth > 8 && return false
    T isa DataType || return false
    isconcretetype(T) || return false
    if T <: Number
        return _is_concrete_num_type(T)
    elseif T <: AbstractArray
        return _is_fixed_lift_type(eltype(T), depth + 1)
    elseif T <: AbstractDict
        return _is_fixed_lift_type(valtype(T), depth + 1)
    elseif T <: Tuple
        for S in T.parameters
            _is_fixed_lift_type(S, depth + 1) || return false
        end
        return true
    elseif T <: NamedTuple
        return T.parameters[2] isa DataType &&
            _is_fixed_lift_type(T.parameters[2], depth + 1)
    end
    for i in 1:fieldcount(T)
        _is_fixed_lift_type(fieldtype(T, i), depth + 1) || return false
    end
    return true
end

function _lift_to_dual_p(template::T, p, st::_LiftState = _LiftState()) where {T}
    if template === p || (p isa T && (_is_fixed_lift_type(T) || !_has_duals(template)))
        return p
    end
    if ismutable(p)
        mkey = (T, p)
        haskey(st.memo, mkey) && return st.memo[mkey]
        return _lift_to_dual_p_body(template, p, st)
    end
    if isbitstype(typeof(p)) ||
            (template isa Dual && p isa Real) ||
            (template isa Complex{<:Dual} && p isa Number)
        return _lift_to_dual_p_body(template, p, st)
    end
    return GC.@preserve p begin
        imm_key = _imm_key!(st.slot, p, st.intern)
        if imm_key !== nothing
            mkey = (T, imm_key)
            if haskey(st.imm_memo, mkey)
                st.slot[] = nothing
                return st.imm_memo[mkey]
            end
            push!(st.imm_roots, st.slot[])
            st.slot[] = nothing
            out = _lift_to_dual_p_body(template, p, st)
            st.imm_memo[mkey] = out
            return out
        end
        _lift_to_dual_p_body(template, p, st)
    end
end

@inline function _inactive_zero(::Type{E}) where {E}
    if _is_concrete_num_type(E)
        return (true, zero(E))
    elseif Float64 <: E
        return (true, 0.0)
    elseif Int <: E
        return (true, 0)
    end
    return (false, nothing)
end

function _rewrap_lifted_parent(pt, out, st::_LiftState)
    out isa typeof(pt) && return out
    E_t = eltype(pt)
    ok_z, zv = _inactive_zero(E_t)
    if pt isa LinearAlgebra.Diagonal
        m, n = size(out)
        d_len = min(m, n)
        d_vec = Vector{E_t}(undef, d_len)
        for i in 1:d_len
            if isassigned(out, i, i)
                d_vec[i] = out[i, i]
            elseif ok_z
                d_vec[i] = zv
            end
        end
        dp = d_vec isa typeof(parent(pt)) ? d_vec : _lift_to_dual_p(parent(pt), d_vec, st)
        return LinearAlgebra.Diagonal(dp)
    elseif pt isa LinearAlgebra.Transpose
        m, n = size(out)
        E_p = eltype(parent(pt))
        ok_zp, zvp = _inactive_zero(E_p)
        if parent(pt) isa AbstractVector && m == 1
            t_vec = Vector{E_p}(undef, n)
            for j in 1:n
                if isassigned(out, 1, j)
                    t_vec[j] = _safe_transpose_val(out[1, j])
                elseif ok_zp
                    t_vec[j] = zvp
                end
            end
            tp = t_vec isa typeof(parent(pt)) ? t_vec : _lift_to_dual_p(parent(pt), t_vec, st)
            return LinearAlgebra.Transpose(tp)
        end
        t_out = Matrix{E_p}(undef, n, m)
        for j in 1:n, i in 1:m
            if isassigned(out, i, j)
                t_out[j, i] = _safe_transpose_val(out[i, j])
            elseif ok_zp
                t_out[j, i] = zvp
            end
        end
        tp = t_out isa typeof(parent(pt)) ? t_out : _lift_to_dual_p(parent(pt), t_out, st)
        return LinearAlgebra.Transpose(tp)
    elseif pt isa LinearAlgebra.Adjoint
        m, n = size(out)
        E_p = eltype(parent(pt))
        ok_zp, zvp = _inactive_zero(E_p)
        if parent(pt) isa AbstractVector && m == 1
            a_vec = Vector{E_p}(undef, n)
            for j in 1:n
                if isassigned(out, 1, j)
                    a_vec[j] = _safe_adjoint_val(out[1, j])
                elseif ok_zp
                    a_vec[j] = zvp
                end
            end
            ap = a_vec isa typeof(parent(pt)) ? a_vec : _lift_to_dual_p(parent(pt), a_vec, st)
            return LinearAlgebra.Adjoint(ap)
        end
        a_out = Matrix{E_p}(undef, n, m)
        for j in 1:n, i in 1:m
            if isassigned(out, i, j)
                a_out[j, i] = _safe_adjoint_val(out[i, j])
            elseif ok_zp
                a_out[j, i] = zvp
            end
        end
        ap = a_out isa typeof(parent(pt)) ? a_out : _lift_to_dual_p(parent(pt), a_out, st)
        return LinearAlgebra.Adjoint(ap)
    elseif pt isa LinearAlgebra.Bidiagonal
        m, n = size(out)
        d_len = min(m, n)
        dv = Vector{E_t}(undef, d_len)
        ev = Vector{E_t}(undef, max(d_len - 1, 0))
        for i in 1:d_len
            if isassigned(out, i, i)
                dv[i] = out[i, i]
            elseif ok_z
                dv[i] = zv
            end
        end
        is_u = pt.uplo == 'U'
        for k in 1:max(d_len - 1, 0)
            ri, ci = is_u ? (k, k + 1) : (k + 1, k)
            if isassigned(out, ri, ci)
                ev[k] = out[ri, ci]
            elseif ok_z
                ev[k] = zv
            end
        end
        dv_p = dv isa typeof(pt.dv) ? dv : _lift_to_dual_p(pt.dv, dv, st)
        ev_p = ev isa typeof(pt.ev) ? ev : _lift_to_dual_p(pt.ev, ev, st)
        return LinearAlgebra.Bidiagonal(dv_p, ev_p, Symbol(pt.uplo))
    elseif pt isa LinearAlgebra.Tridiagonal
        m, n = size(out)
        d_len = min(m, n)
        off_len = max(d_len - 1, 0)
        dl = Vector{E_t}(undef, off_len)
        d = Vector{E_t}(undef, d_len)
        du = Vector{E_t}(undef, off_len)
        for i in 1:d_len
            if isassigned(out, i, i)
                d[i] = out[i, i]
            elseif ok_z
                d[i] = zv
            end
        end
        for k in 1:off_len
            if isassigned(out, k + 1, k)
                dl[k] = out[k + 1, k]
            elseif ok_z
                dl[k] = zv
            end
            if isassigned(out, k, k + 1)
                du[k] = out[k, k + 1]
            elseif ok_z
                du[k] = zv
            end
        end
        dl_p = dl isa typeof(pt.dl) ? dl : _lift_to_dual_p(pt.dl, dl, st)
        d_p = d isa typeof(pt.d) ? d : _lift_to_dual_p(pt.d, d, st)
        du_p = du isa typeof(pt.du) ? du : _lift_to_dual_p(pt.du, du, st)
        return LinearAlgebra.Tridiagonal(dl_p, d_p, du_p)
    elseif pt isa LinearAlgebra.SymTridiagonal
        m, n = size(out)
        d_len = min(m, n)
        off_len = max(d_len - 1, 0)
        dv = Vector{E_t}(undef, d_len)
        ev = Vector{E_t}(undef, off_len)
        for i in 1:d_len
            if isassigned(out, i, i)
                dv[i] = out[i, i]
            elseif ok_z
                dv[i] = zv
            end
        end
        for k in 1:off_len
            if isassigned(out, k, k + 1)
                ev[k] = out[k, k + 1]
            elseif isassigned(out, k + 1, k)
                ev[k] = out[k + 1, k]
            elseif ok_z
                ev[k] = zv
            end
        end
        dv_p = dv isa typeof(pt.dv) ? dv : _lift_to_dual_p(pt.dv, dv, st)
        ev_p = ev isa typeof(pt.ev) ? ev : _lift_to_dual_p(pt.ev, ev, st)
        return LinearAlgebra.SymTridiagonal(dv_p, ev_p)
    elseif pt isa _TriSymHessWrapper
        return _wrap_tri_sym_hess(pt, _rewrap_lifted_parent(parent(pt), out, st))
    elseif pt isa SubArray
        parent_dims, new_inds = _subarray_shape(pt, size(out))
        pt0 = parent(pt)
        if pt0 isa Array
            arr_p = Array{E_t}(undef, parent_dims...)
            for (di, si) in zip(eachindex(arr_p), eachindex(out))
                if isassigned(out, si)
                    arr_p[di] = out[si]
                elseif ok_z
                    arr_p[di] = zv
                end
            end
            return view(arr_p, new_inds...)
        elseif pt0 isa StaticArray
            return _lift_subarray(pt, out, st)
        end
        arr = Tuple(parent_dims) == size(out) ? out : reshape(out, parent_dims...)
        wrapped_p = arr isa typeof(pt0) ? arr : _rewrap_lifted_parent(pt0, arr, st)
        return view(wrapped_p, new_inds...)
    elseif pt isa Base.ReshapedArray
        pt0 = parent(pt)
        p_out = if ndims(pt0) == 1
            v = Vector{E_t}(undef, length(out))
            for (di, si) in zip(eachindex(v), eachindex(out))
                if isassigned(out, si)
                    v[di] = out[si]
                elseif ok_z
                    v[di] = zv
                end
            end
            v
        elseif length(out) == length(pt0)
            a = Array{E_t}(undef, size(pt0)...)
            for (di, si) in zip(eachindex(a), eachindex(out))
                if isassigned(out, si)
                    a[di] = out[si]
                elseif ok_z
                    a[di] = zv
                end
            end
            a
        else
            out
        end
        rp = p_out isa typeof(pt0) ? p_out : _rewrap_lifted_parent(pt0, p_out, st)
        return reshape(rp, size(out))
    elseif pt isa PermutedDimsArray
        perm = _permuted_dims_perm(pt)
        N = length(perm)
        iperm = ntuple(i -> findfirst(==(i), perm)::Int, Val(N))
        p_inv = similar(Array{E_t}, ntuple(d -> axes(out, iperm[d]), Val(N)))
        for I in CartesianIndices(axes(out))
            tI = Tuple(I)
            dst_I = ntuple(d -> tI[iperm[d]], Val(N))
            if isassigned(out, I)
                p_inv[dst_I...] = out[I]
            elseif ok_z
                p_inv[dst_I...] = zv
            end
        end
        pp_w = p_inv isa typeof(parent(pt)) ? p_inv : _rewrap_lifted_parent(parent(pt), p_inv, st)
        return PermutedDimsArray(pp_w, perm)
    end
    return _lift_to_dual_p(pt, out, st)
end

function _lift_tri_sym_hess_parent(
        template::_TriSymHessWrapper,
        p::_TriSymHessWrapper,
        st::_LiftState,
    )
    pt = parent(template)
    pp = parent(p)
    is_sh = template isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian} &&
        p isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}
    same_uplo = !is_sh || template.uplo == p.uplo
    E_t = eltype(pt)
    E_p = eltype(pp)
    if same_uplo && _is_concrete_num_type(E_t) &&
            _is_concrete_num_type(E_p) &&
            (E_p <: Real || E_t <: Complex) &&
            (_dual_type(E_p) === Nothing || _dual_type(E_p) === _dual_type(E_t))
        return _lift_to_dual_p(pt, pp, st)
    end
    m, n = size(pp)
    if _is_sparse_csc(pp) && _is_sparse_csc(pt)
        rv = getfield(pp, :rowval)
        cp = getfield(pp, :colptr)
        nz = getfield(pp, :nzval)
        out_m, out_n = same_uplo ? (m, n) : (n, m)
        new_cp = fill(one(eltype(cp)), out_n + 1)
        new_rv = eltype(rv)[]
        new_nz = E_t[]
        out_sp = _is_sparse_csc(pt) ?
            typeof(pt).name.wrapper(out_m, out_n, new_cp, new_rv, new_nz) :
            typeof(pp).name.wrapper(out_m, out_n, new_cp, new_rv, new_nz)
        if out_sp isa typeof(pt)
            _register_cyclic_lift_placeholder!(
                typeof(template), p, _wrap_tri_sym_hess(template, out_sp), st
            )
        end
        D_t = _dual_type(E_t)
        if same_uplo
            for col in 1:n
                new_cp[col] = length(new_rv) + 1
                for ptr in cp[col]:(cp[col + 1] - 1)
                    row = rv[ptr]
                    isassigned(nz, ptr) || continue
                    pv = nz[ptr]
                    if !_is_active_entry(p, row, col)
                        if pv isa E_t && (_dual_type(typeof(pv)) === Nothing || _dual_type(typeof(pv)) === D_t)
                            push!(new_rv, row)
                            push!(new_nz, pv)
                        end
                        continue
                    end
                    if p isa LinearAlgebra.Hermitian && row == col && pv isa Number
                        pv = real(pv)
                    end
                    if _is_active_entry(template, row, col)
                        st_t, tv = _safe_stored_entry(pt, row, col)
                        lv = (
                                st_t == Int8(2) &&
                                (pv isa typeof(tv) || _lift_compatible(tv, pv))
                            ) ? _lift_to_dual_p(tv, pv, st) :
                            _convert_leaf_target(E_t, pv)
                    else
                        lv = _convert_leaf_target(E_t, pv)
                    end
                    push!(new_rv, row)
                    push!(new_nz, lv)
                end
            end
            new_cp[n + 1] = length(new_rv) + 1
        else
            # Flipped Symmetric/Hermitian uplo: transpose active entries into template.uplo's triangle.
            col_rows = [eltype(rv)[] for _ in 1:m]
            col_vals = [E_t[] for _ in 1:m]
            for col in 1:n
                for ptr in cp[col]:(cp[col + 1] - 1)
                    row = rv[ptr]
                    _is_active_entry(p, row, col) || continue
                    isassigned(nz, ptr) || continue
                    pv = nz[ptr]
                    if row != col
                        pv = p isa LinearAlgebra.Hermitian ? _safe_adjoint_val(pv) :
                            _safe_transpose_val(pv)
                    elseif p isa LinearAlgebra.Hermitian && pv isa Number
                        pv = real(pv)
                    end
                    ti, tj = col, row
                    if _is_active_entry(template, ti, tj)
                        st_t, tv = _safe_stored_entry(pt, ti, tj)
                        lv = (
                                st_t == Int8(2) &&
                                (pv isa typeof(tv) || _lift_compatible(tv, pv))
                            ) ? _lift_to_dual_p(tv, pv, st) :
                            _convert_leaf_target(E_t, pv)
                    else
                        lv = _convert_leaf_target(E_t, pv)
                    end
                    push!(col_rows[tj], ti)
                    push!(col_vals[tj], lv)
                end
            end
            for tj in 1:m
                new_cp[tj] = length(new_rv) + 1
                append!(new_rv, col_rows[tj])
                append!(new_nz, col_vals[tj])
            end
            new_cp[m + 1] = length(new_rv) + 1
        end
        return _rewrap_lifted_parent(pt, out_sp, st)
    end
    out = Array{E_t}(undef, m, n)
    placeholder = out isa typeof(pt) ? out : _alloc_empty_container_like(pt, (m, n))
    if placeholder !== nothing && placeholder isa typeof(pt)
        _register_cyclic_lift_placeholder!(
            typeof(template), p, _wrap_tri_sym_hess(template, placeholder), st
        )
    end
    ok_z, zv = _inactive_zero(E_t)
    concrete_num_t = _is_concrete_num_type(E_t)
    D_t = _dual_type(E_t)
    for j in 1:n, i in 1:m
        if !_is_active_entry(template, i, j)
            if same_uplo
                st_p, pv = _safe_stored_entry(pp, i, j)
                if st_p == Int8(2) && pv isa E_t &&
                        (_dual_type(typeof(pv)) === Nothing || _dual_type(typeof(pv)) === D_t)
                    out[i, j] = pv
                elseif ok_z
                    out[i, j] = zv
                end
            elseif ok_z
                out[i, j] = zv
            end
            continue
        end
        pi, pj = same_uplo ? (i, j) : (j, i)
        st_p, pv = _safe_stored_entry(pp, pi, pj)
        if st_p == Int8(-1)
            concrete_num_t && (out[i, j] = zero(E_t))
            continue
        elseif st_p == Int8(0)
            ok_z && (out[i, j] = zv)
            continue
        elseif st_p == Int8(1)
            out[i, j] = concrete_num_t ? one(E_t) : _convert_leaf_target(E_t, 1)
            continue
        end
        if i == j && p isa LinearAlgebra.Hermitian && pv isa Number
            pv = real(pv)
        elseif !same_uplo && i != j
            pv = p isa LinearAlgebra.Hermitian ? _safe_adjoint_val(pv) :
                _safe_transpose_val(pv)
        end
        st_t, tv = _safe_stored_entry(pt, i, j)
        out[i, j] = (
                st_t == Int8(2) &&
                (pv isa typeof(tv) || _lift_compatible(tv, pv))
            ) ? _lift_to_dual_p(tv, pv, st) :
            _convert_leaf_target(E_t, pv)
    end
    if placeholder !== nothing && placeholder isa typeof(pt)
        placeholder !== out && _fill_rewrapped_parent!(placeholder, out)
        return placeholder
    end
    return _rewrap_lifted_parent(pt, out, st)
end

function _alloc_banded_like(
        template::T, m::Int, n::Int, l::Int, u::Int, ::Type{E_t}
    ) where {T, E_t}
    tdata = getfield(template, :data)
    h_out = max(0, l + u + 1)
    if !(tdata isa SubArray)
        if size(template) == (m, n) && l == getfield(template, :l) && u == getfield(template, :u) &&
                _is_concrete_num_type(E_t)
            out_sim = similar(template, E_t)
            out_sim isa T && return out_sim
        end
        data_new = similar(tdata, E_t, (h_out, n))
        return parentmodule(T)._BandedMatrix(data_new, m, l, u)
    end
    parent_dims, new_inds = _subarray_shape(tdata, (h_out, n))
    backing = similar(parent(tdata), E_t, Tuple(parent_dims))
    base_view = view(backing, new_inds...)
    has_off = any(idx -> idx isa AbstractArray && _has_non_oneto_axes(idx), tdata.indices) ||
        any(ax -> first(ax) != 1, axes(backing))
    data_new = has_off ?
        view(backing, _match_offset_view_inds(tdata, backing, base_view)...) :
        base_view
    return parentmodule(T)._BandedMatrix(data_new, m, l, u)
end

function _lift_to_dual_p_body(template::T, p, st::_LiftState) where {T}
    if template isa Dual && p isa Real
        if p isa Dual && _same_tag(template, p)
            np = _dual_npartials(p)
            nt = _dual_npartials(template)
            if np == 0 && nt > 0
                Td = T.parameters[1]
                Vt = T.parameters[2]
                if _is_concrete_num_type(Vt)
                    if !(Vt <: Dual) && ForwardDiff.value(p) isa Dual
                        throw(
                            ArgumentError(
                                lazy"cannot lift nested Dual parameter of type $(typeof(p)) into template type $(T)"
                            )
                        )
                    end
                    v_lifted = _lift_to_dual_p(
                        ForwardDiff.value(template), ForwardDiff.value(p), st
                    )
                    v_conv = _convert_dual_leaf(Vt, v_lifted)
                    return Dual{Td}(v_conv, _zero_partials_val(zero(Vt), Val(nt)))
                end
                v_lifted = _lift_nonconcrete_component(
                    ForwardDiff.value(template), ForwardDiff.value(p), Vt, st
                )
                v_lifted === nothing && throw(
                    ArgumentError(
                        lazy"cannot lift nested Dual parameter of type $(typeof(p)) into template type $(T)"
                    )
                )
                return Dual{Td, Vt, nt}(
                    v_lifted, _nonconcrete_partials(Vt, Val(nt), _safe_zero_val(v_lifted))
                )
            elseif np != nt
                throw(
                    ArgumentError(
                        lazy"cannot lift Dual parameter of type $(typeof(p)) with $np partials into template type $(T) with $nt partials"
                    )
                )
            elseif T.parameters[2] <: Dual
                Td_in = T.parameters[1]
                Vt_in = T.parameters[2]
                v_lifted = _lift_to_dual_p(
                    ForwardDiff.value(template), ForwardDiff.value(p), st
                )
                v_conv = _convert_dual_leaf(Vt_in, v_lifted)
                ps_conv = _make_partials(
                    typeof(v_conv),
                    ntuple(
                        j -> _convert_dual_leaf(
                            Vt_in,
                            _lift_to_dual_p(
                                ForwardDiff.partials(template, j),
                                ForwardDiff.partials(p, j),
                                st,
                            ),
                        ),
                        Val(nt),
                    ),
                )
                return _SafeDualPair{Td_in}()(v_conv, ps_conv)
            elseif ForwardDiff.value(p) isa Dual || any(pi -> pi isa Dual, ForwardDiff.partials(p))
                if !_is_concrete_num_type(T.parameters[2])
                    Td_in = T.parameters[1]
                    Vt_in = T.parameters[2]
                    v_try = _lift_nonconcrete_component(
                        ForwardDiff.value(template), ForwardDiff.value(p), Vt_in, st
                    )
                    ps_try = ntuple(
                        j -> _lift_nonconcrete_component(
                            ForwardDiff.partials(template, j),
                            ForwardDiff.partials(p, j),
                            Vt_in,
                            st,
                        ),
                        Val(nt),
                    )
                    if v_try !== nothing && all(!isnothing, ps_try)
                        return Dual{Td_in, Vt_in, nt}(v_try, ForwardDiff.Partials{nt, Vt_in}(ps_try))
                    end
                end
                throw(
                    ArgumentError(
                        lazy"cannot lift nested Dual parameter of type $(typeof(p)) into template type $(T)"
                    )
                )
            end
        elseif p isa Dual && T.parameters[2] <: Dual &&
                _has_dual_tag(typeof(p).parameters[1], T.parameters[2])
            Td_sub = T.parameters[1]
            Vt_sub = T.parameters[2]
            nt_sub = _dual_npartials(template)
            v_sub = _convert_dual_leaf(
                Vt_sub, _lift_to_dual_p(ForwardDiff.value(template), p, st)
            )
            if _is_concrete_num_type(Vt_sub)
                return Dual{Td_sub}(v_sub, _zero_partials_val(v_sub, Val(nt_sub)))
            end
            return Dual{Td_sub, Vt_sub, nt_sub}(
                v_sub, _nonconcrete_partials(Vt_sub, Val(nt_sub), _safe_zero_val(v_sub))
            )
        elseif p isa Dual && !_is_concrete_num_type(T.parameters[2]) &&
                _val_dual_tag_depth(typeof(p).parameters[1], template) > 0
            Td_sub = T.parameters[1]
            Vt_sub = T.parameters[2]
            nt_sub = _dual_npartials(template)
            v_sub = _lift_nonconcrete_component(ForwardDiff.value(template), p, Vt_sub, st)
            if v_sub !== nothing
                return Dual{Td_sub, Vt_sub, nt_sub}(
                    v_sub, _nonconcrete_partials(Vt_sub, Val(nt_sub), _safe_zero_val(v_sub))
                )
            end
        end
        return (p isa Dual || !_is_concrete_dual_type(T)) ? _convert_dual_leaf(T, p) : convert(T, p)
    elseif template isa Complex{<:Dual} && p isa Number
        if p isa Dual || (p isa Complex && (real(p) isa Dual || imag(p) isa Dual)) ||
                !_is_concrete_dual_type(real(T))
            return Complex{real(T)}(
                _lift_to_dual_p(real(template), real(p), st),
                _lift_to_dual_p(imag(template), imag(p), st),
            )
        end
        return convert(T, p)
    elseif template isa Complex && T isa DataType && !_is_concrete_num_type(T) && p isa Number
        return _convert_dual_leaf(T, p)
    elseif _is_array_partition(template) && _is_array_partition(p)
        return T.name.wrapper(_lift_to_dual_p(getfield(template, :x), getfield(p, :x), st))
    elseif _is_vector_of_array(template) && _is_vector_of_array(p)
        return T.name.wrapper(_lift_to_dual_p(getfield(template, :u), getfield(p, :u), st))
    elseif !_is_builtin_dict(template) && !_is_builtin_array(template) &&
            !_is_structured_array(template) &&
            SciMLStructures.isscimlstructure(template) && SciMLStructures.isscimlstructure(p)
        lifted = _lift_sciml(template, p, st)
        lifted !== p && typeof(lifted).name.wrapper === T.name.wrapper && return lifted
    end
    if template isa Base.ImmutableDict && p isa Base.ImmutableDict
        K = keytype(template)
        V = valtype(template)
        entries = [(k, _lift_dict_val(template, k, v, V, st)) for (k, v) in p]
        return _build_immutable_dict(K, V, entries)
    elseif template isa AbstractDict && p isa AbstractDict
        K = keytype(template)
        V = valtype(template)
        out = empty(template, K, V)
        ismutable(p) && (st.memo[(T, p)] = out)
        for (k, v) in p
            out[k] = _lift_dict_val(template, k, v, V, st)
        end
        return out
    elseif template isa NamedTuple && p isa NamedTuple && keys(template) === keys(p)
        if T isa DataType && !isconcretetype(T.parameters[2])
            vals = ntuple(length(keys(template))) do i
                tv = getfield(template, i)
                pv = getfield(p, i)
                F = fieldtype(T, i)
                (pv isa typeof(tv) || _lift_compatible(tv, pv)) &&
                    return _lift_to_dual_p(tv, pv, st)
                if pv isa F && (!(pv isa Number) || pv isa Integer || _dual_type(F) === Nothing)
                    return pv
                end
                return _convert_leaf_target(F, pv)
            end
            return T(vals)
        end
        return NamedTuple{keys(template)}(
            map((tv, pv) -> _lift_to_dual_p(tv, pv, st), values(template), values(p))
        )
    elseif template isa Tuple && p isa Tuple && length(template) == length(p)
        return map((tv, pv) -> _lift_to_dual_p(tv, pv, st), template, p)
    elseif template isa SubArray && p isa AbstractArray
        return _lift_subarray(template, p, st)
    elseif template isa PermutedDimsArray && p isa AbstractArray
        return _lift_permuted_dims(template, p, st)
    elseif template isa Base.ReshapedArray && p isa AbstractArray
        return _lift_reshaped_array(template, p, st)
    elseif template isa LinearAlgebra.Diagonal && p isa LinearAlgebra.Diagonal
        return LinearAlgebra.Diagonal(_lift_to_dual_p(parent(template), parent(p), st))
    elseif template isa Union{
            LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
            LinearAlgebra.UnitUpperTriangular, LinearAlgebra.UnitLowerTriangular,
        } && p isa typeof(template).name.wrapper
        return typeof(template).name.wrapper(_lift_tri_sym_hess_parent(template, p, st))
    elseif template isa LinearAlgebra.Symmetric && p isa LinearAlgebra.Symmetric
        return LinearAlgebra.Symmetric(_lift_tri_sym_hess_parent(template, p, st), Symbol(template.uplo))
    elseif template isa LinearAlgebra.Hermitian && p isa LinearAlgebra.Hermitian
        return LinearAlgebra.Hermitian(_lift_tri_sym_hess_parent(template, p, st), Symbol(template.uplo))
    elseif template isa LinearAlgebra.Adjoint && p isa AbstractArray
        pt_p = parent(template)
        p_parent = if p isa LinearAlgebra.Adjoint
            pp_raw = parent(p)
            if pt_p isa AbstractVector && ndims(pp_raw) == 2 && size(pp_raw, 2) == 1
                vec(pp_raw)
            elseif pt_p isa AbstractMatrix && pp_raw isa AbstractVector
                reshape(pp_raw, :, 1)
            else
                pp_raw
            end
        elseif _is_concrete_num_type(eltype(p))
            (pt_p isa AbstractVector && ndims(p) == 2 && size(p, 1) == 1) ?
                vec(adjoint(p)) : adjoint(p)
        else
            _untranspose_for_lift(p, true, pt_p isa AbstractVector)
        end
        if (ismutable(p) || !isbitstype(typeof(p))) &&
                !(_is_concrete_num_type(eltype(pt_p)))
            empty_pt = _alloc_empty_container_like(pt_p, size(p_parent))
            if empty_pt !== nothing
                placeholder = LinearAlgebra.Adjoint(empty_pt)
                if placeholder isa typeof(template)
                    _register_cyclic_lift_placeholder!(typeof(template), p, placeholder, st)
                    lifted_pt = _lift_to_dual_p(pt_p, p_parent, st)
                    _fill_rewrapped_parent!(empty_pt, lifted_pt)
                    return placeholder
                end
            end
            wkey = (:_wrap_lift, typeof(template), p)
            wkey in st.active && return p
            push!(st.active, wkey)
            try
                return LinearAlgebra.Adjoint(_lift_to_dual_p(pt_p, p_parent, st))
            finally
                delete!(st.active, wkey)
            end
        end
        return LinearAlgebra.Adjoint(_lift_to_dual_p(pt_p, p_parent, st))
    elseif template isa LinearAlgebra.Transpose && p isa AbstractArray
        pt_p = parent(template)
        p_parent = if p isa LinearAlgebra.Transpose
            pp_raw = parent(p)
            if pt_p isa AbstractVector && ndims(pp_raw) == 2 && size(pp_raw, 2) == 1
                vec(pp_raw)
            elseif pt_p isa AbstractMatrix && pp_raw isa AbstractVector
                reshape(pp_raw, :, 1)
            else
                pp_raw
            end
        elseif _is_concrete_num_type(eltype(p))
            (pt_p isa AbstractVector && ndims(p) == 2 && size(p, 1) == 1) ?
                vec(transpose(p)) : transpose(p)
        else
            _untranspose_for_lift(p, false, pt_p isa AbstractVector)
        end
        if (ismutable(p) || !isbitstype(typeof(p))) &&
                !(_is_concrete_num_type(eltype(pt_p)))
            empty_pt = _alloc_empty_container_like(pt_p, size(p_parent))
            if empty_pt !== nothing
                placeholder = LinearAlgebra.Transpose(empty_pt)
                if placeholder isa typeof(template)
                    _register_cyclic_lift_placeholder!(typeof(template), p, placeholder, st)
                    lifted_pt = _lift_to_dual_p(pt_p, p_parent, st)
                    _fill_rewrapped_parent!(empty_pt, lifted_pt)
                    return placeholder
                end
            end
            wkey = (:_wrap_lift, typeof(template), p)
            wkey in st.active && return p
            push!(st.active, wkey)
            try
                return LinearAlgebra.Transpose(_lift_to_dual_p(pt_p, p_parent, st))
            finally
                delete!(st.active, wkey)
            end
        end
        return LinearAlgebra.Transpose(_lift_to_dual_p(pt_p, p_parent, st))
    elseif template isa LinearAlgebra.UpperHessenberg && p isa LinearAlgebra.UpperHessenberg
        return LinearAlgebra.UpperHessenberg(_lift_tri_sym_hess_parent(template, p, st))
    elseif template isa LinearAlgebra.Bidiagonal && p isa LinearAlgebra.Bidiagonal
        return LinearAlgebra.Bidiagonal(
            _lift_to_dual_p(template.dv, p.dv, st),
            _lift_to_dual_p(template.ev, p.ev, st),
            Symbol(p.uplo),
        )
    elseif template isa LinearAlgebra.Tridiagonal && p isa LinearAlgebra.Tridiagonal
        return LinearAlgebra.Tridiagonal(
            _lift_to_dual_p(template.dl, p.dl, st),
            _lift_to_dual_p(template.d, p.d, st),
            _lift_to_dual_p(template.du, p.du, st),
        )
    elseif template isa LinearAlgebra.SymTridiagonal && p isa LinearAlgebra.SymTridiagonal
        return LinearAlgebra.SymTridiagonal(
            _lift_to_dual_p(template.dv, p.dv, st),
            _lift_to_dual_p(template.ev, p.ev, st),
        )
    elseif template isa _LAStructuredParent && p isa AbstractMatrix && !(
            (template isa LinearAlgebra.Symmetric && p isa LinearAlgebra.Hermitian) ||
                (template isa LinearAlgebra.Hermitian && p isa LinearAlgebra.Symmetric)
        )
        arr = (_is_sparse_csc(p) || _has_union_sparse_or_la_parent(p)) ?
            _safe_materialize_array(p) : p
        _can_wrap_la_parent(template, arr) || throw(
            ArgumentError(
                lazy"cannot convert matrix of type $(typeof(p)) to structured matrix type $(T)"
            )
        )
        if !(_is_concrete_num_type(eltype(T))) &&
                (ismutable(p) || !isbitstype(typeof(p)))
            empty_pt = _alloc_empty_container_like(template, size(arr))
            if empty_pt !== nothing && empty_pt isa T
                _register_cyclic_lift_placeholder!(T, p, empty_pt, st)
                wrapped = _rewrap_lifted_parent(
                    template, _safe_lift_la_array(template, arr, st), st
                )
                _fill_rewrapped_parent!(empty_pt, wrapped)
                return empty_pt
            end
        end
        return _rewrap_lifted_parent(
            template, _safe_lift_la_array(template, arr, st), st
        )
    elseif _is_banded_matrix(template) && _is_banded_matrix(p)
        E_t = eltype(T)
        tdata = getfield(template, :data)
        pdata = getfield(p, :data)
        is_custom_data = !(
            _is_builtin_array(tdata) || _is_dense_offset_array(tdata) ||
                (tdata isa SubArray && _is_dense_subarray_parent(parent(tdata)))
        )
        if is_custom_data
            lifted_data = _lift_to_dual_p(tdata, pdata, st)
            out_c = parentmodule(T)._BandedMatrix(
                lifted_data, size(p, 1), getfield(p, :l), getfield(p, :u)
            )
            _register_cyclic_lift_placeholder!(T, p, out_c, st)
            return out_c
        end
        out = _alloc_banded_like(template, size(p, 1), size(p, 2), getfield(p, :l), getfield(p, :u), E_t)
        _register_cyclic_lift_placeholder!(T, p, out, st)
        odata = getfield(out, :data)
        if _is_concrete_num_type(E_t)
            fill!(odata, zero(E_t))
        end
        l_t = getfield(template, :l)
        u_t = getfield(template, :u)
        l_p = getfield(p, :l)
        u_p = getfield(p, :u)
        m_t, _ = size(template)
        m_p, n_p = size(p)
        same_sz = size(template) == size(p)
        for j in 1:n_p
            for i in max(1, j - u_p):min(m_p, j + l_p)
                dr_p = u_p + i - j + 1
                isassigned(pdata, dr_p, j) || continue
                pv = pdata[dr_p, j]
                if same_sz && max(1, j - u_t) <= i <= min(m_t, j + l_t)
                    dr_t = u_t + i - j + 1
                    if isassigned(tdata, dr_t, j)
                        tv = tdata[dr_t, j]
                        odata[dr_p, j] = (pv isa typeof(tv) || _lift_compatible(tv, pv)) ?
                            _lift_to_dual_p(tv, pv, st) :
                            _convert_leaf_target(E_t, pv)
                        continue
                    end
                end
                odata[dr_p, j] = _convert_leaf_target(E_t, pv)
            end
        end
        return out
    elseif _is_banded_matrix(template) && p isa AbstractMatrix
        E_t = eltype(T)
        tdata = getfield(template, :data)
        l_t = getfield(template, :l)
        u_t = getfield(template, :u)
        m_t, _ = size(template)
        m_p, n_p = size(p)
        same_sz = size(template) == size(p)
        l_out, u_out = l_t, u_t
        for (col, j) in enumerate(axes(p, 2)), (row, i) in enumerate(axes(p, 1))
            st_p, pv = _safe_stored_entry(p, i, j)
            if st_p == Int8(1) || (st_p == Int8(2) && !(pv isa Number && iszero(pv)))
                l_out = max(l_out, row - col)
                u_out = max(u_out, col - row)
            end
        end
        out = _alloc_banded_like(template, m_p, n_p, l_out, u_out, E_t)
        _register_cyclic_lift_placeholder!(T, p, out, st)
        odata = getfield(out, :data)
        if _is_concrete_num_type(E_t)
            fill!(odata, zero(E_t))
        end
        p_r0 = first(axes(p, 1))
        for (col, j) in enumerate(axes(p, 2))
            for row in max(1, col - u_out):min(m_p, col + l_out)
                i = p_r0 + row - 1
                st_p, pv = _safe_stored_entry(p, i, j)
                st_p == Int8(-1) && continue
                ok_z, zv = _materialize_zero(E_t)
                pv_val = st_p == Int8(0) ? (ok_z ? zv : zero(Float64)) : (st_p == Int8(1) ? 1 : pv)
                dr_o = u_out + row - col + 1
                if same_sz && max(1, col - u_t) <= row <= min(m_t, col + l_t)
                    dr_t = u_t + row - col + 1
                    if isassigned(tdata, dr_t, col)
                        tv = tdata[dr_t, col]
                        odata[dr_o, col] = (
                                pv_val isa typeof(tv) || _lift_compatible(tv, pv_val)
                            ) ? _lift_to_dual_p(tv, pv_val, st) :
                            _convert_leaf_target(E_t, pv_val)
                        continue
                    end
                end
                odata[dr_o, col] = _convert_leaf_target(E_t, pv_val)
            end
        end
        return out
    elseif _is_sparse_csc(template) && _is_sparse_csc(p)
        colptr = convert(typeof(getfield(template, :colptr)), getfield(p, :colptr))
        rowval = convert(typeof(getfield(template, :rowval)), getfield(p, :rowval))
        nz_new = _lift_to_dual_p(getfield(template, :nzval), getfield(p, :nzval), st)
        return typeof(template).name.wrapper(size(p, 1), size(p, 2), colptr, rowval, nz_new)
    elseif _is_sparse_vec(template) && _is_sparse_vec(p)
        nzind = convert(typeof(getfield(template, :nzind)), getfield(p, :nzind))
        nz_new = _lift_to_dual_p(getfield(template, :nzval), getfield(p, :nzval), st)
        return typeof(template).name.wrapper(length(p), nzind, nz_new)
    elseif _is_sparse_csc(template) && p isa AbstractMatrix
        m, n = size(p)
        Ti = eltype(getfield(template, :colptr))
        E_t = eltype(T)
        new_cp = fill(one(Ti), n + 1)
        new_rv = Ti[]
        new_nz = E_t[]
        out = T.name.wrapper(m, n, new_cp, new_rv, new_nz)
        _register_cyclic_lift_placeholder!(T, p, out, st)
        same_sz = size(template) == size(p)
        for (col, j) in enumerate(axes(p, 2))
            new_cp[col] = Ti(length(new_rv) + 1)
            for (row, i) in enumerate(axes(p, 1))
                st_p, pv = _safe_stored_entry(p, i, j)
                (st_p == Int8(-1) || st_p == Int8(0)) && continue
                pv_val = st_p == Int8(1) ? 1 : pv
                pv_val isa Number && iszero(pv_val) && continue
                lv = if same_sz
                    st_t, tv = _safe_stored_entry(template, row, col)
                    (
                            st_t == Int8(2) &&
                            (pv_val isa typeof(tv) || _lift_compatible(tv, pv_val))
                        ) ? _lift_to_dual_p(tv, pv_val, st) :
                        _convert_leaf_target(E_t, pv_val)
                else
                    _convert_leaf_target(E_t, pv_val)
                end
                push!(new_rv, Ti(row))
                push!(new_nz, lv)
            end
        end
        new_cp[n + 1] = Ti(length(new_rv) + 1)
        return out
    elseif _is_sparse_vec(template) && p isa AbstractVector
        n = length(p)
        Ti = eltype(getfield(template, :nzind))
        E_t = eltype(T)
        new_ind = Ti[]
        new_nz = E_t[]
        out = T.name.wrapper(n, new_ind, new_nz)
        _register_cyclic_lift_placeholder!(T, p, out, st)
        same_sz = length(template) == n
        for (pos, i) in enumerate(axes(p, 1))
            st_p, pv = _safe_stored_1d(p, i)
            (st_p == Int8(-1) || st_p == Int8(0)) && continue
            pv_val = st_p == Int8(1) ? 1 : pv
            pv_val isa Number && iszero(pv_val) && continue
            lv = if same_sz
                st_t, tv = _safe_stored_1d(template, pos)
                (
                        st_t == Int8(2) &&
                        (pv_val isa typeof(tv) || _lift_compatible(tv, pv_val))
                    ) ? _lift_to_dual_p(tv, pv_val, st) :
                    _convert_leaf_target(E_t, pv_val)
            else
                _convert_leaf_target(E_t, pv_val)
            end
            push!(new_ind, Ti(pos))
            push!(new_nz, lv)
        end
        return out
    elseif template isa UnitRange && p isa AbstractRange
        (p isa AbstractUnitRange || isone(step(p))) || throw(
            ArgumentError("cannot convert range with step $(step(p)) to $(T)")
        )
        E = eltype(T)
        s_v = _convert_dual_leaf(E, first(p))
        e_v = _convert_dual_leaf(E, last(p))
        e_pad = (
                !isempty(p) && (
                    _strip_all_duals(s_v) isa AbstractFloat ||
                    _strip_all_duals(e_v) isa AbstractFloat
                )
            ) ? e_v + oftype(e_v, 0.5) : e_v
        return UnitRange{E}(s_v, e_pad)
    elseif template isa LinRange && p isa AbstractRange
        E = eltype(T)
        return LinRange{E, typeof(template.len)}(
            _convert_dual_leaf(E, first(p)), _convert_dual_leaf(E, last(p)), length(p)
        )
    elseif template isa StepRangeLen && p isa AbstractRange
        E = eltype(T)
        R = typeof(template.ref)
        S = typeof(template.step)
        p_tp_ref = p isa StepRangeLen && _is_twice_precision_type(typeof(p.ref))
        ref_v = if _is_twice_precision_type(R)
            hi_T = typeof(getfield(template.ref, :hi))
            p_tp_ref ?
                R(
                    _convert_dual_leaf(hi_T, getfield(p.ref, :hi)),
                    _convert_dual_leaf(hi_T, getfield(p.ref, :lo)),
                ) :
                R(_convert_dual_leaf(hi_T, first(p)))
        else
            (p isa StepRangeLen && !p_tp_ref) ?
                _convert_dual_leaf(R, p.ref) : _convert_dual_leaf(R, first(p))
        end
        p_tp_step = p isa StepRangeLen && _is_twice_precision_type(typeof(p.step))
        step_v = if _is_twice_precision_type(S)
            hi_T = typeof(getfield(template.step, :hi))
            p_tp_step ?
                S(
                    _convert_dual_leaf(hi_T, getfield(p.step, :hi)),
                    _convert_dual_leaf(hi_T, getfield(p.step, :lo)),
                ) :
                S(_convert_dual_leaf(hi_T, step(p)))
        else
            _convert_dual_leaf(S, step(p))
        end
        off = (p isa StepRangeLen && (_is_twice_precision_type(R) == p_tp_ref)) ? p.offset : 1
        return StepRangeLen{E, R, S, typeof(template.len)}(ref_v, step_v, length(p), off)
    elseif template isa StepRange && p isa AbstractRange
        E = eltype(T)
        S = typeof(template.step)
        s_v = _convert_dual_leaf(E, first(p))
        if length(p) == 1 && iszero(step(p))
            return StepRange{E, S}(s_v, one(S), s_v)
        end
        if isempty(p) && iszero(step(p))
            return StepRange{E, S}(s_v, one(S), s_v - oneunit(s_v))
        end
        st_v = _convert_dual_leaf(S, step(p))
        e_v = _convert_dual_leaf(E, last(p))
        e_pad = (
                !isempty(p) && (
                    _strip_all_duals(s_v) isa AbstractFloat ||
                    _strip_all_duals(st_v) isa AbstractFloat ||
                    _strip_all_duals(e_v) isa AbstractFloat
                )
            ) ? e_v + oftype(e_v, st_v / 2) : e_v
        return StepRange{E, S}(s_v, st_v, e_pad)
    elseif template isa AbstractArray
        if _is_concrete_num_type(eltype(T))
            out = if p isa AbstractArray &&
                    any(ax -> first(ax) != 1, axes(template)) &&
                    !any(ax -> first(ax) != 1, axes(p)) &&
                    size(p) == size(template) &&
                    ArrayInterface.can_setindex(template)
                sim = similar(template, eltype(T))
                for (io, ip) in zip(eachindex(sim), eachindex(p))
                    isassigned(p, ip) || continue
                    sim[io] = _convert_leaf_target(eltype(T), p[ip])
                end
                sim
            elseif !(T <: Union{Array, StaticArray}) && p isa AbstractArray &&
                    !(p isa Union{SubArray, Base.ReshapedArray, PermutedDimsArray}) &&
                    typeof(p).name.wrapper === T.name.wrapper
                mapped = _safe_map_convert(eltype(T), p)
                if mapped isa T
                    mapped
                else
                    bc = broadcast(_ConvertEltype{eltype(T)}(), p)
                    bc isa T ? bc : convert(T, p)
                end
            elseif T <: Array && p isa AbstractArray && (
                    _is_sparse_csc(p) || _is_sparse_vec(p) || _is_banded_matrix(p) ||
                        _has_union_sparse_or_la_parent(p)
                )
                _safe_convert_array(_safe_materialize_array(p), eltype(T))
            elseif p isa AbstractArray &&
                    eltype(p) !== eltype(T) &&
                    (
                    eltype(p) <: Union{Dual, Complex{<:Dual}} ||
                        !isconcretetype(eltype(p)) ||
                        (eltype(T) <: Number && !_is_concrete_num_type(eltype(T)))
                )
                mapped = _safe_map_convert(eltype(T), p)
                mapped isa T ? mapped : convert(T, mapped)
            else
                convert(T, p)
            end
            ismutable(p) && ismutable(out) && (st.memo[(T, p)] = out)
            return out
        elseif p isa AbstractArray
            if any(ax -> first(ax) != 1, axes(template)) &&
                    !any(ax -> first(ax) != 1, axes(p)) &&
                    size(p) == size(template) &&
                    ArrayInterface.can_setindex(template)
                out = similar(template, eltype(T))
                ismutable(p) && (st.memo[(T, p)] = out)
                for (it, io, ip) in zip(eachindex(template), eachindex(out), eachindex(p))
                    isassigned(p, ip) || continue
                    has_pos = isassigned(template, it)
                    out[io] = _lift_array_elem(template, it, has_pos, p[ip], eltype(T), st)
                end
                return out
            end
            if template isa StaticArray && isconcretetype(T) && size(template) == size(p)
                vals = ntuple(length(template)) do i
                    tv = template[i]
                    pv = p[i]
                    (pv isa typeof(tv) || _lift_compatible(tv, pv)) ?
                        _lift_to_dual_p(tv, pv, st) :
                        _lift_array_elem(template, i, true, pv, eltype(T), st)
                end
                return T(vals)
            end
            if template isa Array
                src = (
                        _is_sparse_csc(p) || _is_sparse_vec(p) ||
                        _has_union_sparse_or_la_parent(p)
                    ) ? _safe_materialize_array(p) : p
                out = any(ax -> first(ax) != 1, axes(src)) ?
                    Array{eltype(T)}(undef, size(src)) :
                    similar(Array{eltype(T)}, axes(src))
                _register_cyclic_lift_placeholder!(T, p, out, st)
                same_size = size(template) == size(src)
                for (di, si) in zip(eachindex(out), eachindex(src))
                    isassigned(src, si) || continue
                    has_pos = same_size && isassigned(template, di)
                    out[di] = _lift_array_elem(template, di, has_pos, src[si], eltype(T), st)
                end
                return out
            end
            if !_is_builtin_array(p) && typeof(p).name.wrapper === T.name.wrapper && !(
                    _is_sparse_csc(p) || _is_sparse_vec(p) || _is_banded_matrix(p) ||
                        _is_banded_matrix(template) ||
                        p isa _LAStructuredParent || _has_union_sparse_or_la_parent(p)
                ) && all(i -> isassigned(p, i), eachindex(p))
                cand_map = try
                    map(
                        pv -> _lift_array_elem(
                            template, firstindex(template), false, pv, eltype(T), st
                        ),
                        p,
                    )
                catch err
                    err isa InterruptException && rethrow()
                    nothing
                end
                if cand_map !== nothing &&
                        typeof(cand_map).name.wrapper === T.name.wrapper &&
                        size(cand_map) == size(p)
                    res_m = if cand_map isa T
                        cand_map
                    else
                        try
                            c1 = convert(T, cand_map)
                            c1 isa T ? c1 : nothing
                        catch err
                            err isa InterruptException && rethrow()
                            nothing
                        end
                    end
                    if res_m === nothing && isconcretetype(T) && fieldcount(T) > 0 &&
                            fieldcount(typeof(cand_map)) == fieldcount(T)
                        res_m = try
                            T(
                                ntuple(
                                    i -> convert(fieldtype(T, i), getfield(cand_map, i)),
                                    fieldcount(T),
                                )...
                            )
                        catch err
                            err isa InterruptException && rethrow()
                            nothing
                        end
                    end
                    if res_m isa T
                        _register_cyclic_lift_placeholder!(T, p, res_m, st)
                        return res_m
                    end
                end
            end
            if ArrayInterface.can_setindex(p) && !(
                    _is_sparse_csc(p) || _is_sparse_vec(p) || _is_banded_matrix(p) ||
                        _is_banded_matrix(template) ||
                        p isa _LAStructuredParent || _has_union_sparse_or_la_parent(p)
                )
                out = similar(p, eltype(T))
                _register_cyclic_lift_placeholder!(T, p, out, st)
                same_size = size(template) == size(p)
                for i in eachindex(p)
                    isassigned(p, i) || continue
                    has_pos = same_size && isassigned(template, i)
                    out[i] = _lift_array_elem(template, i, has_pos, p[i], eltype(T), st)
                end
                return out
            end
            if ArrayInterface.can_setindex(p)
                src = (
                        _is_sparse_csc(p) || _is_sparse_vec(p) ||
                        _has_union_sparse_or_la_parent(p)
                    ) ? _safe_materialize_array(p) : p
                out = (
                        ArrayInterface.can_setindex(template) &&
                        !(_is_sparse_csc(template) || _is_sparse_vec(template))
                    ) ? similar(template, eltype(T), axes(src)) :
                    similar(Array{eltype(T)}, axes(src))
                _register_cyclic_lift_placeholder!(T, p, out, st)
                same_size = size(template) == size(src)
                for (ti, di, si) in zip(
                        same_size ? eachindex(template) : Iterators.repeated(firstindex(template)),
                        eachindex(out),
                        eachindex(src),
                    )
                    isassigned(src, si) || continue
                    has_pos = same_size && isassigned(template, ti)
                    out[di] = _lift_array_elem(template, ti, has_pos, src[si], eltype(T), st)
                end
                return out
            end
            if size(template) == size(p)
                return map(
                    (tv, pv) -> (pv isa typeof(tv) || _lift_compatible(tv, pv)) ?
                        _lift_to_dual_p(tv, pv, st) :
                        _lift_array_elem(template, firstindex(template), false, pv, eltype(T), st),
                    template, p,
                )
            end
            return map(
                v -> _lift_array_elem(template, firstindex(template), false, v, eltype(T), st),
                p,
            )
        end
        return convert(T, p)
    elseif template isa LinearAlgebra.UniformScaling && p isa LinearAlgebra.UniformScaling
        return LinearAlgebra.UniformScaling(_lift_to_dual_p(template.λ, p.λ, st))
    elseif SciMLStructures.isscimlstructure(template) && SciMLStructures.isscimlstructure(p)
        return _lift_sciml(template, p, st)
    end
    if p isa Dual || p isa Complex{<:Dual}
        return _convert_dual_leaf(T, p)
    end
    return convert(T, p)
end

function _lift_sciml(template::T, p, st::_LiftState) where {T}
    if ismutable(p)
        mkey = (T, p)
        if mkey in st.active
            shell = _alloc_cyclic_lift_sciml(template, p, st)
            st.memo[mkey] = shell
            return shell
        end
        push!(st.active, mkey)
        out = try
            _lift_portions(template, p, FD_PORTIONS, st)
        finally
            delete!(st.active, mkey)
        end
        return _finish_mutable_lift_sciml!(T, p, out, st)
    end
    return _lift_portions(template, p, FD_PORTIONS, st)
end

_lift_portions(template, p, ::Tuple{}, st::_LiftState) = p
function _lift_portions(template, p, portions::Tuple, st::_LiftState)
    return _lift_portions(
        template, _lift_portion(template, p, first(portions), st), Base.tail(portions), st
    )
end

function _lift_portion(template, p, portion::S, st::_LiftState) where {S}
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(template)}) || return p
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(p)}) || return p
    tbuf = SciMLStructures.canonicalize(portion, template)[1]
    pbuf, repack, _ = SciMLStructures.canonicalize(portion, p)
    (tbuf === nothing || pbuf === nothing) && return p
    (
        _is_self_aliasing_array_buf(template, tbuf) ||
            _is_self_aliasing_array_buf(p, pbuf) ||
            (tbuf === template && pbuf === p && !(ismutable(p) && (typeof(template), p) in st.active))
    ) && return p
    (pbuf === tbuf || (typeof(pbuf) === typeof(tbuf) && _is_fixed_lift_type(typeof(tbuf)))) && return p
    _has_duals(tbuf) || return p
    lifted = _lift_to_dual_p(tbuf, pbuf, st)
    if hasmethod(SciMLStructures.replace, Tuple{S, typeof(p), typeof(lifted)})
        return SciMLStructures.replace(portion, p, lifted)
    end
    (
        repack === nothing || ismutable(p) || (
            hasmethod(SciMLStructures.ismutablescimlstructure, Tuple{typeof(p)}) &&
                SciMLStructures.ismutablescimlstructure(p)
        )
    ) && return p
    return repack(lifted)
end

struct _ConvertEltype{T} end
@inline (::_ConvertEltype{T})(x) where {T} = _convert_dual_leaf(T, x)

function _safe_map_convert(::Type{E_t}, p::AbstractArray) where {E_t}
    if _is_sparse_csc(p)
        nz_new = _safe_map_convert(E_t, getfield(p, :nzval))
        return typeof(p).name.wrapper(
            size(p, 1), size(p, 2),
            copy(getfield(p, :colptr)), copy(getfield(p, :rowval)), nz_new,
        )
    elseif _is_sparse_vec(p)
        nz_new = _safe_map_convert(E_t, getfield(p, :nzval))
        return typeof(p).name.wrapper(length(p), copy(getfield(p, :nzind)), nz_new)
    end
    if !_is_builtin_array(p) && !isbitstype(eltype(p)) &&
            all(i -> isassigned(p, i), eachindex(p))
        cand_m = try
            map(_ConvertEltype{E_t}(), p)
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        if cand_m !== nothing && typeof(cand_m).name.wrapper === typeof(p).name.wrapper &&
                size(cand_m) == size(p)
            return cand_m
        end
    end
    if !isbitstype(eltype(p)) && ArrayInterface.can_setindex(p)
        mapped = similar(p, E_t)
        ok_z, zv = _inactive_zero(E_t)
        for i in eachindex(p)
            if isassigned(p, i)
                mapped[i] = _convert_dual_leaf(E_t, p[i])
            elseif ok_z
                mapped[i] = zv
            end
        end
        return mapped
    end
    return map(_ConvertEltype{E_t}(), p)
end

_convert_u0_eltype(::Type{D}, u0::Number) where {D} = _convert_dual_leaf(D, u0)
_convert_u0_eltype(::Type{D}, u0::AbstractArray{D}) where {D} = u0
_convert_u0_eltype(::Type{D}, u0::AbstractArray) where {D} = _safe_map_convert(D, u0)
_convert_u0_eltype(::Type, u0) = u0

function _lift_u0_to_dual(u0, d::Dual, copy_alias::Bool = false)
    E = eltype(u0)
    P_u0 = _safe_promote_type_or_unord(E, typeof(d))
    D_u0 = P_u0 === _UnorderableDual ? E : P_u0
    if u0 isa AbstractArray && E === D_u0
        return copy_alias && ArrayInterface.can_setindex(u0) ? copy(u0) : u0
    end
    return _convert_u0_eltype(D_u0, u0)
end

function _dual_zero_from_eltype(@nospecialize(Et))
    if Et isa Union
        da = _dual_zero_from_eltype(Et.a)
        da isa Dual && return da
        return _dual_zero_from_eltype(Et.b)
    elseif Et <: Dual || Et <: Complex{<:Dual}
        ok, zv = _materialize_zero(Et)
        if ok
            zv isa Dual && return zv
            zv isa Complex{<:Dual} && return real(zv)
        end
    end
    return false
end

function _coerce_prob_u0(target::T, u0) where {T}
    u0 isa T && return u0
    d_target = _dual_zero(target)
    if !(d_target isa Dual) && target isa AbstractArray
        d_target = _dual_zero_from_eltype(eltype(target))
    end
    if d_target isa Dual
        u0_clean = u0
        while true
            d_cur = _dual_zero(u0_clean)
            d_cur isa Dual || break
            _same_tag(d_target, d_cur) && break
            D_prom = _safe_promote_dual(typeof(d_cur), typeof(d_target))
            D_prom !== _UnorderableDual && D_prom isa DataType && D_prom.parameters[1] === typeof(d_target).parameters[1] && break
            u0_next = _strip_duals(u0_clean)
            u0_next === u0_clean && break
            u0_clean = u0_next
        end
        if u0_clean isa Number
            return _convert_dual_leaf(T, u0_clean)
        elseif u0_clean isa AbstractArray && T <: AbstractArray &&
                eltype(u0_clean) !== eltype(T) &&
                (
                (eltype(T) <: Number && !_is_concrete_num_type(eltype(T))) ||
                    (
                    isconcretetype(eltype(T)) &&
                        eltype(T) <: Union{Dual, Complex{<:Dual}} &&
                        (
                        eltype(u0_clean) <: Union{Dual, Complex{<:Dual}} ||
                            !isconcretetype(eltype(u0_clean))
                    )
                )
            )
            mapped = _safe_map_convert(eltype(T), u0_clean)
            return mapped isa T ? mapped : convert(T, mapped)
        end
        return convert(T, u0_clean)
    end
    u0_clean = u0
    while _has_duals(u0_clean)
        u0_next = _strip_duals(u0_clean)
        u0_next === u0_clean && break
        u0_clean = u0_next
    end
    if u0_clean isa Number && T isa DataType && T <: Number && !_is_concrete_num_type(T)
        return _convert_dual_leaf(T, u0_clean)
    elseif u0_clean isa AbstractArray && T <: AbstractArray &&
            eltype(T) <: Number && !_is_concrete_num_type(eltype(T)) &&
            eltype(u0_clean) !== eltype(T)
        mapped = _safe_map_convert(eltype(T), u0_clean)
        return mapped isa T ? mapped : convert(T, mapped)
    end
    return convert(T, u0_clean)
end
