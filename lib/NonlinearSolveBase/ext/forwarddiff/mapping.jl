mutable struct _MapState{R}
    memo::Base.IdDict{Any, Any}
    active::Base.IdSet{Any}
    imm_memo::Base.IdDict{Any, Tuple{Any, Bool}}
    imm_active::Base.IdSet{Any}
    imm_roots::Vector{Any}
    intern::Base.IdDict{Any, Int}
    slot::R
    changes::Int
    sciml_rejected::Base.IdSet{Any}
end
function _MapState()
    return _MapState(
        Base.IdDict{Any, Any}(), Base.IdSet{Any}(),
        Base.IdDict{Any, Tuple{Any, Bool}}(), Base.IdSet{Any}(), Any[],
        Base.IdDict{Any, Int}(), Ref{Any}(nothing), 0, Base.IdSet{Any}(),
    )
end

function _refs_obj(v, target, seen::Base.IdSet{Any})
    v === target && return true
    isbitstype(typeof(v)) && return false
    if ismutable(v)
        v in seen && return false
        push!(seen, v)
    end
    if v isa Array || (isdefined(Base, :GenericMemory) && v isa Base.GenericMemory)
        for i in eachindex(v)
            isassigned(v, i) || continue
            _refs_obj(v[i], target, seen) && return true
        end
        return false
    elseif v isa Tuple
        for el in v
            _refs_obj(el, target, seen) && return true
        end
        return false
    elseif v isa NamedTuple
        for el in values(v)
            _refs_obj(el, target, seen) && return true
        end
        return false
    end
    for i in 1:nfields(v)
        isdefined(v, i) || continue
        _refs_obj(getfield(v, i), target, seen) && return true
    end
    return false
end

function _purge_speculative_shell!(st::_MapState, x, shell)
    delete!(st.memo, x)
    push!(st.sciml_rejected, x)
    shell === x && return nothing
    dead_memo = Any[]
    for (k, v) in st.memo
        _refs_obj(v, shell, Base.IdSet{Any}()) && push!(dead_memo, k)
    end
    for k in dead_memo
        delete!(st.memo, k)
    end
    dead_imm = Any[]
    for (k, pair) in st.imm_memo
        _refs_obj(pair[1], shell, Base.IdSet{Any}()) && push!(dead_imm, k)
    end
    for k in dead_imm
        delete!(st.imm_memo, k)
    end
    return nothing
end

function _imm_memo_call(f::F, st::_MapState, @nospecialize(x)) where {F}
    key = _imm_key!(st.slot, x, st.intern)
    if key === nothing
        out, _ = f(x)
        return out
    end
    cached = get(st.imm_memo, key, nothing)
    if cached !== nothing
        st.slot[] = nothing
        cached_out, cached_changed = cached
        cached_changed && (st.changes += 1)
        return cached_out
    end
    # Copy the raw `Any` pointer into `imm_roots::Vector{Any}` before calling `f(x)`
    # so both `x` and all child pointers stored in `key` stay GC-rooted for the traversal.
    push!(st.imm_roots, st.slot[])
    st.slot[] = nothing
    out, changed = f(x)
    st.imm_memo[key] = (out, changed)
    return out
end

# Leaf maps. Converting to the promoted Dual type `D` first keeps differently tagged
# leaves apart.
struct StripDual{D} end
@inline (::StripDual{Dual{Td, Vd, N_d}})(x::Dual{Td}) where {Td, Vd, N_d} = ForwardDiff.value(x)
(::StripDual)(x) = x

struct RetagDual{T, D} end
@inline function (::RetagDual{T, Dual{Td, Vd, N_d}})(
        x::Dual{Td, V_x, N_d}
    ) where {T, Td, Vd, N_d, V_x}
    if (Vd <: Dual && V_x <: Dual && V_x !== Vd) || !_is_concrete_num_type(V_x)
        d = _convert_dual_leaf(Dual{Td, Vd, N_d}, x)
        return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
    end
    return Dual{T}(ForwardDiff.value(x), ForwardDiff.partials(x))
end
@inline function (::RetagDual{T, Dual{Td, Vd, N_d}})(
        x::Dual{Td, V_x, 0}
    ) where {T, Td, Vd, N_d, V_x}
    if (Vd <: Dual && V_x <: Dual && V_x !== Vd) || !_is_concrete_num_type(V_x)
        d = _convert_dual_leaf(Dual{Td, Vd, N_d}, x)
        return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
    end
    return Dual{T}(ForwardDiff.value(x), _zero_partials_val(ForwardDiff.value(x), Val(N_d)))
end
function (::RetagDual{T, D})(x::Dual) where {T, D}
    d = _convert_dual_leaf(D, x)
    return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
end
(::RetagDual)(x) = x

function _strip_leaf_type(
        ::StripDual{Dual{Td, Vd, N_d}}, ::Type{Dual{T_t, V_t, N_t}},
    ) where {Td, Vd, N_d, T_t, V_t, N_t}
    return T_t === Td ? V_t : Dual{T_t, V_t, N_t}
end
function _retag_leaf_type(g, ::Type{D}, ::Type{T}) where {D <: Dual, T <: Dual}
    matches = _safe_promote_dual(D, T) === D || (
        T isa DataType && D isa DataType &&
            T.parameters[1] === D.parameters[1] &&
            (T.parameters[3] == 0 || T.parameters[3] == D.parameters[3])
    )
    matches || return T
    return _is_concrete_dual_type(T) ? typeof(g(zero(T))) : Real
end
_strip_leaf_type(g::RetagDual{T_new, D}, ::Type{T}) where {T_new, D <: Dual, T <: Dual} =
    _retag_leaf_type(g, D, T)
_strip_leaf_type(g, ::Type{T}) where {T <: Dual} = typeof(g(zero(T)))

# Strip Duals from a container element/value type without synthesizing arbitrarily deep
# nested Dict/ImmutableDict types.
function _abstract_super_param_bound(
        @nospecialize(T), target_mod::Module, target_name::Symbol, idx::Int,
    )
    U = T
    while U isa UnionAll
        U = U.body
    end
    while U isa DataType && U !== Any
        if nameof(U) === target_name && parentmodule(U) === target_mod
            P = U.parameters[idx]
            return P isa TypeVar ? P.ub : P
        end
        U = supertype(U)
    end
    return Any
end

@inline _is_open_scalar_type(@nospecialize(T)) = T === Any || T === Number || T === Real

function _strip_type(g::G, @nospecialize(T)) where {G}
    T === Union{} && return Union{}
    T === Any && return Any
    if T isa Union
        return Union{_strip_type(g, T.a), _strip_type(g, T.b)}
    end
    if T <: Dual
        if _is_concrete_dual_type(T)
            return _strip_leaf_type(g, T)
        elseif g isa StripDual && T isa DataType &&
                T.parameters[1] === typeof(g).parameters[1].parameters[1]
            return T.parameters[2]
        end
        return Real
    end
    if T <: Complex
        isconcretetype(T) && return real(T) <: Dual ? Complex{_strip_type(g, real(T))} : T
        return Complex{Float64} <: T ? T : Complex
    end
    if T <: AbstractArray
        E = (T isa DataType && isconcretetype(T)) ? eltype(T) :
            _abstract_super_param_bound(T, Core, :AbstractArray, 1)
        (_dual_type(E) === Nothing || _is_open_scalar_type(E)) && return T
        if T isa DataType && T <: Array && isconcretetype(T)
            return Array{_strip_type(g, E), ndims(T)}
        end
        return AbstractArray
    end
    if T <: AbstractDict
        V = (T isa DataType && isconcretetype(T)) ? valtype(T) :
            _abstract_super_param_bound(T, Base, :AbstractDict, 2)
        (_dual_type(V) === Nothing || _is_open_scalar_type(V)) && return T
        if T isa DataType && T <: Dict && isconcretetype(T)
            return Dict{keytype(T), _strip_type(g, V)}
        elseif T isa DataType && T <: Base.ImmutableDict && isconcretetype(T)
            return Base.ImmutableDict{keytype(T), _strip_type(g, V)}
        elseif T isa DataType && T <: Base.IdDict && isconcretetype(T)
            return Base.IdDict{keytype(T), _strip_type(g, V)}
        end
        return AbstractDict
    end
    if T <: Tuple && T isa DataType && all(S -> S isa Type, T.parameters)
        return Tuple{map(S -> _strip_type(g, S), T.parameters)...}
    end
    if T <: NamedTuple
        if T isa DataType && isconcretetype(T)
            names, vals = T.parameters
            return NamedTuple{names, _strip_type(g, vals)}
        end
        U = T
        while U isa UnionAll
            U = U.body
        end
        if U isa DataType && U <: NamedTuple
            names, vals = U.parameters
            vals isa TypeVar && vals.ub === Tuple && return T
            return names isa Tuple ? NamedTuple{names} : NamedTuple
        end
    end
    if _dual_type(T) !== Nothing
        U = T
        while U isa UnionAll
            U = U.body
        end
        return U isa DataType ? U.name.wrapper : Any
    end
    return T
end

function _same_elements(a::Tuple, b::Tuple)
    length(a) == length(b) || return false
    for i in 1:length(a)
        a[i] === b[i] || return false
    end
    return true
end
function _same_elements(a::NamedTuple{K}, b::NamedTuple{K}) where {K}
    return _same_elements(Tuple(a), Tuple(b))
end
_same_elements(::NamedTuple, ::NamedTuple) = false

function _same_elements(a, b)
    for i in eachindex(a, b)
        isassigned(a, i) == isassigned(b, i) || return false
        isassigned(a, i) && (a[i] === b[i] || return false)
    end
    return true
end

function _fill_array!(out, tmp, x)
    for i in eachindex(x)
        isassigned(x, i) || continue
        out[i] = tmp[i]
    end
    return out
end

function _fill_dict!(out, entries)
    for (k, v) in entries
        out[k] = v
    end
    return out
end

function _alloc_cyclic_container(g::G, x::AbstractDict) where {G}
    return empty(x, keytype(x), _strip_type(g, valtype(x)))
end
function _alloc_cyclic_container(g::G, x::AbstractArray) where {G}
    return similar(x, _strip_type(g, eltype(x)))
end

function _is_closed_tuple_type(@nospecialize(P))
    P isa Type || return false
    isconcretetype(P) && return true
    P isa Union && return _is_closed_tuple_type(P.a) && _is_closed_tuple_type(P.b)
    if P isa DataType && P <: Tuple
        return all(_is_closed_tuple_type, P.parameters)
    elseif P isa DataType && P <: NamedTuple && P.parameters[2] isa DataType &&
            P.parameters[2] <: Tuple
        return all(_is_closed_tuple_type, P.parameters[2].parameters)
    end
    return false
end

function _needs_concrete_narrow(::Type{V_in}, ::Type{V_strip}) where {V_in, V_strip}
    _is_open_scalar_type(V_in) && return false
    V_strip === V_in && return false
    isconcretetype(V_strip) && return false
    V_strip === Union{} && return true
    if V_strip isa Union
        return _needs_concrete_narrow(V_in, V_strip.a) || _needs_concrete_narrow(V_in, V_strip.b)
    end
    if V_strip isa DataType && (V_strip <: Tuple || V_strip <: NamedTuple) &&
            _is_closed_tuple_type(V_strip)
        return false
    end
    V_strip <: V_in && return false
    return true
end

function _narrow_array(x, tmp, ::Type{V_strip}, ::Type{V_in} = V_strip) where {V_strip, V_in}
    R = V_strip
    ok = !_needs_concrete_narrow(V_in, V_strip)
    if ok
        for i in eachindex(x)
            isassigned(x, i) || continue
            if !(tmp[i] isa R)
                ok = false
                break
            end
        end
    end
    if !ok
        R = Union{}
        n = 0
        for i in eachindex(x)
            isassigned(x, i) || continue
            T = typeof(tmp[i])
            if !(T <: R)
                R = n < 4 ? Union{R, T} : typejoin(R, T)
                n += 1
            end
        end
        R === Union{} && (R = V_strip === Union{} ? Any : V_strip)
    end
    R === eltype(tmp) && return tmp
    return _fill_array!(similar(x, R), tmp, x)
end

function _narrow_conflict_array(tmp, ::Type{T0}) where {T0}
    has_assigned = any(i -> isassigned(tmp, i), eachindex(tmp))
    return _narrow_array(tmp, tmp, has_assigned ? Union{} : T0)
end


function _build_immutable_dict(::Type{K}, ::Type{V}, entries) where {K, V}
    out = Base.ImmutableDict{K, V}()
    for (k, v) in Iterators.reverse(entries)
        out = Base.ImmutableDict{K, V}(out, k, v)
    end
    return out
end

struct _MapComplex{G}
    g::G
end
@inline (m::_MapComplex)(x::Complex{<:Dual}) = Complex(m.g(real(x)), m.g(imag(x)))
@inline (m::_MapComplex)(x::Dual) = m.g(x)
@inline (m::_MapComplex)(x::Number) = x

function _map_duals(g::G, x::Dual, state = nothing) where {G}
    state !== nothing && (state.changes += 1)
    return g(x)
end
function _map_duals(g::G, x::Complex{<:Dual}, state = nothing) where {G}
    state !== nothing && (state.changes += 1)
    return Complex(g(real(x)), g(imag(x)))
end
_map_duals(::G, x::Number, state = nothing) where {G} = x
function _map_nonbits_dual_array(g::G, x::AbstractArray{D}) where {G, D <: Dual}
    x isa StaticArray && !ismutable(x) && return map(g, x)
    if _is_concrete_dual_type(D)
        R = typeof(g(zero(D)))
        out = ArrayInterface.can_setindex(x) ? similar(x, R) : similar(Array{R}, axes(x))
        for i in eachindex(x)
            isassigned(x, i) || continue
            out[i] = g(x[i])
        end
        return out
    end
    tmp = similar(Array{Any}, axes(x))
    R_acc = Union{}
    for i in eachindex(x)
        isassigned(x, i) || continue
        v = g(x[i])
        tmp[i] = v
        R_acc = typejoin(R_acc, typeof(v))
    end
    R = R_acc === Union{} ? Real : R_acc
    out = ArrayInterface.can_setindex(x) ? similar(x, R) : similar(Array{R}, axes(x))
    for i in eachindex(x)
        isassigned(x, i) || continue
        out[i] = tmp[i]
    end
    return out
end

function _map_duals(g::G, x::Array{D, N}, state = nothing) where {G, D <: Dual, N}
    if isbitstype(D)
        state === nothing && return map(g, x)
        state.changes += 1
        R = typeof(g(zero(D)))
        return get!(state.memo, x) do
            map(g, x)
        end::Array{R, N}
    end
    state === nothing && return _map_nonbits_dual_array(g, x)
    state.changes += 1
    _is_concrete_dual_type(D) || return get!(() -> _map_nonbits_dual_array(g, x), state.memo, x)
    R = typeof(g(zero(D)))
    return get!(state.memo, x) do
        _map_nonbits_dual_array(g, x)
    end::Array{R, N}
end
function _map_diagonal(g::G, x::LinearAlgebra.Diagonal, state) where {G}
    d_new = _map_duals(g, parent(x), state)
    return d_new === parent(x) ? x : LinearAlgebra.Diagonal(d_new)
end

@inline function _wrap_tri_sym_hess(x::_TriSymHessWrapper, d_new)
    if x isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}
        return typeof(x).name.wrapper(d_new, Symbol(x.uplo))
    end
    return typeof(x).name.wrapper(d_new)
end

function _map_tri_sym_hess_wrapper(g::G, x::_TriSymHessWrapper, state) where {G}
    p = parent(x)
    D = _leaf_target_dual(g)
    if D !== nothing
        d_p = _dual_zero(p)
        d_x = _dual_zero(x)
        conflict = d_p isa _UnorderableDual ||
            (d_p isa Dual && _safe_promote_dual(D, typeof(d_p)) !== D) ||
            (d_p isa Dual && !(d_x isa Dual))
        if conflict
            st = state === nothing ? _MapState() : state
            imm_key = _imm_key!(st.slot, x, st.intern)
            m, n = size(p)
            E = eltype(p)
            if imm_key !== nothing
                cached = get(st.imm_memo, imm_key, nothing)
                if cached !== nothing
                    st.slot[] = nothing
                    cached_out, cached_changed = cached
                    cached_changed && (st.changes += 1)
                    return cached_out
                end
                if imm_key in st.imm_active
                    st.slot[] = nothing
                    if _is_sparse_csc(p)
                        cyc_cp = fill(one(eltype(getfield(p, :colptr))), n + 1)
                        cyc_rv = eltype(getfield(p, :rowval))[]
                        cyc_nz = Vector{_is_open_scalar_type(E) ? E : Any}()
                        cyc_parent = typeof(p).name.wrapper(m, n, cyc_cp, cyc_rv, cyc_nz)
                    else
                        cyc_parent = similar(Array{_is_open_scalar_type(E) ? E : Any}, m, n)
                    end
                    cyc_out = _wrap_tri_sym_hess(x, cyc_parent)
                    st.changes += 1
                    st.imm_memo[imm_key] = (cyc_out, true)
                    return cyc_out
                end
                push!(st.imm_roots, st.slot[])
                st.slot[] = nothing
                push!(st.imm_active, imm_key)
            end
            T0 = _scalar_proto_type(D)
            if _is_sparse_csc(p)
                rv = getfield(p, :rowval)
                cp = getfield(p, :colptr)
                nz = getfield(p, :nzval)
                new_cp = Vector{eltype(cp)}(undef, n + 1)
                new_rv = eltype(rv)[]
                new_nz = Vector{_is_open_scalar_type(E) ? E : Any}()
                changed = false
                try
                    for col in 1:n
                        new_cp[col] = length(new_rv) + 1
                        for ptr in cp[col]:(cp[col + 1] - 1)
                            row = rv[ptr]
                            if _is_active_entry(x, row, col)
                                isassigned(nz, ptr) || continue
                                v = nz[ptr]
                                nv = _map_duals(g, v, st)
                                push!(new_rv, row)
                                push!(new_nz, nv)
                                changed |= nv !== v
                            else
                                changed = true
                            end
                        end
                    end
                    new_cp[n + 1] = length(new_rv) + 1
                finally
                    imm_key !== nothing && delete!(st.imm_active, imm_key)
                end
                if imm_key !== nothing
                    cached_after = get(st.imm_memo, imm_key, nothing)
                    if cached_after !== nothing
                        out_c = cached_after[1]
                        out_c === x && return x
                        pc = parent(out_c)
                        copyto!(getfield(pc, :colptr), new_cp)
                        resize!(getfield(pc, :rowval), length(new_rv))
                        copyto!(getfield(pc, :rowval), new_rv)
                        resize!(getfield(pc, :nzval), length(new_nz))
                        copyto!(getfield(pc, :nzval), new_nz)
                        return out_c
                    end
                end
                if !changed && !(!_is_open_scalar_type(E) && _strip_type(g, E) !== E)
                    imm_key !== nothing && (st.imm_memo[imm_key] = (x, false))
                    return x
                end
                out_nz = _is_open_scalar_type(E) ? new_nz :
                    _narrow_conflict_array(new_nz, T0)
                out_sp = typeof(p).name.wrapper(m, n, new_cp, new_rv, out_nz)
                out = _wrap_tri_sym_hess(x, out_sp)
                st.changes += 1
                imm_key !== nothing && (st.imm_memo[imm_key] = (out, true))
                return out
            end
            tmp = similar(Array{_is_open_scalar_type(E) ? E : Any}, m, n)
            changed = false
            nested_la_p = _has_union_sparse_or_la_parent(p)
            try
                for j in 1:n, i in 1:m
                    if nested_la_p
                        st_e, val_e = _safe_stored_entry(p, i, j)
                        st_e == Int8(-1) && continue
                        v = st_e == Int8(2) ? val_e : (st_e == Int8(1) ? one(T0) : zero(T0))
                    else
                        isassigned(p, i, j) || continue
                        v = p[i, j]
                    end
                    if _is_active_entry(x, i, j)
                        nv = _map_duals(g, v, st)
                        tmp[i, j] = nv
                        changed |= nv !== v
                    elseif v isa Dual || v isa Complex{<:Dual}
                        nv = zero(typeof(_strip_all_duals(v)))
                        tmp[i, j] = nv
                        changed |= nv !== v
                    elseif _has_duals(v)
                        if v isa Number
                            tmp[i, j] = zero(typeof(_strip_all_duals(v)))
                        end
                        changed = true
                    else
                        tmp[i, j] = v
                    end
                end
            catch err
                err isa InterruptException && rethrow()
                imm_key !== nothing && (st.imm_memo[imm_key] = (x, false))
                return x
            finally
                imm_key !== nothing && delete!(st.imm_active, imm_key)
            end
            if imm_key !== nothing
                cached_after = get(st.imm_memo, imm_key, nothing)
                if cached_after !== nothing
                    out_c = cached_after[1]
                    out_c === x && return x
                    _fill_array!(parent(out_c), tmp, tmp)
                    return out_c
                end
            end
            if !changed && !(!_is_open_scalar_type(E) && _strip_type(g, E) !== E)
                imm_key !== nothing && (st.imm_memo[imm_key] = (x, false))
                return x
            end
            out_arr = _is_open_scalar_type(E) ? tmp : _narrow_conflict_array(tmp, T0)
            out = _wrap_tri_sym_hess(x, out_arr)
            st.changes += 1
            imm_key !== nothing && (st.imm_memo[imm_key] = (out, true))
            return out
        end
    end
    d_new = _map_duals(g, p, state)
    return d_new === p ? x : _wrap_tri_sym_hess(x, d_new)
end

function _map_triangular(
        g::G,
        x::Union{
            LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
            LinearAlgebra.UnitUpperTriangular, LinearAlgebra.UnitLowerTriangular,
        },
        state,
    ) where {G}
    return _map_tri_sym_hess_wrapper(g, x, state)
end

function _map_sparse_csc(g::G, x, state) where {G}
    nz_new = _map_duals(g, getfield(x, :nzval), state)
    nz_new === getfield(x, :nzval) && return x
    return typeof(x).name.wrapper(
        size(x, 1), size(x, 2), copy(getfield(x, :colptr)), copy(getfield(x, :rowval)), nz_new
    )
end

function _map_banded_matrix(g::G, x, state) where {G}
    E = eltype(x)
    data = getfield(x, :data)
    l = getfield(x, :l)
    u = getfield(x, :u)
    m, n = size(x)
    st = state === nothing ? _MapState() : state
    if haskey(st.memo, x)
        cached = st.memo[x]
        cached !== x && (st.changes += 1)
        return cached
    end
    is_custom_data = !(
        _is_builtin_array(data) || _is_dense_offset_array(data) ||
            (data isa SubArray && _is_dense_subarray_parent(parent(data)))
    )
    if is_custom_data
        x in st.active && return x
        push!(st.active, x)
        data_new = try
            _map_duals(g, data, st)
        finally
            delete!(st.active, x)
        end
        if data_new === data || size(data_new) != size(data) ||
                typeof(data_new).name.wrapper !== typeof(data).name.wrapper
            st.memo[x] = x
            return x
        end
        out_c = parentmodule(typeof(x))._BandedMatrix(data_new, m, l, u)
        st.changes += 1
        st.memo[x] = out_c
        return out_c
    end
    if x in st.active
        if !_has_duals(x)
            st.memo[x] = x
            return x
        end
        out_cyc = similar(x, _is_open_scalar_type(E) ? E : Any)
        st.changes += 1
        st.memo[x] = out_cyc
        return out_cyc
    end
    push!(st.active, x)
    E_tmp = _is_open_scalar_type(E) ? E : Any
    tmp_data = similar(data, E_tmp)
    changed = false
    try
        for j in 1:n
            for i in max(1, j - u):min(m, j + l)
                dr = u + i - j + 1
                isassigned(data, dr, j) || continue
                v = data[dr, j]
                nv = _map_duals(g, v, st)
                tmp_data[dr, j] = nv
                changed |= nv !== v
            end
        end
    finally
        delete!(st.active, x)
    end
    if haskey(st.memo, x)
        out_c = st.memo[x]
        out_c === x && return x
        out_cdata = getfield(out_c, :data)
        for j in 1:n
            for i in max(1, j - u):min(m, j + l)
                dr = u + i - j + 1
                isassigned(tmp_data, dr, j) || continue
                out_cdata[dr, j] = tmp_data[dr, j]
            end
        end
        return out_c
    end
    E_strip = _is_open_scalar_type(E) ? E : _strip_type(g, E)
    if !changed && E_strip === E
        st.memo[x] = x
        return x
    end
    E_out = if _is_open_scalar_type(E)
        E
    else
        R = Union{}
        nu = 0
        for j in 1:n
            for i in max(1, j - u):min(m, j + l)
                dr = u + i - j + 1
                isassigned(tmp_data, dr, j) || continue
                Ti = typeof(tmp_data[dr, j])
                if !(Ti <: R)
                    R = nu < 4 ? Union{R, Ti} : typejoin(R, Ti)
                    nu += 1
                end
            end
        end
        R === Union{} ? E_strip : R
    end
    out = similar(x, E_out)
    out_data = getfield(out, :data)
    if _is_concrete_num_type(E_out)
        fill!(out_data, zero(E_out))
    end
    for j in 1:n
        for i in max(1, j - u):min(m, j + l)
            dr = u + i - j + 1
            isassigned(tmp_data, dr, j) || continue
            out_data[dr, j] = tmp_data[dr, j]
        end
    end
    st.changes += 1
    st.memo[x] = out
    return out
end

function _map_sym_herm(
        g::G, x::Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}, state,
    ) where {G}
    return _map_tri_sym_hess_wrapper(g, x, state)
end

function _map_adj_trans(
        g::G, x::Union{LinearAlgebra.Adjoint, LinearAlgebra.Transpose}, state,
    ) where {G}
    d_new = _map_duals(g, parent(x), state)
    d_new === parent(x) && return x
    return x isa LinearAlgebra.Adjoint ? LinearAlgebra.Adjoint(d_new) :
        LinearAlgebra.Transpose(d_new)
end

function _map_upper_hessenberg(g::G, x::LinearAlgebra.UpperHessenberg, state) where {G}
    return _map_tri_sym_hess_wrapper(g, x, state)
end

function _map_bidiagonal(g::G, x::LinearAlgebra.Bidiagonal, state) where {G}
    dv_new = _map_duals(g, x.dv, state)
    ev_new = _map_duals(g, x.ev, state)
    dv_new === x.dv && ev_new === x.ev && return x
    return LinearAlgebra.Bidiagonal(dv_new, ev_new, Symbol(x.uplo))
end

function _map_tridiagonal(g::G, x::LinearAlgebra.Tridiagonal, state) where {G}
    dl_new = _map_duals(g, x.dl, state)
    d_new = _map_duals(g, x.d, state)
    du_new = _map_duals(g, x.du, state)
    dl_new === x.dl && d_new === x.d && du_new === x.du && return x
    return LinearAlgebra.Tridiagonal(dl_new, d_new, du_new)
end

function _map_symtridiagonal(g::G, x::LinearAlgebra.SymTridiagonal, state) where {G}
    dv_new = _map_duals(g, x.dv, state)
    ev_new = _map_duals(g, x.ev, state)
    dv_new === x.dv && ev_new === x.ev && return x
    return LinearAlgebra.SymTridiagonal(dv_new, ev_new)
end

function _map_sparse_vec(g::G, x, state) where {G}
    nz_new = _map_duals(g, getfield(x, :nzval), state)
    nz_new === getfield(x, :nzval) && return x
    return typeof(x).name.wrapper(length(x), copy(getfield(x, :nzind)), nz_new)
end

function _map_reshaped(g::G, x::Base.ReshapedArray, state) where {G}
    p = parent(x)
    p_new = _map_duals(g, p, state)
    return p_new === p ? x : reshape(p_new, size(x))
end

function _map_permuted_dims(g::G, x::PermutedDimsArray, state) where {G}
    p = parent(x)
    p_new = _map_duals(g, p, state)
    return p_new === p ? x : PermutedDimsArray(p_new, _permuted_dims_perm(x))
end

_leaf_target_dual(::StripDual{D}) where {D} = D
_leaf_target_dual(::RetagDual{T, D}) where {T, D} = D
_leaf_target_dual(::Any) = nothing

function _collapse_ci0_output(template::SubArray, mat_p, parent_dims)
    if isempty(parent_dims) && length(mat_p) != 1
        isempty(mat_p) && return Array{eltype(mat_p), 0}(undef)
        has_first = false
        has_undef = false
        local first_v
        for i in eachindex(mat_p)
            if !isassigned(mat_p, i)
                has_undef = true
                has_first && throw(
                    ArgumentError(
                        "cannot lift mixed assigned and unassigned values into a 0-dimensional SubArray parent"
                    )
                )
                continue
            end
            has_undef && throw(
                ArgumentError(
                    "cannot lift mixed assigned and unassigned values into a 0-dimensional SubArray parent"
                )
            )
            vi = mat_p[i]
            if !has_first
                first_v = vi
                has_first = true
            elseif !isequal(vi, first_v)
                throw(
                    ArgumentError(
                        "cannot lift distinct values into a 0-dimensional SubArray parent"
                    )
                )
            end
        end
        return has_first ? fill(first_v) : Array{eltype(mat_p), 0}(undef)
    elseif !isempty(parent_dims) && prod(parent_dims) != length(mat_p) &&
            any(
            idx -> idx isa AbstractArray{<:CartesianIndex} && length(eltype(idx)) == 0,
            template.indices,
        )
        collapse_dim = falses(ndims(mat_p))
        k = 1
        for idx in template.indices
            idx isa Integer && continue
            d_end = k + ndims(idx) - 1
            if idx isa AbstractArray{<:CartesianIndex} && length(eltype(idx)) == 0
                for d in k:min(d_end, ndims(mat_p))
                    collapse_dim[d] = true
                end
            end
            k = d_end + 1
        end
        if any(d -> collapse_dim[d] && isempty(axes(mat_p, d)), 1:ndims(mat_p))
            return Array{eltype(mat_p)}(undef, parent_dims...)
        end
        kept_dims = Int[]
        out_dims = Int[]
        for d in 1:ndims(mat_p)
            if !collapse_dim[d]
                push!(kept_dims, d)
                push!(out_dims, length(axes(mat_p, d)))
            end
        end
        sliced = Array{eltype(mat_p)}(undef, out_dims...)
        ax_firsts = ntuple(d -> first(axes(mat_p, d)), ndims(mat_p))
        for I in CartesianIndices(axes(mat_p))
            ref_I = ntuple(d -> collapse_dim[d] ? ax_firsts[d] : I[d], ndims(mat_p))
            a_i = isassigned(mat_p, I)
            a_r = isassigned(mat_p, ref_I...)
            if a_i != a_r || (a_i && !isequal(mat_p[I], mat_p[ref_I...]))
                throw(
                    ArgumentError(
                        "cannot lift distinct values into a repeated CartesianIndex{0} SubArray parent"
                    )
                )
            end
            if a_i && all(d -> !collapse_dim[d] || I[d] == ax_firsts[d], 1:ndims(mat_p))
                out_I = ntuple(j -> I[kept_dims[j]] - ax_firsts[kept_dims[j]] + 1, length(kept_dims))
                sliced[out_I...] = mat_p[I]
            end
        end
        return sliced
    end
    return mat_p
end

function _subarray_shape(template::SubArray, p_size::Tuple)
    t_inds = template.indices
    parent_dims = Int[]
    new_inds = Vector{Any}(undef, length(t_inds))
    k = 1
    for i in eachindex(t_inds)
        idx = t_inds[i]
        if idx isa Int
            push!(parent_dims, 1)
            new_inds[i] = 1
        elseif idx isa AbstractArray{<:CartesianIndex}
            idx_ndims = ndims(idx)
            sub_dims = ntuple(d -> p_size[k + d - 1], idx_ndims)
            k += idx_ndims
            n_el = prod(sub_dims)
            N = length(eltype(idx))
            if N >= 1
                push!(parent_dims, n_el)
                for _ in 2:N
                    push!(parent_dims, 1)
                end
            end
            raw_ci = N == 0 ? fill(CartesianIndex(), n_el) :
                [CartesianIndex(j, ntuple(_ -> 1, Val(N - 1))...) for j in 1:n_el]
            shaped_ci = idx_ndims == 1 ? raw_ci : reshape(raw_ci, sub_dims)
            new_inds[i] = (
                    (idx isa Array) || (idx isa StaticArray && size(idx) == sub_dims)
                ) ? convert(typeof(idx), shaped_ci) : shaped_ci
        else
            idx_ndims = ndims(idx)
            sub_dims = ntuple(d -> p_size[k + d - 1], idx_ndims)
            k += idx_ndims
            sz = prod(sub_dims)
            push!(parent_dims, sz)
            new_inds[i] = if nameof(typeof(idx)) === :Slice
                (:)
            elseif idx isa Base.OneTo
                convert(typeof(idx), Base.OneTo(sz))
            elseif idx isa UnitRange
                convert(typeof(idx), 1:sz)
            elseif idx isa StepRange
                convert(typeof(idx), 1:1:sz)
            elseif idx isa AbstractUnitRange && idx == axes(parent(template), i)
                (:)
            elseif idx isa AbstractVector
                cand = collect(1:sz)
                (idx isa Array || (idx isa StaticArray && length(idx) == sz)) ?
                    convert(typeof(idx), cand) : cand
            elseif idx isa AbstractArray
                cand = reshape(collect(1:sz), sub_dims)
                (idx isa Array || (idx isa StaticArray && size(idx) == sub_dims)) ?
                    convert(typeof(idx), cand) : cand
            else
                1:sz
            end
        end
    end
    return parent_dims, new_inds
end

@inline function _sparse_csc_lookup(sp, ri::Int, ci::Int)
    cp = getfield(sp, :colptr)
    rv = getfield(sp, :rowval)
    nz = getfield(sp, :nzval)
    lo = cp[ci]
    hi = cp[ci + 1] - 1
    lo <= hi || return (false, nothing)
    pos = searchsortedfirst(view(rv, lo:hi), ri)
    ptr = lo + pos - 1
    return (ptr <= hi && rv[ptr] == ri && isassigned(nz, ptr)) ? (true, nz[ptr]) : (false, nothing)
end

@inline function _sparse_vec_lookup(sv, ri::Int)
    ni = getfield(sv, :nzind)
    nz = getfield(sv, :nzval)
    pos = searchsortedfirst(ni, ri)
    return (pos <= length(ni) && ni[pos] == ri && isassigned(nz, pos)) ? (true, nz[pos]) : (false, nothing)
end

function _map_subarray(g::G, x::SubArray, state) where {G}
    if _static_dual_type(x) === Any && !_has_duals(x) && (
            _is_open_scalar_type(eltype(x)) || _strip_type(g, eltype(x)) === eltype(x)
        )
        return x
    end
    p = parent(x)
    D = _leaf_target_dual(g)
    if D !== nothing
        d_p = _dual_zero(p)
        if d_p isa _UnorderableDual || (d_p isa Dual && _safe_promote_dual(D, typeof(d_p)) !== D)
            st = state === nothing ? _MapState() : state
            imm_key = _imm_key!(st.slot, x, st.intern)
            if imm_key !== nothing
                cached = get(st.imm_memo, imm_key, nothing)
                if cached !== nothing
                    st.slot[] = nothing
                    cached_out, cached_changed = cached
                    cached_changed && (st.changes += 1)
                    return cached_out
                end
                if imm_key in st.imm_active
                    st.slot[] = nothing
                    if !_has_duals(x)
                        st.imm_memo[imm_key] = (x, false)
                        return x
                    end
                    out_cyc = if _has_non_oneto_axes(x)
                        similar(x, _is_open_scalar_type(eltype(x)) ? eltype(x) : Any)
                    else
                        parent_dims, new_inds = _subarray_shape(x, size(x))
                        cyc_parent = similar(Array{_is_open_scalar_type(eltype(x)) ? eltype(x) : Any}, parent_dims...)
                        view(cyc_parent, new_inds...)
                    end
                    st.changes += 1
                    st.imm_memo[imm_key] = (out_cyc, true)
                    return out_cyc
                end
                push!(st.imm_roots, st.slot[])
                st.slot[] = nothing
                push!(st.imm_active, imm_key)
            end
            tmp = similar(Array{_is_open_scalar_type(eltype(x)) ? eltype(x) : Any}, size(x))
            changed = false
            T0 = _scalar_proto_type(D)
            safe_union_p = _has_union_sparse_or_la_parent(p)
            try
                if safe_union_p
                    inds_x = x.indices
                    for (ti, I) in zip(eachindex(tmp), CartesianIndices(axes(x)))
                        coords = _subarray_parent_coords(inds_x, Tuple(I))
                        st_e, val_e = _safe_stored_coords(p, coords)
                        st_e == Int8(-1) && continue
                        v = st_e == Int8(2) ? val_e : (st_e == Int8(1) ? one(T0) : zero(T0))
                        nv = _map_duals(g, v, st)
                        tmp[ti] = nv
                        changed |= nv !== v
                    end
                else
                    for (ti, i) in zip(eachindex(tmp), eachindex(x))
                        isassigned(x, i) || continue
                        v = x[i]
                        nv = _map_duals(g, v, st)
                        tmp[ti] = nv
                        changed |= nv !== v
                    end
                end
            catch err
                err isa InterruptException && rethrow()
                imm_key !== nothing && (st.imm_memo[imm_key] = (x, false))
                return x
            finally
                imm_key !== nothing && delete!(st.imm_active, imm_key)
            end
            if imm_key !== nothing
                cached_after = get(st.imm_memo, imm_key, nothing)
                if cached_after !== nothing
                    out_c = cached_after[1]
                    out_c === x && return x
                    for (oi, ti, i) in zip(eachindex(out_c), eachindex(tmp), eachindex(x))
                        (safe_union_p || isassigned(x, i)) || continue
                        isassigned(tmp, ti) || continue
                        out_c[oi] = tmp[ti]
                    end
                    return out_c
                end
            end
            if !changed && !(
                    !_is_open_scalar_type(eltype(x)) && _strip_type(g, eltype(x)) !== eltype(x)
                )
                imm_key !== nothing && (st.imm_memo[imm_key] = (x, false))
                return x
            end
            out_arr = _is_open_scalar_type(eltype(x)) ? tmp : _narrow_conflict_array(tmp, T0)
            if _has_non_oneto_axes(x)
                out_s = similar(x, eltype(out_arr))
                for (oi, ti) in zip(eachindex(out_s), eachindex(out_arr))
                    isassigned(out_arr, ti) || continue
                    out_s[oi] = out_arr[ti]
                end
                st.changes += 1
                imm_key !== nothing && (st.imm_memo[imm_key] = (out_s, true))
                return out_s
            end
            parent_dims, new_inds = _subarray_shape(x, size(out_arr))
            out_arr = _collapse_ci0_output(x, out_arr, parent_dims)
            out_parent = Tuple(parent_dims) == size(out_arr) ? out_arr :
                reshape(out_arr, parent_dims...)
            out = view(out_parent, new_inds...)
            st.changes += 1
            imm_key !== nothing && (st.imm_memo[imm_key] = (out, true))
            return out
        end
    end
    p_new = _map_duals(g, p, state)
    return p_new === p ? x : view(p_new, x.indices...)
end

@inline function _is_twice_precision_type(::Type{T}) where {T}
    return hasfield(T, :hi) && hasfield(T, :lo) && nameof(T) === :TwicePrecision
end

function _map_twice_precision(g::G, r, state) where {G}
    hi = getfield(r, :hi)
    lo = getfield(r, :lo)
    hi_new = _map_duals(g, hi, state)
    lo_new = _map_duals(g, lo, state)
    return (hi_new === hi && lo_new === lo) ? r : typeof(r).name.wrapper(hi_new, lo_new)
end

function _map_range(g::G, x::LinRange, state) where {G}
    s_new = _map_duals(g, x.start, state)
    e_new = _map_duals(g, x.stop, state)
    return (s_new === x.start && e_new === x.stop) ? x : LinRange(s_new, e_new, x.len)
end

function _map_range(g::G, x::UnitRange, state) where {G}
    s_new = _map_duals(g, x.start, state)
    e_new = _map_duals(g, x.stop, state)
    (s_new === x.start && e_new === x.stop) && return x
    e_pad = (
            !isempty(x) && (
                _strip_all_duals(s_new) isa AbstractFloat ||
                _strip_all_duals(e_new) isa AbstractFloat
            )
        ) ? e_new + oftype(e_new, 0.5) : e_new
    return UnitRange(s_new, e_pad)
end

function _map_range(g::G, x::StepRangeLen, state) where {G}
    r_new = _is_twice_precision_type(typeof(x.ref)) ?
        _map_twice_precision(g, x.ref, state) : _map_duals(g, x.ref, state)
    st_new = _is_twice_precision_type(typeof(x.step)) ?
        _map_twice_precision(g, x.step, state) : _map_duals(g, x.step, state)
    return (r_new === x.ref && st_new === x.step) ? x :
        StepRangeLen(r_new, st_new, x.len, x.offset)
end

function _map_range(g::G, x::StepRange, state) where {G}
    s_new = _map_duals(g, x.start, state)
    st_new = _map_duals(g, x.step, state)
    e_new = _map_duals(g, x.stop, state)
    (s_new === x.start && st_new === x.step && e_new === x.stop) && return x
    if s_new isa AbstractFloat || st_new isa AbstractFloat || e_new isa AbstractFloat
        return StepRangeLen(s_new, st_new, length(x))
    end
    e_pad = (
            !isempty(x) && (
                _strip_all_duals(s_new) isa AbstractFloat ||
                _strip_all_duals(st_new) isa AbstractFloat ||
                _strip_all_duals(e_new) isa AbstractFloat
            )
        ) ? e_new + oftype(e_new, st_new / 2) : e_new
    return StepRange{typeof(s_new), typeof(st_new)}(s_new, st_new, e_pad)
end

function _map_structured_array(g::G, x, state) where {G}
    x isa LinearAlgebra.Diagonal && return _map_diagonal(g, x, state)
    if x isa Union{
            LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
            LinearAlgebra.UnitUpperTriangular, LinearAlgebra.UnitLowerTriangular,
        }
        return _map_triangular(g, x, state)
    end
    if x isa Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}
        return _map_sym_herm(g, x, state)
    end
    if x isa Union{LinearAlgebra.Adjoint, LinearAlgebra.Transpose}
        return _map_adj_trans(g, x, state)
    end
    x isa LinearAlgebra.UpperHessenberg && return _map_upper_hessenberg(g, x, state)
    x isa LinearAlgebra.Bidiagonal && return _map_bidiagonal(g, x, state)
    x isa LinearAlgebra.Tridiagonal && return _map_tridiagonal(g, x, state)
    x isa LinearAlgebra.SymTridiagonal && return _map_symtridiagonal(g, x, state)
    x isa Base.ReshapedArray && return _map_reshaped(g, x, state)
    x isa PermutedDimsArray && return _map_permuted_dims(g, x, state)
    x isa SubArray && return _map_subarray(g, x, state)
    x isa Union{LinRange, UnitRange, StepRangeLen, StepRange} && return _map_range(g, x, state)
    _is_sparse_csc(x) && return _map_sparse_csc(g, x, state)
    _is_banded_matrix(x) && return _map_banded_matrix(g, x, state)
    return _map_sparse_vec(g, x, state)
end

function _strip_tag_cleared(g, out)
    g isa StripDual || return true
    D = typeof(g).parameters[1]
    d_out = _dual_zero(out)
    d_out isa _UnorderableDual && return false
    return !(d_out isa Dual) ||
        _dual_tag_depth(D.parameters[1], typeof(d_out)) <
        _dual_tag_depth(D.parameters[1], D)
end

function _is_array_partition(x)
    return nameof(typeof(x)) === :ArrayPartition && hasfield(typeof(x), :x)
end

function _is_vector_of_array(x)
    return nameof(typeof(x)) === :VectorOfArray && hasfield(typeof(x), :u)
end

function _is_self_aliasing_array_buf(x, buf)
    buf isa Base.ReshapedArray && parent(buf) === x && return true
    buf isa SubArray && parent(buf) === x && return true
    x isa AbstractArray && buf === x && return true
    return false
end

function _accept_custom_mapped(g, x, out)
    typeof(out).name.wrapper === typeof(x).name.wrapper || return false
    _strip_tag_cleared(g, out) || return false
    if g isa StripDual
        D = typeof(g).parameters[1]
        if D <: Dual
            d_out = _dual_zero(out)
            if d_out isa Dual
                return GC.@preserve x out !_has_unstripped_tag(
                    zero(D), x, out, Base.IdSet{Any}(), Set{Tuple{Any, Any}}(), Any[],
                    Ref{Any}(nothing), Base.IdDict{Any, Int}(),
                )
            end
        end
    end
    return true
end

function _map_array_partition(g::G, x, state) where {G}
    st = state === nothing ? _MapState() : state
    tx = getfield(x, :x)
    c0 = st.changes
    tx_new = _map_duals(g, tx, st)
    if tx_new === tx && st.changes == c0
        return x
    end
    st.changes == c0 && (st.changes += 1)
    return typeof(x).name.wrapper(tx_new)
end

function _map_duals(g::G, x::AbstractArray{<:Dual}, state = nothing) where {G}
    _is_array_partition(x) && return _map_array_partition(g, x, state)
    _is_structured_array(x) && return _map_structured_array(g, x, state)
    if !_is_builtin_array(x)
        if !_is_array_partition(x) && SciMLStructures.isscimlstructure(x) &&
                !(state !== nothing && ismutable(x) && x in state.sciml_rejected)
            sciml_out = _map_sciml(g, x, state, true)
            if sciml_out !== x && _accept_custom_mapped(g, x, sciml_out)
                return sciml_out
            end
        end
        imm_key = nothing
        if state !== nothing
            if ismutable(x)
                if haskey(state.memo, x)
                    cached = state.memo[x]
                    cached !== x && (state.changes += 1)
                    return cached
                end
            elseif !isbitstype(typeof(x))
                imm_key = _imm_key!(state.slot, x, state.intern)
                if imm_key !== nothing
                    cached = get(state.imm_memo, imm_key, nothing)
                    if cached !== nothing
                        state.slot[] = nothing
                        cached_out, cached_changed = cached
                        cached_changed && (state.changes += 1)
                        return cached_out
                    end
                    push!(state.imm_roots, state.slot[])
                    state.slot[] = nothing
                end
            end
        end
        out = if isbitstype(eltype(x))
            map(g, x)
        else
            cand_m = all(i -> isassigned(x, i), eachindex(x)) ? try
                    map(g, x)
            catch err
                    err isa InterruptException && rethrow()
                    nothing
            end : nothing
            (
                    cand_m !== nothing &&
                    typeof(cand_m).name.wrapper === typeof(x).name.wrapper &&
                    size(cand_m) == size(x)
                ) ? cand_m : _map_nonbits_dual_array(g, x)
        end
        if typeof(out).name.wrapper !== typeof(x).name.wrapper && isbitstype(eltype(x))
            bc = broadcast(g, x)
            if typeof(bc).name.wrapper === typeof(x).name.wrapper && size(bc) == size(x)
                out = bc
            elseif ArrayInterface.can_setindex(x)
                R = typeof(g(zero(eltype(x))))
                sim = similar(x, R)
                if typeof(sim).name.wrapper === typeof(x).name.wrapper && size(sim) == size(x)
                    map!(g, sim, x)
                    out = sim
                end
            end
        end
        if !_accept_custom_mapped(g, x, out)
            if state !== nothing
                ismutable(x) && (state.memo[x] = x)
                imm_key !== nothing && (state.imm_memo[imm_key] = (x, false))
            end
            return x
        end
        if state !== nothing
            state.changes += 1
            ismutable(x) && (state.memo[x] = out)
            imm_key !== nothing && (state.imm_memo[imm_key] = (out, true))
        end
        return out
    end
    if isbitstype(eltype(x))
        if state === nothing || isbitstype(typeof(x))
            state !== nothing && (state.changes += 1)
            return map(g, x)
        end
        state.changes += 1
        if ismutable(x)
            RT = Core.Compiler.return_type(map, Tuple{G, typeof(x)})
            if isconcretetype(RT)
                return get!(state.memo, x) do
                    map(g, x)
                end::RT
            end
            return get!(state.memo, x) do
                map(g, x)
            end
        end
        RT = Core.Compiler.return_type(map, Tuple{G, typeof(x)})
        if isconcretetype(RT)
            return _imm_memo_call(v -> (map(g, v), true), state, x)::RT
        end
        return _imm_memo_call(v -> (map(g, v), true), state, x)
    end
    state === nothing && return _map_nonbits_dual_array(g, x)
    state.changes += 1
    if ismutable(x)
        return get!(state.memo, x) do
            _map_nonbits_dual_array(g, x)
        end
    end
    if !isbitstype(typeof(x))
        return _imm_memo_call(v -> (_map_nonbits_dual_array(g, v), true), state, x)
    end
    return _map_nonbits_dual_array(g, x)
end

function _map_nonbits_complex_dual_array(
        g::G, x::AbstractArray{Complex{D}}
    ) where {G, D <: Dual}
    mg = _MapComplex(g)
    x isa StaticArray && !ismutable(x) && return map(mg, x)
    if _is_concrete_dual_type(D)
        R = Complex{typeof(g(zero(D)))}
        out = ArrayInterface.can_setindex(x) ? similar(x, R) : similar(Array{R}, axes(x))
        for i in eachindex(x)
            isassigned(x, i) || continue
            out[i] = mg(x[i])
        end
        return out
    end
    tmp = similar(Array{Any}, axes(x))
    R_acc = Union{}
    for i in eachindex(x)
        isassigned(x, i) || continue
        v = mg(x[i])
        tmp[i] = v
        R_acc = typejoin(R_acc, typeof(v))
    end
    R = R_acc === Union{} ? Complex : R_acc
    out = ArrayInterface.can_setindex(x) ? similar(x, R) : similar(Array{R}, axes(x))
    for i in eachindex(x)
        isassigned(x, i) || continue
        out[i] = tmp[i]
    end
    return out
end

function _map_duals(g::G, x::Array{Complex{D}, N}, state = nothing) where {G, D <: Dual, N}
    mg = _MapComplex(g)
    if isbitstype(D)
        state === nothing && return map(mg, x)
        state.changes += 1
        R = Complex{typeof(g(zero(D)))}
        return get!(state.memo, x) do
            map(mg, x)
        end::Array{R, N}
    end
    state === nothing && return _map_nonbits_complex_dual_array(g, x)
    state.changes += 1
    _is_concrete_dual_type(D) ||
        return get!(() -> _map_nonbits_complex_dual_array(g, x), state.memo, x)
    R = Complex{typeof(g(zero(D)))}
    return get!(state.memo, x) do
        _map_nonbits_complex_dual_array(g, x)
    end::Array{R, N}
end

function _map_duals(g::G, x::AbstractArray{Complex{D}}, state = nothing) where {G, D <: Dual}
    _is_array_partition(x) && return _map_array_partition(g, x, state)
    _is_structured_array(x) && return _map_structured_array(g, x, state)
    mg = _MapComplex(g)
    if !_is_builtin_array(x)
        if !_is_array_partition(x) && SciMLStructures.isscimlstructure(x) &&
                !(state !== nothing && ismutable(x) && x in state.sciml_rejected)
            sciml_out = _map_sciml(g, x, state, true)
            if sciml_out !== x && _accept_custom_mapped(g, x, sciml_out)
                return sciml_out
            end
        end
        imm_key = nothing
        if state !== nothing
            if ismutable(x)
                if haskey(state.memo, x)
                    cached = state.memo[x]
                    cached !== x && (state.changes += 1)
                    return cached
                end
            elseif !isbitstype(typeof(x))
                imm_key = _imm_key!(state.slot, x, state.intern)
                if imm_key !== nothing
                    cached = get(state.imm_memo, imm_key, nothing)
                    if cached !== nothing
                        state.slot[] = nothing
                        cached_out, cached_changed = cached
                        cached_changed && (state.changes += 1)
                        return cached_out
                    end
                    push!(state.imm_roots, state.slot[])
                    state.slot[] = nothing
                end
            end
        end
        out = if isbitstype(D)
            map(mg, x)
        else
            cand_m = all(i -> isassigned(x, i), eachindex(x)) ? try
                    map(mg, x)
            catch err
                    err isa InterruptException && rethrow()
                    nothing
            end : nothing
            (
                    cand_m !== nothing &&
                    typeof(cand_m).name.wrapper === typeof(x).name.wrapper &&
                    size(cand_m) == size(x)
                ) ? cand_m : _map_nonbits_complex_dual_array(g, x)
        end
        if typeof(out).name.wrapper !== typeof(x).name.wrapper && isbitstype(D)
            bc = broadcast(mg, x)
            if typeof(bc).name.wrapper === typeof(x).name.wrapper && size(bc) == size(x)
                out = bc
            elseif ArrayInterface.can_setindex(x)
                R = Complex{typeof(g(zero(D)))}
                sim = similar(x, R)
                if typeof(sim).name.wrapper === typeof(x).name.wrapper && size(sim) == size(x)
                    map!(mg, sim, x)
                    out = sim
                end
            end
        end
        if !_accept_custom_mapped(g, x, out)
            if state !== nothing
                ismutable(x) && (state.memo[x] = x)
                imm_key !== nothing && (state.imm_memo[imm_key] = (x, false))
            end
            return x
        end
        if state !== nothing
            state.changes += 1
            ismutable(x) && (state.memo[x] = out)
            imm_key !== nothing && (state.imm_memo[imm_key] = (out, true))
        end
        return out
    end
    if isbitstype(D)
        if state === nothing || isbitstype(typeof(x))
            state !== nothing && (state.changes += 1)
            return map(mg, x)
        end
        state.changes += 1
        if ismutable(x)
            RT = Core.Compiler.return_type(map, Tuple{_MapComplex{G}, typeof(x)})
            if isconcretetype(RT)
                return get!(state.memo, x) do
                    map(mg, x)
                end::RT
            end
            return get!(state.memo, x) do
                map(mg, x)
            end
        end
        RT = Core.Compiler.return_type(map, Tuple{_MapComplex{G}, typeof(x)})
        if isconcretetype(RT)
            return _imm_memo_call(v -> (map(mg, v), true), state, x)::RT
        end
        return _imm_memo_call(v -> (map(mg, v), true), state, x)
    end
    state === nothing && return _map_nonbits_complex_dual_array(g, x)
    state.changes += 1
    if ismutable(x)
        return get!(state.memo, x) do
            _map_nonbits_complex_dual_array(g, x)
        end
    end
    if !isbitstype(typeof(x))
        return _imm_memo_call(v -> (_map_nonbits_complex_dual_array(g, v), true), state, x)
    end
    return _map_nonbits_complex_dual_array(g, x)
end

function _map_readonly_array(g::G, arr, st::_MapState) where {G}
    c0 = st.changes
    if arr isa StaticArray && eltype(arr) === Any && isconcretetype(typeof(arr))
        vals = Vector{Any}(undef, length(arr))
        ro_changed = false
        idx = 1
        for i in eachindex(arr)
            v = arr[i]
            c_entry = st.changes
            nv = _map_duals(g, v, st)
            entry_changed = st.changes != c_entry ||
                ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
            vals[idx] = nv
            ro_changed |= entry_changed
            idx += 1
        end
        ro_changed && st.changes == c0 && (st.changes += 1)
        return ro_changed ? typeof(arr)(Tuple(vals)) : arr, ro_changed
    elseif eltype(arr) === Any && (_is_builtin_array(arr) || !all(i -> isassigned(arr, i), eachindex(arr)))
        out_arr = similar(Array{Any}, axes(arr))
        ro_changed = false
        for i in eachindex(arr)
            isassigned(arr, i) || continue
            v = arr[i]
            c_entry = st.changes
            nv = _map_duals(g, v, st)
            out_arr[i] = nv
            ro_changed |= st.changes != c_entry ||
                ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
        end
        ro_changed && st.changes == c0 && (st.changes += 1)
        return ro_changed ? out_arr : arr, ro_changed
    end
    out_m = map(v -> _map_duals(g, v, st), arr)
    narrowed = !_is_open_scalar_type(eltype(arr)) && _strip_type(g, eltype(arr)) !== eltype(arr)
    ro_changed = narrowed || st.changes != c0 ||
        !(_static_dual_type(arr) === Any && _same_elements(out_m, arr))
    ro_changed && st.changes == c0 && (st.changes += 1)
    return ro_changed ? out_m : arr, ro_changed
end

function _map_duals(g::G, x::AbstractArray, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    _is_array_partition(x) && return _map_array_partition(g, x, state)
    _is_structured_array(x) && return _map_structured_array(g, x, state)
    st_cur = state
    if !_is_builtin_array(x) && !_is_array_partition(x) && SciMLStructures.isscimlstructure(x) &&
            !(st_cur !== nothing && ismutable(x) && x in st_cur.sciml_rejected)
        if st_cur === nothing && ismutable(x)
            st_cur = _MapState()
        end
        sciml_out = _map_sciml(g, x, st_cur, true)
        if sciml_out !== x && _accept_custom_mapped(g, x, sciml_out)
            return sciml_out
        end
        st_cur !== nothing && ismutable(x) && push!(st_cur.sciml_rejected, x)
    end
    !_is_dense_indexable(x) && _is_open_scalar_type(eltype(x)) && !_has_duals(x) && return x
    if st_cur !== nothing && ismutable(x)
        if haskey(st_cur.memo, x)
            cached = st_cur.memo[x]
            cached !== x && (st_cur.changes += 1)
            return cached
        end
        if x in st_cur.active
            if !_has_duals(x)
                st_cur.memo[x] = x
                return x
            end
            out = _alloc_cyclic_container(g, x)
            st_cur.changes += 1
            st_cur.memo[x] = out
            return out
        end
    end
    st = st_cur === nothing ? _MapState() : st_cur
    # Immutable containers (e.g. `SVector{2, Real}`, `SVector{1, Any}`) must not pass
    # through mutable `similar`, and `IdDict` hashes immutable values recursively.
    if !ArrayInterface.can_setindex(x)
        if !ismutable(x) && !isbitstype(typeof(x))
            if x isa StaticArray && fieldcount(typeof(x)) == 1 &&
                    hasfield(typeof(x), :data) && getfield(x, :data) isa Tuple
                return _imm_memo_call(v -> _map_readonly_array(g, v, st), st, x)
            end
            imm_key = _imm_key!(st.slot, x, st.intern)
            if imm_key === nothing
                out, _ = _map_readonly_array(g, x, st)
                return out
            end
            cached = get(st.imm_memo, imm_key, nothing)
            if cached !== nothing
                st.slot[] = nothing
                cached_out, cached_changed = cached
                cached_changed && (st.changes += 1)
                return cached_out
            end
            if imm_key in st.imm_active
                st.slot[] = nothing
                if !_has_duals(x)
                    st.imm_memo[imm_key] = (x, false)
                    return x
                end
                out_cyc = _alloc_cyclic_container(g, x)
                st.changes += 1
                st.imm_memo[imm_key] = (out_cyc, true)
                return out_cyc
            end
            push!(st.imm_roots, st.slot[])
            st.slot[] = nothing
            push!(st.imm_active, imm_key)
            out_ro, ro_changed = try
                _map_readonly_array(g, x, st)
            catch err
                (_is_builtin_array(x) || err isa InterruptException) && rethrow()
                st.imm_memo[imm_key] = (x, false)
                return x
            finally
                delete!(st.imm_active, imm_key)
            end
            cached_after = get(st.imm_memo, imm_key, nothing)
            if cached_after !== nothing
                out_c = cached_after[1]
                out_c === x && return x
                return _fill_array!(out_c, out_ro, x)
            end
            if !_is_builtin_array(x) && ro_changed && !_accept_custom_mapped(g, x, out_ro)
                st.imm_memo[imm_key] = (x, false)
                return x
            end
            st.imm_memo[imm_key] = (out_ro, ro_changed)
            return out_ro
        end
        out, ro_changed = try
            _map_readonly_array(g, x, st)
        catch err
            (_is_builtin_array(x) || err isa InterruptException) && rethrow()
            ismutable(x) && (st.memo[x] = x)
            return x
        end
        if !_is_builtin_array(x) && ro_changed && !_accept_custom_mapped(g, x, out)
            ismutable(x) && (st.memo[x] = x)
            return x
        end
        ismutable(x) && (st.memo[x] = ro_changed ? out : x)
        return out
    end
    is_mut = ismutable(x)
    imm_key = nothing
    if is_mut
        push!(st.active, x)
    elseif !isbitstype(typeof(x))
        imm_key = _imm_key!(st.slot, x, st.intern)
        if imm_key !== nothing
            cached = get(st.imm_memo, imm_key, nothing)
            if cached !== nothing
                st.slot[] = nothing
                cached_out, cached_changed = cached
                cached_changed && (st.changes += 1)
                return cached_out
            end
            if imm_key in st.imm_active
                st.slot[] = nothing
                if !_has_duals(x)
                    st.imm_memo[imm_key] = (x, false)
                    return x
                end
                out = _alloc_cyclic_container(g, x)
                st.changes += 1
                st.imm_memo[imm_key] = (out, true)
                return out
            end
            push!(st.imm_roots, st.slot[])
            st.slot[] = nothing
            push!(st.imm_active, imm_key)
        end
    end
    local tmp
    changed = false
    if _is_builtin_array(x)
        tmp = similar(x, _is_open_scalar_type(eltype(x)) ? eltype(x) : Any)
        try
            for i in eachindex(x)
                isassigned(x, i) || continue
                v = x[i]
                nv = _map_duals(g, v, st)
                tmp[i] = nv
                changed |= nv !== v
            end
        finally
            if is_mut
                delete!(st.active, x)
            elseif imm_key !== nothing
                delete!(st.imm_active, imm_key)
            end
        end
    else
        try
            local_tmp = similar(x, _is_open_scalar_type(eltype(x)) ? eltype(x) : Any)
            local_changed = false
            for i in eachindex(x)
                isassigned(x, i) || continue
                v = x[i]
                nv = _map_duals(g, v, st)
                local_tmp[i] = nv
                local_changed |= nv !== v
            end
            tmp = local_tmp
            changed = local_changed
        catch err
            err isa InterruptException && rethrow()
            if !_is_builtin_array(x) && all(i -> isassigned(x, i), eachindex(x))
                cand_ca = try
                    map(v -> _map_duals(g, v, st), x)
                catch err2
                    err2 isa InterruptException && rethrow()
                    nothing
                end
                if cand_ca !== nothing &&
                        typeof(cand_ca).name.wrapper === typeof(x).name.wrapper &&
                        size(cand_ca) == size(x) &&
                        _accept_custom_mapped(g, x, cand_ca)
                    if is_mut
                        st.memo[x] = cand_ca
                    elseif imm_key !== nothing
                        st.imm_memo[imm_key] = (cand_ca, true)
                    end
                    return cand_ca
                end
            end
            if is_mut
                st.memo[x] = x
            elseif imm_key !== nothing
                st.imm_memo[imm_key] = (x, false)
            end
            return x
        finally
            if is_mut
                delete!(st.active, x)
            elseif imm_key !== nothing
                delete!(st.imm_active, imm_key)
            end
        end
    end
    if is_mut
        if haskey(st.memo, x)
            out = st.memo[x]
            out === x && return x
            _fill_array!(out, tmp, x)
            if !_is_builtin_array(x) && !_accept_custom_mapped(g, x, out)
                st.memo[x] = x
                return x
            end
            return out
        end
    elseif imm_key !== nothing
        cached = get(st.imm_memo, imm_key, nothing)
        if cached !== nothing
            out = cached[1]
            out === x && return x
            _fill_array!(out, tmp, x)
            if !_is_builtin_array(x) && !_accept_custom_mapped(g, x, out)
                st.imm_memo[imm_key] = (x, false)
                return x
            end
            return out
        end
    end
    if !changed
        if !_is_open_scalar_type(eltype(x)) && _strip_type(g, eltype(x)) !== eltype(x)
            st.changes += 1
        else
            if is_mut
                st.memo[x] = x
            elseif imm_key !== nothing
                st.imm_memo[imm_key] = (x, false)
            end
            return x
        end
    end
    out = _is_open_scalar_type(eltype(x)) ? tmp : _narrow_array(x, tmp, _strip_type(g, eltype(x)), eltype(x))
    if !_is_builtin_array(x) && typeof(out).name.wrapper !== typeof(x).name.wrapper &&
            all(i -> isassigned(x, i), eachindex(x))
        cand_ca = try
            map(v -> _map_duals(g, v, st), x)
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        if cand_ca !== nothing && typeof(cand_ca).name.wrapper === typeof(x).name.wrapper &&
                size(cand_ca) == size(x)
            out = cand_ca
        end
    end
    if !_is_builtin_array(x) && !_accept_custom_mapped(g, x, out)
        if is_mut
            st.memo[x] = x
        elseif imm_key !== nothing
            st.imm_memo[imm_key] = (x, false)
        end
        return x
    end
    if is_mut
        st.memo[x] = out
    elseif imm_key !== nothing
        st.changes += 1
        st.imm_memo[imm_key] = (out, true)
    end
    return out
end

@noinline function _map_large_tuple(
        g::G, @nospecialize(x::Tuple), state, memo = Base.IdDict{Any, Any}()
    ) where {G}
    haskey(memo, x) && return memo[x]
    if sizeof(x) <= 256
        out = _map_duals(g, x, state)
        memo[x] = out
        return out
    end
    vals = Vector{Any}(undef, length(x))
    for i in eachindex(x)
        v = x[i]
        vals[i] = v isa Tuple && isbitstype(typeof(v)) && sizeof(v) > 256 ?
            _map_large_tuple(g, v, state, memo) : _map_duals(g, v, state)
    end
    out = Tuple(vals)
    memo[x] = out
    return out
end

@inline function _map_tuple_elems(g::G, x::Tuple{T, T}, st::_MapState) where {G, T}
    a, b = x
    ma = _map_duals(g, a, st)
    mb = b === a ? ma : _map_duals(g, b, st)
    return (ma, mb)
end
@inline function _map_tuple_elems(g::G, x::Tuple, st::_MapState) where {G}
    return map(v -> _map_duals(g, v, st), x)
end

Base.@assume_effects :foldable function _is_deep_nonbits_tuple(::Type{T}, rem::Int = 2) where {T}
    isbitstype(T) && return false
    if T <: Tuple
        isconcretetype(T) || return true
        rem <= 0 && return true
        for i in 1:fieldcount(T)
            _is_deep_nonbits_tuple(fieldtype(T, i), rem - 1) && return true
        end
        return false
    elseif T <: NamedTuple
        isconcretetype(T) || return true
        return _is_deep_nonbits_tuple(T.parameters[2], rem)
    end
    return false
end

function _map_tuple_elems_dyn(g::G, @nospecialize(x), st::_MapState) where {G}
    n = nfields(x)
    vals = Vector{Any}(undef, n)
    changed = false
    for i in 1:n
        v = getfield(x, i)
        dup = 0
        if n <= 8
            for j in 1:(i - 1)
                if v === getfield(x, j)
                    dup = j
                    break
                end
            end
        elseif i > 1 && v === getfield(x, i - 1)
            dup = i - 1
        end
        if dup > 0
            vals[i] = vals[dup]
        else
            c_entry = st.changes
            nv = if v isa Tuple && !isbitstype(typeof(v))
                _map_nonbits_tuple(g, v, st)
            elseif v isa NamedTuple && !isbitstype(typeof(v))
                _map_nonbits_namedtuple(g, v, st)
            else
                _map_duals(g, v, st)
            end
            vals[i] = nv
            changed |= st.changes != c_entry ||
                ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
        end
    end
    return vals, changed
end

function _map_nonbits_tuple(g::G, @nospecialize(x::Tuple), st::_MapState) where {G}
    key = _imm_key!(st.slot, x, st.intern)
    if key !== nothing
        cached = get(st.imm_memo, key, nothing)
        if cached !== nothing
            st.slot[] = nothing
            cached_out, cached_changed = cached
            cached_changed && (st.changes += 1)
            return cached_out
        end
        push!(st.imm_roots, st.slot[])
        st.slot[] = nothing
    end
    c0 = st.changes
    vals, changed = _map_tuple_elems_dyn(g, x, st)
    out = if !changed
        x
    else
        st.changes == c0 && (st.changes += 1)
        Tuple(vals)
    end
    key !== nothing && (st.imm_memo[key] = (out, changed))
    return out
end

function _map_duals(g::G, x::Tuple, state = nothing) where {G}
    D = _static_dual_type(x)
    D === Nothing && return x
    if isbitstype(typeof(x))
        sizeof(x) > 1024 && return _map_large_tuple(g, x, state)
        return map(v -> _map_duals(g, v, state), x)
    end
    if state === nothing
        if D === Any || sizeof(x) > 256 || _is_deep_nonbits_tuple(typeof(x))
            return _map_nonbits_tuple(g, x, _MapState())
        elseif nfields(x) > 1
            return let st = _MapState()
                _map_tuple_elems(g, x, st)
            end
        end
        return map(v -> _map_duals(g, v, nothing), x)
    end
    (D === Any || sizeof(x) > 256 || _is_deep_nonbits_tuple(typeof(x))) &&
        return _map_nonbits_tuple(g, x, state)
    return _map_tuple_elems(g, x, state)
end

function _map_nonbits_namedtuple(g::G, @nospecialize(x::NamedTuple), st::_MapState) where {G}
    key = _imm_key!(st.slot, x, st.intern)
    if key !== nothing
        cached = get(st.imm_memo, key, nothing)
        if cached !== nothing
            st.slot[] = nothing
            cached_out, cached_changed = cached
            cached_changed && (st.changes += 1)
            return cached_out
        end
        push!(st.imm_roots, st.slot[])
        st.slot[] = nothing
    end
    c0 = st.changes
    vals, changed = _map_tuple_elems_dyn(g, x, st)
    out = if !changed
        x
    else
        st.changes == c0 && (st.changes += 1)
        n = length(vals)
        tv = Tuple(vals)
        names = keys(x)
        if !isconcretetype(typeof(x).parameters[2])
            if all(i -> vals[i] isa fieldtype(typeof(x), i), 1:n)
                typeof(x)(tv)
            else
                NT_stripped = _strip_type(g, typeof(x))
                if NT_stripped isa DataType && isconcretetype(NT_stripped) &&
                        all(i -> vals[i] isa fieldtype(NT_stripped, i), 1:n)
                    NT_stripped(tv)
                else
                    NamedTuple{names}(tv)
                end
            end
        else
            NamedTuple{names}(tv)
        end
    end
    key !== nothing && (st.imm_memo[key] = (out, changed))
    return out
end

function _map_duals(g::G, x::NamedTuple{names, T}, state = nothing) where {G, names, T}
    D = _static_dual_type(x)
    D === Nothing && return x
    if isbitstype(typeof(x))
        sizeof(x) > 1024 && return NamedTuple{names}(_map_large_tuple(g, Tuple(x), state))
        return map(v -> _map_duals(g, v, state), x)
    end
    if !isconcretetype(T)
        st_dyn = state === nothing ? _MapState() : state
        return _map_nonbits_namedtuple(g, x, st_dyn)
    end
    if state === nothing
        if sizeof(x) > 256 || _is_deep_nonbits_tuple(typeof(x))
            return _map_nonbits_namedtuple(g, x, _MapState())
        elseif nfields(x) > 1
            return let st_top = _MapState()
                NamedTuple{names}(_map_tuple_elems(g, Tuple(x), st_top))
            end
        end
        return map(v -> _map_duals(g, v, nothing), x)
    end
    (D === Any || sizeof(x) > 256 || _is_deep_nonbits_tuple(typeof(x))) &&
        return _map_nonbits_namedtuple(g, x, state)
    return NamedTuple{names}(_map_tuple_elems(g, Tuple(x), state))
end

function _widen_entry_valtype(entries)
    R = Union{}
    n = 0
    for e in entries
        T = typeof(e[2])
        if !(T <: R)
            R = n < 4 ? Union{R, T} : typejoin(R, T)
            n += 1
        end
    end
    return R
end

function _map_immutable_dict(g::G, d::Base.ImmutableDict, st::_MapState) where {G}
    K = keytype(d)
    V_in = valtype(d)
    if isempty(d)
        V_out = _strip_type(g, V_in)
        id_changed = V_out !== V_in
        id_changed && (st.changes += 1)
        return Base.ImmutableDict{K, V_out}(), id_changed
    end
    c0 = st.changes
    entries = Any[]
    id_changed = false
    for (k, v) in d
        c_entry = st.changes
        nv = _map_duals(g, v, st)
        entry_changed = st.changes != c_entry ||
            ((ismutable(v) || isbitstype(typeof(v))) && nv !== v)
        push!(entries, (k, nv))
        id_changed |= entry_changed
    end
    V_out = _strip_type(g, V_in)
    if !id_changed
        if !_is_open_scalar_type(V_in) && V_out !== V_in
            st.changes += 1
        else
            return d, false
        end
    else
        st.changes == c0 && (st.changes += 1)
    end
    if !_is_open_scalar_type(V_in) &&
            (_needs_concrete_narrow(V_in, V_out) || !all(e -> e[2] isa V_out, entries))
        V_out = _widen_entry_valtype(entries)
    end
    return _build_immutable_dict(K, V_out, entries), true
end

function _map_duals(g::G, x::Base.ImmutableDict, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    st = state === nothing ? _MapState() : state
    if !isbitstype(typeof(x))
        return _imm_memo_call(d -> _map_immutable_dict(g, d, st), st, x)
    end
    out, _ = _map_immutable_dict(g, x, st)
    return out
end

function _map_duals(g::G, x::AbstractDict, state = nothing) where {G}
    _static_dual_type(x) === Nothing && return x
    st_cur = state
    if !_is_builtin_dict(x)
        if SciMLStructures.isscimlstructure(x) &&
                !(st_cur !== nothing && ismutable(x) && x in st_cur.sciml_rejected)
            if st_cur === nothing && ismutable(x)
                st_cur = _MapState()
            end
            sciml_out = _map_sciml(g, x, st_cur, true)
            if sciml_out !== x && _accept_custom_mapped(g, x, sciml_out)
                return sciml_out
            end
            st_cur !== nothing && ismutable(x) && push!(st_cur.sciml_rejected, x)
        end
        typeof(empty(x, keytype(x), valtype(x))).name.wrapper === typeof(x).name.wrapper || return x
    end
    if st_cur !== nothing
        if haskey(st_cur.memo, x)
            cached = st_cur.memo[x]
            cached !== x && (st_cur.changes += 1)
            return cached
        end
        if x in st_cur.active
            if !_has_duals(x)
                st_cur.memo[x] = x
                return x
            end
            out = _alloc_cyclic_container(g, x)
            st_cur.changes += 1
            st_cur.memo[x] = out
            return out
        end
    end
    st = st_cur === nothing ? _MapState() : st_cur
    push!(st.active, x)
    entries = Tuple{keytype(x), Any}[]
    changed = false
    try
        for (k, v) in x
            nv = _map_duals(g, v, st)
            push!(entries, (k, nv))
            changed |= nv !== v
        end
    finally
        delete!(st.active, x)
    end
    if haskey(st.memo, x)
        out = st.memo[x]
        out === x && return x
        _fill_dict!(out, entries)
        if !_is_builtin_dict(x) && !_accept_custom_mapped(g, x, out)
            st.memo[x] = x
            return x
        end
        return out
    end
    V_in = valtype(x)
    if !changed
        if !_is_open_scalar_type(V_in) && _strip_type(g, V_in) !== V_in
            st.changes += 1
        else
            st.memo[x] = x
            return x
        end
    end
    V_out = _strip_type(g, V_in)
    if !_is_open_scalar_type(V_in) &&
            (_needs_concrete_narrow(V_in, V_out) || !all(e -> e[2] isa V_out, entries))
        V_out = isempty(entries) ? V_out : _widen_entry_valtype(entries)
    end
    out = empty(x, keytype(x), V_out)
    _fill_dict!(out, entries)
    if !_is_builtin_dict(x) && !_accept_custom_mapped(g, x, out)
        st.memo[x] = x
        return x
    end
    st.memo[x] = out
    return out
end

function _map_duals(g::G, x::SciMLBase.DespecializedParameters, state = nothing) where {G}
    return SciMLBase.DespecializedParameters(_map_duals(g, SciMLBase.unwrap_parameters(x), state))
end

const FD_PORTIONS = (
    SciMLStructures.Tunable(), SciMLStructures.Initials(), SciMLStructures.Discrete(),
    SciMLStructures.Constants(), SciMLStructures.Caches(), SciMLStructures.Input(),
)

function _alloc_cyclic_placeholder(g::G, buf, st::_MapState, depth::Int = 0) where {G}
    if ismutable(buf) && haskey(st.memo, buf)
        return st.memo[buf]
    end
    if buf isa Dual
        return g(buf)
    elseif buf isa Complex{<:Dual}
        return Complex(g(real(buf)), g(imag(buf)))
    elseif buf isa AbstractArray && _has_duals(buf)
        out = _alloc_cyclic_container(g, buf)
        if depth < 16 && ArrayInterface.can_setindex(out) &&
                !(_is_sparse_csc(buf) || _is_sparse_vec(buf))
            for (io, ib) in zip(eachindex(out), eachindex(buf))
                isassigned(buf, ib) || continue
                v = buf[ib]
                ismutable(v) && v in st.active && continue
                pv = _alloc_cyclic_placeholder(g, v, st, depth + 1)
                try
                    out[io] = pv
                catch err
                    err isa InterruptException && rethrow()
                end
            end
        end
        return out
    elseif buf isa AbstractDict && _has_duals(buf)
        return _alloc_cyclic_container(g, buf)
    elseif depth < 16 && buf isa Tuple && _has_duals(buf)
        return isbitstype(typeof(buf)) ? _map_duals(g, buf) :
            map(v -> _alloc_cyclic_placeholder(g, v, st, depth + 1), buf)
    elseif depth < 16 && buf isa NamedTuple && _has_duals(buf)
        return isbitstype(typeof(buf)) ? _map_duals(g, buf) :
            NamedTuple{keys(buf)}(
                map(v -> _alloc_cyclic_placeholder(g, v, st, depth + 1), values(buf))
            )
    end
    return buf
end

function _alloc_cyclic_sciml(g::G, x, st::_MapState) where {G}
    shell = x
    for portion in FD_PORTIONS
        hasmethod(SciMLStructures.canonicalize, Tuple{typeof(portion), typeof(shell)}) || continue
        buf, _, _ = SciMLStructures.canonicalize(portion, shell)
        buf === nothing && continue
        (buf === shell || buf === x) && continue
        pbuf = _alloc_cyclic_placeholder(g, buf, st)
        if hasmethod(SciMLStructures.replace, Tuple{typeof(portion), typeof(shell), typeof(pbuf)})
            cand = try
                SciMLStructures.replace(portion, shell, pbuf)
            catch err
                err isa InterruptException && rethrow()
                nothing
            end
            if cand !== nothing && cand !== shell && ismutable(cand) &&
                    typeof(cand).name.wrapper === typeof(x).name.wrapper
                shell = cand
                continue
            end
        end
        if shell === x && pbuf !== buf &&
                hasmethod(SciMLStructures.replace, Tuple{typeof(portion), typeof(shell), typeof(buf)})
            cand2 = try
                SciMLStructures.replace(portion, shell, buf)
            catch err
                err isa InterruptException && rethrow()
                nothing
            end
            if cand2 !== nothing && cand2 !== shell && ismutable(cand2) &&
                    typeof(cand2).name.wrapper === typeof(x).name.wrapper
                shell = cand2
            end
        end
    end
    return shell
end

function _copy_const_field!(dst, src)
    dst === src && return true
    if dst isa AbstractArray && src isa AbstractArray &&
            ArrayInterface.can_setindex(dst) && axes(dst) == axes(src)
        _fill_array!(dst, src, src)
        return true
    elseif dst isa AbstractDict && src isa AbstractDict && ismutable(dst)
        empty!(dst)
        for (k, v) in src
            dst[k] = v
        end
        return true
    elseif dst isa Tuple && src isa Tuple && length(dst) == length(src)
        return all(i -> _copy_const_field!(dst[i], src[i]), 1:length(dst))
    elseif dst isa NamedTuple && src isa NamedTuple && keys(dst) === keys(src)
        return _copy_const_field!(Tuple(dst), Tuple(src))
    end
    return false
end

function _finish_mutable_sciml!(g, x, out, st::_MapState, speculative::Bool = false)
    if haskey(st.memo, x)
        shell = st.memo[x]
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
                    if (isdefined(x, i) && sf === getfield(x, i)) || !_copy_const_field!(sf, v)
                        ok = false
                        break
                    end
                elseif !isdefined(shell, i) || getfield(shell, i) !== v
                    setfield!(shell, i, v)
                end
            end
            if ok
                if speculative && !_accept_custom_mapped(g, x, shell)
                    _purge_speculative_shell!(st, x, shell)
                    return x
                end
                return shell::typeof(out)
            end
            if speculative
                _purge_speculative_shell!(st, x, shell)
            else
                st.memo[x] = x
            end
            return x
        end
        if speculative
            _purge_speculative_shell!(st, x, shell)
        else
            st.memo[x] = x
        end
        return x
    end
    if speculative && (out === x || !_accept_custom_mapped(g, x, out))
        push!(st.sciml_rejected, x)
        return x
    end
    st.memo[x] = out
    return out
end

function _map_imm_sciml(
        g::G, x, st::_MapState, ::Val{top}, speculative::Bool = false
    ) where {G, top}
    imm_key = _imm_key!(st.slot, x, st.intern)
    if imm_key !== nothing
        if !top
            cached = get(st.imm_memo, imm_key, nothing)
            if cached !== nothing
                st.slot[] = nothing
                cached_out, cached_changed = cached
                cached_changed && (st.changes += 1)
                return cached_out
            end
            if imm_key in st.imm_active
                st.slot[] = nothing
                return x
            end
        end
        push!(st.imm_roots, st.slot[])
        st.slot[] = nothing
        push!(st.imm_active, imm_key)
    end
    c0 = st.changes
    out = try
        _map_portions(g, x, FD_PORTIONS, st)
    finally
        imm_key !== nothing && delete!(st.imm_active, imm_key)
    end
    changed = st.changes != c0 || out !== x
    changed && st.changes == c0 && (st.changes += 1)
    if speculative && (out === x || !_accept_custom_mapped(g, x, out))
        return x
    end
    if !top && imm_key !== nothing
        st.imm_memo[imm_key] = (out, changed)
    end
    return out
end

function _map_duals(g::G, x::LinearAlgebra.UniformScaling, state = nothing) where {G}
    λ_new = _map_duals(g, x.λ, state)
    return λ_new === x.λ ? x : LinearAlgebra.UniformScaling(λ_new)
end

_map_duals(g::G, x, state = nothing) where {G} = _map_sciml(g, x, state)

function _map_sciml(g::G, x, state, speculative::Bool = false) where {G}
    SciMLStructures.isscimlstructure(x) && _has_duals(x) || return x
    # Keep `isbits` `SciMLStructures` (e.g. scalar/SVector structs) allocation-free.
    if isbitstype(typeof(x))
        out_b = _map_portions(g, x, FD_PORTIONS, state)
        if speculative && (out_b === x || !_accept_custom_mapped(g, x, out_b))
            return x
        end
        return out_b
    end
    # Bypass memo lookup for a top-level immutable call so return type inference stays
    # concrete while still sharing a `_MapState` across portions (e.g. `SP2(v, v)`).
    if state === nothing
        st = _MapState()
        ismutabletype(typeof(x)) || return _map_imm_sciml(g, x, st, Val(true), speculative)
        push!(st.active, x)
        out = try
            _map_portions(g, x, FD_PORTIONS, st)
        finally
            delete!(st.active, x)
        end
        return _finish_mutable_sciml!(g, x, out, st, speculative)
    end
    if ismutable(x)
        if haskey(state.memo, x)
            cached = state.memo[x]
            cached !== x && (state.changes += 1)
            return cached
        end
        if x in state.active
            shell = _alloc_cyclic_sciml(g, x, state)
            if speculative && (shell === x || typeof(shell).name.wrapper !== typeof(x).name.wrapper)
                return x
            end
            shell !== x && (state.changes += 1)
            state.memo[x] = shell
            return shell
        end
        push!(state.active, x)
        out_mut = try
            _map_portions(g, x, FD_PORTIONS, state)
        finally
            delete!(state.active, x)
        end
        return _finish_mutable_sciml!(g, x, out_mut, state, speculative)
    end
    return _map_imm_sciml(g, x, state, Val(false), speculative)
end

_map_portions(::G, x, ::Tuple{}, state) where {G} = x
function _map_portions(g::G, x, portions::Tuple, state) where {G}
    return _map_portions(
        g, _map_portion(g, x, first(portions), state), Base.tail(portions), state
    )
end

# `hasportion` is optional in practice (`MTKParameters` omits it), so support for a
# portion is read off `canonicalize`.
function _map_portion(g::G, x, portion::S, state) where {G, S}
    hasmethod(SciMLStructures.canonicalize, Tuple{S, typeof(x)}) || return x
    buf, repack, _ = SciMLStructures.canonicalize(portion, x)
    is_active_cycle = state !== nothing && ismutable(x) && x in state.active
    (
        buf === nothing ||
            _is_self_aliasing_array_buf(x, buf) ||
            (buf === x && !is_active_cycle) ||
            !_has_duals(buf)
    ) && return x
    mapped = _map_duals(g, buf, state)
    if hasmethod(SciMLStructures.replace, Tuple{S, typeof(x), typeof(mapped)})
        return SciMLStructures.replace(portion, x, mapped)
    end
    (
        repack === nothing || ismutable(x) || (
            hasmethod(SciMLStructures.ismutablescimlstructure, Tuple{typeof(x)}) &&
                SciMLStructures.ismutablescimlstructure(x)
        )
    ) && return x
    return repack(mapped)
end

# Remove the outermost Dual level of `x`.
function _strip_duals(x)
    d = _dual_zero(x)
    d isa Dual || return x
    return GC.@preserve x _map_duals(StripDual{typeof(d)}(), x)
end

NonlinearSolveBase.nodual_value(x) = _strip_duals(x)

# Whether `stripped` lost the outermost Dual level of `x`. Duals in an object that cannot
# be rebuilt, such as a field of a user-defined struct, survive stripping.
function _has_unstripped_wrapped_custom_fields(
        d_x::Dual, o, s, seen::Base.IdSet{Any},
        imm_seen::Set{Tuple{Any, Any}}, imm_roots::Vector{Any},
        slot::Ref{Any}, intern::Base.IdDict{Any, Int},
    )
    if s isa Union{
            SubArray, _TriSymHessWrapper,
            LinearAlgebra.Transpose, LinearAlgebra.Adjoint,
            Base.ReshapedArray, PermutedDimsArray,
        }
        return (typeof(o).name.wrapper === typeof(s).name.wrapper) ?
            _has_unstripped_wrapped_custom_fields(
                d_x, parent(o), parent(s), seen, imm_seen, imm_roots, slot, intern
            ) : _visit_wrapped_custom_fields(v -> _has_tag_in_container(d_x, v), s)
    elseif s isa LinearAlgebra.Diagonal
        return (o isa LinearAlgebra.Diagonal) ?
            _has_unstripped_wrapped_custom_fields(
                d_x, o.diag, s.diag, seen, imm_seen, imm_roots, slot, intern
            ) : _visit_wrapped_custom_fields(v -> _has_tag_in_container(d_x, v), s)
    elseif s isa Union{LinearAlgebra.Bidiagonal, LinearAlgebra.SymTridiagonal}
        return (typeof(o).name.wrapper === typeof(s).name.wrapper) ?
            (
                _has_unstripped_wrapped_custom_fields(
                    d_x, o.dv, s.dv, seen, imm_seen, imm_roots, slot, intern
                ) ||
                _has_unstripped_wrapped_custom_fields(
                    d_x, o.ev, s.ev, seen, imm_seen, imm_roots, slot, intern
                )
            ) : _visit_wrapped_custom_fields(v -> _has_tag_in_container(d_x, v), s)
    elseif s isa LinearAlgebra.Tridiagonal
        return (o isa LinearAlgebra.Tridiagonal) ?
            (
                _has_unstripped_wrapped_custom_fields(
                    d_x, o.dl, s.dl, seen, imm_seen, imm_roots, slot, intern
                ) ||
                _has_unstripped_wrapped_custom_fields(
                    d_x, o.d, s.d, seen, imm_seen, imm_roots, slot, intern
                ) ||
                _has_unstripped_wrapped_custom_fields(
                    d_x, o.du, s.du, seen, imm_seen, imm_roots, slot, intern
                )
            ) : _visit_wrapped_custom_fields(v -> _has_tag_in_container(d_x, v), s)
    elseif _is_banded_matrix(s)
        return _is_banded_matrix(o) ?
            _has_unstripped_wrapped_custom_fields(
                d_x, getfield(o, :data), getfield(s, :data),
                seen, imm_seen, imm_roots, slot, intern,
            ) : _visit_wrapped_custom_fields(v -> _has_tag_in_container(d_x, v), s)
    elseif (s isa AbstractMatrix && _is_sparse_csc(s)) ||
            (s isa AbstractVector && _is_sparse_vec(s))
        same_sp = (s isa AbstractMatrix && o isa AbstractMatrix && _is_sparse_csc(o)) ||
            (s isa AbstractVector && o isa AbstractVector && _is_sparse_vec(o))
        return same_sp ?
            _has_unstripped_wrapped_custom_fields(
                d_x, getfield(o, :nzval), getfield(s, :nzval),
                seen, imm_seen, imm_roots, slot, intern,
            ) : _visit_wrapped_custom_fields(v -> _has_tag_in_container(d_x, v), s)
    elseif nameof(typeof(s)) === :OffsetArray && hasfield(typeof(s), :parent)
        return (nameof(typeof(o)) === :OffsetArray && hasfield(typeof(o), :parent)) ?
            _has_unstripped_wrapped_custom_fields(
                d_x, getfield(o, :parent), getfield(s, :parent),
                seen, imm_seen, imm_roots, slot, intern,
            ) : _visit_wrapped_custom_fields(v -> _has_tag_in_container(d_x, v), s)
    elseif s isa AbstractArray && !_is_builtin_array(s) && !_is_structured_array(s)
        s === o && return _has_tag_in_container(d_x, s)
        same_w = typeof(o).name.wrapper === typeof(s).name.wrapper
        for i in 1:fieldcount(typeof(s))
            isdefined(s, i) || continue
            if same_w && isdefined(o, i)
                _has_unstripped_tag(
                    d_x, getfield(o, i), getfield(s, i),
                    seen, imm_seen, imm_roots, slot, intern,
                ) && return true
            else
                _has_tag_in_container(d_x, getfield(s, i)) && return true
            end
        end
    end
    return false
end

function _val_dual_tag_depth(tag, x::Dual{T, V, N}) where {T, V, N}
    _is_concrete_dual_type(Dual{T, V, N}) && return _dual_tag_depth(tag, Dual{T, V, N})
    self = T === tag ? 1 : 0
    sub = _val_dual_tag_depth(tag, ForwardDiff.value(x))
    for p_i in ForwardDiff.partials(x)
        sub = max(sub, _val_dual_tag_depth(tag, p_i))
    end
    return self + sub
end
_val_dual_tag_depth(tag, x) = 0

function _has_unstripped_tag(
        d_x::Dual, o, s, seen::Base.IdSet{Any},
        imm_seen::Set{Tuple{Any, Any}}, imm_roots::Vector{Any},
        slot::Ref{Any}, intern::Base.IdDict{Any, Int},
    )
    s === nothing && return false
    if s isa Dual
        if o isa Dual && _same_tag(d_x, o)
            tag = typeof(d_x).parameters[1]
            return _val_dual_tag_depth(tag, s) >= _val_dual_tag_depth(tag, o)
        end
        # Inverted tag nesting (Dual{Ti}(Dual{To}(...), ...)) is intentionally
        # left untouched to match ForwardDiff's Dual{To, Dual{Ti, Dual{To}}}
        # promotion semantics (see R47 and R55).
        return false
    end
    s isa Complex && return (
        o isa Complex ?
            (
                _has_unstripped_tag(d_x, real(o), real(s), seen, imm_seen, imm_roots, slot, intern) ||
                _has_unstripped_tag(d_x, imag(o), imag(s), seen, imm_seen, imm_roots, slot, intern)
            ) :
            (_has_tag_in_container(d_x, real(s)) || _has_tag_in_container(d_x, imag(s)))
    )
    if ismutable(s)
        s in seen && return false
        push!(seen, s)
    elseif !isbitstype(typeof(s))
        s_key = _imm_key!(slot, s, intern)
        if s_key !== nothing
            push!(imm_roots, slot[])
            slot[] = nothing
            o_key = (!ismutable(o) && !isbitstype(typeof(o))) ? _imm_key!(slot, o, intern) : o
            if !ismutable(o) && !isbitstype(typeof(o)) && o_key !== nothing
                push!(imm_roots, slot[])
                slot[] = nothing
            end
            pair_key = (o_key, s_key)
            pair_key in imm_seen && return false
            push!(imm_seen, pair_key)
        end
    end
    if s isa LinearAlgebra.UniformScaling
        return o isa LinearAlgebra.UniformScaling ?
            _has_unstripped_tag(d_x, o.λ, s.λ, seen, imm_seen, imm_roots, slot, intern) :
            _has_tag_in_container(d_x, s.λ)
    elseif s isa Tuple
        o isa Tuple && length(o) == length(s) || return _has_tag_in_container(d_x, s)
        for i in eachindex(s)
            _has_unstripped_tag(d_x, o[i], s[i], seen, imm_seen, imm_roots, slot, intern) && return true
        end
        return false
    elseif s isa NamedTuple
        o isa NamedTuple && keys(o) === keys(s) || return _has_tag_in_container(d_x, s)
        for i in 1:fieldcount(typeof(s))
            _has_unstripped_tag(d_x, getfield(o, i), getfield(s, i), seen, imm_seen, imm_roots, slot, intern) && return true
        end
        return false
    elseif s isa Core.SimpleVector
        o isa Core.SimpleVector && length(o) == length(s) || return _has_tag_in_container(d_x, s)
        for i in 1:length(s)
            isassigned(s, i) || continue
            if !isassigned(o, i)
                _has_tag_in_container(d_x, s[i]) && return true
                continue
            end
            _has_unstripped_tag(d_x, o[i], s[i], seen, imm_seen, imm_roots, slot, intern) && return true
        end
        return false
    elseif s isa AbstractDict
        o isa AbstractDict || return _has_tag_in_container(d_x, s)
        if !_is_builtin_dict(s) && s === o
            return _has_tag_in_container(d_x, s)
        end
        for (k, v) in s
            _has_tag_in_container(d_x, k) && return true
            if haskey(o, k)
                _has_unstripped_tag(d_x, o[k], v, seen, imm_seen, imm_roots, slot, intern) && return true
            else
                _has_tag_in_container(d_x, v) && return true
            end
        end
        if !_is_builtin_dict(s)
            same_w = typeof(o).name.wrapper === typeof(s).name.wrapper
            for i in 1:fieldcount(typeof(s))
                isdefined(s, i) || continue
                if same_w && isdefined(o, i)
                    _has_unstripped_tag(d_x, getfield(o, i), getfield(s, i), seen, imm_seen, imm_roots, slot, intern) && return true
                else
                    _has_tag_in_container(d_x, getfield(s, i)) && return true
                end
            end
        end
        return false
    elseif s isa _TriSymHessWrapper
        o isa _TriSymHessWrapper && typeof(o).name.wrapper === typeof(s).name.wrapper ||
            return _has_tag_in_container(d_x, s)
        ps = parent(s)
        po = parent(o)
        if ps === po
            return _has_tag_in_container(d_x, s)
        end
        m, n = size(s)
        same_sz = size(o) == size(s)
        for j in 1:n, i in 1:m
            _is_active_entry(s, i, j) || continue
            st_s, vs = _safe_stored_entry(ps, i, j)
            st_s == Int8(2) || continue
            if same_sz
                st_o, vo = _safe_stored_entry(po, i, j)
                if st_o == Int8(2)
                    _has_unstripped_tag(d_x, vo, vs, seen, imm_seen, imm_roots, slot, intern) && return true
                else
                    _has_tag_in_container(d_x, vs) && return true
                end
            else
                _has_tag_in_container(d_x, vs) && return true
            end
        end
        return _has_unstripped_wrapped_custom_fields(
            d_x, po, ps, seen, imm_seen, imm_roots, slot, intern
        )
    elseif s isa AbstractMatrix && _is_sparse_csc(s)
        return (o isa AbstractMatrix && _is_sparse_csc(o)) ?
            _has_unstripped_tag(d_x, getfield(o, :nzval), getfield(s, :nzval), seen, imm_seen, imm_roots, slot, intern) :
            _has_tag_in_container(d_x, s)
    elseif s isa AbstractVector && _is_sparse_vec(s)
        return (o isa AbstractVector && _is_sparse_vec(o)) ?
            _has_unstripped_tag(d_x, getfield(o, :nzval), getfield(s, :nzval), seen, imm_seen, imm_roots, slot, intern) :
            _has_tag_in_container(d_x, s)
    elseif s isa AbstractMatrix && _is_banded_matrix(s)
        o isa AbstractMatrix && _is_banded_matrix(o) || return _has_tag_in_container(d_x, s)
        m, n = size(s)
        ls, us = getfield(s, :l), getfield(s, :u)
        ds = getfield(s, :data)
        lo, uo = getfield(o, :l), getfield(o, :u)
        do_ = getfield(o, :data)
        same_sz = size(o) == size(s)
        for j in 1:n, i in max(1, j - us):min(m, j + ls)
            drs = us + i - j + 1
            isassigned(ds, drs, j) || continue
            if same_sz && max(1, j - uo) <= i <= min(m, j + lo) && isassigned(do_, uo + i - j + 1, j)
                _has_unstripped_tag(d_x, do_[uo + i - j + 1, j], ds[drs, j], seen, imm_seen, imm_roots, slot, intern) && return true
            else
                _has_tag_in_container(d_x, ds[drs, j]) && return true
            end
        end
        return _has_unstripped_wrapped_custom_fields(
            d_x, do_, ds, seen, imm_seen, imm_roots, slot, intern
        )
    elseif s isa SubArray
        if o isa SubArray && size(o) == size(s)
            for (io, is_) in zip(eachindex(o), eachindex(s))
                st_s, vs = is_ isa CartesianIndex ? _safe_stored_coords(s, Tuple(is_)) : _safe_stored_1d(s, is_)
                st_s == Int8(2) || continue
                st_o, vo = io isa CartesianIndex ? _safe_stored_coords(o, Tuple(io)) : _safe_stored_1d(o, io)
                if st_o == Int8(2)
                    _has_unstripped_tag(d_x, vo, vs, seen, imm_seen, imm_roots, slot, intern) && return true
                else
                    _has_tag_in_container(d_x, vs) && return true
                end
            end
            return _has_unstripped_wrapped_custom_fields(
                d_x, parent(o), parent(s), seen, imm_seen, imm_roots, slot, intern
            )
        end
        return _has_tag_in_container(d_x, s)
    elseif s isa Union{LinearAlgebra.Diagonal, LinearAlgebra.Bidiagonal, LinearAlgebra.Tridiagonal, LinearAlgebra.SymTridiagonal, LinearAlgebra.Adjoint, LinearAlgebra.Transpose, Base.ReshapedArray, PermutedDimsArray}
        typeof(o).name.wrapper === typeof(s).name.wrapper || return _has_tag_in_container(d_x, s)
        for i in 1:fieldcount(typeof(s))
            isdefined(s, i) && isdefined(o, i) || continue
            _has_unstripped_tag(d_x, getfield(o, i), getfield(s, i), seen, imm_seen, imm_roots, slot, intern) && return true
        end
        return false
    elseif s isa AbstractArray
        if !_is_builtin_array(s) && !_is_dense_offset_array(s) && s === o
            return _has_tag_in_container(d_x, s)
        end
        o isa AbstractArray && size(o) == size(s) || return _has_tag_in_container(d_x, s)
        unsafe_s = _is_banded_matrix(s) || _is_sparse_csc(s) || _is_sparse_vec(s) ||
            s isa _LAStructuredParent || s isa SubArray || _has_union_sparse_or_la_parent(s)
        unsafe_o = _is_banded_matrix(o) || _is_sparse_csc(o) || _is_sparse_vec(o) ||
            o isa _LAStructuredParent || o isa SubArray || _has_union_sparse_or_la_parent(o)
        for (io, is_) in zip(eachindex(o), eachindex(s))
            if unsafe_s
                st_s, vs = is_ isa CartesianIndex ? _safe_stored_coords(s, Tuple(is_)) : _safe_stored_1d(s, is_)
                st_s == Int8(2) || continue
            else
                isassigned(s, is_) || continue
                vs = s[is_]
            end
            if unsafe_o
                st_o, vo = io isa CartesianIndex ? _safe_stored_coords(o, Tuple(io)) : _safe_stored_1d(o, io)
                if st_o == Int8(2)
                    _has_unstripped_tag(d_x, vo, vs, seen, imm_seen, imm_roots, slot, intern) && return true
                else
                    _has_tag_in_container(d_x, vs) && return true
                end
            elseif isassigned(o, io)
                _has_unstripped_tag(d_x, o[io], vs, seen, imm_seen, imm_roots, slot, intern) && return true
            else
                _has_tag_in_container(d_x, vs) && return true
            end
        end
        if !_is_builtin_array(s) && !_is_dense_offset_array(s)
            same_w = typeof(o).name.wrapper === typeof(s).name.wrapper
            for i in 1:fieldcount(typeof(s))
                isdefined(s, i) || continue
                if same_w && isdefined(o, i)
                    _has_unstripped_tag(d_x, getfield(o, i), getfield(s, i), seen, imm_seen, imm_roots, slot, intern) && return true
                else
                    _has_tag_in_container(d_x, getfield(s, i)) && return true
                end
            end
        end
        return false
    elseif _has_tag_in_container(d_x, s)
        s === o && return true
        if SciMLStructures.isscimlstructure(s) && typeof(o) <: typeof(s).name.wrapper
            for i in 1:fieldcount(typeof(s))
                isdefined(s, i) || continue
                if isdefined(o, i)
                    _has_unstripped_tag(d_x, getfield(o, i), getfield(s, i), seen, imm_seen, imm_roots, slot, intern) && return true
                else
                    _has_tag_in_container(d_x, getfield(s, i)) && return true
                end
            end
            return false
        end
        return true
    end
    return false
end

function _is_stripped(x, stripped)
    rest = _dual_zero(stripped)
    rest isa _UnorderableDual && return false
    rest isa Dual || return true
    d_x = _dual_zero(x)
    d_x isa Dual || return true
    tag = typeof(d_x).parameters[1]
    _dual_tag_depth(tag, typeof(rest)) < _dual_tag_depth(tag, typeof(d_x)) || return false
    return GC.@preserve x stripped !_has_unstripped_tag(
        d_x, x, stripped, Base.IdSet{Any}(), Set{Tuple{Any, Any}}(), Any[],
        Ref{Any}(nothing), Base.IdDict{Any, Int}(),
    )
end

function _unwrap_f(prob)
    is_fw_wrapped(prob.f.f) || return prob
    return @set prob.f.f = NonlinearSolveBase.get_raw_f(prob.f.f)
end

# `prob` without its outermost Dual level, or `nothing` if that level cannot be removed.
function _primal_problem(prob::IntervalNonlinearProblem)
    endpoints = _interval_endpoints(prob.tspan)
    endpoints === nothing && return nothing
    tspan, p = _strip_duals(endpoints), _strip_duals(prob.p)
    _is_stripped(endpoints, tspan) && _is_stripped(prob.p, p) || return nothing
    return IntervalNonlinearProblem(prob.f, tspan, p; prob.kwargs...)
end

_set_p(prob, p) = @set prob.p = p
function _set_p(prob::ImmutableNonlinearProblem, p)
    return ImmutableNonlinearProblem{SciMLBase.isinplace(prob)}(
        prob.f, prob.u0, p, prob.problem_type; prob.kwargs...
    )
end

_set_f(prob, f) = @set prob.f = f
function _set_f(prob::ImmutableNonlinearProblem, f)
    return ImmutableNonlinearProblem{SciMLBase.isinplace(prob)}(
        f, prob.u0, prob.p, prob.problem_type; prob.kwargs...
    )
end

function _replace_u0_p(prob, u0, p)
    if p isa AbstractDict && prob.p isa AbstractDict
        newprob = u0 === prob.u0 ? prob : remake(prob; u0)
        return _set_p(newprob, p)
    end
    return remake(prob; u0, p)
end

struct _SafeTag{S} end
struct _SafeTagAfter{S, W} end

_is_nonstandard_tag(T) = !(T isa DataType && T <: ForwardDiff.Tag)

_has_symbol_tag(::Type{Dual{T, V, N}}) where {T, V, N} =
    _is_nonstandard_tag(T) || _has_symbol_tag(V)
_has_symbol_tag(::Type) = false

_tag_skeleton(::Type{Dual{T, V, N}}) where {T, V, N} = Dual{T, _tag_skeleton(V), 1}
_tag_skeleton(::Type) = Float64

struct _SanitizeSymbolTags{M}
    tag_map::M
end
_SanitizeSymbolTags() = _SanitizeSymbolTags(nothing)

_sanitized_tag(::_SanitizeSymbolTags{Nothing}, T, ::Type{V}) where {V} =
    typeof(ForwardDiff.Tag(_SafeTag{T}(), _tag_skeleton(V)))
function _sanitized_tag(s::_SanitizeSymbolTags{Base.IdDict{Any, Any}}, T, ::Type{V}) where {V}
    return get(s.tag_map, T) do
        typeof(ForwardDiff.Tag(_SafeTag{T}(), _tag_skeleton(V)))
    end
end

function (s::_SanitizeSymbolTags)(x::Dual{T, V, N}) where {T, V, N}
    v = s(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(s, Tuple(ForwardDiff.partials(x))))
    T_new = _is_nonstandard_tag(T) ? _sanitized_tag(s, T, typeof(v)) : T
    return _SafeDualPair{T_new}()(v, ps)
end
(::_SanitizeSymbolTags)(x) = x

function _collect_dual_types!(
        x, out::Base.IdSet{Any}, seen::Base.IdSet{Any},
        imm_seen::Base.IdSet{Any}, imm_roots::Vector{Any},
        slot::Ref{Any}, intern::Base.IdDict{Any, Int},
    )
    x === nothing && return nothing
    D = _static_dual_type(x)
    D === Nothing && return nothing
    if D !== Any && D !== _UnorderableDual
        push!(out, D)
        return nothing
    end
    if ismutable(x)
        x in seen && return nothing
        push!(seen, x)
    elseif isbitstype(typeof(x))
        D === _UnorderableDual || return nothing
    else
        imm_key = _imm_key!(slot, x, intern)
        if imm_key !== nothing
            if imm_key in imm_seen
                slot[] = nothing
                return nothing
            end
            push!(imm_roots, slot[])
            slot[] = nothing
            push!(imm_seen, imm_key)
        end
    end
    if x isa Dual
        dz = _dual_zero_runtime(x, Base.IdSet{Any}(), Base.IdDict{Any, Any}(), slot, intern)
        dz isa Dual && push!(out, typeof(dz))
        return nothing
    end
    if x isa SubArray && _is_rect_csc_view(x)
        sp = parent(x)
        ridx = x.indices[1]
        cidx = x.indices[2]
        rv = sp.rowval
        cp = sp.colptr
        nz = sp.nzval
        cols = cidx isa Integer ? (cidx:cidx) : (cidx isa Colon ? (1:size(sp, 2)) : cidx)
        for col in cols
            (1 <= col <= size(sp, 2)) || continue
            for ptr in cp[col]:(cp[col + 1] - 1)
                row = rv[ptr]
                (ridx isa Colon || row in ridx) || continue
                isassigned(nz, ptr) || continue
                _collect_dual_types!(nz[ptr], out, seen, imm_seen, imm_roots, slot, intern)
            end
        end
        _visit_wrapped_custom_fields(sp) do v
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
            return false
        end
    elseif x isa SubArray && _is_1d_sparse_vec_view(x)
        sv = parent(x)
        idx = x.indices[1]
        ni = getfield(sv, :nzind)
        nz = getfield(sv, :nzval)
        for ptr in eachindex(ni)
            row = ni[ptr]
            (idx isa Colon || row in idx) || continue
            isassigned(nz, ptr) || continue
            _collect_dual_types!(nz[ptr], out, seen, imm_seen, imm_roots, slot, intern)
        end
        _visit_wrapped_custom_fields(sv) do v
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
            return false
        end
    elseif x isa _TriSymHessWrapper
        _visit_tri_sym_hess(x) do v
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
            return false
        end
    elseif _is_banded_matrix(x)
        m, n = size(x)
        l = getfield(x, :l)
        u = getfield(x, :u)
        data = getfield(x, :data)
        for j in 1:n
            for i in max(1, j - u):min(m, j + l)
                dr = u + i - j + 1
                isassigned(data, dr, j) || continue
                _collect_dual_types!(data[dr, j], out, seen, imm_seen, imm_roots, slot, intern)
            end
        end
        _visit_wrapped_custom_fields(data) do v
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
            return false
        end
    elseif x isa SubArray && (
            parent(x) isa _LAStructuredParent || _is_banded_matrix(parent(x)) ||
                _has_union_sparse_or_la_parent(parent(x))
        )
        _visit_la_subarray(x) do v
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
            return false
        end
    elseif x isa AbstractArray && (
            _is_dense_indexable(x) ||
                (x isa SubArray && _is_dense_subarray_parent(parent(x))) ||
                fieldcount(typeof(x)) == 0
        )
        for i in eachindex(x)
            isassigned(x, i) || continue
            _collect_dual_types!(x[i], out, seen, imm_seen, imm_roots, slot, intern)
        end
    elseif x isa AbstractDict
        for (k, v) in x
            _collect_dual_types!(k, out, seen, imm_seen, imm_roots, slot, intern)
            _collect_dual_types!(v, out, seen, imm_seen, imm_roots, slot, intern)
        end
        if !_is_builtin_dict(x)
            for i in 1:fieldcount(typeof(x))
                isdefined(x, i) || continue
                _collect_dual_types!(getfield(x, i), out, seen, imm_seen, imm_roots, slot, intern)
            end
        end
    elseif x isa Core.SimpleVector
        for i in 1:length(x)
            isassigned(x, i) || continue
            _collect_dual_types!(x[i], out, seen, imm_seen, imm_roots, slot, intern)
        end
    else
        for i in 1:fieldcount(typeof(x))
            isdefined(x, i) || continue
            _collect_dual_types!(getfield(x, i), out, seen, imm_seen, imm_roots, slot, intern)
        end
    end
    return nothing
end

function _add_inner_tags!(::Type{Dual{T, V, N}}, ds::Base.IdSet{Any}) where {T, V, N}
    push!(ds, T)
    return _add_inner_tags!(V, ds)
end
_add_inner_tags!(::Type, ::Base.IdSet{Any}) = nothing

function _record_dual_tag_deps!(
        ::Type{Dual{T, V, N}}, deps::Base.IdDict{Any, Base.IdSet{Any}}
    ) where {T, V, N}
    if _is_nonstandard_tag(T)
        ds = get!(() -> Base.IdSet{Any}(), deps, T)
        _add_inner_tags!(V, ds)
    end
    return _record_dual_tag_deps!(V, deps)
end
_record_dual_tag_deps!(::Type, ::Base.IdDict{Any, Base.IdSet{Any}}) = nothing

function _tag_precedes(T_in, T_out)
    T_in === T_out && return false
    if T_in isa DataType && T_in <: ForwardDiff.Tag &&
            T_out isa DataType && T_out <: ForwardDiff.Tag
        D_prom = _safe_promote_dual(Dual{T_in, Float64, 1}, Dual{T_out, Float64, 1})
        return D_prom !== _UnorderableDual && D_prom <: Dual{T_out}
    end
    return true
end

function _resolve_safe_tag!(
        T, deps::Base.IdDict{Any, Base.IdSet{Any}},
        resolved::Base.IdDict{Any, Any}, visiting::Base.IdSet{Any},
    )
    haskey(resolved, T) && return resolved[T]
    T in visiting && return typeof(ForwardDiff.Tag(_SafeTag{T}(), Float64))
    push!(visiting, T)
    inner_resolved = Any[]
    W = Float64
    for dep in deps[T]
        dep === T && continue
        dep_tag = (_is_nonstandard_tag(dep) && haskey(deps, dep)) ?
            _resolve_safe_tag!(dep, deps, resolved, visiting) : dep
        push!(inner_resolved, dep_tag)
        W = Dual{dep_tag, W, 1}
    end
    delete!(visiting, T)
    T_cand = typeof(ForwardDiff.Tag(_SafeTag{T}(), W))
    ok = true
    for dep_tag in inner_resolved
        ok &= _tag_precedes(dep_tag, T_cand)
    end
    T_final = ok ? T_cand : typeof(ForwardDiff.Tag(_SafeTagAfter{T, W}(), W))
    resolved[T] = T_final
    return T_final
end

function _build_sanitizer(objs...)
    dtypes = Base.IdSet{Any}()
    seen = Base.IdSet{Any}()
    imm_seen = Base.IdSet{Any}()
    imm_roots = Any[]
    slot = Ref{Any}(nothing)
    intern = Base.IdDict{Any, Int}()
    for obj in objs
        GC.@preserve obj _collect_dual_types!(
            obj, dtypes, seen, imm_seen, imm_roots, slot, intern
        )
    end
    deps = Base.IdDict{Any, Base.IdSet{Any}}()
    for D in dtypes
        _record_dual_tag_deps!(D, deps)
    end
    resolved = Base.IdDict{Any, Any}()
    visiting = Base.IdSet{Any}()
    for T in keys(deps)
        _resolve_safe_tag!(T, deps, resolved, visiting)
    end
    return _SanitizeSymbolTags(resolved)
end

struct _SanitizeAndRetag{T, D, S <: _SanitizeSymbolTags}
    san::S
end
_leaf_target_dual(::_SanitizeAndRetag{T, D}) where {T, D} = D
_SanitizeAndRetag{T, D}(san::S) where {T, D, S <: _SanitizeSymbolTags} =
    _SanitizeAndRetag{T, D, S}(san)
@inline function (r::_SanitizeAndRetag{T, Dual{Td, Vd, N_d}})(
        x::Dual{Td, V_x, N_d}
    ) where {T, Td, Vd, N_d, V_x}
    if (Vd <: Dual && V_x <: Dual && V_x !== Vd) || !_is_concrete_num_type(V_x)
        d = r.san(_convert_dual_leaf(Dual{Td, Vd, N_d}, x))
        return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
    end
    v = r.san(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(r.san, Tuple(ForwardDiff.partials(x))))
    return _SafeDualPair{T}()(v, ps)
end
@inline function (r::_SanitizeAndRetag{T, Dual{Td, Vd, N_d}})(
        x::Dual{Td, V_x, 0}
    ) where {T, Td, Vd, N_d, V_x}
    if (Vd <: Dual && V_x <: Dual && V_x !== Vd) || !_is_concrete_num_type(V_x)
        d = r.san(_convert_dual_leaf(Dual{Td, Vd, N_d}, x))
        return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
    end
    v = r.san(ForwardDiff.value(x))
    ps = _zero_partials_val(v, Val(N_d))
    return Dual{T}(v, ps)
end
@inline function (r::_SanitizeAndRetag{T, Dual{Td, Vd, 0}})(
        x::Dual{Td, V_x, 0}
    ) where {T, Td, Vd, V_x}
    if (Vd <: Dual && V_x <: Dual && V_x !== Vd) || !_is_concrete_num_type(V_x)
        d = r.san(_convert_dual_leaf(Dual{Td, Vd, 0}, x))
        return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
    end
    v = r.san(ForwardDiff.value(x))
    return Dual{T}(v, _make_partials(typeof(v), ()))
end
function (r::_SanitizeAndRetag{T, D})(x::Dual) where {T, D}
    d = r.san(_convert_dual_leaf(D, x))
    return Dual{T}(ForwardDiff.value(d), ForwardDiff.partials(d))
end
(::_SanitizeAndRetag)(x) = x
_strip_leaf_type(g::_SanitizeAndRetag{T_new, D}, ::Type{T}) where {T_new, D <: Dual, T <: Dual} =
    _retag_leaf_type(g, D, T)

struct _RestoreSymbolTags end
function (r::_RestoreSymbolTags)(x::Dual{ForwardDiff.Tag{_SafeTag{S}, W}, V, N}) where {S, W, V, N}
    v = r(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(r, Tuple(ForwardDiff.partials(x))))
    return _SafeDualPair{S}()(v, ps)
end
function (r::_RestoreSymbolTags)(
        x::Dual{ForwardDiff.Tag{_SafeTagAfter{S, W0}, W}, V, N}
    ) where {S, W0, W, V, N}
    v = r(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(r, Tuple(ForwardDiff.partials(x))))
    return _SafeDualPair{S}()(v, ps)
end
function (r::_RestoreSymbolTags)(x::Dual{T, V, N}) where {T, V, N}
    v = r(ForwardDiff.value(x))
    ps = _make_partials(typeof(v), map(r, Tuple(ForwardDiff.partials(x))))
    return _SafeDualPair{T}()(v, ps)
end
(::_RestoreSymbolTags)(x) = x

function _with_bounds(prob, lb, ub)
    newprob = lb === prob.lb ? prob : (@set prob.lb = lb)
    return ub === newprob.ub ? newprob : (@set newprob.ub = ub)
end

function _strip_bound_for_tag(b, d_outer, san)
    d_b = _dual_zero(b)
    b_u = (d_b isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_b))) ?
        _strip_duals(b) : b
    return san === nothing ? b_u : (GC.@preserve b_u _map_duals(san, b_u))
end

# Retains `d_cur` when `d_cur` and `d_other` have unorderable tags so the caller's outer tag wins.
function _merge_outer_dual(d_cur, d_other)
    d_other isa Dual || return d_cur
    d_cur isa Dual || return d_other
    if _same_tag(d_cur, d_other)
        d_comb = _combine_dual(d_cur, d_other)
        return d_comb isa Dual ? d_comb : d_cur
    end
    _has_dual_tag(_dual_tag(d_cur), typeof(ForwardDiff.value(d_other))) && return d_other
    _has_dual_tag(_dual_tag(d_other), typeof(ForwardDiff.value(d_cur))) && return d_cur
    d_comb = _combine_dual(d_cur, d_other)
    return d_comb isa Dual ? d_comb : d_cur
end

function _matching_outer_dual(d_hint, d_p, d_u, d_b = false)
    d_hint isa Dual || return false
    d_p isa Dual && _same_tag(d_hint, d_p) && return d_p
    d_u isa Dual && _same_tag(d_hint, d_u) && return d_u
    d_b isa Dual && _same_tag(d_hint, d_b) && return d_b
    return false
end

function _problem_outer_dual(prob, d_hint = nothing)
    d_p = _dual_zero(prob.p)
    d_u = _dual_zero(prob.u0)
    d_b = hasfield(typeof(prob), :lb) ? _dual_zero_bounds(prob) : false
    d = _matching_outer_dual(d_hint, d_p, d_u, d_b)
    d = _merge_outer_dual(d, d_p)
    d = _merge_outer_dual(d, d_u)
    d = _merge_outer_dual(d, d_b)
    return d
end

@inline function _has_tag_in_container(d::Dual, x)
    dx = _dual_zero(x)
    return dx isa Dual && _same_tag(d, dx)
end

function _primal_problem(prob, d_hint = nothing)
    d_p = _dual_zero(prob.p)
    d_u = _dual_zero(prob.u0)
    (d_p isa _UnorderableDual || d_u isa _UnorderableDual) && return nothing
    has_bounds = hasfield(typeof(prob), :lb)
    d_lb = has_bounds ? _dual_zero(prob.lb) : false
    d_ub = has_bounds ? _dual_zero(prob.ub) : false
    (d_lb isa _UnorderableDual || d_ub isa _UnorderableDual) && return nothing
    d_b = has_bounds ? _combine_dual(d_lb, d_ub) : false
    d_b isa _UnorderableDual && return nothing
    d_outer = _matching_outer_dual(d_hint, d_p, d_u, d_b)
    d_outer = _merge_outer_dual(d_outer, d_p)
    d_outer = _merge_outer_dual(d_outer, d_u)
    has_bounds && (d_outer = _merge_outer_dual(d_outer, d_b))
    if d_p isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_p))
        p = _strip_duals(prob.p)
        _is_stripped(prob.p, p) || return nothing
    else
        p = prob.p
    end
    if d_u isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_u))
        u0 = _strip_duals(prob.u0)
        _is_stripped(prob.u0, u0) || return nothing
    else
        u0 = prob.u0
    end
    # The wrapper signatures in `prob.f.f` may be keyed off a Dual `u0` and would miss the
    # primal calls. The inner solve wraps the raw function again.
    newprob = _unwrap_f(_replace_u0_p(prob, u0, p))
    if has_bounds && (d_lb isa Dual || d_ub isa Dual)
        lb = if d_lb isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_lb))
            s = _strip_duals(newprob.lb)
            _is_stripped(newprob.lb, s) || return nothing
            s
        else
            newprob.lb
        end
        ub = if d_ub isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_ub))
            s = _strip_duals(newprob.ub)
            _is_stripped(newprob.ub, s) || return nothing
            s
        else
            newprob.ub
        end
        newprob = _with_bounds(newprob, lb, ub)
    end
    if hasfield(typeof(newprob.f), :resid_prototype) && newprob.f.resid_prototype !== nothing
        d_rp = _dual_zero(newprob.f.resid_prototype)
        d_rp isa _UnorderableDual && return nothing
        if d_rp isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_rp))
            rp = _strip_duals(newprob.f.resid_prototype)
            _is_stripped(newprob.f.resid_prototype, rp) || return nothing
            f_rp = newprob.f
            newprob = _set_f(newprob, @set f_rp.resid_prototype = rp)
        end
    end
    if hasfield(typeof(newprob.f), :jac_prototype) && newprob.f.jac_prototype !== nothing
        old_jp = newprob.f.jac_prototype
        d_jp = _dual_zero(old_jp)
        d_jp isa _UnorderableDual && return nothing
        if d_jp isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_jp))
            jp = _strip_duals(old_jp)
            _is_stripped(old_jp, jp) || return nothing
            f_jp = newprob.f
            same_sp = hasfield(typeof(f_jp), :sparsity) && f_jp.sparsity === old_jp
            f_jp = @set f_jp.jac_prototype = jp
            same_sp && (f_jp = @set f_jp.sparsity = jp)
            newprob = _set_f(newprob, f_jp)
        end
    end
    if hasfield(typeof(newprob.f), :sparsity) && newprob.f.sparsity isa AbstractMatrix
        d_sp = _dual_zero(newprob.f.sparsity)
        d_sp isa _UnorderableDual && return nothing
        if d_sp isa Dual && (!(d_outer isa Dual) || _same_tag(d_outer, d_sp))
            sp = _strip_duals(newprob.f.sparsity)
            _is_stripped(newprob.f.sparsity, sp) || return nothing
            f_sp = newprob.f
            newprob = _set_f(newprob, @set f_sp.sparsity = sp)
        end
    end
    return newprob
end

@inline _has_tag_duals(::Dual{T}, ::Dual{T}) where {T} = true
@inline _has_tag_duals(::Dual{T}, u0::AbstractArray{<:Dual{T}}) where {T} = true
@inline function _has_tag_duals(::Dual{T}, u0::AbstractArray) where {T}
    _static_dual_type(u0) === Nothing && return false
    return any(x -> x isa Dual{T}, u0)
end
@inline _has_tag_duals(::Dual, _) = false

struct _RetagAfter{F, V} end

# Check every nested ForwardDiff.Tag in `Dual` without short-circuiting so all inner
# tags have their `tagcount` assigned before `_fresh_retag_type` creates a fallback tag.
@inline function _inner_tags_precede(::Type{Dual{T, V, N}}, ::Type{T_out}) where {T, V, N, T_out}
    ok_self = T !== T_out
    ok_inner = _inner_tags_precede(V, T_out)
    ok_order = if T isa DataType && T <: ForwardDiff.Tag &&
            T_out isa DataType && T_out <: ForwardDiff.Tag
        D_prom = _safe_promote_dual(Dual{T, Float64, 1}, Dual{T_out, Float64, 1})
        D_prom !== _UnorderableDual && D_prom <: Dual{T_out}
    else
        true
    end
    return ok_self & ok_inner & ok_order
end
@inline _inner_tags_precede(::Type, ::Type) = true

@noinline function _fresh_retag_type(fn::F, ::Type{V}) where {F, V}
    return typeof(ForwardDiff.Tag(_RetagAfter{F, V}(), V))
end

@inline function _safe_retag_type(fn, ::Type{V}) where {V}
    T_retag = typeof(ForwardDiff.Tag(fn, V))
    _inner_tags_precede(V, T_retag) && return T_retag
    return _fresh_retag_type(fn, V)
end

_has_dual_tag(tag, ::Type{Dual{T, V, N}}) where {T, V, N} =
    tag === T || _has_dual_tag(tag, V)
_has_dual_tag(_, ::Type) = false

_dual_tag_depth(tag, ::Type{Dual{T, V, N}}) where {T, V, N} =
    (tag === T ? 1 : 0) + _dual_tag_depth(tag, V)
_dual_tag_depth(_, ::Type) = 0

_extract_tag_partial(::Type{T}, x::Dual{T, V, N}, j::Int) where {T, V, N} =
    N == 0 ? _safe_zero_val(ForwardDiff.value(x)) : ForwardDiff.partials(x, j)
function _extract_tag_partial(::Type{T}, x::Dual{S, W, M}, j::Int) where {T, S, W, M}
    v_out = _extract_tag_partial(T, ForwardDiff.value(x), j)
    return _SafeDualPair{S}()(
        v_out,
        _make_partials(
            typeof(v_out),
            ntuple(k -> _extract_tag_partial(T, ForwardDiff.partials(x, k), j), Val(M)),
        ),
    )
end
_extract_tag_partial(::Type, x::Real, j::Int) = zero(x)

_partial_for_tag(::Dual{T}, x::Dual{T, V, N}, j::Int) where {T, V, N} =
    N == 0 ? _safe_zero_val(ForwardDiff.value(x)) : ForwardDiff.partials(x, j)
function _partial_for_tag(d::Dual{T, V}, x::Dual{S}, j::Int) where {T, V, S}
    has_t = _is_concrete_dual_type(typeof(x)) ? _has_dual_tag(T, typeof(x)) :
        _val_dual_tag_depth(T, x) > 0
    has_t || return (_is_concrete_num_type(V) ? zero(V) : _safe_zero_val(ForwardDiff.value(d)))
    return _extract_tag_partial(T, x, j)
end
_partial_for_tag(d::Dual{T, V}, x, j::Int) where {T, V} =
    _is_concrete_num_type(V) ? zero(V) : _safe_zero_val(ForwardDiff.value(d))
