# Support for running the solver loops under `Reactant.@compile`/`@jit`. Outside a
# Reactant compilation `ReactantCore.within_compile()` is a compile-time `false`, so every
# helper here folds away on the ordinary Julia path.

"""
    within_compile()

Return `true` while Reactant is compiling a traced program and `false` otherwise.
"""
within_compile() = ReactantCore.within_compile()

"""
    maybe_traced(x)

Return `x` promoted to a traced scalar when called during a Reactant compilation and `x`
itself otherwise.
"""
maybe_traced(x) = ReactantCore.within_compile() ? ReactantCore.promote_to_traced(x) : x

"""
    dealias_traced!(x)

Copy traced arrays and scalars reachable from `x` so independent loop-carried paths
have separate values. Cyclic references retain their links. Subgraphs with no traced
descendants are returned unchanged. If a mutable type has no
constructor that can restore its const fields, those fields use the alias relationships
of `deepcopy`.
"""
function dealias_traced!(x)
    ReactantCore.within_compile() || return x
    scalar = typejoin(typeof(maybe_traced(false)), typeof(maybe_traced(0)))
    scan = _TracedScan(IdDict{Any, Bool}(), IdDict{Any, Int}(), Any[], Bool[], 0)
    _, traced = _scan_traced!(x, scalar, scan)
    traced || return x
    copies = _DealiasCopies(IdDict{Any, _DealiasCopy}(), _DealiasCopy[])
    y = _dealias_traced!(x, scalar, copies, scan.has_traced)
    haskey(copies.by_source, x) && return y
    return _publish_dealiased!(x, y, scalar)
end

_is_scalar_ref(x) = false
_is_scalar_ref(x::Ref{T}) where {T} = x isa typeof(Ref{T}())

# Solver loops ignore the bang return, so a mutable root keeps identity when its
# const fields are unchanged and receives the dealiased non-const fields.
# Traced arrays and scalars are replaced by copies; publishing onto them would
# keep the original object and leave loop-carried aliases intact.
function _publish_dealiased!(x, y, scalar)
    (ismutable(x) && y !== x && !_is_scalar_ref(x)) || return y
    (x isa AbstractArray || x isa scalar) && return y
    T = typeof(x)
    names = fieldnames(T)
    for name in names
        isconst(T, name) || continue
        isdefined(x, name) && isdefined(y, name) || return y
        getfield(x, name) === getfield(y, name) || return y
    end
    for name in names
        (isdefined(y, name) && !isconst(T, name)) || continue
        setfield!(x, name, getfield(y, name))
    end
    return x
end

function _matches_mutable_shell(x::T, candidate::T, names, values) where {T}
    for (name, value) in zip(names, values)
        if !isdefined(x, name)
            isdefined(candidate, name) && return false
        elseif isconst(T, name)
            isdefined(candidate, name) && getfield(candidate, name) === value || return false
        end
    end
    return true
end

function _construct_mutable_shell(x::T, names, values) where {T}
    prefix = findfirst(name -> !isdefined(x, name), names)
    n = prefix === nothing ? length(names) : prefix - 1
    last_const = findlast(name -> isconst(T, name), names)
    min_fields = last_const === nothing ? n : min(last_const, n)
    constructor = ConstructionBase.constructorof(T)
    for count in n:-1:min_fields
        args = ntuple(i -> values[i], count)
        for build in (constructor, T)
            applicable(build, args...) || continue
            candidate = try
                build(args...)
            catch err
                # A constructor may validate concrete values using scalar indexing.
                err isa ErrorException && startswith(err.msg, "Scalar indexing is disallowed.") || rethrow()
                continue
            end
            candidate isa T && candidate !== x || continue
            _matches_mutable_shell(x, candidate, names, values) && return candidate
        end
    end
    return deepcopy(x)
end

mutable struct _DealiasCopy
    source::Any
    value::Any
    depth::Int
    cyclic::Bool
end

struct _DealiasCopies
    by_source::IdDict{Any, _DealiasCopy}
    stack::Vector{_DealiasCopy}
end

function _start_dealias_copy!(copies, x, value)
    entry = _DealiasCopy(x, value, length(copies.stack) + 1, false)
    copies.by_source[x] = entry
    push!(copies.stack, entry)
    return entry
end

function _finish_dealias_copy!(copies, entry)
    pop!(copies.stack)
    entry.depth = 0
    # Retain completed copies only for objects that participate in a cycle.
    entry.cyclic || delete!(copies.by_source, entry.source)
    return entry.value
end

function _reuse_dealias_copy!(copies, entry)
    entry.depth == 0 && return entry.value
    for i in entry.depth:length(copies.stack)
        copies.stack[i].cyclic = true
    end
    if entry.value === nothing
        # A const field needs a back reference before its containing shell exists.
        cycle = view(copies.stack, entry.depth:length(copies.stack))
        values = deepcopy(map(frame -> frame.source, cycle))
        for (frame, value) in zip(cycle, values)
            frame.value = value
        end
    end
    return entry.value
end

mutable struct _TracedScan
    has_traced::IdDict{Any, Bool}
    on_stack::IdDict{Any, Int}
    stack_objs::Vector{Any}
    stack_traced::Vector{Bool}
    next_index::Int
end

function _is_traced_leaf(x, scalar)
    return x isa scalar || (x isa DenseArray && !(x isa Array) && eltype(x) <: scalar)
end

function _is_host_leaf(x, scalar)
    if x isa Array
        return isbitstype(eltype(x))
    elseif x isa DenseArray
        return !(eltype(x) <: scalar)
    end
    return isbits(x) || x isa Union{Type, Module, AbstractString, Symbol} ||
        isempty(fieldnames(typeof(x)))
end

# Tarjan SCC reachability marks every reachable object with a traced descendant.
function _scan_traced!(x, scalar, scan::_TracedScan)
    _is_traced_leaf(x, scalar) && return 0, true
    _is_host_leaf(x, scalar) && return 0, false
    cached = get(scan.has_traced, x, nothing)
    cached !== nothing && return 0, cached
    stack_idx = get(scan.on_stack, x, 0)
    stack_idx != 0 && return stack_idx, false

    idx = scan.next_index += 1
    low = idx
    traced = false
    scan.on_stack[x] = idx
    push!(scan.stack_objs, x)
    stack_pos = length(scan.stack_objs)
    push!(scan.stack_traced, false)

    if x isa Array
        for i in eachindex(x)
            isassigned(x, i) || continue
            child_low, child_traced = _scan_traced!(x[i], scalar, scan)
            if child_low != 0 && child_low < low
                low = child_low
            end
            traced |= child_traced
        end
    else
        for i in 1:nfields(x)
            isdefined(x, i) || continue
            child_low, child_traced = _scan_traced!(getfield(x, i), scalar, scan)
            if child_low != 0 && child_low < low
                low = child_low
            end
            traced |= child_traced
        end
    end

    scan.stack_traced[stack_pos] = traced
    if low == idx
        scc_traced = traced
        for i in stack_pos:length(scan.stack_objs)
            scc_traced |= scan.stack_traced[i]
        end
        while length(scan.stack_objs) >= stack_pos
            obj = pop!(scan.stack_objs)
            pop!(scan.stack_traced)
            delete!(scan.on_stack, obj)
            scan.has_traced[obj] = scc_traced
        end
        return 0, scc_traced
    end
    return low, traced
end

function _dealias_traced!(x, scalar, copies, has_traced)
    x isa scalar && return oftype(x, x + zero(x))
    if x isa Array
        get(has_traced, x, false) || return x
        haskey(copies.by_source, x) && return _reuse_dealias_copy!(copies, copies.by_source[x])::typeof(x)
        entry = _start_dealias_copy!(copies, x, copy(x))
        for i in eachindex(x)
            isassigned(x, i) || continue
            value = _dealias_traced!(x[i], scalar, copies, has_traced)
            entry.value[i] = value
        end
        return _finish_dealias_copy!(copies, entry)::typeof(x)
    elseif x isa DenseArray
        eltype(x) <: scalar || return x
        return oftype(x, x .+ zero(eltype(x)))
    end
    get(has_traced, x, false) || return x
    T = typeof(x)
    names = fieldnames(T)
    if ismutable(x)
        haskey(copies.by_source, x) && return _reuse_dealias_copy!(copies, copies.by_source[x])::T
        if _is_scalar_ref(x)
            entry = _start_dealias_copy!(copies, x, Ref{eltype(T)}())
            if isassigned(x)
                value = _dealias_traced!(x[], scalar, copies, has_traced)
                entry.value[] = value
            end
            return _finish_dealias_copy!(copies, entry)::T
        end

        entry = _start_dealias_copy!(copies, x, nothing)
        values = map(names) do name
            isdefined(x, name) || return nothing
            field = getfield(x, name)
            return isconst(T, name) ? _dealias_traced!(field, scalar, copies, has_traced) : field
        end
        if entry.value === nothing
            entry.value = _construct_mutable_shell(x, names, values)
        end
        for name in names
            (isdefined(x, name) && !isconst(T, name)) || continue
            value = _dealias_traced!(getfield(x, name), scalar, copies, has_traced)
            setfield!(entry.value, name, value)
        end
        return _finish_dealias_copy!(copies, entry)::T
    end
    fields = map(name -> getfield(x, name), names)
    values = map(field -> _dealias_traced!(field, scalar, copies, has_traced), fields)
    values === fields && return x
    x isa Tuple && return values
    x isa NamedTuple && return NamedTuple{names}(values)
    return ConstructionBase.setproperties(x, NamedTuple{names}(values))
end

"""
    select(cond, a, b)

`ifelse(cond, a, b)` that also works when `cond` is a traced scalar and `a`, `b` are
arrays, in which case the selection is elementwise.
"""
select(cond::Bool, a, b) = ifelse(cond, a, b)
select(cond, a, b) = a isa AbstractArray ? ifelse.(cond, a, b) : ifelse(cond, a, b)
