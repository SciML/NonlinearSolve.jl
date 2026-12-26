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

Replace every traced array or scalar reachable from `x` with a fresh copy so that no two
loop-carried paths share a traced value.
"""
function dealias_traced!(x)
    ReactantCore.within_compile() || return x
    scalar = typejoin(typeof(maybe_traced(false)), typeof(maybe_traced(0)))
    y = _dealias_traced!(x, scalar, IdDict())
    return _publish_dealiased!(x, y, scalar)
end

# Solver loops ignore the bang return, so a mutable root keeps identity when its
# const fields are unchanged and receives the dealiased non-const fields.
# Traced arrays and scalars are replaced by copies; publishing onto them would
# keep the original object and leave loop-carried aliases intact.
function _publish_dealiased!(x, y, scalar)
    (ismutable(x) && y !== x && !(x isa Base.RefValue)) || return y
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

function _all_fields_defined(x, names)
    for name in names
        isdefined(x, name) || return false
    end
    return true
end

function _clone_mutable_shell(x, names)
    if _all_fields_defined(x, names)
        vals = map(name -> getfield(x, name), names)
        cloned = try
            ConstructionBase.setproperties(x, NamedTuple{names}(vals))
        catch
            nothing
        end
        cloned !== nothing && cloned !== x && return cloned
    end
    return deepcopy(x)
end

function _defined_prefix_length(x, names)
    n = 0
    for name in names
        isdefined(x, name) || break
        n += 1
    end
    for i in (n + 1):length(names)
        isdefined(x, names[i]) && return 0
    end
    return n
end

function _rebuild_mutable(x, names, new_vals)
    if _all_fields_defined(x, names)
        return ConstructionBase.setproperties(x, NamedTuple{names}(new_vals))
    end
    n = _defined_prefix_length(x, names)
    n == 0 && return nothing
    prefix = ntuple(i -> new_vals[i], n)
    T = typeof(x)
    rebuilt = try
        T(prefix...)
    catch
        try
            ConstructionBase.constructorof(T)(prefix...)
        catch
            nothing
        end
    end
    rebuilt === nothing && return nothing
    for i in 1:n
        name = names[i]
        isconst(T, name) && continue
        value = new_vals[i]
        isdefined(rebuilt, name) && getfield(rebuilt, name) === value && continue
        setfield!(rebuilt, name, value)
    end
    return rebuilt
end

function _dealias_traced!(x, scalar, visited)
    x isa scalar && return oftype(x, x + zero(x))
    if x isa Array
        isbitstype(eltype(x)) && return x
        haskey(visited, x) && return visited[x]::typeof(x)
        result = copy(x)
        visited[x] = result
        for i in eachindex(x)
            isassigned(x, i) && (result[i] = _dealias_traced!(x[i], scalar, visited))
        end
        return result
    elseif x isa DenseArray
        eltype(x) <: scalar || return x
        return oftype(x, x .+ zero(eltype(x)))
    end
    (isbits(x) || x isa Union{Type, Module, AbstractString, Symbol}) && return x
    T = typeof(x)
    names = fieldnames(T)
    isempty(names) && return x
    if ismutable(x)
        haskey(visited, x) && return visited[x]::T
        if x isa Base.RefValue
            result = Ref{eltype(T)}()
            visited[x] = result
            isassigned(x) && (result[] = _dealias_traced!(x[], scalar, visited))
            return result
        end
        clone = _clone_mutable_shell(x, names)
        visited[x] = clone
        const_changed = false
        new_vals = map(names) do name
            isdefined(x, name) || return nothing
            field = getfield(x, name)
            value = _dealias_traced!(field, scalar, visited)
            if isconst(T, name)
                value !== field && (const_changed = true)
            elseif isdefined(clone, name)
                value !== getfield(clone, name) && setfield!(clone, name, value)
            else
                setfield!(clone, name, value)
            end
            return value
        end
        if const_changed
            rebuilt = _rebuild_mutable(x, names, new_vals)
            if rebuilt !== nothing
                clone = rebuilt
                visited[x] = clone
            end
        end
        return clone
    end
    fields = map(name -> getfield(x, name), names)
    values = map(field -> _dealias_traced!(field, scalar, visited), fields)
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
