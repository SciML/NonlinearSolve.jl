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
    return _dealias_traced!(x, scalar, IdDict())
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
        if x isa Ref && !(x isa AbstractArray)
            result = Ref{eltype(T)}()
            visited[x] = result
            isassigned(x) && (result[] = _dealias_traced!(x[], scalar, visited))
            return result
        end
        has_const = any(name -> isconst(T, name), names)
        if !has_const
            visited[x] = x
            for name in names
                isdefined(x, name) || continue
                field = getfield(x, name)
                value = _dealias_traced!(field, scalar, visited)
                value !== field && setfield!(x, name, value)
            end
            return x
        end
        const_changed = false
        init_vals = map(names) do name
            if isdefined(x, name) && isconst(T, name)
                field = getfield(x, name)
                value = _dealias_traced!(field, scalar, visited)
                value !== field && (const_changed = true)
                return value
            end
            return isdefined(x, name) ? getfield(x, name) : nothing
        end
        result = const_changed ? ConstructionBase.setproperties(x, NamedTuple{names}(init_vals)) : x
        visited[x] = result
        for name in names
            (isdefined(x, name) && !isconst(T, name)) || continue
            field = getfield(x, name)
            value = _dealias_traced!(field, scalar, visited)
            value !== getfield(result, name) && setfield!(result, name, value)
        end
        return result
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
