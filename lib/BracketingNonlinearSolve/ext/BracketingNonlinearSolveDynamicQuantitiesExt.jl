module BracketingNonlinearSolveDynamicQuantitiesExt

using BracketingNonlinearSolve: BracketingNonlinearSolve
using DynamicQuantities: UnionAbstractQuantity, AbstractSymbolicDimensions, dimension,
    uexpand, ustrip

# A quantity in SI units. DynamicQuantities 1.0 defines `uexpand` for symbolic units only.
si(q::UnionAbstractQuantity{<:Any, <:AbstractSymbolicDimensions}) = uexpand(q)
si(q::UnionAbstractQuantity) = q

# The type of a DynamicQuantities value does not carry its dimension, so promotion cannot
# tell whether a tolerance and a residual compare. When `abstol` has the dimension of the
# residual, it keeps its physical size: a residual in symbolic units (e.g. `us"km"`, whose
# numeric value is in km) gets the tolerance in those units, so 1e-8 m becomes 1e-11 km and
# not 1e-8 km. Otherwise (e.g. x in m and f in N) the SI value of `abstol` is used in the
# units of the residual. `oneunit` keeps the dimension and the quantity type of `fx`. The
# value keeps the precision of `abstol`, which may differ from that of the residual.
function BracketingNonlinearSolve.Impl.residual_tolerance(
        abstol::UnionAbstractQuantity, fx::UnionAbstractQuantity
    )
    tol = si(abstol)
    unit = oneunit(abs(fx))
    scale = si(unit) # One unit of the residual, in SI units
    if dimension(tol) == dimension(scale)
        return (ustrip(tol) / ustrip(scale)) * unit
    end
    return ustrip(tol) * unit
end

# A plain residual: the SI value of the tolerance
function BracketingNonlinearSolve.Impl.residual_tolerance(abstol::UnionAbstractQuantity, fx)
    return ustrip(si(abstol))
end

# A plain tolerance with a residual with units: the tolerance in the units of the residual
function BracketingNonlinearSolve.Impl.residual_tolerance(abstol, fx::UnionAbstractQuantity)
    return abstol * oneunit(abs(fx))
end

end
