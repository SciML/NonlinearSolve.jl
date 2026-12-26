using NonlinearSolveBase, Test

r = NonlinearSolveBase.DescentResult(; δu = [1.0])
D, U, E = typeof(r).parameters[1:3]
read_extras(d::NonlinearSolveBase.DescentResult{D, U, E}) where {D, U, E <: NamedTuple} = d.extras
@test NonlinearSolveBase.DescentResult{D, U, E} === typeof(r)
@test r isa NonlinearSolveBase.DescentResult{D, U, E}
@test read_extras(r) == NamedTuple()
@test r.success === true
@test r.linsolve_success === true
r5 = NonlinearSolveBase.DescentResult([1.0], missing, true, true, (;))
@test typeof(r5) === typeof(r)
