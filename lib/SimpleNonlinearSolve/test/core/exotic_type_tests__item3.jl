using SciMLBase, SimpleNonlinearSolve, Test

struct StrictFloat64 <: AbstractFloat
    value::Float64
    StrictFloat64(value::Float64) = new(value)
end

StrictFloat64(x::StrictFloat64) = x
StrictFloat64(x::Integer) = StrictFloat64(Float64(x))
Base.abs(x::StrictFloat64) = StrictFloat64(abs(x.value))
Base.:-(x::StrictFloat64, y::StrictFloat64) = StrictFloat64(x.value - y.value)
Base.:/(x::StrictFloat64, y::StrictFloat64) = StrictFloat64(x.value / y.value)
Base.:(==)(x::StrictFloat64, y::StrictFloat64) = x.value == y.value
Base.:(<=)(x::StrictFloat64, y::StrictFloat64) = x.value <= y.value

f = NonlinearFunction{false}(
    (u, p) -> u - StrictFloat64(2.0); jac = (u, p) -> StrictFloat64(1.0)
)
prob = NonlinearProblem(f, StrictFloat64(3.0))
tol = StrictFloat64(0.01)
sol = solve(prob, SimpleNewtonRaphson(); abstol = tol, reltol = tol)
@test sol.retcode == ReturnCode.Success
@test sol.u === StrictFloat64(2.0)
@test sol.resid === StrictFloat64(0.0)
