linear_f(u, p) = u .- p
quadratic_f(u, p) = u .* u .- p
quadratic_f!(du, u, p) = (du .= u .* u .- p)
quadratic_f2(u, p) = @. p[1] * u * u - p[2]

# With the derivative, for `NewtonBisection`
linear_fn = IntervalNonlinearFunction(linear_f; jac = (u, p) -> one(u))
quadratic_fn = IntervalNonlinearFunction(quadratic_f; jac = (u, p) -> 2u)
quadratic_fn2 = IntervalNonlinearFunction(quadratic_f2; jac = (u, p) -> 2 * p[1] * u)
