using NonlinearSolveFirstOrder
using ForwardDiff, SparseArrays

function diffusion!(r, u, p)
    n = length(u)
    for i in 1:n
        left = i > 1 ? u[i - 1] : zero(eltype(u))
        right = i < n ? u[i + 1] : zero(eltype(u))
        r[i] = p[1] * (left - 2u[i] + right) - p[2] * u[i]^3 + 1
    end
    return nothing
end

n = 8
q = [2.0, 0.5]
pattern = spdiagm(-1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1))

@testset "$alg" for alg in (NewtonRaphson, TrustRegion)
    loss(p, f) = sum(abs2, solve(NonlinearProblem(f, zeros(n), p), alg(); abstol = 1.0e-10).u)
    dense = NonlinearFunction(diffusion!)
    reference = ForwardDiff.gradient(q -> loss(q, dense), q)

    # The duals of a structured `p` reach the state, the prototype has none.
    f = NonlinearFunction(diffusion!; jac_prototype = pattern)
    @test ForwardDiff.gradient(q -> loss(Tuple(q), f), q) ≈ reference rtol = 1.0e-6

    # The state is stripped of its duals, the prototype still has them.
    gradient = ForwardDiff.gradient(q) do q
        f = NonlinearFunction(diffusion!; jac_prototype = eltype(q).(pattern))
        loss(q, f)
    end
    @test gradient ≈ reference rtol = 1.0e-6
end
