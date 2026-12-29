using NonlinearSolve, SciMLBase

# Issue #1396: the default ArcLengthContinuation's first step jumped onto a different
# branch and still returned Success. Logit QRE of a 3-player, 2-strategy game; the
# branch through u0 ends at σ.(100 .* u) ≈ [0.8183, 0.1340, 0.1362] (independently
# confirmed by a fine-step tangent run and by LogitNash.jl).
A = (
    [0.7 -2.4; 0.5 -0.1;;; 0.8 1.2; 0.0 0.8],
    [-1.1 0.3; 0.0 -0.6;;; 0.5 -0.1; -0.8 1.0],
    [-0.6 -1.1; 0.1 1.1;;; 0.7 -0.8; 0.1 -1.0],
)
σ(x) = 1 / (1 + exp(-x))
function H(u, A, λ)
    q = σ.(λ .* u)
    p = [(1 - q[i], q[i]) for i in 1:3]
    gap(i) = sum(
        A[i][s...] * (s[i] == 2 ? 1 : -1) * prod(p[j][s[j]] for j in 1:3 if j != i)
            for s in Iterators.product(1:2, 1:2, 1:2)
    )
    return u .- [gap(i) for i in 1:3]
end

u0 = -H(zeros(3), A, 0.0)
prob = HomotopyProblem(H, u0, A; λspan = (0.0, 100.0))
expected = [0.8183037300162743, 0.13403244356815447, 0.13617297476984633]

for predictor in (:secant, :tangent)
    sol = solve(prob, ArcLengthContinuation(; predictor))
    @test SciMLBase.successful_retcode(sol)
    @test σ.(100 .* sol.u) ≈ expected atol = 1.0e-6
end

# Two separated simple roots: the residual at the target is zero on either branch, so
# only the first-step safeguard keeps the solver on the branch through the anchor.
λboot = 0.01 / sqrt(0.5)
g(λ) = -expm1(-16 * log(2.5) * (λ / λboot)^4)
sep(y) = 1 + 2 * y * (1 - y)
H2(u, p, λ) = [(only(u) - g(λ)) * (only(u) - g(λ) + sep(g(λ)))]
prob2 = HomotopyProblem(H2, [0.0]; λspan = (0.0, 1.0))
for predictor in (:secant, :tangent)
    sol = solve(prob2, ArcLengthContinuation(; predictor))
    @test SciMLBase.successful_retcode(sol)
    @test abs(only(sol.u) - 1) < 1.0e-7
end

# Configured step controls are honoured: an explicit small first step with a larger
# min_ds must not be raised onto the neighbouring branch.
H3(u, p, λ) = [(only(u) - λ) * (only(u) - λ + 0.05 / sqrt(0.5))]
prob3 = HomotopyProblem(H3, [0.0]; λspan = (0.0, 1.0))
for predictor in (:secant, :tangent)
    alg = ArcLengthContinuation(;
        predictor, initial_step_factor = 0.01, min_ds = 0.05, max_step_factor = 0.1
    )
    sol = solve(prob3, alg)
    @test SciMLBase.successful_retcode(sol)
    @test only(sol.u) ≈ 1 atol = 1.0e-7
end

# With growth disabled (expand_factor = 1) the configured step is kept for the whole
# run, so a straight branch still reaches the target within a small step budget.
H4(u, p, λ) = [only(u) - λ]
prob4 = HomotopyProblem(H4, [0.0]; λspan = (0.0, 1.0))
for predictor in (:secant, :tangent)
    sol = solve(prob4, ArcLengthContinuation(; predictor, expand_factor = 1.0, maxsteps = 12))
    @test SciMLBase.successful_retcode(sol)
    @test only(sol.u) ≈ 1 atol = 1.0e-7
end
