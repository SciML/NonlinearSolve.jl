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
