using NonlinearSolveQuasiNewton
using NonlinearSolveBase: NonlinearSolveBase
using SciMLBase: SciMLBase, NonlinearProblem, init, solve
using LinearAlgebra: Diagonal, I, diag, svd
using StaticArrays: SVector, SMatrix
using Test

const InternalAPI = NonlinearSolveBase.InternalAPI

halfshift(u, p) = u ./ 2 .- p  # the root is 2p
halfshift!(du, u, p) = (du .= u ./ 2 .- p)

# Textbook Broyden updates of the inverse Jacobian H, with ' the conjugate transpose.
good_update(H, du, dfu) = H + (du - H * dfu) * (du' * H) / (du' * H * dfu)
bad_update(H, du, dfu) = H + (du - H * dfu) * dfu' / (dfu' * dfu)

# Apply one update of the solver's rule to H, taking the previous residual to be zero.
function solver_update(alg, H, du, dfu)
    u = zero(du)
    cache = init(NonlinearProblem(halfshift, u, zero(u)), alg)
    rule = cache.update_rule_cache
    NonlinearSolveBase.reset_update_rule_state!(rule, zero(dfu))
    return InternalAPI.solve!(rule, H, dfu, u, du)
end

const H0 = ComplexF64[2 1im 0; 0.5 1 - 1im 0.25; -1im 0 3]
const du0 = ComplexF64[2im, 1 - 1im, 0.5 + 2im]
const dfu0 = ComplexF64[1im, 2, -1 + 1im]

@testset "dense secant equation: $(rule)" for (rule, reference) in (
        (:good_broyden, good_update), (:bad_broyden, bad_update),
    )
    alg = Broyden(; update_rule = Val(rule))
    @testset "$(typeof(du))" for (H, du, dfu) in (
            (copy(H0), copy(du0), copy(dfu0)),
            (SMatrix{3, 3}(H0), SVector{3}(du0), SVector{3}(dfu0)),
        )
        Hnew = solver_update(alg, copy(H), du, dfu)
        @test Hnew * dfu ≈ du
        @test Hnew ≈ reference(H, du, dfu)
    end
    @testset "scalar" begin
        Hnew = solver_update(alg, 1.0 + 2.0im, 2.0im, 1.0 + 1.0im)
        @test Hnew * (1.0 + 1.0im) ≈ 2.0im
    end
end

@testset "diagonal update is the diagonal of the dense update: $(rule)" for (rule, reference) in (
        (:good_broyden, good_update), (:bad_broyden, bad_update),
    )
    H = Diagonal(diag(H0))
    Hnew = solver_update(Broyden(; update_rule = Val(rule)), H, du0, dfu0)
    # The good rule's diagonal variant is the one selected by `Val(:diagonal)`.
    @test Hnew isa Diagonal
    @test diag(Hnew) ≈ diag(reference(Matrix(H), du0, dfu0))
end

@testset "LimitedMemoryBroyden secant equation" begin
    u = zeros(ComplexF64, 3)
    cache = init(
        NonlinearProblem(halfshift, u, zero(u)), LimitedMemoryBroyden(; threshold = Val(3))
    )
    rule = cache.update_rule_cache
    NonlinearSolveBase.reset_update_rule_state!(rule, zero(u))
    H = cache.J
    fu = zero(u)
    dense = H.alpha * Matrix{ComplexF64}(I, 3, 3)
    for (du, dfu) in ((du0, dfu0), (dfu0, [1.0 + 0im, -1im, 2]))
        fu = fu + dfu
        H = InternalAPI.solve!(rule, H, fu, u, du)
        dense = good_update(dense, du, dfu)
        @test H * dfu ≈ du
        @test H * dfu0 ≈ dense * dfu0
    end
end

@testset "LimitedMemoryBroyden at capacity: $method" for method in (
        :simple, :restart, :svd,
    )
    u = zeros(ComplexF64, 3)
    alg = LimitedMemoryBroyden(;
        threshold = 2, alpha = 2.0, reduction_method = Val(method),
        to_retain = method === :svd ? 1 : nothing
    )
    H = init(NonlinearProblem(halfshift, u, u), alg).J
    seed = H.alpha * Matrix{ComplexF64}(I, 3, 3)
    first = good_update(seed, du0, dfu0)
    full = good_update(first, dfu0, du0)
    solver_update(alg, H, du0, dfu0)
    solver_update(alg, H, dfu0, du0)
    @test H.idx == 2
    @test H * du0 ≈ full * du0

    du, dfu = reverse(du0), reverse(dfu0)
    solver_update(alg, H, du, dfu)
    if method === :simple
        # The original circular update uses the full operator, then overwrites column 1.
        expected = good_update(full, du, dfu) - (first - seed)
    else
        reduced = seed
        if method === :svd
            U, S, V = svd(full - seed)
            @test S[1] > S[2] > 1.0e-3
            reduced += S[1] * U[:, 1] * V[:, 1]'
        end
        expected = good_update(reduced, du, dfu)
        @test H * dfu ≈ du
        @test H.idx == (method === :restart ? 1 : 2)
    end
    for e in eachcol(Matrix{ComplexF64}(I, 3, 3))
        @test H * e ≈ expected * e
    end
end

@testset "complex solves reach the root: $(name)" for (name, alg) in (
        ("good_broyden", Broyden()),
        ("bad_broyden", Broyden(; update_rule = Val(:bad_broyden))),
        ("diagonal", Broyden(; update_rule = Val(:diagonal))),
        ("limited memory", LimitedMemoryBroyden(; threshold = Val(1))),
    )
    @testset "$(T)" for (T, p) in ((Float64, 2.0), (ComplexF64, 2.0im))
        for prob in (
                NonlinearProblem(halfshift, zero(T), p),
                NonlinearProblem(halfshift, zeros(T, 1), [p]),
                NonlinearProblem(halfshift!, zeros(T, 1), [p]),
                NonlinearProblem(halfshift, zero(SVector{1, T}), SVector(p)),
            )
            sol = solve(prob, alg; maxiters = 10)
            @test SciMLBase.successful_retcode(sol)
            @test all(sol.u .≈ 2p)
        end
    end
end
