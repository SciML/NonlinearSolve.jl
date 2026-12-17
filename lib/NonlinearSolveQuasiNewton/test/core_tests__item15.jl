using NonlinearSolveQuasiNewton
using NonlinearSolveBase: NonlinearSolveBase
using SciMLBase: SciMLBase, NonlinearProblem, init, solve
using LinearAlgebra: Diagonal, I, diag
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

@testset "LimitedMemoryBroyden CPU reinit keeps the low-rank history" begin
    u = zeros(4)
    fu = fill(0.5, 4)
    cache = init(
        NonlinearProblem(halfshift, u, zero(u)),
        LimitedMemoryBroyden(; threshold = Val(4))
    )
    J = cache.J
    # `idx == 0` makes the stored columns unreachable on the host, so a reinit does
    # not have to clear them (that clear is only needed for traced factors).
    for _ in 1:3
        J.U .= 1
        J.Vᵀ .= 1
        InternalAPI.solve!(cache.initialization_cache, fu, u, Val(true))
        @test J.idx == 0
        @test all(isone, J.U)
        @test all(isone, J.Vᵀ)
        @test J * ones(4) ≈ J.alpha .* ones(4)
    end
end
