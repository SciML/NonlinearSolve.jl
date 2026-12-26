using NonlinearSolveBase, SciMLBase, ADTypes, ForwardDiff, SparseArrays,
    SparseMatrixColorings, Test

f!(du, u, p) = (du .= 2 .* u .^ 2; nothing)
function analytic_jac!(J, u, p)
    nonzeros(J) .= 4 .* u
    return nothing
end

stats() = SciMLBase.NLStats(0, 0, 0, 0, 0)
diagonal_prototype() = sparse([1, 2], [1, 2], [0.0, 0.0])

function test_jacobian_cache(nf)
    prob = NonlinearProblem(nf, [1.0, 2.0], nothing)
    fu = copy(prob.u0)
    f!(fu, prob.u0, prob.p)
    cache = NonlinearSolveBase.construct_jacobian_cache(
        prob, nothing, nf, fu; stats = stats(), autodiff = AutoForwardDiff(),
        linsolve = nothing
    )
    return fu, cache
end

@testset "in-place AD evaluation uses a private residual" begin
    for (case, prototype) in (("dense", nothing), ("sparse", diagonal_prototype()))
        @testset "$case" begin
            nf = if prototype === nothing
                NonlinearFunction{true}(f!)
            else
                NonlinearFunction{true}(f!; jac_prototype = prototype)
            end
            fu, cache = test_jacobian_cache(nf)
            @test cache.fu !== fu
            J = cache([3.0, 4.0])
            @test fu == [2.0, 8.0]
            @test Matrix(J) == [12.0 0.0; 0.0 16.0]
            if prototype !== nothing
                @test cache.autodiff isa AutoSparse
                @test J isa SparseMatrixCSC
            end
        end
    end
end

@testset "analytic sparse Jacobian reuses the residual prototype" begin
    nf = NonlinearFunction{true}(
        f!; jac = analytic_jac!, jac_prototype = diagonal_prototype()
    )
    fu, cache = test_jacobian_cache(nf)
    @test cache.fu === fu
    J = cache([3.0, 4.0])
    @test fu == [2.0, 8.0]
    @test J isa SparseMatrixCSC
    @test Matrix(J) == [12.0 0.0; 0.0 16.0]
end
