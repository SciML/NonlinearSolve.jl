using SciMLJacobianOperators

using ADTypes, SciMLBase
using ForwardDiff, FiniteDiff, ReverseDiff, Zygote, Tracker
using SciMLJacobianOperators

# Conditionally import Enzyme only if not on Julia prerelease
if isempty(VERSION.prerelease) && VERSION < v"1.12"
    using Enzyme
end

reverse_ADs = [
    AutoZygote(),
    AutoTracker(),
    AutoReverseDiff(),
    AutoFiniteDiff(),
]
if isempty(VERSION.prerelease) && VERSION < v"1.12"
    push!(reverse_ADs, AutoEnzyme())
    push!(reverse_ADs, AutoEnzyme(; mode = Enzyme.Reverse))
end

forward_ADs = [
    AutoForwardDiff(),
    AutoFiniteDiff(),
]
if isempty(VERSION.prerelease) && VERSION < v"1.12"
    push!(forward_ADs, AutoEnzyme())
    push!(forward_ADs, AutoEnzyme(; mode = Enzyme.Forward))
end

prob = NonlinearProblem(
    NonlinearFunction{false}((u, p) -> u .^ 2 .- p .+ u[2] * u[1]), [1.0, 3.0], 2.0
)

analytic_jac(u, p) = [2 * u[1] + u[2] u[1]; u[2] 2 * u[2] + u[1]]
analytic_jvp(v, u, p) = analytic_jac(u, p) * v
analytic_vjp(v, u, p) = analytic_jac(u, p)' * v

states = ([0.1, 0.3], [0.2, 0.7], [0.6, 0.4], [0.9, 0.8])
directions = ([0.2, 0.8], [0.3, 0.4], [0.7, 0.6], [0.8, 0.1])

@testset "AutoDiff" begin
    @testset for jvp_autodiff in forward_ADs, vjp_autodiff in reverse_ADs

        jac_op = JacobianOperator(prob, [2.0, 3.0], prob.u0; jvp_autodiff, vjp_autodiff)

        @testset for u in states, v in directions

            sop = StatefulJacobianOperator(jac_op, u, prob.p)
            @test (sop * v) ≈ analytic_jvp(v, u, prob.p) atol = 1.0e-5
            @test (sop' * v) ≈ analytic_vjp(v, u, prob.p) atol = 1.0e-5

            normal_form_sop = sop' * sop
            JᵀJv = normal_form_sop * v
            J_analytic = analytic_jac(u, prob.p)
            JᵀJv_analytic = J_analytic' * J_analytic * v
            @test JᵀJv ≈ JᵀJv_analytic atol = 1.0e-5
        end
    end
end

prob = NonlinearProblem(
    NonlinearFunction{false}(
        (u, p) -> u .^ 2 .- p .+ u[2] * u[1];
        vjp = analytic_vjp, jvp = analytic_jvp
    ), [1.0, 3.0], 2.0
)

@testset "Analytic JVP/VJP" begin
    jac_op = JacobianOperator(prob, [2.0, 3.0], prob.u0)

    @testset for u in states, v in directions

        sop = StatefulJacobianOperator(jac_op, u, prob.p)
        @test (sop * v) ≈ analytic_jvp(v, u, prob.p) atol = 1.0e-5
        @test (sop' * v) ≈ analytic_vjp(v, u, prob.p) atol = 1.0e-5

        normal_form_sop = sop' * sop
        JᵀJv = normal_form_sop * v
        J_analytic = analytic_jac(u, prob.p)
        JᵀJv_analytic = J_analytic' * J_analytic * v
        @test JᵀJv ≈ JᵀJv_analytic atol = 1.0e-5
    end
end

prob = NonlinearProblem(
    NonlinearFunction{false}(
        (u, p) -> u .^ 2 .- p .+ u[2] * u[1];
        jac = analytic_jac
    ), [1.0, 3.0], 2.0
)

@testset "Analytic Jacobian" begin
    jac_op = JacobianOperator(prob, [2.0, 3.0], prob.u0)

    @testset for u in states, v in directions

        sop = StatefulJacobianOperator(jac_op, u, prob.p)
        @test (sop * v) ≈ analytic_jvp(v, u, prob.p) atol = 1.0e-5
        @test (sop' * v) ≈ analytic_vjp(v, u, prob.p) atol = 1.0e-5

        normal_form_sop = sop' * sop
        JᵀJv = normal_form_sop * v
        J_analytic = analytic_jac(u, prob.p)
        JᵀJv_analytic = J_analytic' * J_analytic * v
        @test JᵀJv ≈ JᵀJv_analytic atol = 1.0e-5
    end
end

rectangular_residual(u, p) = reshape(
    [u[1] + u[2], 2 * u[1] - u[2], u[1] - 3 * u[2]], 3, 1
)
rectangular_jacobian(u, p) = [1 1; 2 -1; 1 -3]
rectangular_u = [2.0, 1.0]
rectangular_fu = rectangular_residual(rectangular_u, nothing)
rectangular_prob = NonlinearLeastSquaresProblem(
    NonlinearFunction{false}(rectangular_residual; jac = rectangular_jacobian), rectangular_u
)

@testset "Rectangular Analytic Jacobian" begin
    jac_op = JacobianOperator(rectangular_prob, rectangular_fu, rectangular_u)
    sop = StatefulJacobianOperator(jac_op, rectangular_u, rectangular_prob.p)
    v = [3.0, 2.0]

    Jv = sop * v
    @test size(Jv) == size(rectangular_fu)
    @test Jv ≈ reshape(rectangular_jacobian(rectangular_u, nothing) * v, 3, 1)
end
