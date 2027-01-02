module NonlinearSolveBaseGPUArraysCoreExt

using GPUArraysCore: AbstractGPUMatrix
using LinearAlgebra: checksquare, diagind, isdiag, pinv

using NonlinearSolveBase: Utils

# `pinv(A)`, with the diagonal case (the usual initial Jacobian) written out. The one in
# LinearAlgebra on Julia 1.14 broadcasts a closure over a type, which GPU kernels reject;
# this closure captures the zero instead.
function Utils.linsolve_identity!!(::Nothing, A::AbstractGPUMatrix{T}) where {T}
    n = checksquare(A)
    isdiag(A) || return pinv(A)
    d = view(A, diagind(A))
    tol = eps(real(float(one(T)))) * n * maximum(abs, d; init = zero(real(T)))
    z = zero(inv(oneunit(T)) / sqrt(one(T) + one(T)))
    A_inv = fill!(similar(A, typeof(z)), z)
    view(A_inv, diagind(A_inv)) .= (x -> abs(x) > tol ? pinv(x) : z).(d)
    return A_inv
end

end
