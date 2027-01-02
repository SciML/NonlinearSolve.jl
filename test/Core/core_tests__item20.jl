using NonlinearSolve

u0_broken = [[0.2, 0.4], [0.6, 0.8]]
f(u, p) = u
prob = NonlinearProblem(f, u0_broken)
@test_throws SciMLBase.NonNumberEltypeError solve(prob)
