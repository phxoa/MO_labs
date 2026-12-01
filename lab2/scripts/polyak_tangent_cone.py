"""Full tangent-cone Polyak experiment on the final lab3 datasets."""
import numpy as np
from scipy.optimize import minimize
from scripts.final_comparison_lab3 import build_oracle, reference_solution, feasible_projection, TOL, MAX_ITER

def direction(oracle, x, g, active_tol=1e-10):
    # Scale return normal for numerical conditioning.
    b = oracle.b / np.linalg.norm(oracle.b)
    bounds = [(0 if v <= active_tol else None,
               0 if v >= oracle.w_max-active_tol else None) for v in x]
    cons = [{"type":"eq","fun":lambda p:p.sum(),"jac":lambda p:np.ones_like(p)}]
    if (oracle.ret(x)-oracle.r_min)/np.linalg.norm(oracle.b) <= active_tol:
        cons.append({"type":"ineq","fun":lambda p:b@p,"jac":lambda p:b})
    scale = np.linalg.norm(g)
    if scale == 0:
        return np.zeros_like(g)
    h = g/scale
    res = minimize(lambda p:.5*np.dot(p+h,p+h), np.zeros_like(g),
                   jac=lambda p:p+h, bounds=bounds, constraints=cons,
                   method="SLSQP", options={"ftol":1e-14,"maxiter":200})
    if not res.success:
        raise RuntimeError(res.message)
    return res.x*scale

def run(oracle, x0, star, max_iter=MAX_ITER):
    L = np.linalg.eigvalsh(oracle.A)[-1]
    x = x0.copy()
    gstar = oracle.grad(star)
    max_viol = 0.
    for k in range(max_iter+1):
        g = oracle.grad(x)
        pg = np.linalg.norm(x-feasible_projection(x-g/L,oracle))*L
        if pg <= TOL or k == max_iter:
            break
        p = direction(oracle,x,g)
        d = x-star
        # Exact quadratic expansion, avoids subtracting nearly equal objectives.
        gap = float(gstar@d + .5*d@oracle.A@d)
        pp = float(p@p)
        if pp <= 0 or gap <= 0:
            break
        x = feasible_projection(x+(gap/pp)*p,oracle)
        max_viol = max(max_viol,oracle.violations(x)["max"])
    return dict(iterations=k, pg_norm=float(pg), converged=bool(pg<=TOL),
                gap=float(oracle.f(x)-oracle.f(star)), max_violation=float(max_viol))

def main():
    for n in (12,50):
        oracle = build_oracle(n)
        star,_ = reference_solution(oracle)
        x0 = feasible_projection(np.full(n,1/n),oracle)
        print(n,run(oracle,x0,star),flush=True)

if __name__=="__main__":
    main()
