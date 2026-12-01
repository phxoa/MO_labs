"""Run from lab2: python -m scripts.compare_projected_polyak.
Separate diagnostic; does not overwrite the original lab3-final results.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scripts.final_comparison_lab3 import (
    build_oracle, reference_solution, run_method, feasible_projection, TOL, MAX_ITER,
)

def reference_bounds(oracle, w):
    g = oracle.grad(w)
    # Convexity: f(y) >= f(w) + g @ (y-w).
    lp = linprog(g, A_ub=-oracle.b[None, :], b_ub=[-oracle.r_min],
                 A_eq=np.ones((1, oracle.dim)), b_eq=[1.0],
                 bounds=[(0, oracle.w_max)] * oracle.dim, method="highs")
    if not lp.success:
        raise RuntimeError(lp.message)
    upper = float(oracle.f(w))
    return upper + float(lp.fun - g @ w), upper

def polyak(oracle, x0, f_star, variant, tol=TOL, max_iter=MAX_ITER):
    L = float(np.linalg.eigvalsh(oracle.A)[-1])
    eta_ref = 1 / L
    x = x0.copy()
    history = []
    max_violation = oracle.violations(x)["max"]
    for k in range(max_iter + 1):
        g = oracle.grad(x)
        pg = np.linalg.norm(x - feasible_projection(x - eta_ref*g, oracle))*L
        gap = float(oracle.f(x) - f_star)
        d = g - g.mean() if variant == "budget_tangent" else g
        gg = float(d @ d)
        raw = max(gap, 0.0)/gg if gg > 0 else 0.0
        eta = float(np.clip(raw, .01*eta_ref, 1000*eta_ref)) if variant == "clipped" else raw
        history.append(dict(iteration=k, gap=gap, pg_norm=pg, grad_norm=np.linalg.norm(g),
                            direction_norm=np.sqrt(gg), raw_eta=raw, eta=eta,
                            eta_over_gd=eta/eta_ref))
        if pg <= tol or k == max_iter:
            break
        if eta <= 0:
            break
        x = feasible_projection(x - eta*d, oracle)
        max_violation = max(max_violation, oracle.violations(x)["max"])
        if not oracle.is_feasible(x, 1e-8):
            raise RuntimeError("Infeasible iterate")
    return dict(iterations=k, converged=bool(pg <= tol), pg_norm=pg,
                gap=gap, max_violation=max_violation), history

def main():
    out = Path(__file__).resolve().parents[1]/"results"/"polyak_diagnostic"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dim in (12, 50):
        oracle = build_oracle(dim, 0)
        w_star, ref_pg = reference_solution(oracle)
        lower, upper = reference_bounds(oracle, w_star)
        x0 = feasible_projection(np.full(dim, 1/dim), oracle)
        print(f"n={dim}, reference PG={ref_pg:.3e}, bound gap={upper-lower:.3e}", flush=True)
        for variant in ("classic", "clipped", "budget_tangent"):
            result, history = polyak(oracle, x0, upper, variant)
            row = dict(n=dim, variant=variant, reference_bound_gap=upper-lower, **result)
            rows.append(row)
            print(row, flush=True)
            with (out/f"n{dim}_{variant}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
        gd = run_method(oracle, "pgd1", x0)
        rows.append(dict(n=dim, variant="pgd1", reference_bound_gap=upper-lower,
                         iterations=gd["iterations"], converged=gd["converged"],
                         pg_norm=gd["pg_norm"], gap=oracle.f(gd["x"])-upper,
                         max_violation=gd["max_violation_traj"]))
    with (out/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
