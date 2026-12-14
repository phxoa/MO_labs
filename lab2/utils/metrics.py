import time
import numpy as np


class Timer:
    """Измерение времени выполнения блока кода."""

    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0


def grad_norm(oracle, x):
    return float(np.linalg.norm(oracle.grad(x)))


def suboptimality(oracle, x):
    if oracle.info.f_star is None:
        return None
    return float(oracle.f(x) - oracle.info.f_star)


def distance_to_opt(oracle, x):
    if oracle.info.x_star is None:
        return None
    return float(np.linalg.norm(x - oracle.info.x_star))


def condition_number(oracle, x=None):
    H = oracle.hess(np.zeros(oracle.dim) if x is None else x)
    if H is None:
        return None
    eigenvalues = np.linalg.eigvalsh(H)
    if eigenvalues.min() <= 0:
        return float("inf")
    return float(eigenvalues.max() / eigenvalues.min())


def iterations_to_tol(history, tol=1e-6):
    for k, value in enumerate(history.grad_norm):
        if value <= tol:
            return k
    return None


def summarize(history, oracle=None, tol=1e-6):
    out = {
        "n_iter": max(len(history.f) - 1, 0),
        "f_final": history.f[-1] if history.f else None,
        "grad_norm_final": history.grad_norm[-1] if history.grad_norm else None,
        "iters_to_tol": iterations_to_tol(history, tol),
    }
    if oracle is not None and history.x:
        x_last = history.x[-1]
        out["suboptimality"] = suboptimality(oracle, x_last)
        out["dist_to_opt"] = distance_to_opt(oracle, x_last)
    return out
