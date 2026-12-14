import numpy as np
from .base import Oracle, OracleInfo


class QuadraticOracle(Oracle):
    """f(x) = 1/2 x^T A x - b^T x, где A положительно определена."""

    def __init__(self, dim=100, kappa=100.0, L=1.0, seed=0):
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        eigs = np.linspace(L / kappa, L, dim)
        self.A = Q @ np.diag(eigs) @ Q.T
        self.A = 0.5 * (self.A + self.A.T)
        self.b = rng.standard_normal(dim)
        self.dim = dim
        self.name = f"quadratic(dim={dim}, kappa={kappa:g})"
        self._L = float(L)
        self._mu = float(L / kappa)
        self._x_star = np.linalg.solve(self.A, self.b)
        self._f_star = self.f(self._x_star)

    def f(self, x):
        return float(0.5 * x @ self.A @ x - self.b @ x)

    def grad(self, x):
        return self.A @ x - self.b

    def hess(self, x):
        return self.A

    @property
    def info(self):
        return OracleInfo(L=self._L, mu=self._mu,
                          x_star=self._x_star, f_star=self._f_star)
