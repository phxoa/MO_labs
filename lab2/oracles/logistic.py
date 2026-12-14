import numpy as np
from .base import Oracle, OracleInfo


class LogisticOracle(Oracle):
    """L2-регуляризованная логистическая регрессия."""

    def __init__(self, n=1000, dim=50, l2=1.0, seed=0):
        rng = np.random.default_rng(seed)
        self.X = rng.standard_normal((n, dim))
        self.y = np.sign(rng.standard_normal(n))
        self.y[self.y == 0] = 1.0
        self.l2 = float(l2)
        self.dim = dim
        self.name = f"logistic(n={n}, dim={dim}, l2={l2:g})"
        sigma_max = np.linalg.norm(self.X, ord=2)
        self._L = float(sigma_max ** 2 / (4.0 * n) + self.l2)
        self._mu = self.l2

    def f(self, w):
        z = -self.y * (self.X @ w)
        loss = np.mean(np.logaddexp(0.0, z))
        return float(loss + 0.5 * self.l2 * (w @ w))

    def grad(self, w):
        z = -self.y * (self.X @ w)
        sigmoid = np.exp(-np.logaddexp(0.0, -z))
        return -(self.X.T @ (self.y * sigmoid)) / len(self.y) + self.l2 * w

    def hess(self, w):
        z = -self.y * (self.X @ w)
        sigmoid = np.exp(-np.logaddexp(0.0, -z))
        weights = sigmoid * (1.0 - sigmoid)
        return self.X.T @ (self.X * weights[:, None]) / len(self.y) + self.l2 * np.eye(self.dim)

    @property
    def info(self):
        return OracleInfo(L=self._L, mu=self._mu)
