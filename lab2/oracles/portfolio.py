import numpy as np
from .base import Oracle, OracleInfo


class PortfolioOracle(Oracle):
    """Безусловная задача Марковица с квадратичной регуляризацией.

    f(w) = 1/2 w^T Sigma w - lambda * returns^T w
           + alpha/2 * ||w||^2
    """

    def __init__(self, returns, covariance, risk_return=1.0,
                 regularization=0.0):
        self.returns = np.asarray(returns, dtype=float)
        self.covariance = np.asarray(covariance, dtype=float)
        self.risk_return = float(risk_return)
        self.regularization = float(regularization)
        self.dim = len(self.returns)
        self.H = self.covariance + self.regularization * np.eye(self.dim)
        self.b = self.risk_return * self.returns
        eigenvalues = np.linalg.eigvalsh(self.H)
        self._mu = float(eigenvalues[0])
        self._L = float(eigenvalues[-1])
        self._x_star = np.linalg.solve(self.H, self.b)
        self._f_star = self.f(self._x_star)
        self.name = f"portfolio(dim={self.dim}, alpha={self.regularization:g})"

    def f(self, w):
        return float(0.5 * w @ self.H @ w - self.b @ w)

    def grad(self, w):
        return self.H @ w - self.b

    def hess(self, w):
        return self.H

    @property
    def info(self):
        return OracleInfo(L=self._L, mu=self._mu,
                          x_star=self._x_star, f_star=self._f_star)
