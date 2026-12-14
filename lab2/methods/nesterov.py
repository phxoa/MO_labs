import numpy as np
from .base import Method


class Nesterov(Method):
    """Ускоренный градиентный метод Нестерова для сильно выпуклой функции."""

    def __init__(self, oracle, max_iter=1000, tol=1e-8):
        super().__init__(oracle, max_iter=max_iter, tol=tol)
        L = oracle.info.L
        mu = oracle.info.mu
        self.step = 1.0 / L
        self.beta = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
        self.name = "nesterov"

    def _step(self, state):
        x = state["x"]
        x_prev = state["x_prev"]
        y = x + self.beta * (x - x_prev)
        x_new = y - self.step * self.oracle.grad(y)

        state["x_prev"] = x.copy()
        state["x"] = x_new
        state["step"] = self.step
        return state
