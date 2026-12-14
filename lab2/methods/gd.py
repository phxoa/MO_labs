import numpy as np
from .base import Method


class GD(Method):
    """Обычный градиентный спуск: x_{k+1} = x_k - eta * grad f(x_k)."""

    def __init__(self, oracle, step=None, max_iter=1000, tol=1e-8):
        super().__init__(oracle, max_iter=max_iter, tol=tol)
        self.step = 1.0 / oracle.info.L if step is None else float(step)
        self.name = "gd"

    def _step(self, state):
        x = state["x"]
        g = self.oracle.grad(x)
        state["x_prev"] = x.copy()
        state["x"] = x - self.step * g
        state["step"] = self.step
        return state
