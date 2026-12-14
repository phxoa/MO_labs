import numpy as np
from .base import Method


class AdaptiveStep(Method):
    """Градиентный спуск с шагом Барзилая-Борвейна (BB1 или BB2)."""

    def __init__(self, oracle, strategy="bb1", eta0=None,
                 max_iter=1000, tol=1e-8):
        super().__init__(oracle, max_iter=max_iter, tol=tol)
        self.strategy = strategy
        self.eta0 = 1.0 / oracle.info.L if eta0 is None else float(eta0)
        self._eta = self.eta0
        self._prev_x = None
        self._prev_grad = None
        self.name = f"adaptive_step({strategy})"

    def _step(self, state):
        x = state["x"]
        g = self.oracle.grad(x)
        step = self._eta

        if self._prev_x is not None:
            s = x - self._prev_x
            y = g - self._prev_grad
            if self.strategy == "bb1":
                step = float(s @ s) / (float(s @ y) + 1e-12)
            else:
                step = float(s @ y) / (float(y @ y) + 1e-12)
            step = max(step, 1e-12)

        self._prev_x = x.copy()
        self._prev_grad = g.copy()
        self._eta = step

        state["x_prev"] = x.copy()
        state["x"] = x - step * g
        state["step"] = step
        return state
