from .base import Method


class Polyak(Method):
    """Градиентный спуск с шагом Поляка при известном значении f*."""

    def __init__(self, oracle, max_iter=1000, tol=1e-8):
        super().__init__(oracle, max_iter=max_iter, tol=tol)
        self.f_star = oracle.info.f_star
        if self.f_star is None:
            raise ValueError("Методу Поляка необходимо известное значение f_star.")
        self.name = "polyak"

    def _step(self, state):
        x = state["x"]
        g = self.oracle.grad(x)
        grad_sq = float(g @ g)

        if grad_sq == 0.0:
            step = 0.0
        else:
            step = max(self.oracle.f(x) - self.f_star, 0.0) / grad_sq

        state["x_prev"] = x.copy()
        state["x"] = x - step * g
        state["step"] = step
        return state
