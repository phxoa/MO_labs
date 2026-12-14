from .base import Method


class BacktrackingGD(Method):
    """Градиентный спуск с поиском шага по условию Армихо."""

    def __init__(self, oracle, initial_step=1.0, contraction=0.5,
                 armijo=1e-4, max_iter=1000, tol=1e-8):
        super().__init__(oracle, max_iter=max_iter, tol=tol)
        self.initial_step = float(initial_step)
        self.contraction = float(contraction)
        self.armijo = float(armijo)
        self.name = "backtracking"

    def _step(self, state):
        x = state["x"]
        g = self.oracle.grad(x)
        grad_sq = float(g @ g)
        step = self.initial_step if state["k"] == 0 else state["step"]
        fx = self.oracle.f(x)

        while self.oracle.f(x - step * g) > fx - self.armijo * step * grad_sq:
            step *= self.contraction

        state["x_prev"] = x.copy()
        state["x"] = x - step * g
        state["step"] = step
        return state
