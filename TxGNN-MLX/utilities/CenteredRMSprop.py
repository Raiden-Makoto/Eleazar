from collections.abc import Callable

import mlx.core as mx  # type: ignore
import mlx.optimizers as optim  # type: ignore


class CenteredRMSprop(optim.Optimizer):
    def __init__(
        self,
        learning_rate: float | Callable[[mx.array], mx.array],
        alpha: float = 0.99,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if not callable(learning_rate) and learning_rate < 0.0:
            raise ValueError(
                f"CenteredRMSprop learning_rate must be >= 0, got {learning_rate}"
            )
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"CenteredRMSprop alpha must be in [0, 1], got {alpha}")
        if eps <= 0.0:
            raise ValueError(f"CenteredRMSprop eps must be > 0, got {eps}")
        self._maybe_schedule("learning_rate", learning_rate)
        self.alpha = alpha
        self.eps = eps

    def init_single(self, parameter: mx.array, state: dict) -> None:
        state["v"] = mx.zeros_like(parameter)
        state["g_avg"] = mx.zeros_like(parameter)

    def apply_single(
        self, gradient: mx.array, parameter: mx.array, state: dict
    ) -> mx.array:
        lr = self.learning_rate.astype(gradient.dtype)
        v = self.alpha * state["v"] + (1 - self.alpha) * mx.square(gradient)
        g_avg = self.alpha * state["g_avg"] + (1 - self.alpha) * gradient
        state["v"] = v
        state["g_avg"] = g_avg

        avg = mx.maximum(v - mx.square(g_avg), 0.0)
        return parameter - lr * gradient / (mx.sqrt(avg) + self.eps)
