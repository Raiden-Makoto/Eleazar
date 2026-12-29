from collections.abc import Callable
from typing import Any

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
import mlx.optimizers as optim  # type: ignore
from mlx.utils import tree_flatten, tree_map, tree_unflatten  # type: ignore
from utilities.CenteredRMSprop import CenteredRMSprop

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/graphmask/lagrangian_optimization.py


class LagrangianOptimization:
    min_alpha: float
    max_alpha: float
    original_optimizer: optim.Optimizer
    optimizer_alpha: CenteredRMSprop
    alpha: mx.array
    batch_size_multiplier: int | None
    update_counter: int
    _accum_model_grads: dict | None
    _accum_alpha_grad: mx.array | None

    def __init__(
        self,
        original_optimizer: optim.Optimizer,
        init_alpha: float = 0.55,
        min_alpha: float = -2.0,
        max_alpha: float = 30.0,
        alpha_optimizer_lr: float = 1e-2,
        batch_size_multiplier: int | None = None,
    ) -> None:
        if min_alpha > max_alpha:
            raise ValueError(
                f"min_alpha ({min_alpha}) must be <= max_alpha ({max_alpha})"
            )
        if not (min_alpha <= init_alpha <= max_alpha):
            raise ValueError(
                f"init_alpha ({init_alpha}) must be within [{min_alpha}, {max_alpha}]"
            )
        if batch_size_multiplier is not None and (
            isinstance(batch_size_multiplier, bool) or batch_size_multiplier < 1
        ):
            raise ValueError(
                f"batch_size_multiplier must be >= 1, got {batch_size_multiplier}"
            )

        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.batch_size_multiplier = batch_size_multiplier
        self.update_counter = 0

        self.alpha = mx.array(init_alpha, dtype=mx.float32)
        self.optimizer_alpha = CenteredRMSprop(learning_rate=alpha_optimizer_lr)
        self.original_optimizer = original_optimizer
        self._accum_model_grads = None
        self._accum_alpha_grad = None

    def _apply_step(
        self,
        model: nn.Module,
        model_grads: dict,
        alpha_grad: mx.array,
    ) -> None:
        self.original_optimizer.update(model, model_grads)
        updated_alpha = self.optimizer_alpha.apply_gradients(
            {"alpha": -alpha_grad},
            {"alpha": self.alpha},
        )["alpha"]
        self.alpha = mx.clip(updated_alpha, self.min_alpha, self.max_alpha)

    def update(
        self,
        model: nn.Module,
        loss_fn: Callable[
            ..., tuple[mx.array, mx.array] | tuple[mx.array, mx.array, Any]
        ],
        *args: Any,
        **kwargs: Any,
    ) -> tuple[mx.array, mx.array, mx.array] | tuple[mx.array, mx.array, mx.array, Any]:
        """
        Compute L(x, alpha) = f(x) + softplus(alpha) * g(x), minimizing w.r.t.
        model parameters and maximizing w.r.t. alpha.
        """

        def inner_fn(
            params: dict,
            alpha: mx.array,
            *fn_args: Any,
            **fn_kwargs: Any,
        ) -> (
            tuple[mx.array, mx.array, mx.array]
            | tuple[mx.array, mx.array, mx.array, Any]
        ):
            model.update(params)
            out = loss_fn(*fn_args, **fn_kwargs)
            if len(out) == 3:
                f, g, aux = out
                loss = f + nn.softplus(alpha) * g
                return loss, f, g, aux
            f, g = out
            loss = f + nn.softplus(alpha) * g
            return loss, f, g

        trainable_params = tree_unflatten(tree_flatten(model.trainable_parameters()))
        result, (model_grads, alpha_grad) = mx.value_and_grad(inner_fn, argnums=(0, 1))(
            trainable_params, self.alpha, *args, **kwargs
        )

        if self.batch_size_multiplier is not None and self.batch_size_multiplier > 1:
            if self._accum_model_grads is None or self._accum_alpha_grad is None:
                self._accum_model_grads = model_grads
                self._accum_alpha_grad = alpha_grad
            else:
                self._accum_model_grads = tree_map(
                    mx.add, self._accum_model_grads, model_grads
                )
                self._accum_alpha_grad = self._accum_alpha_grad + alpha_grad

            self.update_counter += 1
            if self.update_counter % self.batch_size_multiplier == 0:
                self._apply_step(model, self._accum_model_grads, self._accum_alpha_grad)
                self._accum_model_grads = None
                self._accum_alpha_grad = None
        else:
            self._apply_step(model, model_grads, alpha_grad)

        return result
