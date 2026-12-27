import mlx.core as mx # type: ignore
import mlx.nn as nn # type: ignore
import math

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/graphmask/hard_concrete.py
class HardConcrete(nn.Module):
    def __init__(
        self,
        beta: float=1/3,
        gamma: float=-0.2,
        zeta: float=1.0,
        fix_temp: bool=True,
        loc_bias: float=3.0
    ) -> None:
        super().__init__()
        if beta <= 0:
            raise ValueError("beta must be > 0")
        if gamma >= 0:
            raise ValueError("gamma must be < 0")
        if zeta <= 0:
            raise ValueError("zeta must be > 0")
        self.temperature: float | mx.array = beta if fix_temp else mx.full((1,), beta, dtype=mx.float32)
        self.gamma = gamma
        self.zeta = zeta
        self.gamma_zeta_ratio: float = math.log(-gamma / zeta)
        self.loc_bias = loc_bias

    def __call__(
        self,
        x: mx.array,
        summarize: bool=True
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        x = x + self.loc_bias
        if self.training:
            u = mx.random.uniform(
                low=1e-6,
                high=1.0 - 1e-6,
                shape=x.shape,
                dtype=mx.float32
            )
            s = mx.sigmoid(
                (mx.log(u) - mx.log(1 - u) + x) / self.temperature
            )
            penalty = mx.sigmoid(x - self.temperature * self.gamma_zeta_ratio)
            penalty_not_sum = mx.stop_gradient(penalty)
        else:
            s = mx.sigmoid(x)
            penalty = mx.zeros_like(x)
            penalty_not_sum = mx.stop_gradient(penalty)
        if summarize: penalty = penalty.mean()
        s = s * (self.zeta - self.gamma) + self.gamma
        clipped_s = self.clip(s)
        hard_concrete = (clipped_s > 0.5).astype(mx.float32)
        clipped_s2 = clipped_s + mx.stop_gradient(hard_concrete - clipped_s)
        return clipped_s2, penalty, clipped_s, penalty_not_sum

    def clip(self, x: mx.array, min_val: float = 0.0, max_val: float = 1.0) -> mx.array:
        return mx.clip(x, min_val, max_val)