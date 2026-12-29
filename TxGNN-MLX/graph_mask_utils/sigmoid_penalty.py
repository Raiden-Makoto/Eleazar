import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/graphmask/sigmoid_penalty.py


class SigmoidPenalty(nn.Module):
    def __init__(
        self,
        threshold: float = 0.5,
        remove_key_parts: bool = False,
        use_top_k: bool = False,
        top_k: float = 0.05,
    ):
        super().__init__()
        self.loc_bias = 3
        self.threshold = threshold
        self.remove_key_parts = remove_key_parts
        self.use_top_k = use_top_k
        self.top_k = top_k

    def __call__(
        self, x: mx.array, summarize: bool = True
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        x = x + self.loc_bias
        penalty = mx.sigmoid(x)
        penalty_not_sum = mx.stop_gradient(penalty)
        clipped_s = self.clip(penalty)
        if self.use_top_k:
            include = int(len(clipped_s) * self.top_k)
            include = max(include, 1)  # edge case
            threshold = mx.min(mx.topk(clipped_s, include))
        else:
            threshold = self.threshold
        if self.remove_key_parts:
            soft_concrete = (clipped_s < threshold).astype(mx.float32)
        else:
            soft_concrete = (clipped_s > threshold).astype(mx.float32)
        clipped_s2 = clipped_s + mx.stop_gradient(soft_concrete - clipped_s)
        if summarize:
            penalty = penalty.mean()
        return clipped_s2, penalty, mx.sigmoid(x), penalty_not_sum

    def clip(self, x: mx.array, min_val: float = 0.0, max_val: float = 1.0) -> mx.array:
        return mx.clip(x, min_val, max_val)
