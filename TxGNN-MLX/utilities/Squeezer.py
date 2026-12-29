import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/graphmask/squeezer.py


class Squeezer(nn.Module):
    def __init__(self):
        super().__init__()

    def __call__(self, x: mx.array) -> mx.array:
        return mx.squeeze(x, axis=-1)
