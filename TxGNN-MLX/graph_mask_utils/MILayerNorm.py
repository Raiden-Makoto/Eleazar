from collections.abc import Sequence
from math import sqrt

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/graphmask/multiple_inputs_layernorm_linear.py


class MultipleInputLayerNorm(nn.Module):
    input_shape: list[int]
    output_shape: int
    init_type: str
    components: int
    transforms: list[nn.Linear]
    layer_norms: list[nn.LayerNorm]
    full_bias: mx.array

    def __init__(
        self,
        input_shape: Sequence[int],
        output_shape: int,
        init_type: str = "xavier",
        force_output: int | None = None,
        requires_grad: bool = True,
    ) -> None:
        super().__init__()
        dims = list(input_shape)
        if not dims:
            raise ValueError("input_shape must be non-empty")
        if any(d <= 0 for d in dims):
            raise ValueError("all input_shape dimensions must be > 0")
        if output_shape <= 0:
            raise ValueError("output_shape must be > 0")
        if force_output is not None and force_output <= 0:
            raise ValueError("force_output must be > 0")

        self.input_shape = dims
        self.output_shape = output_shape if force_output is None else force_output
        self.init_type = init_type
        self.components = len(dims)
        self.transforms = []  # lists of layers are trainable by default in MLX
        self.layer_norms = []  # lists of layers are trainable by default in MLX
        for dim in self.input_shape:
            self.transforms.append(nn.Linear(dim, output_shape, bias=False))
            self.layer_norms.append(nn.LayerNorm(output_shape))
        self.full_bias = mx.zeros((output_shape,), dtype=mx.float32)
        self.reset_parameters()
        if not requires_grad:
            self.freeze()

    def reset_parameters(self) -> None:
        fan_in = sum(self.input_shape)
        std = sqrt(2.0 / float(fan_in + self.output_shape))
        a = sqrt(3.0) * std  # Calculate uniform bounds from standard deviation
        for transform in self.transforms:
            if self.init_type == "xavier":
                transform.weight = mx.random.uniform(
                    low=-a,
                    high=a,
                    shape=transform.weight.shape,
                    dtype=transform.weight.dtype,
                )
            else:
                raise NotImplementedError(f"Unsupported init_type: {self.init_type}")
        self.full_bias = mx.zeros_like(self.full_bias)
        for layer_norm in self.layer_norms:
            layer_norm.weight = mx.ones_like(layer_norm.weight)
            layer_norm.bias = mx.zeros_like(layer_norm.bias)

    def __call__(self, input_tensors: Sequence[mx.array]) -> mx.array:
        if len(input_tensors) != self.components:
            raise ValueError(
                f"Expected {self.components} input tensors, got {len(input_tensors)}"
            )
        output = self.full_bias
        for component in range(self.components):
            transform = self.transforms[component]
            norm = self.layer_norms[component]
            output = output + norm(transform(input_tensors[component]))
        return output / self.components

    def call_indexed(
        self,
        node_tensors: Sequence[mx.array],
        indices: Sequence[mx.array],
    ) -> mx.array:
        if len(node_tensors) != self.components:
            raise ValueError(
                f"Expected {self.components} node tensors, got {len(node_tensors)}"
            )
        if len(indices) != self.components:
            raise ValueError(
                f"Expected {self.components} index arrays, got {len(indices)}"
            )
        output = self.full_bias
        for component in range(self.components):
            proj = self.layer_norms[component](
                self.transforms[component](node_tensors[component])
            )
            output = output + proj[indices[component]]
        return output / self.components
