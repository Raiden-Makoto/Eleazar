import mlx.core as mx  # type: ignore


def cosine_similarity(a: mx.array, b: mx.array, eps: float = 1e-8) -> mx.array:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got shapes {a.shape} and {b.shape}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Feature dimensions must match, got {a.shape[1]} and {b.shape[1]}"
        )
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    a_n = mx.linalg.norm(a, axis=1, keepdims=True)
    b_n = mx.linalg.norm(b, axis=1, keepdims=True)
    a_norm = a / mx.maximum(a_n, eps)
    b_norm = b / mx.maximum(b_n, eps)
    sim_mt = mx.matmul(a_norm, b_norm.T)
    return sim_mt
