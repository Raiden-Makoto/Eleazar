import mlx.nn as nn  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py


def disable_all_gradients(module: nn.Module) -> nn.Module:
    if not isinstance(module, nn.Module):
        raise TypeError(f"Expected mlx.nn.Module, got {type(module).__name__}")
    return module.freeze(recurse=True)
