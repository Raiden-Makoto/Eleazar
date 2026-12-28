from typing import Any

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py


def convert2str(x: Any) -> str:
    s = str(x)
    if "_" in s:
        return s
    try:
        return str(float(s))
    except ValueError:
        return s
