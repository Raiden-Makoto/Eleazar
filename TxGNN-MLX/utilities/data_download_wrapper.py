import os
from pathlib import Path

import requests  # type: ignore
from tqdm.auto import tqdm  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py


def dataverse_download(
    url: str,
    save_path: str | Path,
    chunk_size: int = 8192,
    timeout: float = 30.0,
) -> Path:
    if not url:
        raise ValueError("url must be a non-empty string")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if timeout <= 0:
        raise ValueError(f"timeout must be > 0, got {timeout}")

    path = Path(save_path)
    if path.exists() and path.stat().st_size > 0:
        print("Found local copy...")
        return path

    print("Local copy not detected... Downloading...")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".part")

    try:
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))
            progress_bar = tqdm(total=total_size, unit="iB", unit_scale=True)
            try:
                with open(tmp_path, "wb") as file:
                    for data in response.iter_content(chunk_size):
                        if data:
                            progress_bar.update(len(data))
                            file.write(data)
            finally:
                progress_bar.close()
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return path


def data_download_wrapper(
    url: str,
    save_path: str | Path,
    chunk_size: int = 8192,
    timeout: float = 30.0,
) -> Path:
    path = Path(save_path)
    if path.exists() and path.stat().st_size > 0:
        print("Found local copy...")
        return path
    result = dataverse_download(url, path, chunk_size=chunk_size, timeout=timeout)
    print("Done!")
    return result
