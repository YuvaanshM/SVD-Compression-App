from __future__ import annotations

import numpy as np
from typing import List, Tuple

SVD2D = Tuple[np.ndarray, np.ndarray, np.ndarray]
SVD3D = List[SVD2D]

# float32 is much faster than float64 for large SVDs with negligible visual difference.
_DTYPE = np.float32


def compute_svd(A: np.ndarray) -> SVD2D:
    A = np.asarray(A, dtype=_DTYPE)
    if A.ndim != 2:
        raise ValueError("compute_svd expects a 2D array; use compute_svd_rgb for RGB.")
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return U, S, Vt


def compute_svd_rgb(A: np.ndarray) -> SVD3D:
    A = np.asarray(A, dtype=_DTYPE)
    if A.ndim != 3 or A.shape[2] != 3:
        raise ValueError("compute_svd_rgb expects shape (H, W, 3).")
    return [compute_svd(A[:, :, c]) for c in range(3)]


def reconstruct_image(U: np.ndarray, S: np.ndarray, Vt: np.ndarray, k: int) -> np.ndarray:
    k = int(k)
    if k < 1:
        raise ValueError("k must be at least 1.")
    r = min(k, U.shape[1], len(S), Vt.shape[0])
    Uk = U[:, :r]
    Sk = S[:r]
    Vtk = Vt[:r, :]
    # float32 matmul U @ diag(S) @ Vt often overflows for image-sized matrices.
    # (U * S) @ Vt equals U @ diag(S) @ Vt without building diag(S); use float64 for the product.
    Uk64 = Uk.astype(np.float64, copy=False)
    Sk64 = Sk.astype(np.float64, copy=False)
    Vtk64 = Vtk.astype(np.float64, copy=False)
    Ak = (Uk64 * Sk64) @ Vtk64
    return Ak.astype(np.float32, copy=False)


def reconstruct_rgb(svd_channels: SVD3D, k: int) -> np.ndarray:
    channels = [reconstruct_image(U, S, Vt, k) for U, S, Vt in svd_channels]
    return np.stack(channels, axis=2)


def compress_image(A: np.ndarray, k: int) -> np.ndarray:
    A = np.asarray(A, dtype=_DTYPE)
    k = int(k)
    if A.ndim == 2:
        U, S, Vt = compute_svd(A)
        return reconstruct_image(U, S, Vt, k)
    if A.ndim == 3 and A.shape[2] == 3:
        return reconstruct_rgb(compute_svd_rgb(A), k)
    raise ValueError("A must be 2D grayscale or (H,W,3) RGB.")


def calculate_error(A: np.ndarray, A_k: np.ndarray) -> float:
    return float(np.linalg.norm(A - A_k, ord="fro"))


def max_rank(A: np.ndarray) -> int:
    A = np.asarray(A)
    if A.ndim == 2:
        m, n = A.shape
    else:
        m, n = A.shape[0], A.shape[1]
    return min(m, n)


def compressed_storage_bytes(k: int, m: int, n: int, channels: int = 1) -> int:
    return int(channels * k * (m + n + 1))
