from typing import Union
import numpy as np
import torch


def _to_numpy_f32(x: Union[np.ndarray, torch.Tensor, list]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(x, dtype=np.float32)


def l2_normalize(x: Union[np.ndarray, torch.Tensor], axis: int = -1) -> Union[np.ndarray, torch.Tensor]:
    """Normalizes vector or batch of vectors to unit length."""
    if isinstance(x, torch.Tensor):
        return torch.nn.functional.normalize(x, p=2, dim=axis)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    norm = np.where(norm == 0, 1e-12, norm)
    return x / norm


def find_cosine_distance(
    source_representation: Union[np.ndarray, torch.Tensor, list],
    test_representation: Union[np.ndarray, torch.Tensor, list],
) -> Union[float, np.ndarray, torch.Tensor]:
    """
    Computes Cosine Distance (1 - cosine_similarity).
    Supports NumPy arrays, PyTorch tensors, and 1D/2D batches.
    """
    if isinstance(source_representation, torch.Tensor) and isinstance(test_representation, torch.Tensor):
        if source_representation.device != test_representation.device:
            test_representation = test_representation.to(source_representation.device)

        a = source_representation.float()
        b = test_representation.float()
        if a.ndim == 1:
            a = a.unsqueeze(0)
        if b.ndim == 1:
            b = b.unsqueeze(0)

        a_norm = torch.nn.functional.normalize(a, p=2, dim=1)
        b_norm = torch.nn.functional.normalize(b, p=2, dim=1)
        sim = torch.mm(a_norm, b_norm.t())
        dist = torch.clamp(1.0 - sim, min=0.0, max=2.0)

        if dist.numel() == 1:
            return float(dist.item())
        return dist

    # Fallback to NumPy (handles mixed torch.Tensor / np.ndarray / list safely)
    a = _to_numpy_f32(source_representation)
    b = _to_numpy_f32(test_representation)

    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)

    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)

    sim = np.dot(a_norm, b_norm.T)
    dist = np.clip(1.0 - sim, 0.0, 2.0)

    if dist.size == 1:
        return float(dist.item())
    return dist


def find_euclidean_distance(
    source_representation: Union[np.ndarray, torch.Tensor, list],
    test_representation: Union[np.ndarray, torch.Tensor, list],
) -> Union[float, np.ndarray, torch.Tensor]:
    """Computes Euclidean distance between representations."""
    if isinstance(source_representation, torch.Tensor) and isinstance(test_representation, torch.Tensor):
        if source_representation.device != test_representation.device:
            test_representation = test_representation.to(source_representation.device)
        a = source_representation.float()
        b = test_representation.float()
        if a.ndim == 1:
            a = a.unsqueeze(0)
        if b.ndim == 1:
            b = b.unsqueeze(0)
        dist = torch.cdist(a, b)
        if dist.numel() == 1:
            return float(dist.item())
        return dist

    a = _to_numpy_f32(source_representation)
    b = _to_numpy_f32(test_representation)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)

    if a.shape[0] == 1 and b.shape[0] == 1:
        return float(np.linalg.norm(a[0] - b[0]))

    # O(M * N) memory pairwise Euclidean distance instead of O(M * N * D) broadcast
    a_sq = np.sum(a * a, axis=1, keepdims=True)
    b_sq = np.sum(b * b, axis=1, keepdims=True).T
    dist_sq = np.maximum(a_sq + b_sq - 2.0 * np.dot(a, b.T), 0.0)
    dist = np.sqrt(dist_sq)
    if dist.size == 1:
        return float(dist.item())
    return dist


def find_cosine_distance_cpu(a: Union[np.ndarray, torch.Tensor, list], b: Union[np.ndarray, torch.Tensor, list]) -> float:
    """Convenience CPU cosine distance between two 1D vectors."""
    a_arr = _to_numpy_f32(a).ravel()
    b_arr = _to_numpy_f32(b).ravel()
    denom = float(np.linalg.norm(a_arr) * np.linalg.norm(b_arr))
    if denom == 0.0:
        return 1.0
    return float(np.clip(1.0 - np.dot(a_arr, b_arr) / denom, 0.0, 2.0))


def find_euclidean_distance_cpu(a: Union[np.ndarray, torch.Tensor, list], b: Union[np.ndarray, torch.Tensor, list]) -> float:
    """Convenience CPU euclidean distance between two 1D vectors."""
    a_arr = _to_numpy_f32(a).ravel()
    b_arr = _to_numpy_f32(b).ravel()
    return float(np.linalg.norm(a_arr - b_arr))


