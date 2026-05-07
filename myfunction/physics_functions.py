from pathlib import Path

import numpy as np


def load_curve_matrix(path, expected_rows=None):
    """读取物理响应曲线矩阵，支持npz/npy/csv/txt，返回[row, wavelength]。"""
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=False)
        for key in ("curves", "responses", "transmittance", "weights", "arr_0"):
            if key in data:
                curves = data[key]
                break
        else:
            raise KeyError(f"npz curve file has no supported curve key: {path}")
    elif path.suffix == ".npy":
        curves = np.load(path, allow_pickle=False)
    elif path.suffix in {".csv", ".txt"}:
        delimiter = "," if path.suffix == ".csv" else None
        curves = np.genfromtxt(path, delimiter=delimiter, dtype=np.float32)
    else:
        raise ValueError(f"unsupported curve file format: {path}")

    curves = np.asarray(curves, dtype=np.float32)
    if curves.ndim != 2:
        raise ValueError(f"curve matrix should be 2D, got {curves.shape}")
    if expected_rows is not None and curves.shape[0] != expected_rows:
        if curves.shape[1] == expected_rows:
            curves = curves.T
        else:
            raise ValueError(f"curve matrix rows should be {expected_rows}, got {curves.shape}")
    return curves


def _normalize_rows(curves):
    """按曲线积分归一化，用于计算响应重叠和曲线矩。"""
    curves = np.asarray(curves, dtype=np.float32)
    sums = curves.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("curve row sum should be positive")
    return curves / sums


def physics_descriptor(filter_curves, detector_curves):
    """把滤光片和探测器曲线压缩为模型条件向量。"""
    filter_curves = np.asarray(filter_curves, dtype=np.float32)
    detector_curves = np.asarray(detector_curves, dtype=np.float32)
    if filter_curves.shape[1] != detector_curves.shape[1]:
        raise ValueError(
            f"filter/detector curve length mismatch: {filter_curves.shape[1]} vs {detector_curves.shape[1]}"
        )

    x = np.linspace(0.0, 1.0, filter_curves.shape[1], dtype=np.float32)
    filter_norm = _normalize_rows(filter_curves)
    detector_norm = _normalize_rows(detector_curves)

    filter_area = filter_curves.sum(axis=1)
    filter_center = (filter_norm * x[None, :]).sum(axis=1)
    filter_width = np.sqrt((filter_norm * (x[None, :] - filter_center[:, None]) ** 2).sum(axis=1))
    filter_peak = filter_curves.max(axis=1)
    overlaps = filter_norm @ detector_norm.T
    filter_features = np.concatenate(
        [
            filter_area[:, None],
            filter_center[:, None],
            filter_width[:, None],
            filter_peak[:, None],
            overlaps,
        ],
        axis=1,
    )

    detector_area = detector_curves.sum(axis=1)
    detector_center = (detector_norm * x[None, :]).sum(axis=1)
    detector_width = np.sqrt((detector_norm * (x[None, :] - detector_center[:, None]) ** 2).sum(axis=1))
    detector_peak = detector_curves.max(axis=1)
    detector_features = np.stack([detector_area, detector_center, detector_width, detector_peak], axis=1)
    return np.concatenate([filter_features.reshape(-1), detector_features.reshape(-1)]).astype(np.float32)


def pan_weights_from_curves(filter_curves, detector_curves, detector_index):
    """用指定探测器响应与9通道滤光片重叠量生成PAN合成权重。"""
    filter_curves = np.asarray(filter_curves, dtype=np.float32)
    detector_curves = np.asarray(detector_curves, dtype=np.float32)
    detector_index = int(detector_index)
    if detector_index < 0 or detector_index >= detector_curves.shape[0]:
        raise ValueError(f"detector_index out of range: {detector_index}")
    if filter_curves.shape[1] != detector_curves.shape[1]:
        raise ValueError(
            f"filter/detector curve length mismatch: {filter_curves.shape[1]} vs {detector_curves.shape[1]}"
        )

    weights = (filter_curves * detector_curves[detector_index][None, :]).sum(axis=1)
    weight_sum = weights.sum()
    if weight_sum <= 0:
        raise ValueError("PAN response weights sum should be positive")
    return (weights / weight_sum).astype(np.float32)


def build_physical_pan_method(filter_transmittance_path, detector_response_path, detector_index):
    """构建Wald使用的物理PAN生成函数。"""
    filter_curves = load_curve_matrix(filter_transmittance_path, expected_rows=9)
    detector_curves = load_curve_matrix(detector_response_path, expected_rows=2)
    weights = pan_weights_from_curves(filter_curves, detector_curves, detector_index)

    def pan_method(hr):
        hr = np.asarray(hr, dtype=np.float32)
        if hr.shape[0] != weights.shape[0]:
            raise ValueError(f"PAN weights expect {weights.shape[0]} channels, got {hr.shape[0]}")
        return np.tensordot(weights, hr, axes=(0, 0)).astype(np.float32)

    return pan_method
