# 检查原始数据是否适合训练，并保存通道均值灰度预览图。
r"""
Raw data suitability checks for the pansharpening model.

This script only inspects source data under data/srcdata. It does not cut data
into patches and does not connect the raw files to the training pipeline.
Run with:
    D:\Anaconda3\envs\torch312\python.exe datapreprocess/data_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from myfunction.common_functions import read_mat2dict, read_spectral_hdr_nondat


ROOT = PROJECT_ROOT
SRC_DIR = ROOT / "data" / "srcdata"
OUT_DIR = ROOT / "results" / "data_check"
SUMMARY_PATH = OUT_DIR / "data_check_summary.json"

MODEL_MS_CHANNELS = 9
PATCH_SIZE = 256
NODATA_ABS_THRESHOLD = 1.0e30
NODATA_SENTINEL = -3.4028234663852886e38


ENVI_DATASETS = [
    {
        "name": "Chikusei",
        "hdr": SRC_DIR / "HyperspecVNIR_Chikusei_20140729.hdr",
        "data": SRC_DIR / "HyperspecVNIR_Chikusei_20140729.bsq",
    },
    {
        "name": "CASI",
        "hdr": SRC_DIR / "2013_IEEE_GRSS_DF_Contest_CASI.hdr",
        "data": SRC_DIR / "2013_IEEE_GRSS_DF_Contest_CASI.tif",
    },
    {
        "name": "LiDAR",
        "hdr": SRC_DIR / "2013_IEEE_GRSS_DF_Contest_LiDAR.hdr",
        "data": SRC_DIR / "2013_IEEE_GRSS_DF_Contest_LiDAR.tif",
    },
]

MAT_DATASETS = [
    {"name": "Botswana", "path": SRC_DIR / "Botswana.mat"},
    {"name": "PaviaC", "path": SRC_DIR / "PaviaC.mat"},
    {"name": "PaviaU", "path": SRC_DIR / "PaviaU.mat"},
]

TIF_DATASETS = [
    {"name": "dc", "path": SRC_DIR / "dc.tif"},
]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _safe_float(value: Any) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value


def _format_float(value: Any, digits: int = 6) -> str:
    value = _safe_float(value)
    if value is None:
        return "None"
    return f"{value:.{digits}g}"


def _main_numeric_key(mat_dict: Dict[str, Any]) -> Tuple[str, np.ndarray]:
    candidates: List[Tuple[str, np.ndarray]] = []
    for key, value in mat_dict.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.ndim >= 2 and np.issubdtype(arr.dtype, np.number):
            candidates.append((key, arr))

    if not candidates:
        raise ValueError("No numeric array found in MAT file.")

    candidates.sort(key=lambda item: item[1].size, reverse=True)
    return candidates[0]


def _to_hwc(arr: np.ndarray) -> np.ndarray:
    """Normalize image/cube arrays to [H, W, C]."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D data, got shape {arr.shape}")

    # Most source cubes here are HWC. This branch catches common TIFF CHW reads.
    first_is_channel = arr.shape[0] <= 512 and arr.shape[1] > 512 and arr.shape[2] > 512
    last_is_channel = arr.shape[2] <= 512
    if first_is_channel and not last_is_channel:
        return np.transpose(arr, (1, 2, 0))
    return arr


def read_tif_data(path: Path) -> np.ndarray:
    """Read TIFF-only data. Used only for dc.tif."""
    try:
        import tifffile

        return tifffile.imread(path)
    except Exception as tif_error:
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise RuntimeError(
                f"Failed to read TIFF with tifffile and cv2. tifffile error: {tif_error}"
            ) from tif_error
        return arr


def _clean_for_stats(arr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    arr = np.asarray(arr, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    huge_mask = np.abs(arr) >= NODATA_ABS_THRESHOLD
    nodata_mask = huge_mask & finite_mask
    valid_mask = finite_mask & (~huge_mask)

    report = {
        "total_count": int(arr.size),
        "nan_count": int(np.isnan(arr).sum()),
        "inf_count": int(np.isinf(arr).sum()),
        "nodata_like_count": int(nodata_mask.sum()),
        "valid_count": int(valid_mask.sum()),
    }

    valid = arr[valid_mask]
    return valid, report


def _basic_stats(valid: np.ndarray) -> Dict[str, Optional[float]]:
    if valid.size == 0:
        return {
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "p2": None,
            "p50": None,
            "p98": None,
            "zero_ratio": None,
        }

    return {
        "min": _safe_float(np.min(valid)),
        "max": _safe_float(np.max(valid)),
        "mean": _safe_float(np.mean(valid)),
        "std": _safe_float(np.std(valid)),
        "p2": _safe_float(np.percentile(valid, 2)),
        "p50": _safe_float(np.percentile(valid, 50)),
        "p98": _safe_float(np.percentile(valid, 98)),
        "zero_ratio": _safe_float(np.count_nonzero(valid == 0) / valid.size),
    }


def _sample_hwc_array(arr: np.ndarray, max_pixels: int = 512 * 512) -> np.ndarray:
    h, w, _ = arr.shape
    step = max(1, int(np.ceil(np.sqrt((h * w) / max_pixels))))
    return np.asarray(arr[::step, ::step, :])


def _sample_envi(dataset: Any, window_size: int = 128) -> np.ndarray:
    h, w, _ = dataset.shape
    win_h = min(window_size, h)
    win_w = min(window_size, w)
    row_starts = sorted({0, max(0, h // 2 - win_h // 2), max(0, h - win_h)})
    col_starts = sorted({0, max(0, w // 2 - win_w // 2), max(0, w - win_w)})

    windows = []
    for row_start in row_starts:
        for col_start in col_starts:
            chunk = np.asarray(
                dataset.read_subregion(
                    (row_start, row_start + win_h),
                    (col_start, col_start + win_w),
                )
            )
            windows.append(_to_hwc(chunk).reshape(-1, 1, dataset.shape[2]))

    return np.concatenate(windows, axis=0)


def _channel_stats(sample_hwc: np.ndarray) -> Dict[str, Any]:
    c = sample_hwc.shape[2]
    means: List[float] = []
    stds: List[float] = []
    zero_var_channels: List[int] = []
    invalid_channels: List[int] = []

    for idx in range(c):
        valid, invalid = _clean_for_stats(sample_hwc[:, :, idx])
        if invalid["valid_count"] == 0:
            invalid_channels.append(idx)
            continue
        mean = float(np.mean(valid))
        std = float(np.std(valid))
        means.append(mean)
        stds.append(std)
        if std == 0:
            zero_var_channels.append(idx)

    return {
        "mean_min": _safe_float(np.min(means)) if means else None,
        "mean_max": _safe_float(np.max(means)) if means else None,
        "std_min": _safe_float(np.min(stds)) if stds else None,
        "std_max": _safe_float(np.max(stds)) if stds else None,
        "zero_var_channels": zero_var_channels,
        "invalid_channels": invalid_channels,
    }


def _scale_to_uint8(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float64)
    valid, _ = _clean_for_stats(img)
    if valid.size == 0:
        return np.zeros(img.shape, dtype=np.uint8)

    p_low, p_high = np.percentile(valid, [2, 98])
    if p_high <= p_low:
        p_low, p_high = np.min(valid), np.max(valid)

    clean = np.where(np.isfinite(img) & (np.abs(img) < NODATA_ABS_THRESHOLD), img, p_low)
    if p_high > p_low:
        clean = np.clip(clean, p_low, p_high)
        return ((clean - p_low) / (p_high - p_low) * 255).astype(np.uint8)
    return np.zeros(img.shape, dtype=np.uint8)


def _save_gray_png(mean_img: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_scale_to_uint8(mean_img)).save(output_path)


def _mean_gray_from_hwc(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    valid_mask = np.isfinite(arr) & (np.abs(arr) < NODATA_ABS_THRESHOLD)
    clean = np.where(valid_mask, arr, 0.0)
    counts = valid_mask.sum(axis=2)
    sums = clean.sum(axis=2)
    mean_img = np.divide(sums, counts, out=np.zeros_like(sums, dtype=np.float64), where=counts > 0)
    return mean_img


def _mean_gray_from_envi(dataset: Any, chunk_rows: int = 256) -> np.ndarray:
    h, w, _ = dataset.shape
    mean_img = np.zeros((h, w), dtype=np.float32)
    for row_start in range(0, h, chunk_rows):
        row_end = min(h, row_start + chunk_rows)
        chunk = np.asarray(dataset.read_subregion((row_start, row_end), (0, w)), dtype=np.float64)
        chunk = _to_hwc(chunk)
        mean_img[row_start:row_end] = _mean_gray_from_hwc(chunk)
    return mean_img


def _estimate_memory_mb(shape: Iterable[int], dtype: Any) -> Optional[float]:
    try:
        return float(np.prod(tuple(shape)) * np.dtype(dtype).itemsize / (1024**2))
    except Exception:
        return None


def _suitability(shape: Tuple[int, int, int], invalid_report: Dict[str, Any]) -> Dict[str, Any]:
    h, w, c = shape
    reasons: List[str] = []
    warnings: List[str] = []

    if c < MODEL_MS_CHANNELS:
        reasons.append(f"channel_count {c} < required {MODEL_MS_CHANNELS}")
    if h < PATCH_SIZE or w < PATCH_SIZE:
        reasons.append(f"spatial_size {h}x{w} < patch_size {PATCH_SIZE}")
    if invalid_report["valid_count"] == 0:
        reasons.append("no valid finite pixels after no-data filtering")
    if invalid_report["nodata_like_count"] > 0 or invalid_report["nan_count"] > 0 or invalid_report["inf_count"] > 0:
        warnings.append("contains invalid/no-data-like values; mask or replace before training")

    return {
        "suitable_for_current_hr_source": len(reasons) == 0,
        "reasons": reasons,
        "warnings": warnings,
    }


def _build_record(
    name: str,
    data_type: str,
    source_files: List[Path],
    shape: Tuple[int, int, int],
    dtype: Any,
    sample_hwc: np.ndarray,
    mean_gray: np.ndarray,
    metadata: Optional[Dict[str, Any]] = None,
    mat_key: Optional[str] = None,
) -> Dict[str, Any]:
    valid, invalid_report = _clean_for_stats(sample_hwc)
    stats = _basic_stats(valid)
    channel_stats = _channel_stats(sample_hwc)
    png_path = OUT_DIR / f"{name}_mean_gray.png"
    _save_gray_png(mean_gray, png_path)

    record = {
        "name": name,
        "data_type": data_type,
        "source_files": [str(p) for p in source_files],
        "mat_key": mat_key,
        "shape_hwc": tuple(int(x) for x in shape),
        "dtype": str(dtype),
        "estimated_memory_mb": _estimate_memory_mb(shape, dtype),
        "sample_shape_hwc": tuple(int(x) for x in sample_hwc.shape),
        "invalid_check_on_sample": invalid_report,
        "stats_on_sample": stats,
        "channel_stats_on_sample": channel_stats,
        "model_suitability": _suitability(shape, invalid_report),
        "mean_gray_png": str(png_path),
    }
    if metadata:
        record["metadata"] = metadata
    return record


def check_envi_dataset(spec: Dict[str, Any]) -> Dict[str, Any]:
    hdr = Path(spec["hdr"])
    data = Path(spec["data"])
    if not hdr.is_file() or not data.is_file():
        raise FileNotFoundError(f"Missing ENVI files for {spec['name']}: {hdr}, {data}")

    dataset = read_spectral_hdr_nondat(str(hdr), str(data))
    shape = tuple(int(x) for x in dataset.shape)
    sample = _sample_envi(dataset)
    mean_gray = _mean_gray_from_envi(dataset)

    metadata = getattr(dataset, "metadata", {}) or {}
    useful_metadata = {
        key: metadata.get(key)
        for key in ["samples", "lines", "bands", "interleave", "data type", "byte order", "wavelength units"]
        if key in metadata
    }

    return _build_record(
        name=spec["name"],
        data_type="ENVI",
        source_files=[hdr, data],
        shape=shape,
        dtype=getattr(dataset, "dtype", sample.dtype),
        sample_hwc=sample,
        mean_gray=mean_gray,
        metadata=useful_metadata,
    )


def check_mat_dataset(spec: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(spec["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing MAT file for {spec['name']}: {path}")

    mat_dict = read_mat2dict(str(path))
    key, arr = _main_numeric_key(mat_dict)
    hwc = _to_hwc(arr)
    sample = _sample_hwc_array(hwc)
    mean_gray = _mean_gray_from_hwc(hwc)

    return _build_record(
        name=spec["name"],
        data_type="MAT",
        source_files=[path],
        shape=tuple(int(x) for x in hwc.shape),
        dtype=hwc.dtype,
        sample_hwc=sample,
        mean_gray=mean_gray,
        mat_key=key,
    )


def check_tif_dataset(spec: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(spec["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing TIFF file for {spec['name']}: {path}")

    arr = read_tif_data(path)
    hwc = _to_hwc(arr)
    sample = _sample_hwc_array(hwc)
    mean_gray = _mean_gray_from_hwc(hwc)

    return _build_record(
        name=spec["name"],
        data_type="TIFF",
        source_files=[path],
        shape=tuple(int(x) for x in hwc.shape),
        dtype=hwc.dtype,
        sample_hwc=sample,
        mean_gray=mean_gray,
    )


def _print_record(record: Dict[str, Any]) -> None:
    shape = record["shape_hwc"]
    stats = record["stats_on_sample"]
    invalid = record["invalid_check_on_sample"]
    channel = record["channel_stats_on_sample"]
    suitability = record["model_suitability"]

    print(f"\n[{record['data_type']}] {record['name']}")
    print(f"  shape(H,W,C): {shape}; dtype: {record['dtype']}; memory: {_format_float(record['estimated_memory_mb'])} MB")
    if record.get("mat_key"):
        print(f"  MAT key: {record['mat_key']}")
    print(
        "  sample invalid: "
        f"nan={invalid['nan_count']}, inf={invalid['inf_count']}, "
        f"nodata_like={invalid['nodata_like_count']}, valid={invalid['valid_count']}"
    )
    print(
        "  sample stats: "
        f"min={_format_float(stats['min'])}, max={_format_float(stats['max'])}, "
        f"mean={_format_float(stats['mean'])}, std={_format_float(stats['std'])}, "
        f"p2={_format_float(stats['p2'])}, p50={_format_float(stats['p50'])}, p98={_format_float(stats['p98'])}, "
        f"zero_ratio={_format_float(stats['zero_ratio'])}"
    )
    print(
        "  channel stats: "
        f"mean_range=({_format_float(channel['mean_min'])}, {_format_float(channel['mean_max'])}), "
        f"std_range=({_format_float(channel['std_min'])}, {_format_float(channel['std_max'])}), "
        f"zero_var={channel['zero_var_channels']}, invalid={channel['invalid_channels']}"
    )
    print(f"  suitable_for_current_hr_source: {suitability['suitable_for_current_hr_source']}")
    if suitability["reasons"]:
        print(f"  reasons: {'; '.join(suitability['reasons'])}")
    if suitability["warnings"]:
        print(f"  warnings: {'; '.join(suitability['warnings'])}")
    print(f"  mean gray: {record['mean_gray_png']}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    checks = [
        (ENVI_DATASETS, check_envi_dataset),
        (MAT_DATASETS, check_mat_dataset),
        (TIF_DATASETS, check_tif_dataset),
    ]

    for specs, checker in checks:
        for spec in specs:
            try:
                record = checker(spec)
                records.append(record)
                _print_record(record)
            except Exception as exc:
                failure = {
                    "name": str(spec.get("name")),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                failures.append(failure)
                print(f"\n[ERROR] {failure['name']}: {failure['error_type']}: {failure['error']}")

    summary = {
        "source_dir": str(SRC_DIR),
        "output_dir": str(OUT_DIR),
        "model_requirements": {
            "ms_channels": MODEL_MS_CHANNELS,
            "patch_size": PATCH_SIZE,
            "layout_for_training_after_cutting": "[C,H,W]",
        },
        "records": records,
        "failures": failures,
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=_json_default)

    print(f"\nSaved summary: {SUMMARY_PATH}")
    if failures:
        print("Some datasets failed. See failures in the JSON summary.")


if __name__ == "__main__":
    main()
