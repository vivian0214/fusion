# 将原始光谱数据裁切为训练图像块，并生成预览PNG。
r"""
Cut raw source cubes into dataloader-ready MAT patches and mean-gray PNGs.

Outputs:
    data/cutdata/{train,val,test}/*.mat
    data/cutdata_vis/{train,val,test}/*.png

Each MAT file stores ``imgMS`` as [H, W, C], matching _load_image() in
myfunction/model_functions.py. dc.tif and LiDAR are intentionally excluded.

Run:
    D:\Anaconda3\envs\torch312\python.exe datapreprocess/data_cut.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as scio
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from myfunction.common_functions import read_mat2dict, read_spectral_hdr_nondat


ROOT = PROJECT_ROOT
DEFAULT_SRC_DIR = ROOT / "data" / "srcdata"
DEFAULT_OUT_ROOT = ROOT / "data" / "cutdata"
DEFAULT_VIS_ROOT = ROOT / "data" / "cutdata_vis"
CASI_ZERO_DIR_NAME = "CASI_zero_candidates"

MAT_KEY = "imgMS"
PATCH_SIZE = 256
STRIDE = 256
SPLIT_RATIO = (0.7, 0.2, 0.1)
SEED = 2026

INVALID_FRACTION_LIMIT = 0.005
EMPTY_PIXEL_FRACTION_LIMIT = 0.005
MIN_BLOCK_STD = 1.0e-8
NODATA_ABS_THRESHOLD = 1.0e30

# CASI has possible clouds. This conservative rule drops very bright/saturated
# blocks without trying to perform semantic cloud detection.
CASI_BRIGHT_PIXEL_FRACTION_LIMIT = 0.10
CASI_BRIGHT_PERCENTILE = 99.0
CASI_SATURATION_FRACTION_LIMIT = 0.005


@dataclass(frozen=True)
class Block:
    dataset: str
    part: str
    row_start: int
    row_end: int
    col_start: int
    col_end: int

    @property
    def base_name(self) -> str:
        return (
            f"{self.dataset}_{self.part}_"
            f"r{self.row_start:04d}-{self.row_end:04d}_"
            f"c{self.col_start:04d}-{self.col_end:04d}"
        )


@dataclass
class SourceStats:
    dataset: str
    part: str
    source_shape: Tuple[int, int, int]
    crop_box: Tuple[int, int, int, int]
    candidates: int = 0
    saved: int = 0
    skipped_small: int = 0
    skipped_invalid: int = 0
    skipped_empty: int = 0
    skipped_low_std: int = 0
    skipped_cloud: int = 0
    skipped_existing: int = 0


class ArraySource:
    def __init__(
        self,
        name: str,
        part: str,
        data: np.ndarray,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
    ):
        self.name = name
        self.part = part
        self.data = _to_hwc(data)
        self.source_shape = tuple(int(x) for x in self.data.shape)
        self.crop_box = crop_box or (0, self.data.shape[0], 0, self.data.shape[1])
        r0, r1, c0, c1 = self.crop_box
        self.shape = (r1 - r0, c1 - c0, self.data.shape[2])

    def read_block(self, block: Block) -> np.ndarray:
        r0, _, c0, _ = self.crop_box
        return np.asarray(
            self.data[
                r0 + block.row_start : r0 + block.row_end,
                c0 + block.col_start : c0 + block.col_end,
                :,
            ]
        )


class EnviSource:
    def __init__(
        self,
        name: str,
        part: str,
        hdr_path: Path,
        data_path: Path,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
    ):
        self.name = name
        self.part = part
        self.hdr_path = hdr_path
        self.data_path = data_path
        self.dataset = read_spectral_hdr_nondat(str(hdr_path), str(data_path))
        self.source_shape = tuple(int(x) for x in self.dataset.shape)
        self.crop_box = crop_box or (0, self.source_shape[0], 0, self.source_shape[1])
        r0, r1, c0, c1 = self.crop_box
        self.shape = (r1 - r0, c1 - c0, self.source_shape[2])

    def read_block(self, block: Block) -> np.ndarray:
        r0, _, c0, _ = self.crop_box
        arr = self.dataset.read_subregion(
            (r0 + block.row_start, r0 + block.row_end),
            (c0 + block.col_start, c0 + block.col_end),
        )
        return _to_hwc(np.asarray(arr))


def _to_hwc(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D/3D data, got shape {arr.shape}")
    first_is_channel = arr.shape[0] <= 512 and arr.shape[1] > 512 and arr.shape[2] > 512
    last_is_channel = arr.shape[2] <= 512
    if first_is_channel and not last_is_channel:
        return np.transpose(arr, (1, 2, 0))
    return arr


def _main_numeric_mat_array(path: Path) -> Tuple[str, np.ndarray]:
    mat = read_mat2dict(str(path))
    candidates: List[Tuple[str, np.ndarray]] = []
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.ndim == 3 and np.issubdtype(arr.dtype, np.number):
            candidates.append((key, arr))
    if not candidates:
        raise ValueError(f"No 3D numeric array found in {path}")
    candidates.sort(key=lambda item: item[1].size, reverse=True)
    return candidates[0]


def _valid_mask(arr: np.ndarray) -> np.ndarray:
    arr64 = np.asarray(arr, dtype=np.float64)
    return np.isfinite(arr64) & (np.abs(arr64) < NODATA_ABS_THRESHOLD)


def _mean_gray(arr: np.ndarray) -> np.ndarray:
    arr64 = np.asarray(arr, dtype=np.float64)
    valid = _valid_mask(arr64)
    clean = np.where(valid, arr64, 0.0)
    counts = valid.sum(axis=2)
    sums = clean.sum(axis=2)
    return np.divide(sums, counts, out=np.zeros_like(sums, dtype=np.float64), where=counts > 0)


def _save_gray_png(mean_img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.asarray(mean_img, dtype=np.float64)
    finite = np.isfinite(img)
    valid_values = img[finite]
    if valid_values.size == 0:
        out = np.zeros(img.shape, dtype=np.uint8)
    else:
        low, high = np.percentile(valid_values, [2, 98])
        if high <= low:
            low, high = float(valid_values.min()), float(valid_values.max())
        clean = np.where(finite, img, low)
        if high > low:
            clean = np.clip(clean, low, high)
            out = ((clean - low) / (high - low) * 255).astype(np.uint8)
        else:
            out = np.zeros(img.shape, dtype=np.uint8)
    Image.fromarray(out).save(path)


def _gray_uint8(mean_img: np.ndarray) -> np.ndarray:
    img = np.asarray(mean_img, dtype=np.float64)
    finite = np.isfinite(img)
    valid_values = img[finite]
    if valid_values.size == 0:
        return np.zeros(img.shape, dtype=np.uint8)
    low, high = np.percentile(valid_values, [2, 98])
    if high <= low:
        low, high = float(valid_values.min()), float(valid_values.max())
    clean = np.where(finite, img, low)
    if high > low:
        clean = np.clip(clean, low, high)
        return ((clean - low) / (high - low) * 255).astype(np.uint8)
    return np.zeros(img.shape, dtype=np.uint8)


def _save_zero_overlay_png(block: np.ndarray, path: Path) -> Dict[str, float]:
    mean_img = _mean_gray(block)
    zero_mask = mean_img <= 0
    gray = _gray_uint8(mean_img)
    rgb = np.stack([gray, gray, gray], axis=2)
    rgb[zero_mask] = np.array([255, 0, 0], dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    return {
        "zero_pixel_fraction": float(zero_mask.mean()),
        "mean": float(np.mean(mean_img)),
        "p50": float(np.percentile(mean_img, 50)),
        "p98": float(np.percentile(mean_img, 98)),
    }


def _detect_chikusei_crop(dataset: Any, zero_fraction_limit: float = 0.95) -> Tuple[int, int, int, int]:
    h, w, _ = dataset.shape
    row_zero = np.zeros(h, dtype=np.float64)
    col_zero_counts = np.zeros(w, dtype=np.float64)

    for row_start in range(0, h, 128):
        row_end = min(h, row_start + 128)
        arr = np.asarray(dataset.read_subregion((row_start, row_end), (0, w)), dtype=np.float64)
        mean_img = _mean_gray(arr)
        zeros = mean_img <= 0
        row_zero[row_start:row_end] = zeros.mean(axis=1)
        col_zero_counts += zeros.sum(axis=0)

    col_zero = col_zero_counts / h
    valid_rows = np.where(row_zero <= zero_fraction_limit)[0]
    valid_cols = np.where(col_zero <= zero_fraction_limit)[0]
    if valid_rows.size == 0 or valid_cols.size == 0:
        raise ValueError("Could not detect a valid Chikusei crop box.")
    return int(valid_rows[0]), int(valid_rows[-1] + 1), int(valid_cols[0]), int(valid_cols[-1] + 1)


def _detect_edge_zero_crop(dataset: Any, zero_fraction_limit: float = 0.005) -> Tuple[int, int, int, int]:
    """Crop only leading/trailing rows/cols whose mean-gray zero ratio is too high."""
    h, w, _ = dataset.shape
    row_zero = np.zeros(h, dtype=np.float64)

    for row_start in range(0, h, 64):
        row_end = min(h, row_start + 64)
        arr = np.asarray(dataset.read_subregion((row_start, row_end), (0, w)), dtype=np.float64)
        zeros = _mean_gray(arr) <= 0
        row_zero[row_start:row_end] = zeros.mean(axis=1)

    row_start = 0
    while row_start < h and row_zero[row_start] > zero_fraction_limit:
        row_start += 1
    row_end = h
    while row_end > row_start and row_zero[row_end - 1] > zero_fraction_limit:
        row_end -= 1
    if row_end <= row_start:
        raise ValueError("Could not detect valid rows for edge-zero crop.")

    col_zero_counts = np.zeros(w, dtype=np.float64)
    for chunk_start in range(row_start, row_end, 64):
        chunk_end = min(row_end, chunk_start + 64)
        arr = np.asarray(dataset.read_subregion((chunk_start, chunk_end), (0, w)), dtype=np.float64)
        zeros = _mean_gray(arr) <= 0
        col_zero_counts += zeros.sum(axis=0)
    col_zero = col_zero_counts / (row_end - row_start)

    col_start = 0
    while col_start < w and col_zero[col_start] > zero_fraction_limit:
        col_start += 1
    col_end = w
    while col_end > col_start and col_zero[col_end - 1] > zero_fraction_limit:
        col_end -= 1
    if col_end <= col_start:
        raise ValueError("Could not detect valid cols for edge-zero crop.")

    return int(row_start), int(row_end), int(col_start), int(col_end)


def _axis_starts(length: int, block_size: int, stride: int, include_edge: bool) -> List[int]:
    if length < block_size:
        return []
    starts = list(range(0, length - block_size + 1, stride))
    edge_start = length - block_size
    if include_edge and starts and starts[-1] != edge_start:
        starts.append(edge_start)
    if include_edge and not starts:
        starts.append(edge_start)
    return sorted(set(starts))


def iter_blocks(source: Any, block_size: int, stride: int, include_edge: bool) -> Tuple[List[Block], bool]:
    h, w, _ = source.shape
    row_starts = _axis_starts(h, block_size, stride, include_edge)
    col_starts = _axis_starts(w, block_size, stride, include_edge)
    if not row_starts or not col_starts:
        return [], True
    blocks = [
        Block(source.name, source.part, r, r + block_size, c, c + block_size)
        for r in row_starts
        for c in col_starts
    ]
    return blocks, False


def block_quality(block: np.ndarray, dataset_name: str) -> Tuple[Dict[str, float], Optional[str]]:
    arr64 = np.asarray(block, dtype=np.float64)
    valid = _valid_mask(arr64)
    invalid_fraction = float(1.0 - valid.mean())

    mean_img = _mean_gray(arr64)
    empty_fraction = float((mean_img <= 0).mean())
    valid_values = arr64[valid]
    std = float(np.std(valid_values)) if valid_values.size else 0.0

    metrics: Dict[str, float] = {
        "invalid_fraction": invalid_fraction,
        "empty_pixel_fraction": empty_fraction,
        "std": std,
        "mean": float(np.mean(valid_values)) if valid_values.size else 0.0,
        "p98": float(np.percentile(valid_values, 98)) if valid_values.size else 0.0,
        "max": float(np.max(valid_values)) if valid_values.size else 0.0,
        "casi_bright_pixel_fraction": 0.0,
        "casi_saturation_fraction": 0.0,
    }

    if invalid_fraction > INVALID_FRACTION_LIMIT:
        return metrics, "invalid"
    if empty_fraction > EMPTY_PIXEL_FRACTION_LIMIT:
        return metrics, "empty"
    if std <= MIN_BLOCK_STD:
        return metrics, "low_std"

    if dataset_name == "CASI" and valid_values.size:
        bright_threshold = np.percentile(mean_img[np.isfinite(mean_img)], CASI_BRIGHT_PERCENTILE)
        bright_fraction = float((mean_img >= bright_threshold).mean())
        saturation_fraction = 0.0
        if np.issubdtype(block.dtype, np.integer):
            dtype_max = np.iinfo(block.dtype).max
            saturation_fraction = float((valid_values >= dtype_max * 0.98).mean())
        metrics["casi_bright_pixel_fraction"] = bright_fraction
        metrics["casi_saturation_fraction"] = saturation_fraction
        if bright_fraction > CASI_BRIGHT_PIXEL_FRACTION_LIMIT or saturation_fraction > CASI_SATURATION_FRACTION_LIMIT:
            return metrics, "cloud"

    return metrics, None


def unique_pair_paths(mat_path: Path, png_path: Path) -> Tuple[Path, Path]:
    if not mat_path.exists() and not png_path.exists():
        return mat_path, png_path
    for idx in range(1, 10000):
        mat_candidate = mat_path.with_name(f"{mat_path.stem}_dup{idx:03d}{mat_path.suffix}")
        png_candidate = png_path.with_name(f"{png_path.stem}_dup{idx:03d}{png_path.suffix}")
        if not mat_candidate.exists() and not png_candidate.exists():
            return mat_candidate, png_candidate
    raise RuntimeError(f"Too many duplicate names for {mat_path}")


def find_existing_pair(out_root: Path, vis_root: Path, base_name: str) -> Optional[Tuple[Path, Path]]:
    for split in ("train", "val", "test"):
        mat_path = out_root / split / f"{base_name}.mat"
        png_path = vis_root / split / f"{base_name}.png"
        if mat_path.exists() and png_path.exists():
            return mat_path, png_path
    return None


def save_block(mat_path: Path, png_path: Path, block: np.ndarray, metadata: Dict[str, Any]) -> None:
    mat_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    scio.savemat(
        str(mat_path),
        {
            MAT_KEY: block,
            "source_info": json.dumps(metadata, ensure_ascii=False),
        },
        do_compression=True,
    )
    _save_gray_png(_mean_gray(block), png_path)


def existing_manifest_row(mat_path: Path, png_path: Path) -> Dict[str, Any]:
    try:
        mat = scio.loadmat(str(mat_path))
        raw = mat.get("source_info", "{}")
        if isinstance(raw, np.ndarray):
            raw = raw.squeeze()
            if raw.shape == ():
                raw = raw.item()
            else:
                raw = "".join(str(x) for x in raw.ravel())
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        metadata = json.loads(str(raw))
    except Exception:
        metadata = {
            "dataset": "unknown",
            "part": "unknown",
            "split": mat_path.parent.name,
            "shape_hwc": [],
            "block": {},
            "quality": {},
        }
    return {
        "mat_path": str(mat_path),
        "png_path": str(png_path),
        **metadata,
    }


def build_sources(src_dir: Path) -> List[Any]:
    chikusei_hdr = src_dir / "HyperspecVNIR_Chikusei_20140729.hdr"
    chikusei_data = src_dir / "HyperspecVNIR_Chikusei_20140729.bsq"
    chikusei_probe = read_spectral_hdr_nondat(str(chikusei_hdr), str(chikusei_data))
    chikusei_crop = _detect_chikusei_crop(chikusei_probe)
    casi_hdr = src_dir / "2013_IEEE_GRSS_DF_Contest_CASI.hdr"
    casi_data = src_dir / "2013_IEEE_GRSS_DF_Contest_CASI.tif"
    casi_probe = read_spectral_hdr_nondat(str(casi_hdr), str(casi_data))
    casi_crop = _detect_edge_zero_crop(casi_probe)

    sources: List[Any] = [
        EnviSource("Chikusei", "crop", chikusei_hdr, chikusei_data, crop_box=chikusei_crop),
        EnviSource("CASI", "crop", casi_hdr, casi_data, crop_box=casi_crop),
    ]

    for dataset_name, file_name in [("Botswana", "Botswana.mat"), ("PaviaU", "PaviaU.mat")]:
        _, arr = _main_numeric_mat_array(src_dir / file_name)
        sources.append(ArraySource(dataset_name, "full", arr))

    _, pavia_c = _main_numeric_mat_array(src_dir / "PaviaC.mat")
    pavia_c = _to_hwc(pavia_c)
    seam_col = 223
    sources.append(
        ArraySource(
            "PaviaC",
            "right_c0223-0715",
            pavia_c,
            crop_box=(0, pavia_c.shape[0], seam_col, pavia_c.shape[1]),
        )
    )

    return sources


def build_casi_source(src_dir: Path) -> EnviSource:
    return EnviSource(
        "CASI",
        "full",
        src_dir / "2013_IEEE_GRSS_DF_Contest_CASI.hdr",
        src_dir / "2013_IEEE_GRSS_DF_Contest_CASI.tif",
    )


def save_casi_zero_candidates(args: argparse.Namespace, src_dir: Path, vis_root: Path) -> Dict[str, Any]:
    source = build_casi_source(src_dir)
    blocks, too_small = iter_blocks(source, args.block_size, args.stride, args.include_edge)
    out_dir = vis_root / CASI_ZERO_DIR_NAME
    rows: List[Dict[str, Any]] = []

    for block in blocks:
        patch = source.read_block(block)
        png_path = out_dir / f"{block.base_name}.png"
        metrics = _save_zero_overlay_png(patch, png_path)
        rows.append({
            "png_path": str(png_path),
            "dataset": block.dataset,
            "part": block.part,
            "block": asdict(block),
            "shape_hwc": [int(x) for x in patch.shape],
            **metrics,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "casi_zero_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    if rows:
        with (out_dir / "casi_zero_manifest.csv").open("w", encoding="utf-8", newline="") as f:
            fieldnames = ["png_path", "dataset", "part", "block", "shape_hwc", "zero_pixel_fraction", "mean", "p50", "p98"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(row[key], ensure_ascii=False) if isinstance(row[key], (dict, list)) else row[key]
                    for key in fieldnames
                })

    return {
        "enabled": True,
        "output_dir": str(out_dir),
        "source_shape": tuple(int(x) for x in source.source_shape),
        "candidates": len(blocks),
        "skipped_small": 1 if too_small else 0,
        "zero_fraction_min": min((row["zero_pixel_fraction"] for row in rows), default=None),
        "zero_fraction_max": max((row["zero_pixel_fraction"] for row in rows), default=None),
    }


def assign_splits(blocks: Sequence[Block], ratios: Tuple[float, float, float], seed: int) -> Dict[str, List[Block]]:
    blocks = list(blocks)
    random.Random(seed).shuffle(blocks)
    total = sum(ratios)
    train_ratio, val_ratio, _ = [x / total for x in ratios]
    n = len(blocks)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    return {
        "train": blocks[:n_train],
        "val": blocks[n_train : n_train + n_val],
        "test": blocks[n_train + n_val :],
    }


def split_lookup(split_blocks: Dict[str, List[Block]]) -> Dict[Block, str]:
    out: Dict[Block, str] = {}
    for split, blocks in split_blocks.items():
        for block in blocks:
            out[block] = split
    return out


def write_manifest(out_root: Path, rows: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    manifest_dir = out_root / "manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with (manifest_dir / "data_cut_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with (manifest_dir / "data_cut_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if rows:
        with (manifest_dir / "data_cut_manifest.csv").open("w", encoding="utf-8", newline="") as f:
            fieldnames = ["mat_path", "png_path", "dataset", "part", "split", "shape_hwc", "block", "quality"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(row[key], ensure_ascii=False) if isinstance(row[key], (dict, list)) else row[key]
                    for key in fieldnames
                })


def cut_data(args: argparse.Namespace) -> Dict[str, Any]:
    src_dir = Path(args.src_dir).resolve()
    out_root = Path(args.out_root).resolve()
    vis_root = Path(args.vis_root).resolve()
    ratios = tuple(float(x) for x in args.split_ratio)

    sources = build_sources(src_dir)
    casi_zero_summary = None
    if args.casi_zero_vis and not args.dry_run:
        casi_zero_summary = save_casi_zero_candidates(args, src_dir, vis_root)
    source_by_key = {(source.name, source.part): source for source in sources}
    stats: Dict[Tuple[str, str], SourceStats] = {}
    all_blocks: List[Block] = []

    for source in sources:
        blocks, too_small = iter_blocks(source, args.block_size, args.stride, args.include_edge)
        stat = SourceStats(
            dataset=source.name,
            part=source.part,
            source_shape=tuple(int(x) for x in source.source_shape),
            crop_box=tuple(int(x) for x in source.crop_box),
            candidates=len(blocks),
            skipped_small=1 if too_small else 0,
        )
        stats[(source.name, source.part)] = stat
        all_blocks.extend(blocks)

    if args.limit is not None:
        all_blocks = all_blocks[: args.limit]

    split_blocks = assign_splits(all_blocks, ratios, args.seed)
    lookup = split_lookup(split_blocks)
    manifest_rows: List[Dict[str, Any]] = []

    for block in all_blocks:
        source = source_by_key[(block.dataset, block.part)]
        stat = stats[(block.dataset, block.part)]
        split = lookup[block]
        base_mat_path = out_root / split / f"{block.base_name}.mat"
        base_png_path = vis_root / split / f"{block.base_name}.png"
        existing_pair = find_existing_pair(out_root, vis_root, block.base_name) if args.skip_existing else None
        if existing_pair is not None:
            stat.skipped_existing += 1
            manifest_rows.append(existing_manifest_row(existing_pair[0], existing_pair[1]))
            continue

        patch = source.read_block(block)
        quality, reason = block_quality(patch, block.dataset)

        if reason == "invalid":
            stat.skipped_invalid += 1
            continue
        if reason == "empty":
            stat.skipped_empty += 1
            continue
        if reason == "low_std":
            stat.skipped_low_std += 1
            continue
        if reason == "cloud":
            stat.skipped_cloud += 1
            continue

        mat_path, png_path = unique_pair_paths(base_mat_path, base_png_path)

        metadata = {
            "dataset": block.dataset,
            "part": block.part,
            "split": split,
            "shape_hwc": [int(x) for x in patch.shape],
            "dtype": str(patch.dtype),
            "block": asdict(block),
            "source_crop_box": [int(x) for x in source.crop_box],
            "quality": quality,
        }

        if not args.dry_run:
            save_block(mat_path, png_path, patch, metadata)
        stat.saved += 1
        manifest_rows.append({
            "mat_path": str(mat_path),
            "png_path": str(png_path),
            **metadata,
        })

    summary = {
        "src_dir": str(src_dir),
        "out_root": str(out_root),
        "vis_root": str(vis_root),
        "mat_key": MAT_KEY,
        "block_size": args.block_size,
        "stride": args.stride,
        "split_ratio": list(ratios),
        "seed": args.seed,
        "excluded": ["LiDAR", "dc.tif"],
        "casi_zero_candidates": casi_zero_summary or {"enabled": bool(args.casi_zero_vis), "written": False},
        "pavia_c_policy": "split at Python column 223 and use only right side",
        "chikusei_policy": "auto crop black border before cutting, then filter residual empty pixels",
        "thresholds": {
            "invalid_fraction_limit": INVALID_FRACTION_LIMIT,
            "empty_pixel_fraction_limit": EMPTY_PIXEL_FRACTION_LIMIT,
            "min_block_std": MIN_BLOCK_STD,
            "casi_bright_pixel_fraction_limit": CASI_BRIGHT_PIXEL_FRACTION_LIMIT,
            "casi_saturation_fraction_limit": CASI_SATURATION_FRACTION_LIMIT,
        },
        "stats": [asdict(item) for item in stats.values()],
        "split_counts_before_quality": {split: len(blocks) for split, blocks in split_blocks.items()},
        "saved_count": len(manifest_rows),
        "dry_run": bool(args.dry_run),
    }

    if not args.dry_run:
        write_manifest(out_root, manifest_rows, summary)
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    print("\nData cut summary")
    print(f"  source: {summary['src_dir']}")
    print(f"  mat output: {summary['out_root']}")
    print(f"  png output: {summary['vis_root']}")
    print(f"  dry_run: {summary['dry_run']}")
    print(f"  split_counts_before_quality: {summary['split_counts_before_quality']}")
    print(f"  saved_count: {summary['saved_count']}")
    if summary.get("casi_zero_candidates", {}).get("output_dir"):
        casi = summary["casi_zero_candidates"]
        print(
            f"  CASI zero previews: {casi['candidates']} -> {casi['output_dir']} "
            f"zero_fraction=({casi['zero_fraction_min']}, {casi['zero_fraction_max']})"
        )
    for item in summary["stats"]:
        print(
            f"  {item['dataset']}:{item['part']} "
            f"shape={item['source_shape']} crop={item['crop_box']} "
            f"candidates={item['candidates']} saved={item['saved']} "
            f"small={item['skipped_small']} invalid={item['skipped_invalid']} "
            f"empty={item['skipped_empty']} low_std={item['skipped_low_std']} "
            f"cloud={item['skipped_cloud']} existing={item['skipped_existing']}"
        )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cut raw cubes into MAT patches plus mean-gray PNGs.")
    parser.add_argument("--src-dir", default=str(DEFAULT_SRC_DIR))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--vis-root", default=str(DEFAULT_VIS_ROOT))
    parser.add_argument("--block-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--split-ratio", nargs=3, type=float, default=SPLIT_RATIO, metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--include-edge", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--casi-zero-vis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-existing", action="store_true", help="Resume mode: skip samples whose base MAT and PNG already exist.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit after block discovery.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    summary = cut_data(args)
    print_summary(summary)


if __name__ == "__main__":
    main()
