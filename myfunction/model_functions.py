# 提供模型侧数据读取、通道选择和滤光片曲线工具函数。
import numpy as np
import scipy
import cv2
import random
import hashlib
import json
from pathlib import Path


def make_gaussian_filter_bank(
    in_channels,
    out_channels=9,
    sigma_scale=1 / 3,
    inward_fwhm=0.5,
    normalize=True,
):
    """
    Generate a Gaussian spectral response bank.

    Returns:
        weights: [out_channels, in_channels], each row sums to 1 when normalize=True.
        metadata: generation parameters and curve diagnostics.
    """
    in_channels = int(in_channels)
    out_channels = int(out_channels)
    sigma_scale = float(sigma_scale)
    inward_fwhm = float(inward_fwhm)

    if in_channels <= 0:
        raise ValueError(f"in_channels should be positive, got {in_channels}")
    if out_channels <= 0:
        raise ValueError(f"out_channels should be positive, got {out_channels}")
    if sigma_scale <= 0:
        raise ValueError(f"sigma_scale should be positive, got {sigma_scale}")
    if inward_fwhm < 0:
        raise ValueError(f"inward_fwhm should be non-negative, got {inward_fwhm}")

    axis = np.arange(in_channels, dtype=np.float64)
    if out_channels == 1:
        spacing = max(in_channels - 1, 1)
        sigma = max(spacing * sigma_scale, 1e-6)
        centers = np.array([(in_channels - 1) / 2], dtype=np.float64)
    else:
        # First estimate the filter width from a full-span uniform layout, then
        # move the edge centers inward so their half-FWHM edge remains in range.
        base_spacing = (in_channels - 1) / (out_channels - 1)
        sigma = max(base_spacing * sigma_scale, 1e-6)
        fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma
        edge_margin = min((in_channels - 1) / 2, inward_fwhm * fwhm)
        centers = np.linspace(edge_margin, (in_channels - 1) - edge_margin, out_channels)
        spacing = centers[1] - centers[0]

    weights = np.exp(-0.5 * ((axis[None, :] - centers[:, None]) / sigma) ** 2)
    raw_sums = weights.sum(axis=1)
    if np.any(raw_sums <= 0):
        raise ValueError("Generated an empty Gaussian response curve.")

    if normalize:
        weights = weights / raw_sums[:, None]

    sums = weights.sum(axis=1)
    peaks = weights.argmax(axis=1)
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma
    metadata = {
        "type": "gaussian_filter_bank",
        "in_channels": in_channels,
        "out_channels": out_channels,
        "sigma_scale": sigma_scale,
        "sigma": float(sigma),
        "variance": float(sigma ** 2),
        "fwhm": float(fwhm),
        "inward_fwhm": inward_fwhm,
        "edge_margin": float(centers[0]) if len(centers) else 0.0,
        "spacing": float(spacing),
        "centers": centers.tolist(),
        "peak_indices": peaks.astype(int).tolist(),
        "row_sums": sums.tolist(),
        "normalize": bool(normalize),
        "half_fwhm_edges_in_range": bool(
            np.all(centers - fwhm / 2 >= -1e-9) and np.all(centers + fwhm / 2 <= in_channels - 1 + 1e-9)
        ),
    }
    return weights.astype(np.float32), metadata


def save_filter_bank(path, weights, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, weights=np.asarray(weights, dtype=np.float32), metadata_json=json.dumps(metadata, ensure_ascii=False))


def load_filter_bank(path):
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    weights = data["weights"].astype(np.float32)
    metadata_json = str(data["metadata_json"]) if "metadata_json" in data else "{}"
    metadata = json.loads(metadata_json)
    return weights, metadata


def _dataset_prefix_from_path(path):
    stem = Path(path).stem
    return stem.split("_", 1)[0]


def _resolve_filter_bank_path(path, in_channels, out_channels, filter_bank_path=None, filter_bank_dir=None, filter_bank_map=None):
    if filter_bank_path is not None:
        return Path(filter_bank_path)

    prefix = _dataset_prefix_from_path(path)
    if filter_bank_map is not None:
        for key in (in_channels, str(in_channels), prefix):
            if key in filter_bank_map:
                return Path(filter_bank_map[key])

    if filter_bank_dir is None:
        raise ValueError(
            "known_filter_bank needs filter_bank_path, filter_bank_map, or filter_bank_dir "
            f"for input channels={in_channels}, output channels={out_channels}"
        )

    filter_bank_dir = Path(filter_bank_dir)
    candidates = sorted(filter_bank_dir.glob(f"*_{in_channels}_to_{out_channels}.npz"))
    if not candidates:
        raise FileNotFoundError(
            f"No filter bank matching '*_{in_channels}_to_{out_channels}.npz' in {filter_bank_dir}"
        )
    prefix_matches = [item for item in candidates if item.stem.startswith(f"{prefix}_")]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        f"Multiple filter banks match channels {in_channels}->{out_channels} in {filter_bank_dir}; "
        "pass filter_bank_path or filter_bank_map to disambiguate. "
        f"Candidates: {[str(item) for item in candidates]}"
    )


def plot_filter_bank(weights, output_png, title=None):
    import matplotlib.pyplot as plt

    weights = np.asarray(weights, dtype=np.float64)
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(weights.shape[1])
    plt.figure(figsize=(9, 5), dpi=140)
    for idx, curve in enumerate(weights):
        plt.plot(x, curve, linewidth=1.8, label=f"Filter {idx + 1}")
    plt.xlabel("Input spectral channel index")
    plt.ylabel("Normalized response weight")
    plt.title(title or "Gaussian spectral response bank")
    plt.grid(alpha=0.25)
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_png)
    plt.close()


def generate_default_filter_banks(output_dir="data/filter_banks", plot_dir="data/filter_banks_vis"):
    datasets = {
        "Chikusei": 128,
        "Botswana": 145,
        "PaviaU": 103,
        "PaviaC": 102,
        "CASI": 144,
    }
    output_dir = Path(output_dir)
    plot_dir = Path(plot_dir)
    results = {}
    for name, in_channels in datasets.items():
        weights, metadata = make_gaussian_filter_bank(in_channels, out_channels=9)
        stem = f"{name}_{in_channels}_to_9"
        bank_path = output_dir / f"{stem}.npz"
        png_path = plot_dir / f"{stem}.png"
        save_filter_bank(bank_path, weights, metadata)
        plot_filter_bank(weights, png_path, title=f"{name}: {in_channels} to 9 Gaussian filters")
        results[name] = {
            "filter_bank": str(bank_path),
            "plot": str(png_path),
            "metadata": metadata,
        }
    return results


def _apply_filter_bank(img, weights):
    weights = np.asarray(weights, dtype=np.float32)
    if weights.ndim != 2:
        raise ValueError(f"filter bank weights should be 2D, got {weights.shape}")
    if img.shape[0] != weights.shape[1]:
        raise ValueError(f"filter bank expects {weights.shape[1]} channels, got {img.shape[0]}")

    original_dtype = img.dtype
    filtered = np.tensordot(weights, img.astype(np.float32, copy=False), axes=(1, 0))
    if np.issubdtype(original_dtype, np.floating):
        return filtered.astype(original_dtype, copy=False)
    return filtered


def _load_image(
    path,
    need_channel,
    channel_sample_mode='fixed_per_sample',
    channel_seed=42,
    filter_bank_path=None,
    filter_bank_dir=None,
    filter_bank_map=None,
    gaussian_sigma_scale=1 / 3,
    gaussian_inward_fwhm=0.5,
):
    """加载图像，支持多种格式
    return: [C, H, W] 的 numpy 数组
    """
    path = Path(path)
    if path.suffix == '.npz':
        img = np.load(path)
        img=img['hr']
        img = img.transpose(2, 0, 1)  # [C, H, W]

    elif path.suffix == '.tif' or path.suffix == '.tiff':
        img = cv2.imread(path, -1)
        if img is None:
            raise ValueError(f"无法读取图像: {path}")
        if len(img.shape) == 2:
            img = img[np.newaxis, ...]  # [1, H, W]
        else:
            img = img.transpose(2, 0, 1)  # [C, H, W]

    elif path.suffix == '.mat':
        img = scipy.io.loadmat(path)
        key = 'imgMS'
        if key not in img:
            key = 'I_MS'
        img = img[key]
        if img.ndim == 3:
            # [H, W, C] -> [C, H, W]
            img = np.transpose(img, (2, 0, 1))
        else:
            raise f'hr img has not 3 dimension'  # type: ignore

    else:
        raise ValueError(f"不支持的文件格式: {path}")
    if need_channel==-1:
        return img
    C=img.shape[0]
    if C > need_channel:
        if channel_sample_mode == 'gaussian_filter':
            weights, _ = make_gaussian_filter_bank(
                C,
                out_channels=need_channel,
                sigma_scale=gaussian_sigma_scale,
                inward_fwhm=gaussian_inward_fwhm,
            )
            img = _apply_filter_bank(img, weights)
        elif channel_sample_mode == 'known_filter_bank':
            resolved_filter_bank = _resolve_filter_bank_path(
                path,
                C,
                need_channel,
                filter_bank_path=filter_bank_path,
                filter_bank_dir=filter_bank_dir,
                filter_bank_map=filter_bank_map,
            )
            weights, _ = load_filter_bank(resolved_filter_bank)
            if weights.shape[0] != need_channel:
                raise ValueError(
                    f"filter bank {resolved_filter_bank} outputs {weights.shape[0]} channels, "
                    f"need_channel={need_channel}"
                )
            if weights.shape[1] != C:
                raise ValueError(f"filter bank {resolved_filter_bank} expects {weights.shape[1]} channels, got {C}")
            img = _apply_filter_bank(img, weights)
        elif channel_sample_mode == 'fixed_per_sample':
            token = f"{str(path)}::{channel_seed}::{C}::{need_channel}"
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            seed_int = int(digest[:16], 16)
            rng = random.Random(seed_int)
            chosen = rng.sample(range(C), need_channel)
            chosen.sort()
        elif channel_sample_mode == 'random_every_call':
            chosen = random.sample(range(C), need_channel)
        elif channel_sample_mode == 'first_n':
            chosen = list(range(need_channel))
        else:
            raise ValueError(f"Unsupported channel_sample_mode: {channel_sample_mode}")
        if channel_sample_mode in {'fixed_per_sample', 'random_every_call', 'first_n'}:
            img = img[chosen, :, :]
    return img


def _load_wald_triplet(path):
    """读取离线Wald三元组，返回Dataset需要的lr/pan/hr。"""
    path = Path(path)
    mat = scipy.io.loadmat(path)
    # 离线Wald数据由data_wald.py固定写入这三个key。
    lr = np.asarray(mat["lr"], dtype=np.float32)
    pan = np.asarray(mat["pan"], dtype=np.float32)
    hr = np.asarray(mat["hr"], dtype=np.float32)
    return lr, pan, hr
