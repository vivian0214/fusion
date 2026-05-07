# 离线生成Wald协议三元组: lr, pan, hr。
#
# 这个脚本用于把cutdata中的原始HR-MS样本预处理成训练直接读取的三元组文件。
# 每个源文件先通过filter_banks投影为9通道HR，再生成PAN和9通道LR。
# Dataset不再在线执行Wald退化，因此训练前需要先运行本脚本。
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import scipy.io as scio

from myfunction.model_functions import _load_image
from myfunction.common_functions import define_path, list_files
from myfunction.physics_functions import build_physical_pan_method

SPLITS = ("train", "val", "test")
MAT_KEYS = ("lr", "pan", "hr")
PROJECT_ROOT = Path(r'D:\project\python\fusion')


@dataclass
class WaldConfig:
    """data_wald.py的运行配置。

    src_root必须包含train/val/test三个子目录。
    dst_root会按相同split结构写出.mat文件。
    源文件文件名保持不变；如果同一个split内递归扫描到重复文件名，直接报错。
    """

    src_root: Path = PROJECT_ROOT / "data" / "cutdata"
    dst_root: Path = PROJECT_ROOT / "data" / "wald_9ch"
    filter_bank_dir: Path = PROJECT_ROOT / "data" / "filter_banks"
    filter_transmittance_path: Path = PROJECT_ROOT / "data" / "physics" / "filter_transmittance_9ch.npz"
    detector_response_path: Path = PROJECT_ROOT / "data" / "physics" / "detector_responses.npz"
    ms_channels: int = 9
    scale: int = 2
    wald_method: str = "bicubic"
    use_physical_pan: bool = True
    pan_detector_index: int = 0
    noise_std_lr: float = 0.01
    noise_std_pan: float = 0.01
    overwrite: bool = False
    dry_run: bool = False

    def __post_init__(self):
        """规范化配置类型并立即校验，避免后续流程使用非法参数。"""
        self.src_root = Path(self.src_root)
        self.dst_root = Path(self.dst_root)
        self.filter_bank_dir = Path(self.filter_bank_dir)
        self.filter_transmittance_path = Path(self.filter_transmittance_path)
        self.detector_response_path = Path(self.detector_response_path)
        self.wald_method = str(self.wald_method).lower()
        self.validate()

    def validate(self):
        """校验基础参数和源数据根目录。缺少必要输入时直接报错。"""
        if self.scale <= 0:
            raise ValueError(f"scale should > 0, got {self.scale}")
        if self.wald_method not in {"bicubic", "gaussian"}:
            raise ValueError(f"Unsupported wald_method: {self.wald_method}")
        if self.noise_std_lr < 0:
            raise ValueError(f"noise_std_lr should >= 0, got {self.noise_std_lr}")
        if self.noise_std_pan < 0:
            raise ValueError(f"noise_std_pan should >= 0, got {self.noise_std_pan}")
        if self.ms_channels <= 0:
            raise ValueError(f"ms_channels should > 0, got {self.ms_channels}")
        if not self.src_root.is_dir():
            raise FileNotFoundError(f"src_root not found or not a directory: {self.src_root}")
        if not self.filter_bank_dir.is_dir():
            raise FileNotFoundError(f"filter_bank_dir not found or not a directory: {self.filter_bank_dir}")
        if self.use_physical_pan and not self.filter_transmittance_path.is_file():
            raise FileNotFoundError(f"filter_transmittance_path not found: {self.filter_transmittance_path}")
        if self.use_physical_pan and not self.detector_response_path.is_file():
            raise FileNotFoundError(f"detector_response_path not found: {self.detector_response_path}")

    def to_summary(self):
        """生成manifest中的summary基础信息。"""
        return {
            "src_root": str(self.src_root),
            "dst_root": str(self.dst_root),
            "filter_bank_dir": str(self.filter_bank_dir),
            "filter_transmittance_path": str(self.filter_transmittance_path),
            "detector_response_path": str(self.detector_response_path),
            "ms_channels": self.ms_channels,
            "scale": self.scale,
            "wald_method": self.wald_method,
            "use_physical_pan": self.use_physical_pan,
            "pan_detector_index": self.pan_detector_index,
            "noise_std_lr": self.noise_std_lr,
            "noise_std_pan": self.noise_std_pan,
            "splits": {},
        }


def _read_source_info(path: Path):
    """读取源.mat里的source_info，并解析为dict。

    非.mat源文件没有source_info，返回空dict。
    如果source_info存在但不是合法JSON，直接抛出异常，便于暴露数据问题。
    """
    if path.suffix != ".mat":
        return {}
    mat = scio.loadmat(str(path))
    if "source_info" not in mat:
        return {}
    raw = mat["source_info"]
    if isinstance(raw, np.ndarray):
        raw = raw.squeeze()
        if raw.shape == ():
            raw = raw.item()
        else:
            raw = "".join(str(x) for x in raw.ravel())
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(str(raw))


def _add_speckle_noise(img: np.ndarray, std: float):
    """添加乘性散粒噪声: noisy = img * (1 + N(0, std))。"""
    if std <= 0:
        return img
    noisy = img.astype(np.float32) * (1.0 + np.random.normal(0.0, std, size=img.shape).astype(np.float32))
    return np.clip(noisy, a_min=0.0, a_max=None)


def make_wald_triplet(hr: np.ndarray, scale: int, wald_method: str, noise_std_lr: float, noise_std_pan: float,
                      pan_method=None):
    """从HR-MS生成Wald三元组。

    输入:
        hr: [C,H,W] 高分辨率多光谱数据。

    输出:
        lr_ms: [C,H/scale,W/scale]，由HR-MS空间退化得到。
        pan: [1,H,W]，当前用HR-MS各通道均值模拟PAN。
        hr: [C,H,W]，原始HR-MS，作为监督目标保存。

    退化逻辑:
        bicubic: 每个波段直接双三次下采样。
        gaussian: 每个波段先高斯模糊，再按scale间隔采样。
    """

    hr = np.asarray(hr, dtype=np.float32)
    if hr.ndim != 3:
        raise ValueError(f"hr should have shape [C,H,W], got {hr.shape}")
    c, h, w = hr.shape
    if h < scale or w < scale:
        raise ValueError(f"hr spatial shape {hr.shape[-2:]} smaller than scale={scale}")

    out_h = h // scale
    out_w = w // scale
    lr_ms = np.zeros((c, out_h, out_w), dtype=np.float32)
    method = wald_method.lower()
    if method == "gaussian":
        # Wald高斯退化：先模拟低通模糊，再采样到LR网格。
        sigma = scale / np.pi
        for band in range(c):
            blurred = cv2.GaussianBlur(hr[band], (0, 0), sigmaX=sigma)
            lr_ms[band] = blurred[::scale, ::scale][:out_h, :out_w]
    elif method == "bicubic":
        # 简化退化：直接使用OpenCV双三次插值降采样。
        for band in range(c):
            lr_ms[band] = cv2.resize(hr[band], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    else:
        raise ValueError(f"Unsupported wald_method: {wald_method}")

    if pan_method is None:
        pan = np.mean(hr, axis=0, dtype=np.float32)
    else:
        pan = pan_method(hr)
    pan = pan[np.newaxis, ...]
    # 噪声在离线阶段一次性固化，训练时Dataset不再随机添加Wald噪声。
    lr_ms = _add_speckle_noise(lr_ms, noise_std_lr).astype(np.float32, copy=False)
    pan = _add_speckle_noise(pan, noise_std_pan).astype(np.float32, copy=False)
    return lr_ms, pan, hr


def _write_triplet(dst_path: Path, lr: np.ndarray, pan: np.ndarray, hr: np.ndarray, source_info: dict):
    """把三元组写成.mat文件，固定key为lr/pan/hr/source_info。"""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    scio.savemat(
        str(dst_path),
        {
            "lr": lr.astype(np.float32, copy=False),
            "pan": pan.astype(np.float32, copy=False),
            "hr": hr.astype(np.float32, copy=False),
            "source_info": json.dumps(source_info, ensure_ascii=False),
        },
        do_compression=True,
    )


def generate_wald_dataset(config: WaldConfig):
    """批量生成离线Wald数据集。

    主流程:
        1. 按train/val/test遍历src_root中的源文件。
        2. 使用filter_banks把源HR-MS投影为9通道HR。
        3. 由9通道HR生成PAN和9通道LR。
        4. 按原文件名写到dst_root对应split目录。
        5. 写出.mat文件，并记录manifest。

    dry_run=True时不写文件，只执行读取、退化和统计，适合正式生成前检查数据。
    """
    config.validate()
    summary = config.to_summary()
    manifest = []
    pan_method = None
    if config.use_physical_pan:
        # 离线Wald的PAN使用与模型一致的滤光片/探测器物理曲线。
        pan_method = build_physical_pan_method(
            config.filter_transmittance_path,
            config.detector_response_path,
            config.pan_detector_index,
        )

    for split in SPLITS:
        src_dir = config.src_root / split
        dst_dir = config.dst_root / split
        src_files = list_files(src_dir, include_ext=[".mat", ".npz", ".tif", ".tiff"], recursive=True)
        if not src_files:
            raise FileNotFoundError(f"no source files found in split directory: {src_dir}")
        stats = {"source": len(src_files), "written": 0}
        seen_output_names = set()

        for src_path in src_files:
            # 输出只保留原文件名，不保留递归子目录。
            dst_path = (dst_dir / src_path.name).with_suffix(".mat")
            if dst_path.name in seen_output_names:
                raise FileExistsError(f"duplicate output filename in split '{split}': {dst_path.name}")
            seen_output_names.add(dst_path.name)
            if dst_path.exists() and not config.overwrite:
                raise FileExistsError(f"output file already exists: {dst_path}")

            # _load_image负责读取源文件，并根据filter_bank_dir投影成9通道HR。
            hr = _load_image(
                src_path,
                need_channel=config.ms_channels,
                channel_sample_mode="known_filter_bank",
                filter_bank_dir=config.filter_bank_dir,
            )
            lr, pan, hr = make_wald_triplet(
                hr=hr,
                scale=config.scale,
                wald_method=config.wald_method,
                noise_std_lr=config.noise_std_lr,
                noise_std_pan=config.noise_std_pan,
                pan_method=pan_method,
            )
            source_info = _read_source_info(src_path)
            # source_info用于追踪数据来源和Wald退化参数，便于复现实验。
            source_info["wald"] = {
                "source_path": str(src_path),
                "scale": config.scale,
                "wald_method": config.wald_method,
                "noise_std_lr": config.noise_std_lr,
                "noise_std_pan": config.noise_std_pan,
                "ms_channels": config.ms_channels,
                "filter_bank_dir": str(config.filter_bank_dir),
                "filter_transmittance_path": str(config.filter_transmittance_path),
                "detector_response_path": str(config.detector_response_path),
                "use_physical_pan": config.use_physical_pan,
                "pan_detector_index": config.pan_detector_index,
                "keys": MAT_KEYS,
            }

            if not config.dry_run:
                define_path(dst_dir)
                _write_triplet(dst_path, lr, pan, hr, source_info)

            stats["written"] += 1
            manifest.append({
                "split": split,
                "source": str(src_path),
                "output": str(dst_path),
                "status": "dry_run" if config.dry_run else "written",
                "lr_shape": list(lr.shape),
                "pan_shape": list(pan.shape),
                "hr_shape": list(hr.shape),
            })

        summary["splits"][split] = stats

    if not config.dry_run:
        # manifest记录每个样本的输入、输出、shape和状态。
        manifest_dir = config.dst_root / "manifest"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        with (manifest_dir / "wald_manifest.json").open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "items": manifest}, f, indent=2, ensure_ascii=False)

    return summary, manifest


def main():
    """命令行入口。"""
    config = WaldConfig()
    summary, manifest = generate_wald_dataset(config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
