# 将裁切后的高光谱样本预计算为固定9通道MAT文件。
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as scio

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from myfunction.model_functions import _load_image


SPLITS = ("train", "val", "test")
MAT_KEY = "imgMS"


def _read_source_info(mat_path: Path):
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
        return json.loads(str(raw))
    except Exception:
        return {}


def _count_split(root: Path, split: str):
    split_dir = root / split
    if not split_dir.exists():
        return 0
    return len(list(split_dir.glob("*.mat")))


def precompute_cutdata_9ch(
        src_root: Path,
        dst_root: Path,
        filter_bank_dir: Path,
        need_channel: int = 9,
        overwrite: bool = False,
        dry_run: bool = False):
    manifest = []
    summary = {"src_root": str(src_root), "dst_root": str(dst_root), "splits": {}}

    for split in SPLITS:
        src_dir = src_root / split
        dst_dir = dst_root / split
        src_files = sorted(src_dir.glob("*.mat")) if src_dir.exists() else []
        split_stats = {"source": len(src_files), "written": 0, "skipped_existing": 0, "errors": 0}

        if not dry_run:
            dst_dir.mkdir(parents=True, exist_ok=True)

        for src_path in src_files:
            dst_path = dst_dir / src_path.name
            if dst_path.exists() and not overwrite:
                split_stats["skipped_existing"] += 1
                manifest.append({
                    "split": split,
                    "source": str(src_path),
                    "output": str(dst_path),
                    "status": "skipped_existing",
                })
                continue

            try:
                img_chw = _load_image(
                    src_path,
                    need_channel=need_channel,
                    channel_sample_mode="known_filter_bank",
                    filter_bank_dir=filter_bank_dir,
                )
                if img_chw.shape[0] != need_channel:
                    raise ValueError(f"{src_path} produced shape {img_chw.shape}, expected C={need_channel}")
                img_hwc = np.transpose(img_chw, (1, 2, 0)).astype(np.float32, copy=False)
                source_info = _read_source_info(src_path)
                source_info["precomputed_9ch"] = {
                    "source_path": str(src_path),
                    "filter_bank_dir": str(filter_bank_dir),
                    "need_channel": need_channel,
                }

                if not dry_run:
                    scio.savemat(
                        str(dst_path),
                        {
                            MAT_KEY: img_hwc,
                            "source_info": json.dumps(source_info, ensure_ascii=False),
                        },
                        do_compression=True,
                    )

                split_stats["written"] += 1
                manifest.append({
                    "split": split,
                    "source": str(src_path),
                    "output": str(dst_path),
                    "status": "written" if not dry_run else "dry_run",
                    "shape": list(img_hwc.shape),
                })
            except Exception as exc:
                split_stats["errors"] += 1
                manifest.append({
                    "split": split,
                    "source": str(src_path),
                    "output": str(dst_path),
                    "status": "error",
                    "error": str(exc),
                })

        summary["splits"][split] = split_stats

    summary["source_total"] = sum(_count_split(src_root, split) for split in SPLITS)
    summary["output_total"] = sum(_count_split(dst_root, split) for split in SPLITS) if dst_root.exists() else 0

    if not dry_run:
        manifest_dir = dst_root / "manifest"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        with (manifest_dir / "precompute_9ch_manifest.json").open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "items": manifest}, f, indent=2, ensure_ascii=False)

    return summary, manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute cutdata into fixed 9-channel imgMS mat files.")
    parser.add_argument("--src-root", type=Path, default=PROJECT_ROOT / "data" / "cutdata")
    parser.add_argument("--dst-root", type=Path, default=PROJECT_ROOT / "data" / "cutdata_9ch")
    parser.add_argument("--filter-bank-dir", type=Path, default=PROJECT_ROOT / "data" / "filter_banks")
    parser.add_argument("--need-channel", type=int, default=9)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    summary, manifest = precompute_cutdata_9ch(
        src_root=args.src_root,
        dst_root=args.dst_root,
        filter_bank_dir=args.filter_bank_dir,
        need_channel=args.need_channel,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    errors = [item for item in manifest if item["status"] == "error"]
    if errors:
        print(f"Errors: {len(errors)}")
        for item in errors[:10]:
            print(f"{item['source']}: {item['error']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
