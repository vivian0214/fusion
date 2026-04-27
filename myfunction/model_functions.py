import numpy as np
import scipy
import cv2
import random
import hashlib

def _load_image(path, need_channel, channel_sample_mode='fixed_per_sample', channel_seed=42):
    """加载图像，支持多种格式
    return: [C, H, W] 的 numpy 数组
    """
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
        if channel_sample_mode == 'fixed_per_sample':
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
        img = img[chosen, :, :]
    return img
