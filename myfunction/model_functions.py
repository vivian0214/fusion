import numpy as np
import scipy
import cv2
import random

def _load_image(path,need_channel):
    """加载图像，支持多种格式"""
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
    C=img.shape[0]
    if C > need_channel:
        chosen = random.sample(range(C), need_channel)
        img = img[chosen, :, :]
    return img
