# 提供早期图像读取和Wald退化处理辅助函数。
from skimage import exposure
import scipy.ndimage

import numpy as np
import cv2


def load_image_hr(path):
    """
    简单加载图像文件
    Args:
        path: 图像路径
        key:  mat 文件的key

    Returns:

    """
    if path.suffix=='.npy':
        img = np.load(path)

    elif path.suffix=='.tif' or path.suffix=='.tiff':
        img = cv2.imread(path, -1)
        if img is None:
            raise ValueError(f"无法读取图像: {path}")
        if len(img.shape) == 2:
            img = img[np.newaxis, ...]  # [1, H, W]
        else:
            img = img.transpose(2, 0, 1)  # [C, H, W]
    else:
        raise ValueError(f"不支持的文件格式: {path}")

    return img

def load_mat_hr(path,key=None):
    """
    读.mat
    Args:
        path: 绝对路径
        key:

    Returns:

    """
    if path.suffix=='.mat':
        img=scipy.io.loadmat(path)
        key='imgMS'
        if key not in img:
            key='I_MS'
        img=img[key]
        if img.ndim == 3:
            # [H, W, C] -> [C, H, W]
            img = np.transpose(img, (2, 0, 1))
        else:
            raise f'hr img has not 3 dimension'
    else:
        raise ValueError(f"不支持的文件格式: {path}")
    return img

def match_histogram(pan, lr_ms):
    """直方图匹配，使全色图像与多光谱强度分布一致"""
    # 计算多光谱的强度（平均或加权平均）
    if lr_ms.shape[0] == 4:  # 4波段
        # 常见权重：0.25, 0.25, 0.25, 0.25 或根据传感器调整
        intensity = np.mean(lr_ms, axis=0)
    elif lr_ms.shape[0] == 3:  # RGB
        intensity = 0.299 * lr_ms[0] + 0.587 * lr_ms[1] + 0.114 * lr_ms[2]
    else:
        intensity = np.mean(lr_ms, axis=0)

    # 直方图匹配
    matched = exposure.match_histograms(pan[0], intensity, channel_axis=None)
    return matched[np.newaxis, ...]

def _random_crop1(self, lr_ms, pan, hr_ms):
    """随机裁剪为固定大小的patch"""
    _, H, W = lr_ms.shape

    # 确保图像足够大
    if H < self.patch_size or W < self.patch_size:
        # 如果图像太小，进行填充
        pad_h = max(0, self.patch_size - H)
        pad_w = max(0, self.patch_size - W)
        lr_ms = np.pad(lr_ms, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')
        pan = np.pad(pan, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')
        hr_ms = np.pad(hr_ms, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')
        _, H, W = lr_ms.shape

    # 随机选择裁剪位置
    i = np.random.randint(0, H - self.patch_size + 1)
    j = np.random.randint(0, W - self.patch_size + 1)

    lr_ms = lr_ms[:, i:i + self.patch_size, j:j + self.patch_size]
    pan = pan[:, i:i + self.patch_size, j:j + self.patch_size]
    hr_ms = hr_ms[:, i:i + self.patch_size, j:j + self.patch_size]

    return lr_ms, pan, hr_ms

def _random_crop(self, hr_ms):
    """随机裁剪为固定大小的patch"""
    _, H, W = hr_ms.shape

    # 确保图像足够大
    if H < self.patch_size or W < self.patch_size:
        raise f'hr smaller than patch size'

    # 随机选择裁剪位置
    i = np.random.randint(0, H - self.patch_size + 1)
    j = np.random.randint(0, W - self.patch_size + 1)

    # lr_ms = lr_ms[:, i:i + self.patch_size, j:j + self.patch_size]
    # pan = pan[:, i:i + self.patch_size, j:j + self.patch_size]
    hr_ms = hr_ms[:, i:i + self.patch_size, j:j + self.patch_size]

    return hr_ms
# @staticmethod
def _upsample_lr_to_hr(lr_ms, target_shape, method='bicubic'):
    """
    上采样低分辨率图像到目标尺寸

    参数:
        lr_ms: 低分辨率图像 [C, H, W]
        target_shape: 目标形状 (C, H, W) 或 (H, W)
        method: 插值方法

    返回:
        上采样后的图像
    """
    if len(target_shape) == 3:
        _, target_H, target_W = target_shape
    else:
        target_H, target_W = target_shape

    C, H, W = lr_ms.shape
    upsampled = np.zeros((C, target_H, target_W))

    for c in range(C):
        if method == 'bicubic':
            upsampled[c] = cv2.resize(lr_ms[c], (target_W, target_H),
                                      interpolation=cv2.INTER_CUBIC)
        elif method == 'nearest':
            upsampled[c] = cv2.resize(lr_ms[c], (target_W, target_H),
                                      interpolation=cv2.INTER_NEAREST)

    return upsampled

