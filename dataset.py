# 构建Wald全色锐化训练使用的数据集和DataLoader。
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
import cv2
import random
from typing import Any, Callable, Dict, List, Optional, Tuple
from myfunction.physics_functions import build_physical_pan_method

class _PansharpeningDataset(Dataset):
    """全色锐化数据集，支持Wald协议"""

    def __init__(self, data_list: List[Any],
                 read_func: Callable[..., Any],
                 scale: int,
                 data_channel: int,
                 transform: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]],
                 training: bool,
                 use_wald: bool,
                 wald_method: str,
                 pan_method: Optional[Callable[[np.ndarray], np.ndarray]],
                 norm_mode: str,
                 norm_scale: float,
                 noise_std_lr: float,
                 noise_std_pan: float,
                 noise_train_only: bool,
                 use_physical_pan: bool,
                 filter_transmittance_path,
                 detector_response_path,
                 pan_detector_index: int) -> None:
        """
        data_list与read_func对应，hr、lr、pan，usewald时只需要hr
        Args:
            data_list: 数据list，一个item对应一组数据，应是可迭代对象
            transform: 数据增强函数，train only
            training: 训练数据标志
            use_wald:  是否使用Wald协议生成数据
            scale:  Wald协议中的降采样比例
            wald_method:  Wald协议中的下采样方法，默认bicubic，可选gaussian
            pan_method:  wald计算pan，默认各通道平均值，pan_method(
            data_channel: 多光谱数据通道数
            read_func: data_list[idx]的读入函数，read_func(data_list[idx]): hr (wald) 或 lr, pan, hr (none wald)，格式应为ndarray[c,h,w]
        """

        self.data_list = data_list
        self.transform = transform
        self.training = training
        self.use_wald = use_wald
        if use_physical_pan:
            # Wald的PAN由滤光片透过率和指定探测器响应的重叠权重生成。
            self.pan_method = build_physical_pan_method(
                filter_transmittance_path,
                detector_response_path,
                pan_detector_index,
            )
        else:
            self.pan_method = pan_method
        self.scale = scale
        self.wald_method = wald_method
        self.data_channel=data_channel
        self.read_func = read_func
        self.norm_mode = norm_mode
        self.norm_scale = norm_scale
        if noise_std_lr < 0:
            raise ValueError(f'noise_std_lr should >= 0, got {noise_std_lr}')
        if noise_std_pan < 0:
            raise ValueError(f'noise_std_pan should >= 0, got {noise_std_pan}')
        self.noise_std_lr = noise_std_lr
        self.noise_std_pan = noise_std_pan
        self.noise_train_only = noise_train_only

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        """
        获取一个数据，数据增强
        Args:
            idx:

        Returns: lr[C,w,h], pan[1,W,H], hr[C,W,H]

        """
        # 读取lr, pan, hr
        if self.use_wald:
            # Wald协议：从HR MS生成LR MS
            hr= self.read_func(self.data_list[idx])
            lr,pan=self._wald(hr)
        else:
            # 直接读取LR HR pan
            lr, pan, hr=self.read_func(self.data_list[idx])

        C, H, W = hr.shape

        if C != self.data_channel:
            raise ValueError(f'hr size:{hr.shape[0]} not equal to data_channel:{self.data_channel}')

        if len(pan.shape) == 2: # 维度统一
            pan = pan[np.newaxis, ...]

        # 同一标尺归一化，保持 lr/pan/hr 之间相对关系
        lr, pan, hr = self._normalize_triplet(lr, pan, hr)

        # 直方图匹配
        # pan = self._match_histogram(pan, lr_ms)

        # 数据增强
        if self.transform and self.training:
            lr, pan, hr = self.transform(
                lr, pan, hr
            )

        # 转换为tensor
        lr = torch.FloatTensor(lr)
        pan = torch.FloatTensor(pan)
        hr = torch.FloatTensor(hr)

        return lr, pan, hr

    def _wald(self, hr:np.ndarray):
        """
        根据wald规则下采样，默认双三次下采样lr，平均求pan
        Args:
            hr: [C,H,W]

        Returns:
            lr: 低分辨率多光谱图像 [C, H/scale, W/scale]
            pan: 全色图像 [C, H/scale, W/scale]

        """
        C, H, W = hr.shape
        if self.wald_method == 'gaussian':
            # 高斯模糊+下采样
            sigma = self.scale / np.pi
            lr_ms = np.zeros((C, H // self.scale, W // self.scale))
            for c in range(C):
                # 使用 OpenCV 的高斯模糊替代 scipy
                blurred = cv2.GaussianBlur(hr[c], (0, 0), sigmaX=sigma)
                lr_ms[c] = blurred[::self.scale, ::self.scale]
        else:
            # 双三次下采样
            lr_ms = np.zeros((C, H // self.scale, W // self.scale))
            for c in range(C):
                lr_ms[c] = cv2.resize(hr[c], (W // self.scale, H // self.scale),
                                      interpolation=cv2.INTER_CUBIC)
        if self.pan_method is None:
            pan=np.mean(hr,axis=0)
        else:
            pan = self.pan_method(hr)

        # 退化模型：在 LR 与 PAN 上添加轻微散粒噪声
        if (not self.noise_train_only) or self.training:
            if self.noise_std_lr > 0:
                lr_ms = self._add_speckle_noise(lr_ms, self.noise_std_lr)
            if self.noise_std_pan > 0:
                pan = self._add_speckle_noise(pan, self.noise_std_pan)

        return lr_ms,pan

    @staticmethod
    def _add_speckle_noise(img: np.ndarray, std: float):
        noisy = img.astype(np.float32) * (1.0 + np.random.normal(0.0, std, size=img.shape).astype(np.float32))
        return np.clip(noisy, a_min=0.0, a_max=None)

    def _normalize_triplet(self, lr, pan, hr):
        lr = lr.astype(np.float32)
        pan = pan.astype(np.float32)
        hr = hr.astype(np.float32)

        if self.norm_mode == 'none':
            return lr, pan, hr

        if self.norm_mode == 'global_scale':
            scale = float(self.norm_scale)
            if scale <= 0:
                raise ValueError(f'norm_scale should > 0 for global_scale, got {scale}')
            return lr / scale, pan / scale, hr / scale

        if self.norm_mode == 'shared_minmax':
            ref_min = hr.min()
            ref_max = hr.max()
            if ref_max > ref_min:
                denom = ref_max - ref_min
                lr = (lr - ref_min) / denom
                pan = (pan - ref_min) / denom
                hr = (hr - ref_min) / denom
            return lr, pan, hr

        raise ValueError(f'Unsupported norm_mode: {self.norm_mode}')


def _make_loader_kwargs(
        batch_size: int,
        shuffle: bool,
        num_workers: int,
        pin_memory: bool,
        drop_last: bool,
        config) -> Dict[str, Any]:
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = config.persistent_workers
        kwargs["prefetch_factor"] = config.prefetch_factor
    return kwargs


def get_train_loaders(config):
    """获取训练和验证数据加载器"""
    if config.split_data:  # 比例f划分测试训练
        # print(type(config.train_hr_dir), config.train_hr_dir)
        # hr_dir=config.train_hr_dir
        data_list = config.list_func(config.train_hr_dir)
        train_data_list, val_data_list = _split_data(data_list, config.split_factor)
    else:
        if config.val_hr_dir is None: raise ValueError('none split need val_hr_dir')
        train_data_list = config.list_func(config.train_hr_dir)
        val_data_list = config.list_func(config.val_hr_dir)

    # 创建Dataset
    train_dataset = _PansharpeningDataset(data_list=train_data_list, read_func=config.read_func,
                                          scale=config.wald_scale, data_channel=config.ms_channels,
                                          transform=config.transform, training=True, use_wald=config.use_wald,
                                          wald_method=config.wald_method, pan_method=config.pan_method,
                                          norm_mode=config.norm_mode,
                                          norm_scale=config.norm_scale,
                                          noise_std_lr=config.noise_std_lr,
                                          noise_std_pan=config.noise_std_pan,
                                          noise_train_only=config.noise_train_only,
                                          use_physical_pan=config.use_wald and config.use_physical_pan,
                                          filter_transmittance_path=config.filter_transmittance_path,
                                          detector_response_path=config.detector_response_path,
                                          pan_detector_index=config.pan_detector_index)
    val_dataset = _PansharpeningDataset(data_list=val_data_list, read_func=config.read_func, scale=config.wald_scale,
                                        data_channel=config.ms_channels, transform=config.transform, training=False,
                                        use_wald=config.use_wald, wald_method=config.wald_method,
                                        pan_method=config.pan_method,
                                        norm_mode=config.norm_mode,
                                        norm_scale=config.norm_scale,
                                        noise_std_lr=config.noise_std_lr,
                                        noise_std_pan=config.noise_std_pan,
                                        noise_train_only=config.noise_train_only,
                                        use_physical_pan=config.use_wald and config.use_physical_pan,
                                        filter_transmittance_path=config.filter_transmittance_path,
                                        detector_response_path=config.detector_response_path,
                                        pan_detector_index=config.pan_detector_index)

    train_loader = DataLoader(
        train_dataset,
        **_make_loader_kwargs(
            batch_size=config.train_batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            drop_last=True,
            config=config,
        ),
    )
    val_loader = DataLoader(
        val_dataset,
        **_make_loader_kwargs(
            batch_size=config.val_batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            drop_last=False,
            config=config,
        ),
    )

    return train_loader, val_loader

def get_test_loaders(config):
    """获取可视化测试加载器"""
    test_data_list = config.list_func(config.test_hr_ms_dir)

    # 创建Dataset
    test_dataset = _PansharpeningDataset(data_list=test_data_list, read_func=config.read_func, scale=config.wald_scale,
                                         data_channel=config.ms_channels, transform=config.transform, training=False,
                                         use_wald=config.test_use_wald, wald_method=config.wald_method,
                                         pan_method=config.pan_method,
                                         norm_mode=config.norm_mode,
                                         norm_scale=config.norm_scale,
                                         noise_std_lr=config.noise_std_lr,
                                         noise_std_pan=config.noise_std_pan,
                                         noise_train_only=config.noise_train_only,
                                         use_physical_pan=config.test_use_wald and config.use_physical_pan,
                                         filter_transmittance_path=config.filter_transmittance_path,
                                         detector_response_path=config.detector_response_path,
                                         pan_detector_index=config.pan_detector_index)

    test_loader = DataLoader(
        test_dataset,
        **_make_loader_kwargs(
            batch_size=config.test_batch_size,
            shuffle=True,
            num_workers=config.test_num_workers,
            pin_memory=config.test_pin_memory,
            drop_last=True,
            config=config,
        ),
    )

    return test_loader

def _split_data(data_list, split_factor):
    # data_list = list_files(config.train_hr_dir, include_ext='mat', recursive=True)
    # print(f'found {len(data_list)} data')
    # indices = np.random.permutation(len(data_list))
    random.shuffle(data_list)
    # 计算分割点
    split_point = int(len(data_list) * split_factor)

    # 获取对应元素
    test_data_list = data_list[:split_point]
    train_data_list = data_list[split_point:]
    print(f'train num: {len(train_data_list)}')
    print(f'test num: {len(test_data_list)}')
    return train_data_list, test_data_list
