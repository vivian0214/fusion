from pathlib import Path
from functools import partial
from typing import Union

from myfunction.model_functions import _load_image
from myfunction.common_functions import list_files


class TestConfig(dict):
    """Visualization/inference-only config, decoupled from training config.py."""

    # root_path=r'/home/vivian-he/projects/fusion/'
    root_path=Path(r'D:\project\python\fusion\\')
    model_path=root_path/r'checkpoints\model2-train3\best.pth'

    # runtime
    device = "cuda"
    test_batch_size = 1
    test_num_workers = 0

    # data
    pan_channels = 1
    ms_channels = 9
    test_hr_ms_dir = root_path / "data" / "test"
    list_func = staticmethod(partial(list_files, recursive=True))
    channel_sample_mode = 'fixed_per_sample'
    channel_seed = 2026
    read_func = staticmethod(partial(_load_image, need_channel=ms_channels,
                                     channel_sample_mode=channel_sample_mode,
                                     channel_seed=channel_seed))

    # wald/data generation behavior in dataset
    test_use_wald = True
    use_wald = True
    wald_scale = 2
    wald_method = "bicubic"
    pan_method = None
    transform = None

    # model structure (must match training)
    shallow_feat_dim = 64
    shallow_kernel_size = 3
    trans_num_heads = 8
    trans_mlp_ratio = 2
    trans_qkv_bias = True
    trans_num_layers_ms = 4
    trans_num_layers_pan = 2
    trans_num_layers = trans_num_layers_ms
    trans_window_size = 16
    trans_window_ratio = wald_scale
    cross_num_heads = 0
    cross_num_layers = 2
    cross_window_size = trans_window_size
    recon_layers_num = 4

    # checkpoint / outputs
    # checkpoint_path = root_path / "checkpoints" / "model1-train4.pth"
    output_dir = root_path / "results/model2-train3"  # 可视化结果输出目录
