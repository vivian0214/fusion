# 配置可视化与推理运行所需的路径和模型参数。
from pathlib import Path
import sys
from functools import partial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from myfunction.model_functions import _load_image
from myfunction.common_functions import list_files


class TestConfig(dict):
    """Visualization/inference-only config, decoupled from training config.py."""

    # root_path=r'/home/vivian-he/projects/fusion/'
    root_path=PROJECT_ROOT
    model_path=root_path / "checkpoints/model4-train4/best.pth"

    # runtime
    device = "cuda"
    test_batch_size = 1
    test_num_workers = 0
    test_pin_memory = False
    persistent_workers = False
    prefetch_factor = 2
    non_blocking = True
    use_amp = False

    # data
    pan_channels = 1
    ms_channels = 9
    test_hr_ms_dir = root_path / "data" / "cutdata_9ch" / "test"
    list_func = staticmethod(partial(list_files, include_ext='.mat', recursive=True))
    # 旧随机抽通道配置，取消注释可回退：
    # channel_sample_mode = 'fixed_per_sample'
    # channel_seed = 2026
    # read_func = staticmethod(partial(_load_image, need_channel=ms_channels,
    #                                  channel_sample_mode=channel_sample_mode,
    #                                  channel_seed=channel_seed))
    channel_sample_mode = 'known_filter_bank'
    filter_bank_dir = root_path / "data" / "filter_banks"
    # 物理曲线配置需与训练保持一致。
    filter_transmittance_path = root_path / "data" / "physics" / "filter_transmittance_9ch.npz"
    detector_response_path = root_path / "data" / "physics" / "detector_responses.npz"
    use_physics_conditioning = True
    read_func = staticmethod(partial(_load_image, need_channel=ms_channels,
                                     channel_sample_mode=channel_sample_mode,
                                     filter_bank_dir=filter_bank_dir))

    # wald/data generation behavior in dataset
    test_use_wald = True
    use_wald = True
    wald_scale = 2
    wald_method = "bicubic"
    pan_method = None
    use_physical_pan = True
    pan_detector_index = 0
    transform = None
    norm_mode = 'shared_minmax'
    norm_scale = 1.0
    noise_std_lr = 0.01
    noise_std_pan = 0.01
    noise_train_only = True

    # model structure (must match training)
    panformer_n_feats = 64
    panformer_n_heads = 4
    panformer_head_dim = 16
    panformer_win_size = 4
    panformer_n_blocks = 3
    panformer_cross_module = ('pan', 'ms')
    panformer_cat_feat = ('pan', 'ms')
    panformer_sa_fusion = False
    output_clamp = True

    # checkpoint / outputs
    # checkpoint_path = root_path / "checkpoints" / "model1-train4.pth"
    output_dir = root_path / "results/model4-train4"  # 可视化结果输出目录
