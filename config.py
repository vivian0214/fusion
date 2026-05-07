"""训练配置：一阶段空间预训练，不启用物理条件模块。"""

from functools import partial
from pathlib import Path

from myfunction.common_functions import find_latest_file, list_files
from myfunction.model_functions import _load_wald_triplet


class Config(dict):
    """全色锐化训练配置。"""

    root_path = Path('/home/vivian-he/projects/fusion')
    # root_path = Path(r'D:\project\python\fusion')

    # 保存与日志：一阶段输出目录。
    log_dir = root_path / "tensor_data/model5-train1"
    save_interval = 20
    save_dir = root_path / "checkpoints/model5-train1"

    resume = False
    latest_interval = 5
    resume_ckp = find_latest_file(save_dir, extension='.pth')

    # 一阶段从零训练。
    start_model = False
    start_ckp = None

    stage1_epochs = 10000
    stage2_epochs = 800
    num_epochs = stage1_epochs
    learning_rate = 3e-5
    min_lr = 1e-7
    weight_decay = 1e-4
    grad_clip_norm = 1.0
    use_two_stage = False
    train_stage = 'spatial_pretrain'

    loss_type = 'l1'
    stage1_l1_weight = 1.0
    stage1_sam_weight = 0.0
    stage1_spatial_weight = 0.0
    stage1_correlation_weight = 0.0
    stage1_ssim_weight = 0.0
    stage1_edge_weight = 0.0

    l1_weight = stage1_l1_weight
    sam_weight = stage1_sam_weight
    spatial_weight = stage1_spatial_weight
    correlation_weight = stage1_correlation_weight
    ssim_weight = stage1_ssim_weight
    edge_weight = stage1_edge_weight

    stage2_l1_weight = 1.0
    stage2_sam_weight = 0.0
    stage2_spatial_weight = 0.0
    stage2_correlation_weight = 0.0
    stage2_ssim_weight = 0.0
    stage2_edge_weight = 0.0
    stage2_freeze_backbone = True

    device = 'cuda'
    pin_memory = True
    persistent_workers = True
    prefetch_factor = 2
    non_blocking = True
    set_to_none = True
    cudnn_benchmark = True
    use_amp = False
    profile_timing = False
    val_interval = 1
    num_workers = 4
    train_batch_size = 16
    val_batch_size = 16
    warmup_epochs = 5
    hold_lr_epochs = 0
    warm_factor = 0.1

    pan_channels = 1
    ms_channels = 9
    train_hr_dir = root_path / "data/wald_9ch/train"
    val_hr_dir = root_path / "data/wald_9ch/val"
    list_func = staticmethod(partial(list_files, include_ext='.mat', recursive=True))

    # 离线Wald三元组读取：每个样本直接返回lr/pan/hr。
    read_func = staticmethod(_load_wald_triplet)

    # 一阶段不启用物理条件模块；二阶段再读取这些物理曲线。
    filter_bank_dir = root_path / "data/filter_banks"
    filter_transmittance_path = root_path / "data/physics/filter_transmittance_9ch.npz"
    detector_response_path = root_path / "data/physics/detector_responses.npz"
    use_physics_conditioning = False

    # 读取离线三元组时不在线执行Wald，也不在线用物理权重生成PAN。
    use_wald = False
    pan_method = None
    use_physical_pan = False
    pan_detector_index = 0
    wald_scale = 2
    wald_method = 'bicubic'
    noise_std_lr = 0.01
    noise_std_pan = 0.01
    noise_train_only = True

    norm_mode = 'shared_minmax'
    norm_scale = 1.0
    transform = None
    split_data = False

    panformer_n_feats = 64
    panformer_n_heads = 4
    panformer_head_dim = 16
    panformer_win_size = 4
    panformer_n_blocks = 3
    panformer_cross_module = ('pan', 'ms')
    panformer_cat_feat = ('pan', 'ms')
    panformer_sa_fusion = False
    output_clamp = True
