# 配置训练路径、模型超参数、损失函数和运行参数。
"""

"""

from pathlib import Path

from myfunction.common_functions import list_files, find_latest_file
from myfunction.model_functions import _load_image
from functools import partial

class Config(dict):
    """训练配置参数
    wald，比例2，1：9划分训练、测试
    """
    root_path = Path('/home/vivian-he/projects/fusion')
    # root_path = Path(r'D:\project\python\fusion')

    # 保存与日志
    # experiment_name = "stage pansharpening_v1"
    # experiment_name = "stage pansharpening_v2"  # 模型名
    log_dir = root_path / "tensor_data/model2-train5"  # tensorboard 路径
    save_interval = 20  # 每隔多少epoch保存一次
    save_dir = root_path / "checkpoints/model2-train5"  # 保存点路径

    resume = False  # 是否从指定检查点恢复
    latest_interval = 5
    resume_ckp= find_latest_file(save_dir,extension='.pth')

    # 初始化使用的模型
    start_model=False
    start_ckp = root_path / "checkpoints/model2-train2/best.pth"

    # 训练参数（丹炉）
    stage1_epochs = 1200
    stage2_epochs = 800
    num_epochs = stage1_epochs
    learning_rate = 3e-5
    min_lr=1e-8
    weight_decay = 1e-4
    grad_clip_norm = 1.0
    # weight_decay = 0.01  # unused
    # clip_grad_norm = 1.0  # unused

    use_two_stage = False
    train_stage = 'spatial_pretrain'


    # 两阶段损失权重
    stage1_l1_weight = 0.55
    stage1_sam_weight = 0.20
    stage1_spatial_weight = 0.15
    stage1_correlation_weight = 0.08
    stage1_ssim_weight = 0.0
    stage1_edge_weight = 0.15

    l1_weight = stage1_l1_weight
    sam_weight = stage1_sam_weight
    spatial_weight = stage1_spatial_weight
    correlation_weight = stage1_correlation_weight
    ssim_weight = stage1_ssim_weight
    edge_weight = stage1_edge_weight

    stage2_l1_weight = 0.45
    stage2_sam_weight = 0.20
    stage2_spatial_weight = 0.02
    stage2_correlation_weight = 0.20
    stage2_ssim_weight = 0.0
    stage2_edge_weight = 0.02
    stage2_freeze_backbone = True

    # 运行参数（火候）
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
    num_workers = 16  # 数据加载线程数
    train_batch_size = 16  # 训练集batch
    val_batch_size = 16  # 测试集batch
    warmup_epochs = 5  # 学习率预热
    warm_factor=0.1
    num_workers = 4

    # 训练集数据预处理参数
    pan_channels = 1  # 全色波段数
    ms_channels=9  # 多通道波段数
    # 路径
    train_hr_dir = root_path / "data/cutdata/train"  # hr训练集
    val_hr_dir = root_path / "data/cutdata/val"  # hr测试集
    # io函数
    list_func=staticmethod(partial(list_files,include_ext='.mat',recursive=True))  # 读列表函数
    # 旧随机抽通道配置，取消注释可回退：
    # channel_sample_mode = 'fixed_per_sample'
    # channel_seed = 2026
    # read_func=staticmethod(partial(_load_image, need_channel=ms_channels,
    #                                channel_sample_mode=channel_sample_mode,
    #                                channel_seed=channel_seed))
    channel_sample_mode = 'known_filter_bank'
    train_hr_dir = root_path / "data/cutdata_9ch/train"
    val_hr_dir = root_path / "data/cutdata_9ch/val"
    # train_hr_dir = root_path+"data/cutdata/train"
    # val_hr_dir = root_path+"data/cutdata/val"
    filter_bank_dir = root_path / "data/filter_banks"
    read_func=staticmethod(partial(_load_image, need_channel=ms_channels,
                                   channel_sample_mode=channel_sample_mode,
                                   filter_bank_dir=filter_bank_dir))  # 读文件函数

    # wald参数
    use_wald=True  # 是否wald降采样生成
    pan_method = None
    wald_scale=2  # 降采样比例
    wald_method='bicubic'
    # Wald 退化过程附加轻微散粒噪声（乘性）
    noise_std_lr = 0.01
    noise_std_pan = 0.01
    noise_train_only = True

    # 归一化策略（lr/pan/hr 使用同一标尺）
    norm_mode = 'shared_minmax'   # optional: shared_minmax/global_scale/none
    norm_scale = 1.0
    # 数据生成方式
    transform = None  # 数据增强函数
    split_data=False  # 训练数据与测试数据放一起
    # split_factor=0.1  # 测试训练比例
    # patch_size=128  # 图块大小

    # need_channel=4  测试后可删
    # sp_chose_method=None  测试后可删

    # 模型参数
    # 浅层
    shallow_feat_dim = 64
    shallow_kernel_size=3
    # transformer
    trans_num_heads=8
    trans_mlp_ratio=2
    trans_qkv_bias=True # liner是否使用kx+b的b
    trans_num_layers_ms=4
    trans_num_layers_pan=2  # PAN 分支减半（与 MS 分支分开配置）
    trans_num_layers=trans_num_layers_ms  # 兼容旧代码
    trans_window_size = 16 # transformer window size
    trans_window_ratio=wald_scale  # 分层窗口比例，与 wald_scale 保持一致
    # 融合
    cross_num_heads=trans_num_heads
    cross_num_layers=2  # CrossAttentionDecoder 作用在 MS 后 n 层
    cross_window_size=trans_window_size
    # 重建
    recon_layers_num=4
    recon_kernel_size=3
    residual_alpha_init = 0.2

    # depths = [2, 2, 2]  # unused
    # window_size = 8  # 窗口大小

    # # # 训练完成测试运行结果配置
    # test_hr_ms_dir=root_path+r'data/cutdata/test'  # 可视化参数路径
    # # result_dir = "results"  # unused
    # test_batch_size=2
    # test_num_workers=2
    # test_use_wald=True

