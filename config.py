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
    log_dir = root_path / "tensor_data/model4-train4"  # tensorboard 路径
    save_interval = 20  # 每隔多少epoch保存一次
    save_dir = root_path / "checkpoints/model4-train4"  # 保存点路径

    resume = False  # 是否从指定检查点恢复
    latest_interval = 5
    resume_ckp= find_latest_file(save_dir,extension='.pth')

    # 初始化使用的模型
    start_model=False
    start_ckp = None

    # 训练参数（丹炉）
    stage1_epochs = 10000
    stage2_epochs = 800
    num_epochs = stage1_epochs
    learning_rate = 3e-5
    min_lr=1e-7
    weight_decay = 1e-4
    grad_clip_norm = 1.0
    # weight_decay = 0.01  # unused
    # clip_grad_norm = 1.0  # unused

    use_two_stage = False
    train_stage = 'spatial_pretrain'


    # 两阶段损失权重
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
    hold_lr_epochs = 0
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
    # 物理曲线：滤光片透过率为[9,L]，探测器响应为[2,L]，支持npz/npy/csv/txt。
    filter_transmittance_path = root_path / "data/physics/filter_transmittance_9ch.npz"
    detector_response_path = root_path / "data/physics/detector_responses.npz"
    use_physics_conditioning = True
    read_func=staticmethod(partial(_load_image, need_channel=ms_channels,
                                   channel_sample_mode=channel_sample_mode,
                                   filter_bank_dir=filter_bank_dir))  # 读文件函数

    # wald参数
    use_wald=True  # 是否wald降采样生成
    pan_method = None
    use_physical_pan = True
    pan_detector_index = 0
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

    # PanFormer风格模型参数
    panformer_n_feats = 64
    panformer_n_heads = 4
    panformer_head_dim = 16
    panformer_win_size = 4
    panformer_n_blocks = 3
    panformer_cross_module = ('pan', 'ms')  # 融合特征来源，选项：'pan', 'ms'，至少一个
    panformer_cat_feat = ('pan', 'ms')  # 连接特征来源，选项：'pan', 'ms'，至少一个
    panformer_sa_fusion = False # 是否在编码器阶段就进行自注意力融合
    output_clamp = True

    # depths = [2, 2, 2]  # unused
    # window_size = 8  # 窗口大小

    # # # 训练完成测试运行结果配置
    # test_hr_ms_dir=root_path+r'data/cutdata/test'  # 可视化参数路径
    # # result_dir = "results"  # unused
    # test_batch_size=2
    # test_num_workers=2
    # test_use_wald=True

