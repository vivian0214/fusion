"""

"""

from myfunction.common_functions import list_files,find_latest_file
from myfunction.model_functions import _load_image
from functools import partial

class Config(dict):
    """训练配置参数
    wald，比例2，1：9划分训练、测试
    """
    root_path=r'/home/vivian-he/projects/fusion/'
    # root_path=r'D:\project\python\fusion\\'

    # 保存与日志
    # experiment_name = "stage pansharpening_v1"
    # experiment_name = "stage pansharpening_v2"  # 模型名
    log_dir = "tensor_data_moedl2-2"  # tensorboard 路径
    save_interval = 20  # 每隔多少epoch保存一次
    save_dir = root_path+"/checkpoints_model2-2"  # 保存点路径

    resume = False  # 是否从指定检查点恢复
    resume_ckp= find_latest_file(save_dir,extension='.pth')

    # 初始化使用的模型
    start_model=True
    start_ckp = r'checkpoints_model2-1/epoch_2000.pth'

    # 训练参数（丹炉）
    num_epochs = 2000
    learning_rate = 1e-5
    min_lr=1e-8
    # weight_decay = 0.01  # unused
    # clip_grad_norm = 1.0  # unused

    # 损失函数权重（炼丹）
    l1_weight = 0.8
    sam_weight = 0.05  # 中等光谱权重 sam_loss系数,l1loss 一阶段0.005
    spatial_weight = 0.05  # 先提高空间约束权重，强化细节/边缘学习
    correlation_weight = 0  # 较低相关性权重 波段相关性保持
    ssim_weight = 0
    edge_weight = 0.02  # 边缘一致性（pred vs target）

    # 运行参数（火候）
    device = 'cuda'
    num_workers = 16  # 数据加载线程数
    train_batch_size = 16  # 训练集batch
    val_batch_size = 16  # 测试集batch
    warmup_epochs = 5  # 学习率预热
    warm_factor=0.1

    # 训练集数据预处理参数
    pan_channels = 1  # 全色波段数
    ms_channels=9  # 多通道波段数
    # 路径
    train_hr_dir = root_path+r"data/train"  # hr训练集
    val_hr_dir = root_path+r"data/val"  # hr测试集
    # io函数
    list_func=staticmethod(partial(list_files,include_ext='.mat',recursive=True))  # 读列表函数
    read_func=staticmethod(partial(_load_image,need_channel=ms_channels))  # 读文件函数

    # wald参数
    use_wald=True  # 是否wald降采样生成
    pan_method = None
    wald_scale=2  # 降采样比例
    wald_method='bicubic'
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
    cross_num_heads=0
    cross_num_layers=2  # CrossAttentionDecoder 作用在 MS 后 n 层
    cross_window_size=trans_window_size
    # 重建
    recon_layers_num=4

    # depths = [2, 2, 2]  # unused
    # window_size = 8  # 窗口大小

    # # # 训练完成测试运行结果配置
    # test_hr_ms_dir=root_path+r'data/test'  # 可视化参数路径
    # # result_dir = "results"  # unused
    # test_batch_size=2
    # test_num_workers=2
    # test_use_wald=True

