# 在测试样本上运行模型推理，并保存可视化对比结果。
import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from matplotlib.lines import Line2D
# from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from test_config import TestConfig
from dataset import get_test_loaders
from model import PansharpeningNet
import torch.nn.functional as F
# from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image import StructuralSimilarityIndexMeasure
from myfunction.common_functions import define_path

# from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity  # 如果未使用可删除

# ---------------------------- 指标定义 ---------------------------------
def psnr_torch(pred, target, data_range=1.0):
    """峰值信噪比，pred/target: (B,C,H,W) 范围[0,1]"""
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr = 20 * torch.log10(data_range / torch.sqrt(mse + 1e-8))
    return psnr.mean().item()


def ssim_torch(pred, target, data_range=1.0):
    """结构相似性，对每个波段计算后平均"""
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=data_range)
    # 输入要求 (B,C,H,W)，返回标量
    return ssim_metric(pred, target).item()


def ergas(pred, target, ratio=4):
    """相对全局无量纲误差，ratio为PAN与MS的分辨率比"""
    pred, target = pred.cpu().numpy(), target.cpu().numpy()  # (B,C,H,W)
    B, C, H, W = pred.shape
    rmse = np.sqrt(np.mean((pred - target) ** 2, axis=(2, 3)))  # (B,C)
    mean_target = np.mean(target, axis=(2, 3))  # (B,C)
    ergas_val = 100 * ratio * np.sqrt(np.mean((rmse / (mean_target + 1e-8)) ** 2))
    return ergas_val


def sam(pred, target):
    """光谱角映射，返回平均角度（度）"""
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    B, C, H, W = pred.shape
    pred_flat = pred.reshape(B, C, -1)
    target_flat = target.reshape(B, C, -1)
    dot = np.sum(pred_flat * target_flat, axis=1)
    norm_pred = np.linalg.norm(pred_flat, axis=1)
    norm_target = np.linalg.norm(target_flat, axis=1)
    cos_sim = dot / (norm_pred * norm_target + 1e-8)
    cos_sim = np.clip(cos_sim, -1, 1)
    sam_rad = np.arccos(cos_sim)
    sam_deg = np.mean(sam_rad) * 180 / np.pi
    return sam_deg


# ---------------------------- 可视化函数 --------------------------------
# def plot_loss_curve(csv_path, save_path='loss_curve.png'):
#     """绘制训练/验证损失曲线，需要csv文件包含列：epoch, train_loss, val_loss, train_l1, val_l1, train_sam, val_sam"""
#     if not os.path.exists(csv_path):
#         print(f"未找到损失历史文件 {csv_path}，跳过损失曲线绘制。")
#         return
#     # 使用numpy读取CSV，避免pandas依赖
#     data = np.genfromtxt(csv_path, delimiter=',', names=True, encoding='utf-8')
#     epochs = data['epoch']
#     plt.figure(figsize=(12, 4))
#     plt.subplot(1, 3, 1)
#     plt.plot(epochs, data['train_loss'], label='Train Total')
#     plt.plot(epochs, data['val_loss'], label='Val Total')
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.legend()
#     plt.title('Total Loss')
#     plt.subplot(1, 3, 2)
#     plt.plot(epochs, data['train_l1'], label='Train L1')
#     plt.plot(epochs, data['val_l1'], label='Val L1')
#     plt.xlabel('Epoch')
#     plt.ylabel('L1 Loss')
#     plt.legend()
#     plt.title('L1 Loss')
#     plt.subplot(1, 3, 3)
#     plt.plot(epochs, data['train_sam'], label='Train SAM')
#     plt.plot(epochs, data['val_sam'], label='Val SAM')
#     plt.xlabel('Epoch')
#     plt.ylabel('SAM Loss')
#     plt.legend()
#     plt.title('Spectral Angle Loss')
#     plt.tight_layout()
#     plt.savefig(save_path)
#     plt.close()
#     print(f"损失曲线已保存至 {save_path}")


def spectral_curves(pred_hr, true_hr, num_points=5, save_path='spectral_curves.png'):
    """随机选取像素点绘制光谱曲线，输入形状 (C, H, W) 或 (1,C,H,W)"""
    if pred_hr.dim() == 4:
        pred_hr = pred_hr.squeeze(0)  # (C,H,W)
        true_hr = true_hr.squeeze(0)
    C, H, W = pred_hr.shape
    # 随机选择像素位置
    np.random.seed(42)
    rows = np.random.randint(0, H, num_points)
    cols = np.random.randint(0, W, num_points)
    plt.figure(figsize=(10, 6))
    sample_handles = []
    for i, (r, c) in enumerate(zip(rows, cols)):
        pred_vals = pred_hr[:, r, c].cpu().numpy()
        true_vals = true_hr[:, r, c].cpu().numpy()
        color = plt.cm.tab10(i % 10) # type: ignore
        plt.plot(range(C), pred_vals, '--', color=color, alpha=0.7)
        plt.plot(range(C), true_vals, '-', color=color, alpha=0.7)
        sample_handles.append(Line2D([0], [0], color=color, linestyle='-', label=f'Sample {i + 1}'))
    plt.xlabel('Band index')
    plt.ylabel('Reflectance')
    plt.title(f'Spectral curves at {num_points} random pixels')
    style_handles = [
        Line2D([0], [0], color='black', linestyle='--', label='Pred'),
        Line2D([0], [0], color='black', linestyle='-', label='True')
    ]
    plt.legend(handles=sample_handles + style_handles, ncol=2)
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"光谱曲线图已保存至 {save_path}")


def display_images(
    pan,
    ms_up,
    true_rgb,
    pred_rgb,
    error_map,
    upsample_metrics,
    fusion_metrics,
    save_path='comparison.png'
):
    """并排显示PAN、上采样MS、真值RGB、预测RGB、误差热力图，并标注指标"""
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    titles = ['PAN', 'MS (upsampled)', 'Ground Truth', 'Fusion Result', 'Absolute Error']
    images = [pan, ms_up, true_rgb, pred_rgb, error_map]
    for ax, img, title in zip(axes, images, titles):
        # 归一化到[0,1]用于显示
        if img.max() > 1:
            img = img / 255.0
        ax.imshow(img, cmap='gray' if title == 'PAN' else None)
        ax.set_title(title)
        ax.axis('off')

    up_text = (
        f"Upsample - PSNR: {upsample_metrics['psnr']:.4f}, "
        f"SSIM: {upsample_metrics['ssim']:.4f}, "
        f"ERGAS: {upsample_metrics['ergas']:.4f}, "
        f"SAM: {upsample_metrics['sam']:.4f}"
    )
    fusion_text = (
        f"Fusion   - PSNR: {fusion_metrics['psnr']:.4f}, "
        f"SSIM: {fusion_metrics['ssim']:.4f}, "
        f"ERGAS: {fusion_metrics['ergas']:.4f}, "
        f"SAM: {fusion_metrics['sam']:.4f}"
    )
    fig.text(
        0.5,
        0.01,
        f"{up_text}\n{fusion_text}",
        ha='center',
        va='bottom',
        fontsize=9,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')
    )
    plt.tight_layout(rect=(0, 0.12, 1, 1))
    plt.savefig(save_path)
    plt.close()
    print(f"对比图已保存至 {save_path}")


# ---------------------------- 主流程 ------------------------------------
def main():
    config = TestConfig()
    # 加载模型
    device = config.device
    model = PansharpeningNet(config).to(device)
    checkpoint = torch.load(config.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("模型加载完成")

    # 加载验证集
    val_loader = get_test_loaders(config) # 单张计算指标

    # 收集指标
    psnr_list, ssim_list, ergas_list, sam_list = [], [], [], []
    up_psnr_list, up_ssim_list, up_ergas_list, up_sam_list = [], [], [], []
    # 存储用于可视化的样例
    display_samples = []  # 存储 (pan_np, ms_up_np, true_np, pred_np, error_np, up_metrics, fusion_metrics)
    spectral_samples = []  # 存储 (pred_hr, true_hr)

    with torch.no_grad():
        for i, (lr, pan, hr) in enumerate(val_loader):
            lr = lr.to(device)
            pan = pan.to(device)
            hr = hr.to(device)
            pred = model(pan, lr)  # (1,9,H,W)
            ms_up = F.interpolate(lr, size=hr.shape[-2:], mode='bilinear', align_corners=False)

            pred = pred.cpu()
            ms_up = ms_up.cpu()
            hr = hr.cpu()

            # 计算指标
            fusion_psnr = psnr_torch(pred, hr)
            fusion_ssim = ssim_torch(pred, hr)
            fusion_ergas = ergas(pred, hr, ratio=config.wald_scale)
            fusion_sam = sam(pred, hr)

            up_psnr = psnr_torch(ms_up, hr)
            up_ssim = ssim_torch(ms_up, hr)
            up_ergas = ergas(ms_up, hr, ratio=config.wald_scale)
            up_sam = sam(ms_up, hr)

            psnr_list.append(fusion_psnr)
            ssim_list.append(fusion_ssim)
            ergas_list.append(fusion_ergas)
            sam_list.append(fusion_sam)

            up_psnr_list.append(up_psnr)
            up_ssim_list.append(up_ssim)
            up_ergas_list.append(up_ergas)
            up_sam_list.append(up_sam)

            # 保存前4个样本用于图像显示
            if i < 4:
                # 转numpy并反归一化（如果数据集做了归一化，需要相应处理，假设值在[0,1]）
                pan_np = pan[0, 0].cpu().numpy()
                # 上采样lr到HR大小用于显示
                ms_up_np = ms_up[0, :3].cpu().numpy()  # 取前3通道RGB
                ms_up_np = np.transpose(ms_up_np, (1, 2, 0))  # (H,W,3)
                true_np = hr[0, :3].cpu().numpy()
                true_np = np.transpose(true_np, (1, 2, 0))
                pred_np = pred[0, :3].cpu().numpy()
                pred_np = np.transpose(pred_np, (1, 2, 0))
                # 误差热力图：所有波段的平均绝对误差
                error = torch.mean(torch.abs(pred - hr), dim=1).squeeze().cpu().numpy()
                upsample_metrics = {
                    'psnr': up_psnr,
                    'ssim': up_ssim,
                    'ergas': up_ergas,
                    'sam': up_sam
                }
                fusion_metrics = {
                    'psnr': fusion_psnr,
                    'ssim': fusion_ssim,
                    'ergas': fusion_ergas,
                    'sam': fusion_sam
                }
                display_samples.append((pan_np, ms_up_np, true_np, pred_np, error, upsample_metrics, fusion_metrics))

            # 保存第一个样本用于光谱曲线
            if i == 0:
                spectral_samples.append((pred[0], hr[0]))  # (C,H,W)

            if i >= 10:  # 限制计算量，可根据需要调整
                break
    
    # 创建输出目录
    define_path(config.output_dir)

    # 打印指标表格
    fusion_avg_metrics = {
        'PSNR (dB)': np.mean(psnr_list),
        'SSIM': np.mean(ssim_list),
        'ERGAS': np.mean(ergas_list),
        'SAM (deg)': np.mean(sam_list)
    }

    upsample_avg_metrics = {
        'PSNR (dB)': np.mean(up_psnr_list),
        'SSIM': np.mean(up_ssim_list),
        'ERGAS': np.mean(up_ergas_list),
        'SAM (deg)': np.mean(up_sam_list)
    }

    print("\n========== 全参考指标（验证集平均） ==========")
    print("---- 原始MS直接上采样 ----")
    for key, value in upsample_avg_metrics.items():
        print(f"{key}: {value:.4f}")
    print("---- 融合结果 ----")
    for key, value in fusion_avg_metrics.items():
        print(f"{key}: {value:.4f}")

    # 保存指标到文本文件
    with open(f'{config.output_dir}/metrics.txt', 'w') as f:
        f.write("=== 原始MS直接上采样 ===\n")
        for key, value in upsample_avg_metrics.items():
            f.write(f"{key}: {value:.4f}\n")
        f.write("\n=== 融合结果 ===\n")
        for key, value in fusion_avg_metrics.items():
            f.write(f"{key}: {value:.4f}\n")

    # # 损失曲线（需要事先保存loss_history.csv）
    # plot_loss_curve('loss_history.csv')

    # 光谱曲线
    if spectral_samples:
        pred_hr, true_hr = spectral_samples[0]
        spectral_curves(pred_hr, true_hr, num_points=5,save_path=f'{config.output_dir}/spectral_curves.png')

    # 并排显示图像
    for idx, (pan_np, ms_up_np, true_np, pred_np, error_np, upsample_metrics, fusion_metrics) in enumerate(display_samples):
        display_images(pan_np, ms_up_np, true_np, pred_np, error_np, upsample_metrics, fusion_metrics,
                       save_path=f'{config.output_dir}/comparison_sample_{idx}.png')

    print("可视化完成！")
    

if __name__ == '__main__':
    main()
