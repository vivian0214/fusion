import os
import re
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
# from torch.utils.data import DataLoader
from test_config import TestConfig
from config import Config
from dataset import get_test_loaders, get_train_loaders
from model import PansharpeningNet
from loss import SpectralFocusedLoss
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


def spectral_curves(pred_hr, true_hr, num_points=10, save_path='spectral_curves.png'):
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


def display_images(pan, ms_up, true_rgb, pred_rgb, error_map, save_path='comparison.png'):
    """并排显示PAN、上采样MS、真值RGB、预测RGB、误差热力图"""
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
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"对比图已保存至 {save_path}")


def _validate_loss_epoch(model, val_loader, criterion, device):
    """在验证集上计算一个checkpoint的平均损失"""
    model.eval()
    total_loss = 0.0
    total_l1 = 0.0
    total_sam = 0.0

    with torch.no_grad():
        for lr, pan, hr in val_loader:
            pan = pan.to(device)
            ms = lr.to(device)
            gt = hr.to(device)
            output = model(pan, ms)
            loss, loss_dict = criterion(output, gt, pan)
            total_loss += loss.item()
            total_l1 += loss_dict['l1']
            total_sam += loss_dict['sam']

    n = len(val_loader)
    return total_loss / n, total_l1 / n, total_sam / n


def visualize_val_loss_from_checkpoints(config=None, checkpoint_dir=None, epoch_interval=20,
                                        save_name='val_loss_curve_every20.png',
                                        save_csv='val_loss_curve_every20.csv'):
    """
    顺序读取checkpoint（epoch_{n}.pth），按间隔计算验证集loss并可视化。
    默认读取训练配置中的save_dir，并写入同目录下结果文件。
    """
    if config is None:
        config = Config()

    device = config.device
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else Path(config.save_dir)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f'checkpoint目录不存在: {ckpt_dir}')

    define_path(ckpt_dir)

    _, val_loader = get_train_loaders(config)
    model = PansharpeningNet(config).to(device)
    criterion = SpectralFocusedLoss(
        l1_weight=config.l1_weight,
        sam_weight=config.sam_weight,
        spatial_weight=config.spatial_weight,
        correlation_weight=config.correlation_weight,
        ssim_weight=config.ssim_weight,
        edge_weight=getattr(config, 'edge_weight', 0),
        supervised_flag=True
    ).to(device)

    epoch_pattern = re.compile(r'^epoch_(\d+)\.pth$')
    epoch_ckpts = []
    for p in ckpt_dir.glob('epoch_*.pth'):
        match = epoch_pattern.match(p.name)
        if match is None:
            continue
        epoch = int(match.group(1))
        if epoch_interval is None or epoch % epoch_interval == 0:
            epoch_ckpts.append((epoch, p))

    epoch_ckpts.sort(key=lambda x: x[0])
    if not epoch_ckpts:
        raise RuntimeError(f'未找到符合间隔={epoch_interval}的checkpoint: {ckpt_dir}')

    epochs, val_total_losses, val_l1_losses, val_sam_losses = [], [], [], []

    for epoch, ckpt_path in epoch_ckpts:
        checkpoint = torch.load(ckpt_path, map_location=device)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(state_dict)

        val_loss, val_l1, val_sam = _validate_loss_epoch(model, val_loader, criterion, device)
        epochs.append(epoch)
        val_total_losses.append(val_loss)
        val_l1_losses.append(val_l1)
        val_sam_losses.append(val_sam)
        print(f'[Val @ epoch {epoch:04d}] total={val_loss:.6f}, l1={val_l1:.6f}, sam={val_sam:.6f}')

    csv_path = ckpt_dir / save_csv
    data = np.column_stack([epochs, val_total_losses, val_l1_losses, val_sam_losses])
    np.savetxt(csv_path, data, delimiter=',', fmt=['%d', '%.8f', '%.8f', '%.8f'],
               header='epoch,val_total_loss,val_l1_loss,val_sam_loss', comments='')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, val_total_losses, marker='o', label='Val Total')
    axes[0].set_title('Val Total Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, val_l1_losses, marker='o', color='tab:orange', label='Val L1')
    axes[1].set_title('Val L1 Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('L1')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, val_sam_losses, marker='o', color='tab:green', label='Val SAM')
    axes[2].set_title('Val SAM Loss')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('SAM')
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f'Validation Loss Curves (every {epoch_interval} epochs)')
    fig.tight_layout()
    fig.savefig(ckpt_dir / save_name, dpi=200)
    plt.close(fig)

    print(f'验证损失CSV已保存: {csv_path}')
    print(f'验证损失曲线已保存: {ckpt_dir / save_name}')

    return {
        'epochs': epochs,
        'val_total_loss': val_total_losses,
        'val_l1_loss': val_l1_losses,
        'val_sam_loss': val_sam_losses
    }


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
    # 存储用于可视化的样例
    sample_idx = 0
    display_samples = []  # 存储 (pan_np, ms_up_np, true_np, pred_np, error_np)
    spectral_samples = []  # 存储 (pred_hr, true_hr)

    with torch.no_grad():
        for i, (lr, pan, hr) in enumerate(val_loader):
            lr = lr.to(device)
            pan = pan.to(device)
            hr = hr.to(device)
            pred = model(pan, lr)  # (1,9,H,W)

            pred = pred.cpu()
            hr = hr.cpu()

            # 计算指标
            psnr_list.append(psnr_torch(pred, hr))
            ssim_list.append(ssim_torch(pred, hr))
            ergas_list.append(ergas(pred, hr, ratio=config.wald_scale))
            sam_list.append(sam(pred, hr))

            # 保存前4个样本用于图像显示
            if i < 4:
                # 转numpy并反归一化（如果数据集做了归一化，需要相应处理，假设值在[0,1]）
                pan_np = pan[0, 0].cpu().numpy()
                # 上采样lr到HR大小用于显示
                ms_up = F.interpolate(lr, size=hr.shape[-2:], mode='bilinear', align_corners=False)
                ms_up_np = ms_up[0, :3].cpu().numpy()  # 取前3通道RGB
                ms_up_np = np.transpose(ms_up_np, (1, 2, 0))  # (H,W,3)
                true_np = hr[0, :3].cpu().numpy()
                true_np = np.transpose(true_np, (1, 2, 0))
                pred_np = pred[0, :3].cpu().numpy()
                pred_np = np.transpose(pred_np, (1, 2, 0))
                # 误差热力图：所有波段的平均绝对误差
                error = torch.mean(torch.abs(pred - hr), dim=1).squeeze().cpu().numpy()
                display_samples.append((pan_np, ms_up_np, true_np, pred_np, error))

            # 保存第一个样本用于光谱曲线
            if i == 0:
                spectral_samples.append((pred[0], hr[0]))  # (C,H,W)

            if i >= 10:  # 限制计算量，可根据需要调整
                break
    
    # 创建输出目录
    define_path(config.output_dir)

    # 打印指标表格
    metrics = {
        'PSNR (dB)': np.mean(psnr_list),
        'SSIM': np.mean(ssim_list),
        'ERGAS': np.mean(ergas_list),
        'SAM (deg)': np.mean(sam_list)
    }
    print("\n========== 全参考指标（验证集平均） ==========")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    # 保存指标到文本文件
    with open(f'{config.output_dir}/metrics.txt', 'w') as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value:.4f}\n")

    # # 损失曲线（需要事先保存loss_history.csv）
    # plot_loss_curve('loss_history.csv')

    # 光谱曲线
    if spectral_samples:
        pred_hr, true_hr = spectral_samples[0]
        spectral_curves(pred_hr, true_hr, num_points=10,save_path=f'{config.output_dir}/spectral_curves.png')

    # 并排显示图像
    for idx, (pan_np, ms_up_np, true_np, pred_np, error_np) in enumerate(display_samples):
        display_images(pan_np, ms_up_np, true_np, pred_np, error_np,
                       save_path=f'{config.output_dir}/comparison_sample_{idx}.png')

    print("可视化完成！")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualization and checkpoint val-loss tools')
    parser.add_argument('--mode', type=str, default='visualize',
                        choices=['visualize', 'ckpt_val_loss'],
                        help='visualize: 原始可视化流程; ckpt_val_loss: 每隔固定epoch读取checkpoint并计算val loss')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='checkpoint目录，默认使用Config().save_dir')
    parser.add_argument('--epoch_interval', type=int, default=20,
                        help='checkpoint筛选间隔，默认20')
    parser.add_argument('--save_name', type=str, default='val_loss_curve_every20.png',
                        help='val loss曲线图文件名')
    parser.add_argument('--save_csv', type=str, default='val_loss_curve_every20.csv',
                        help='val loss统计CSV文件名')

    args = parser.parse_args()

    if args.mode == 'ckpt_val_loss':
        visualize_val_loss_from_checkpoints(
            config=Config(),
            checkpoint_dir=args.checkpoint_dir,
            epoch_interval=args.epoch_interval,
            save_name=args.save_name,
            save_csv=args.save_csv
        )
    else:
        main()
