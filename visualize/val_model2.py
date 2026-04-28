# 遍历已保存的检查点，在验证集上计算损失并可视化结果。
"用于遍历过程checkpoint文件，计算验证集损失并可视化"
import torch
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config
from dataset import get_train_loaders
from model import PansharpeningNet
from myfunction.common_functions import define_path
import re
from loss import SpectralFocusedLoss
import matplotlib.pyplot as plt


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

if __name__ == '__main__':
    config = Config()
    visualize_val_loss_from_checkpoints(config=config, epoch_interval=20)
