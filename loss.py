# 定义与 PanFormer 训练方式对齐的重建损失。
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReconstructionLoss(nn.Module):
    """PanFormer 风格重建损失，支持 L1 或 L2。"""

    def __init__(self, loss_type='l1'):
        super().__init__()
        loss_type = str(loss_type).lower()
        if loss_type == 'l1':
            self.loss = nn.L1Loss()
        elif loss_type in ('l2', 'mse'):
            self.loss = nn.MSELoss()
            loss_type = 'l2'
        else:
            raise ValueError(f"Unsupported reconstruction loss type: {loss_type}")
        self.loss_type = loss_type

    def forward(self, out, gt):
        return self.loss(out, gt)


class SpectralFocusedLoss(nn.Module):
    """
    兼容旧训练接口的 PanFormer 对齐版 loss。

    当前训练目标只使用 reconstruction loss；保留类名、set_weights 和 loss_dict
    键，避免修改 train.py/train_epoch.py 的调用方式。
    """

    def __init__(
        self,
        l1_weight=1.0,
        sam_weight=0.0,
        spatial_weight=0.0,
        correlation_weight=0.0,
        ssim_weight=0.0,
        edge_weight=0.0,
        supervised_flag=True,
        reconstruction_loss_type='l1',
    ):
        super().__init__()
        self.supervised_flag = supervised_flag
        self.reconstruction_loss = ReconstructionLoss(reconstruction_loss_type)
        print(f"初始化 PanFormer 对齐重建损失:")
        print(f"  rec_loss_type: {self.reconstruction_loss.loss_type}")
        print("  training objective: rec_loss only")

    def forward(self, pred, target, pan=None):
        if target is None:
            raise ValueError("PanFormer-aligned reconstruction loss requires target")

        rec_loss = self.reconstruction_loss(pred, target)
        with torch.no_grad():
            l1_value = F.l1_loss(pred, target).item()

        loss_dict = {
            'rec_loss': rec_loss.item(),
            'l1': l1_value,
            'sam': 0.0,
            'total': rec_loss.item(),
        }
        return rec_loss, loss_dict

    def set_weights(
        self,
        l1_weight,
        sam_weight,
        spatial_weight,
        correlation_weight,
        ssim_weight,
        edge_weight,
    ):
        return
