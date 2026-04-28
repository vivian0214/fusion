# 定义光谱、空间、相关性和边缘约束等损失项。
"""
当前已定义损失项：
F.l1_loss()                 L1，直接调用F.l1_loss()
_spectral_angle_loss        SAM，1-sam，使用余弦值
_spatial_gradient_loss      空间梯度 相似度（l1）
_band_correlation_loss      波段线性度 相似度（l1）
_structural_similarity_loss 结构相似度 波段均值
_perceptual_loss            VGG特征 相似度（l1） 未启用，未调试
_residual_entropy_loss      残差见单度 （鼓励残差直方图简单） 未启用，未调试
_residual_sparsity_loss     残差特征稀疏度（鼓励残差多0分布） 未启用，未调试

多尺度损失MultiScaleLoss      未启用，未调试
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from torch import Tensor

class SpectralFocusedLoss(nn.Module):
    """
    光谱优先的全色锐化损失函数
    针对2:1比例和光谱优先需求优化
    """

    def __init__(self, l1_weight=1, sam_weight=0, spatial_weight=0,
                 correlation_weight=0, ssim_weight=0, edge_weight=0, supervised_flag=True):
        """
        Args:
            l1_weight: l1损失权重，有监督参数
            sam_weight: 光谱角损失权重0-1，有监督参数
            spatial_weight: 空间梯度损失权重，有监督参数
            correlation_weight: 波段线性相关性保持损失权重，有监督参数
            ssim_weight: 结构相似性权重
            edge_weight: 边缘一致性损失权重（pred vs target）
            supervised_flag: 监督标志
        """
        super().__init__()

        # 损失权重配置
        self.l1_weight = l1_weight
        self.spectral_weight = sam_weight
        self.spatial_weight = spatial_weight
        self.correlation_weight = correlation_weight
        self.supervised_flag = supervised_flag
        self.ssim_weight = ssim_weight
        self.edge_weight = edge_weight

        # 用于空间损失计算的Sobel滤波器
        self.register_buffer('sobel_x', torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3) / 8.0)

        self.register_buffer('sobel_y', torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3) / 8.0)

        # 用于计算各向异性扩散的拉普拉斯滤波器
        self.register_buffer('laplacian', torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3))

        print(f"初始化损失函数（监督：{self.supervised_flag}）:")
        print(f"  l1_weight: {l1_weight}")
        print(f"  sam权重: {sam_weight}")
        print(f"  空间梯度权重: {spatial_weight}")
        print(f"  相关性权重: {correlation_weight}")
        print(f"  ssim权重: {ssim_weight}")
        print(f"  edge权重: {edge_weight}")

    def forward(self, pred, target :Tensor, pan=None):
        """
        计算总损失

        参数:
            pred: 预测的高分辨率多光谱 [B, C, H, W]
            target: 目标高分辨率多光谱 [B, C, H, W]
            pan: 全色图像 [B, 1, H, W] (可选)
            residual: 预测的残差 [B, C, H, W] (可选)

        返回:
            total_loss: 总损失
            loss_dict: 各项损失的详细字典
        """

        if target is None and self.supervised_flag is False:
            raise ValueError(f'supervised {self.supervised_flag} need target')
        if self.spatial_weight > 0 and pan is None:
            raise ValueError(f'spatial loss weight:{self.spatial_weight} need pan')
        if self.edge_weight > 0 and target is None:
            raise ValueError(f'edge loss weight:{self.edge_weight} need target')

        loss_dict = {}

        # 1. L1损失（像素级）
        l1_loss = F.l1_loss(pred, target)
        loss_dict['l1'] = l1_loss.item()

        # 2. 光谱角损失（核心）
        sam_loss = self._spectral_angle_loss(pred, target)
        loss_dict['sam'] = sam_loss.item()


        # 3. 空间梯度损失（可选）
        spatial_loss = torch.tensor(0.0, device=pred.device)
        if pan is not None and self.spatial_weight > 0:
            spatial_loss = self._spatial_gradient_loss(pred, pan)
            loss_dict['spatial'] = spatial_loss.item()


        # 4. 波段相关性损失（保持波段间关系）
        correlation_loss = torch.tensor(0.0, device=pred.device)
        if self.correlation_weight > 0:
            correlation_loss = self._band_correlation_loss(pred, target)
            loss_dict['correlation'] = correlation_loss.item()

        # 8. 结构相似性损失（可选）
        ssim_loss = torch.tensor(0.0, device=pred.device)
        if pred.shape[1] >= 3 and self.ssim_weight > 0:  # 至少有3个波段才能计算SSIM
            ssim_loss = self._structural_similarity_loss(pred, target)
            loss_dict['ssim'] = ssim_loss.item()

        # 9. 边缘一致性损失（pred 与 target 的边缘应一致）
        edge_loss = torch.tensor(0.0, device=pred.device)
        if self.edge_weight > 0:
            edge_loss = self._edge_consistency_loss(pred, target)
            loss_dict['edge'] = edge_loss.item()

        # 计算总损失（加权和）
        total_loss = self.l1_weight * l1_loss
        total_loss += self.spectral_weight * sam_loss
        total_loss += self.spatial_weight * spatial_loss
        total_loss += self.correlation_weight * correlation_loss
        total_loss += self.ssim_weight * ssim_loss  # 结构相似性
        total_loss += self.edge_weight * edge_loss
        if torch.isnan(total_loss):
            print(f'l1_loss: {l1_loss.item():.6f}')
            print(f'sam_loss: {sam_loss.item():.6f}')
            print(f'空间梯度相关性: {spatial_loss.item():.6f}')
            print(f'波段相关性: {correlation_loss.item():.6f}')
            print(f'ssim loss: {ssim_loss.item():.6f}')
            print(f'edge loss: {edge_loss.item():.6f}')
            print(f'total_loss: {total_loss.item():.6f}')
            raise RuntimeError(f'loss is nan !')

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict

    def set_weights(
        self,
        l1_weight=None,
        sam_weight=None,
        spatial_weight=None,
        correlation_weight=None,
        ssim_weight=None,
        edge_weight=None
    ):
        if l1_weight is not None:
            self.l1_weight = float(l1_weight)
        if sam_weight is not None:
            self.spectral_weight = float(sam_weight)
        if spatial_weight is not None:
            self.spatial_weight = float(spatial_weight)
        if correlation_weight is not None:
            self.correlation_weight = float(correlation_weight)
        if ssim_weight is not None:
            self.ssim_weight = float(ssim_weight)
        if edge_weight is not None:
            self.edge_weight = float(edge_weight)

    def _spectral_angle_loss(self, pred, target):
        """
        光谱角损失（SAM）
        计算预测与目标之间每个像素的光谱向量夹角（1-余弦值）
        """
        # 归一化
        pred_norm = torch.norm(pred, dim=1, keepdim=True)
        target_norm = torch.norm(target, dim=1, keepdim=True)

        # 防止除零
        epsilon = 1e-8
        pred_norm = torch.clamp(pred_norm, min=epsilon)
        target_norm = torch.clamp(target_norm, min=epsilon)

        # 计算余弦相似度
        pred_normalized = pred / pred_norm
        target_normalized = target / target_norm

        # 计算点积和余弦值
        dot_product = torch.sum(pred_normalized * target_normalized, dim=1)
        cos_sim = 1-torch.clamp(dot_product, -1 + epsilon, 1 - epsilon)

        # # 计算角度（弧度）
        # sam_rad = torch.acos(cos_sim)
        #
        # # 转换为角度并取平均
        # sam_deg = torch.rad2deg(sam_rad)
        return torch.mean(cos_sim)

    def _spatial_gradient_loss(self, pred, pan):
        """
        空间梯度损失
        强制预测图像的梯度与全色图像梯度一致
        """
        # 计算预测图像的平均梯度（跨所有波段）
        pred_grad_x = F.conv2d(pred.mean(dim=1, keepdim=True), self.sobel_x, padding=1) # type: ignore
        pred_grad_y = F.conv2d(pred.mean(dim=1, keepdim=True), self.sobel_y, padding=1) # type: ignore

        # 计算全色图像的梯度
        pan_grad_x = F.conv2d(pan, self.sobel_x, padding=1) # type: ignore
        pan_grad_y = F.conv2d(pan, self.sobel_y, padding=1) # type: ignore

        # 计算梯度幅度
        pred_grad_mag = torch.sqrt(pred_grad_x ** 2 + pred_grad_y ** 2 + 1e-8)
        pan_grad_mag = torch.sqrt(pan_grad_x ** 2 + pan_grad_y ** 2 + 1e-8)

        # 梯度损失（L1损失）
        grad_loss = F.l1_loss(pred_grad_mag, pan_grad_mag)

        return grad_loss

    def _edge_consistency_loss(self, pred, target):
        """
        边缘一致性损失（监督）：
        约束预测图像与目标图像在梯度幅值上保持一致。
        """
        pred_gray = pred.mean(dim=1, keepdim=True)
        target_gray = target.mean(dim=1, keepdim=True)

        pred_grad_x = F.conv2d(pred_gray, self.sobel_x, padding=1) # type: ignore
        pred_grad_y = F.conv2d(pred_gray, self.sobel_y, padding=1) # type: ignore
        target_grad_x = F.conv2d(target_gray, self.sobel_x, padding=1) # type: ignore
        target_grad_y = F.conv2d(target_gray, self.sobel_y, padding=1) # type: ignore

        pred_grad_mag = torch.sqrt(pred_grad_x ** 2 + pred_grad_y ** 2 + 1e-8)
        target_grad_mag = torch.sqrt(target_grad_x ** 2 + target_grad_y ** 2 + 1e-8)
        return F.l1_loss(pred_grad_mag, target_grad_mag)

    def _band_correlation_loss(self, pred, target):

        """
        波段相关性损失，基于皮尔逊相关系数
        目的：预测图像具有与目标图像相同的线性相关结构
        """
        batch_size, num_bands, height, width = pred.shape

        # 重塑为 [B, C, H*W]
        pred_flat = pred.reshape(batch_size, num_bands, -1)
        target_flat = target.reshape(batch_size, num_bands, -1)

        # 计算协方差矩阵
        pred_corr = self._compute_correlation_matrix(pred_flat)
        target_corr = self._compute_correlation_matrix(target_flat)

        # 相关性损失（保持结构一致）
        corr_loss = F.mse_loss(pred_corr, target_corr)

        return corr_loss

    def _compute_correlation_matrix(self, x):
        """
        计算批次内每个样本的波段间相关性矩阵
        x: [B, C, N] 其中N=H*W
        """
        batch_size, channels, num_pixels = x.shape

        # 减去均值
        x_mean = x.mean(dim=2, keepdim=True)
        x_centered = x - x_mean

        # 计算协方差
        cov = torch.bmm(x_centered, x_centered.transpose(1, 2)) / (num_pixels - 1)

        # 计算标准差
        std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2))
        std = std.unsqueeze(2)

        # 防止除零
        epsilon = 1e-8
        std = torch.clamp(std, min=epsilon)

        # 计算相关性矩阵
        corr = cov / (std @ std.transpose(1, 2))

        return corr

    def downscale_consistency_loss(self, pred, target, pan=None, scale_factor=2):
        """
        降尺度一致性损失
        将高分辨率预测降尺度后应与低分辨率目标一致
        注意：这里target已经是高分辨率，我们需要它的低分辨率版本
        """
        # 将预测降尺度
        pred_down = F.interpolate(pred, scale_factor=1 / scale_factor, mode='area')

        # 将目标降尺度（模拟真实低分辨率）
        target_down = F.interpolate(target, scale_factor=1 / scale_factor, mode='area')

        # 一致性损失
        consistency_loss = F.l1_loss(pred_down, target_down)

        return consistency_loss


    def _structural_similarity_loss(self, pred, target):
        """
        图像结构相似性损失（SSIM），考虑图像的结构信息、亮度和对比度
        仅对前3个波段（RGB）计算
        """
        print('计算ssim，需要调试')
        batch_size = pred.shape[0]
        ssim_loss = 0.0

        for i in range(batch_size):
            pred = pred[i].unsqueeze(0)
            target = target[i].unsqueeze(0)

            # 计算SSIM（需要转换为numpy）
            pred_np = pred.permute(0, 2, 3, 1).cpu().detach().numpy()
            target_np = target.permute(0, 2, 3, 1).cpu().detach().numpy()

            # 计算每个样本的SSIM
            for j in range(pred_np.shape[0]):
                ssim_val = ssim(pred_np[j], target_np[j],
                                data_range=1.0,
                                channel_axis=2,
                                win_size=7)
                ssim_loss += 1.0 - ssim_val  # 转换为损失（越低越好） # type: ignore

        return torch.tensor(ssim_loss / batch_size, device=pred.device)

    # def _perceptual_loss(self, pred, target, vgg_layers=None):
    #     """
    #     感知损失（VGG特征匹配）
    #     可选：需要预训练的VGG模型
    #     """
    #     if vgg_layers is None:
    #         return torch.tensor(0.0, device=pred.device)
    #
    #     # 提取特征
    #     pred_features = vgg_layers(pred)
    #     target_features = vgg_layers(target)
    #
    #     # 特征匹配损失
    #     perceptual_loss = F.l1_loss(pred_features, target_features)
    #
    #     return perceptual_loss
    #
    # def _residual_entropy_loss(self, residual):
    #     """
    #     残差熵损失（鼓励残差分布简单）
    #     """
    #     batch_size, channels, height, width = residual.shape
    #
    #     # 计算直方图（近似）
    #     hist_bins = 32
    #     residual_flat = residual.reshape(batch_size, channels, -1)
    #
    #     # 归一化到[0, 1]
    #     residual_min = residual_flat.min(dim=2, keepdim=True)[0]
    #     residual_max = residual_flat.max(dim=2, keepdim=True)[0]
    #     residual_norm = (residual_flat - residual_min) / (residual_max - residual_min + 1e-8)
    #
    #     # 计算直方图
    #     hist = torch.zeros(batch_size, channels, hist_bins, device=residual.device)
    #     bin_indices = (residual_norm * (hist_bins - 1)).long()
    #
    #     for b in range(batch_size):
    #         for c in range(channels):
    #             hist[b, c] = torch.bincount(bin_indices[b, c], minlength=hist_bins)
    #
    #     # 归一化得到概率
    #     hist = hist / (height * width)
    #
    #     # 计算熵
    #     epsilon = 1e-8
    #     entropy = -torch.sum(hist * torch.log(hist + epsilon), dim=2)
    #
    #     # 平均熵（鼓励低熵，即简单分布）
    #     mean_entropy = torch.mean(entropy)
    #
    #     return mean_entropy
    #
    # def _residual_sparsity_loss(self, residual):
    #     """
    #     残差稀疏性损失
    #     鼓励残差图像是稀疏的（大部分区域接近0）
    #     """
    #     # L1正则化鼓励稀疏性
    #     sparse_loss = torch.mean(torch.abs(residual))
    #
    #     # 可选：使用更复杂的稀疏性度量
    #     # entropy_loss = self.residual_entropy_loss(residual)
    #     # sparse_loss += 0.1 * entropy_loss
    #
    #     return sparse_loss


# class MultiScaleLoss(nn.Module):
#     """
#     多尺度损失
#     在不同分辨率上计算损失，增强模型的多尺度适应性
#     """
#
#     def __init__(self, base_loss, scales=[1.0, 0.5, 0.25]):
#         super().__init__()
#         self.base_loss = base_loss
#         self.scales = scales
#
#     def forward(self, pred, target, pan=None, residual=None):
#         total_loss = 0
#         loss_dict = {}
#
#         for i, scale in enumerate(self.scales):
#             # 调整尺度
#             if scale < 1.0:
#                 size = (int(pred.shape[2] * scale), int(pred.shape[3] * scale))
#                 pred_scaled = F.interpolate(pred, size=size, mode='bilinear', align_corners=False)
#                 target_scaled = F.interpolate(target, size=size, mode='bilinear', align_corners=False)
#                 pan_scaled = F.interpolate(pan, size=size, mode='bilinear',
#                                            align_corners=False) if pan is not None else None
#             else:
#                 pred_scaled, target_scaled, pan_scaled = pred, target, pan
#
#             # 计算损失
#             loss, losses = self.base_loss(pred_scaled, target_scaled, pan_scaled, residual)
#             total_loss += loss / len(self.scales)
#
#             # 记录各尺度损失
#             for key, value in losses.items():
#                 if f'{key}_scale{scale}' not in loss_dict:
#                     loss_dict[f'{key}_scale{scale}'] = value
#                 else:
#                     loss_dict[f'{key}_scale{scale}'] += value / len(self.scales)
#
#         return total_loss, loss_dict

