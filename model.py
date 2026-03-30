# model.py
import torch.nn as nn
import torch.nn.functional as F

from modules import ChannelTransformerBlock, CrossAttentionDecoder, Reconstruction, ShallowExtraction


class PansharpeningNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # 阶段1: 浅层特征提取（返回PAN和MS的特征）
        self.shallow_extract = ShallowExtraction(
            pan_channels=config.pan_channels,
            ms_channels=config.ms_channels,
            feat_dim=config.shallow_feat_dim,
            kernel_size=config.shallow_kernel_size
        )

        # 阶段2: Transformer自注意力编码（作用于MS特征）
        self.transformer_blocks = nn.ModuleList([
            ChannelTransformerBlock(
                dim=config.shallow_feat_dim,
                num_heads=config.trans_num_heads,
                mlp_ratio=config.trans_mlp_ratio,
                qkv_bias=config.trans_qkv_bias
            ) for _ in range(config.trans_num_layers)
        ])
        # （作用于pan特征）
        self.transformer_blocks2 = nn.ModuleList([
            ChannelTransformerBlock(
                dim=config.shallow_feat_dim,
                num_heads=config.trans_num_heads,
                mlp_ratio=config.trans_mlp_ratio,
                qkv_bias=config.trans_qkv_bias
            ) for _ in range(config.trans_num_layers)
        ])

        # 阶段3: 跨注意力解码（简单融合）
        self.cross_decoder = CrossAttentionDecoder(
            embed_dim=config.shallow_feat_dim,
            num_heads=config.cross_num_heads
        )

        # 阶段4: 重建
        self.reconstruction = Reconstruction(
            in_dim=config.shallow_feat_dim,
            out_channels=config.ms_channels,
            num_layers=config.recon_layers_num
        )

    def forward(self, pan, ms):
        # 将LR-MS上采样到PAN的尺寸
        ms_up = F.interpolate(ms, size=pan.shape[-2:], mode='bicubic', align_corners=False)
        # 1. 浅层特征提取：分别得到PAN特征和MS特征
        pan_feat, ms_feat = self.shallow_extract(pan, ms_up)  # 两者均为 (B, C, H, W)

        # 2. Transformer自注意力编码（仅对MS特征进行编码）
        x = ms_feat
        for blk in self.transformer_blocks:
            x = blk(x)  # x 仍为 (B, C, H, W)
        y=pan_feat
        for blk in self.transformer_blocks2:
            y = blk(y)

        # 3. 跨注意力解码：融合PAN特征和编码后的MS特征
        fused = self.cross_decoder(x, y)  # (B, C, H, W)

        # 4. 重建
        out = self.reconstruction(fused)  # (B, 9, H, W)

        # 可选：添加全局残差连接（输出 = 上采样MS + out）
        # ms_up = F.interpolate(ms, size=pan.shape[-2:], mode='bilinear', align_corners=False)
        out = ms_up + out  # 残差学习

        return out