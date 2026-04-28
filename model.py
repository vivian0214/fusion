# 定义全色锐化模型的顶层网络结构。
import torch.nn as nn
import torch.nn.functional as F
import torch

from modules import ChannelTransformerBlock, CrossAttentionDecoder, Reconstruction, ShallowExtraction


def _get_layer_window(base_window: int, ratio: int, layer_idx: int, total_layers: int) -> int:
    """
    分层窗口策略:
    - 前半层使用 base_window
    - 后半层使用 base_window // ratio
    """
    if ratio <= 1 or total_layers <= 1:
        return max(1, base_window)
    split = total_layers // 2
    if layer_idx < split:
        return max(1, base_window)
    return max(1, base_window // ratio)


class PansharpeningNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.ms_layers = config.trans_num_layers_ms
        self.pan_layers = config.trans_num_layers_pan
        self.cross_layers = config.cross_num_layers

        if self.ms_layers <= 0:
            raise ValueError(f"trans_num_layers_ms should > 0, got {self.ms_layers}")
        if self.pan_layers <= 0:
            raise ValueError(f"trans_num_layers_pan should > 0, got {self.pan_layers}")
        if self.cross_layers < 0:
            raise ValueError(f"cross_num_layers should >= 0, got {self.cross_layers}")
        if self.cross_layers > self.ms_layers:
            raise ValueError(
                f"cross_num_layers({self.cross_layers}) should <= trans_num_layers_ms({self.ms_layers})"
            )

        base_window = config.trans_window_size
        hier_ratio = config.trans_window_ratio
        if base_window <= 0:
            raise ValueError(f"trans_window_size should > 0, got {base_window}")
        if hier_ratio <= 0:
            raise ValueError(f"trans_window_ratio should > 0, got {hier_ratio}")

        # 阶段1: 浅层特征提取（含 PAN 高频引导分支）
        self.shallow_extract = ShallowExtraction(
            pan_channels=config.pan_channels,
            ms_channels=config.ms_channels,
            feat_dim=config.shallow_feat_dim,
            kernel_size=config.shallow_kernel_size,
        )

        # 阶段2: MS 分支 Transformer 编码
        self.transformer_blocks_ms = nn.ModuleList(
            [
                ChannelTransformerBlock(
                    dim=config.shallow_feat_dim,
                    num_heads=config.trans_num_heads,
                    window_size=_get_layer_window(base_window, hier_ratio, i, self.ms_layers),
                    mlp_ratio=config.trans_mlp_ratio,
                    qkv_bias=config.trans_qkv_bias,
                )
                for i in range(self.ms_layers)
            ]
        )

        # 阶段2: PAN 分支 Transformer 编码（层数可与 MS 不同，默认减半）
        self.transformer_blocks_pan = nn.ModuleList(
            [
                ChannelTransformerBlock(
                    dim=config.shallow_feat_dim,
                    num_heads=config.trans_num_heads,
                    window_size=_get_layer_window(base_window, hier_ratio, i, self.pan_layers),
                    mlp_ratio=config.trans_mlp_ratio,
                    qkv_bias=config.trans_qkv_bias,
                )
                for i in range(self.pan_layers)
            ]
        )

        # 阶段3: 在 MS 后 n 层叠加 CrossAttentionDecoder
        cross_heads = config.cross_num_heads
        cross_window = config.cross_window_size
        if cross_heads <= 0:
            raise ValueError(f"cross_num_heads should > 0, got {cross_heads}")
        if cross_window <= 0:
            raise ValueError(f"cross_window_size should > 0, got {cross_window}")
        self.cross_decoders = nn.ModuleList(
            [
                CrossAttentionDecoder(
                    embed_dim=config.shallow_feat_dim,
                    num_heads=cross_heads,
                    window_size=cross_window,
                    qkv_bias=config.trans_qkv_bias,
                )
                for _ in range(self.cross_layers)
            ]
        )

        # 阶段4: 重建
        self.reconstruction = Reconstruction(
            in_dim=config.shallow_feat_dim,
            out_channels=config.ms_channels,
            num_layers=config.recon_layers_num,
            kernel_size=config.recon_kernel_size,
        )
        alpha_init = float(config.residual_alpha_init)
        self.residual_alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    def _select_pan_state(self, pan_states, tail_idx):
        """把 cross tail 索引映射到 PAN 后段特征。"""
        if len(pan_states) == 0:
            raise ValueError("pan_states should not be empty")
        if self.cross_layers <= 0:
            return pan_states[-1]
        start = max(0, len(pan_states) - self.cross_layers)
        idx = min(start + tail_idx, len(pan_states) - 1)
        return pan_states[idx]

    def forward(self, pan, ms):
        # 将 LR-MS 上采样到 PAN 分辨率
        ms_up = F.interpolate(ms, size=pan.shape[-2:], mode="bicubic", align_corners=False)
        pan_feat, ms_feat = self.shallow_extract(pan, ms_up)  # [B, C, H, W]

        # 先编码 PAN 分支，并保留各层状态用于后段 cross-attn。
        pan_states = [pan_feat]
        y = pan_feat
        for blk in self.transformer_blocks_pan:
            y = blk(y)
            pan_states.append(y)

        # 编码 MS 分支；仅在后 n 层插入 cross-attn。
        x = ms_feat
        tail_start = max(0, self.ms_layers - self.cross_layers)
        for i, blk in enumerate(self.transformer_blocks_ms):
            x = blk(x)
            if i >= tail_start and self.cross_layers > 0:
                tail_idx = i - tail_start
                pan_ref = self._select_pan_state(pan_states, tail_idx)
                x = self.cross_decoders[tail_idx](x, pan_ref)

        out = self.reconstruction(x)  # [B, C_ms, H, W]
        alpha = torch.clamp(self.residual_alpha, 0.0, 1.0)
        out = ms_up + alpha * out  # 全局残差学习（可学习缩放）
        return out
