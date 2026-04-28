# 定义全色锐化模型中可复用的神经网络模块。
import torch
from torch import nn as nn
from torch.nn import functional as F
from typing import Optional


def _build_relative_position_index(window_size: int) -> torch.Tensor:
    """构建窗口内 token 两两相对位置的索引表，形状为 (ws*ws, ws*ws)。"""
    coords_h = torch.arange(window_size)
    coords_w = torch.arange(window_size)
    try:
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
    except TypeError:
        coords = torch.stack(torch.meshgrid(coords_h, coords_w))
    coords_flatten = torch.flatten(coords, 1)
    relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
    relative_coords = relative_coords.permute(1, 2, 0).contiguous()
    relative_coords[:, :, 0] += window_size - 1
    relative_coords[:, :, 1] += window_size - 1
    relative_coords[:, :, 0] *= 2 * window_size - 1
    return relative_coords.sum(-1)


def _window_partition(x: torch.Tensor, window_size: int):
    """
    将特征图按窗口切分为 token 序列。
    输入: x [B, C, H, W]
    输出:
    - windows: [B*nW, ws*ws, C]
    - meta: (B, C, H, W, Hp, Wp, pad_h, pad_w)
    """
    b, c, h, w = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0)
    hp, wp = h + pad_h, w + pad_w

    x = x.reshape(b, c, hp // window_size, window_size, wp // window_size, window_size)
    x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
    windows = x.reshape(b * (hp // window_size) * (wp // window_size), window_size * window_size, c)
    return windows, (b, c, h, w, hp, wp, pad_h, pad_w)


def _window_reverse(windows: torch.Tensor, window_size: int, meta):
    """将窗口 token 逆变换回特征图，输出 [B, C, H, W]。"""
    b, c, h, w, hp, wp, pad_h, pad_w = meta
    x = windows.reshape(b, hp // window_size, wp // window_size, window_size, window_size, c)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
    x = x.reshape(b, c, hp, wp)
    if pad_h > 0 or pad_w > 0:
        x = x[:, :, :h, :w]
    return x


def _scaled_dot_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    attn_bias: Optional[torch.Tensor] = None,
):
    """
    统一注意力计算入口:
    - 优先使用 PyTorch 原生 SDP 注意力
    - 低版本自动回退到手写 matmul/softmax
    q/k/v 形状均为 [B*, heads, N, head_dim]
    """
    q = q * scale
    if hasattr(F, "scaled_dot_product_attention"):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)

    attn = q @ k.transpose(-2, -1)
    if attn_bias is not None:
        attn = attn + attn_bias
    attn = attn.softmax(dim=-1)
    return attn @ v


class ShallowExtraction(nn.Module):
    """浅层特征提取: 分别对 PAN/MS 做两层卷积，输出同维特征。"""

    def __init__(self, pan_channels=1, ms_channels=9, feat_dim=64, kernel_size=3):
        super().__init__()
        self.pan_conv = nn.Sequential(
            nn.Conv2d(pan_channels, feat_dim // 2, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim // 2, feat_dim, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
        )
        self.ms_conv = nn.Sequential(
            nn.Conv2d(ms_channels, feat_dim // 2, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim // 2, feat_dim, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
        )
        # PAN 高频引导语义分支：先提高频，再映射到 feat_dim。
        self.pan_hf_conv = nn.Sequential(
            nn.Conv2d(1, feat_dim // 2, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim // 2, feat_dim, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
        )
        # 高频门控：控制高频注入强度，降低噪声引入风险。
        self.pan_hf_gate = nn.Sequential(
            nn.Conv2d(feat_dim * 2, feat_dim, kernel_size=1),
            nn.Sigmoid(),
        )

        self.register_buffer(
            "laplacian",
            torch.tensor(
                [[0, 1, 0],
                 [1, -4, 1],
                 [0, 1, 0]],
                dtype=torch.float32,
            ).view(1, 1, 3, 3),
            persistent=False,
        )

    def forward(self, pan, ms):
        feat_pan = self.pan_conv(pan)
        feat_ms = self.ms_conv(ms)
        # 高频图: 拉普拉斯响应绝对值，强调边缘/细节。
        pan_hf = torch.abs(F.conv2d(pan, self.laplacian, padding=1))
        pan_hf_feat = self.pan_hf_conv(pan_hf)
        gate = self.pan_hf_gate(torch.cat([feat_pan, pan_hf_feat], dim=1))
        feat_pan = feat_pan + gate * pan_hf_feat
        return feat_pan, feat_ms


class ChannelTransformerBlock(nn.Module):
    """通道维 Transformer block: 局部窗口注意力 + MLP 残差。"""

    def __init__(self, dim, num_heads, window_size=8, mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowSelfAttention(dim, num_heads, window_size, qkv_bias)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim),
        )

    def forward(self, x):
        b, c, h, w = x.shape

        # 先转为 token 表示 [B, HW, C] 再做 LayerNorm，避免多次重复 reshape/permute 链。
        tokens = x.flatten(2).transpose(1, 2)
        attn_in = self.norm1(tokens).transpose(1, 2).reshape(b, c, h, w)
        x = x + self.attn(attn_in)

        tokens2 = x.flatten(2).transpose(1, 2)
        mlp_out = self.mlp(self.norm2(tokens2)).transpose(1, 2).reshape(b, c, h, w)
        x = x + mlp_out
        return x


class WindowSelfAttention(nn.Module):
    """窗口自注意力: 在局部窗口内做 MHSA，并加入相对位置偏置。"""

    def __init__(self, dim, num_heads=4, window_size=8, qkv_bias=True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim({dim}) must be divisible by num_heads({num_heads})")

        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        self.register_buffer(
            "relative_position_index",
            _build_relative_position_index(window_size),
            persistent=False,
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x):
        windows, meta = _window_partition(x, self.window_size)
        bw, n, c = windows.shape

        qkv = self.qkv(windows).reshape(bw, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 偏置形状: [1, heads, N, N]，可直接作为 SDP attention 的 additive bias。
        relative_bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        relative_bias = relative_bias.reshape(n, n, self.num_heads).permute(2, 0, 1).unsqueeze(0).contiguous()

        out = _scaled_dot_attn(q, k, v, scale=self.scale, attn_bias=relative_bias)
        out = out.transpose(1, 2).reshape(bw, n, c)
        out = self.proj(out)
        return _window_reverse(out, self.window_size, meta)


class CrossAttentionDecoder(nn.Module):
    """交叉注意力解码: MS 特征为 Q，PAN 特征为 K/V。"""

    def __init__(self, embed_dim=64, num_heads=4, window_size=8, qkv_bias=True):
        super().__init__()
        if num_heads <= 0:
            num_heads = 1
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim({embed_dim}) must be divisible by num_heads({num_heads})")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        self.register_buffer(
            "relative_position_index",
            _build_relative_position_index(window_size),
            persistent=False,
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # 轻量门控融合：先估计门控，再残差融合，最后卷积整合。
        self.gate = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, ms_feat, pan_shallow_feat):
        b, c, h, w = ms_feat.shape
        if pan_shallow_feat.shape[:2] != (b, c):
            raise ValueError("ms_feat and pan_shallow_feat must share batch/channel dimensions")
        if pan_shallow_feat.shape[-2:] != (h, w):
            pan_shallow_feat = F.interpolate(pan_shallow_feat, size=(h, w), mode="bilinear", align_corners=False)

        q_windows, meta = _window_partition(ms_feat, self.window_size)
        kv_windows, _ = _window_partition(pan_shallow_feat, self.window_size)
        bw, n, _ = q_windows.shape

        q_tokens = self.norm_q(q_windows)
        kv_tokens = self.norm_kv(kv_windows)

        q = self.q_proj(q_tokens).reshape(bw, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(kv_tokens).reshape(bw, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(kv_tokens).reshape(bw, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        relative_bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        relative_bias = relative_bias.reshape(n, n, self.num_heads).permute(2, 0, 1).unsqueeze(0).contiguous()

        cross = _scaled_dot_attn(q, k, v, scale=self.scale, attn_bias=relative_bias)
        cross = cross.transpose(1, 2).reshape(bw, n, c)
        cross = self.out_proj(cross)
        cross = _window_reverse(cross, self.window_size, meta)

        gate = self.gate(torch.cat([ms_feat, cross], dim=1))
        fused = ms_feat + gate * cross
        out = self.fusion(fused)
        return out


class Reconstruction(nn.Module):
    """重建头: 若干卷积后回归到多光谱通道数。"""

    def __init__(self, in_dim=64, out_channels=9, num_layers=3, kernel_size=3):
        super().__init__()
        layers = []
        for _ in range(num_layers - 1):
            layers.append(nn.Conv2d(in_dim, in_dim, kernel_size, padding=kernel_size // 2))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_dim, out_channels, kernel_size, padding=kernel_size // 2))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class SpectralSelfAttention(nn.Module):
    """光谱维自注意力: 在 [N, C] token 表示上建模通道关系。"""

    def __init__(self, dim, num_heads=4, qkv_bias=True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim({dim}) must be divisible by num_heads({num_heads})")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B, N, C]

        qkv = self.qkv(tokens).reshape(b, h * w, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        out = _scaled_dot_attn(q, k, v, scale=self.scale, attn_bias=None)
        out = out.transpose(1, 2).reshape(b, h * w, c)
        out = self.proj(out)
        return out.transpose(1, 2).reshape(b, c, h, w)
