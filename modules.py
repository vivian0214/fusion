import torch
from torch import nn as nn
from torch.nn import functional as F


class ShallowExtraction(nn.Module):
    """改进的浅层特征提取：分别返回PAN和MS的特征，并可选融合"""
    def __init__(self, pan_channels=1, ms_channels=9, feat_dim=64, kernel_size=3):
        super().__init__()
        self.pan_conv = nn.Sequential(
            nn.Conv2d(pan_channels, feat_dim//2, kernel_size, padding=kernel_size//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim//2, feat_dim, kernel_size, padding=kernel_size//2),
            nn.ReLU(inplace=True)
        )
        self.ms_conv = nn.Sequential(
            nn.Conv2d(ms_channels, feat_dim//2, kernel_size, padding=kernel_size//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim//2, feat_dim, kernel_size, padding=kernel_size//2),
            nn.ReLU(inplace=True)
        )

    def forward(self, pan, ms):
        # pan: (B,1,H,W)
        # ms: (B,9,h,w) 假设h,w小于H,W
        # ms_up = F.interpolate(ms, size=pan.shape[-2:], mode='bilinear', align_corners=False)
        feat_pan = self.pan_conv(pan)
        feat_ms = self.ms_conv(ms)
        return feat_pan, feat_ms  # 返回两个特征


# class ChannelSelfAttention(nn.Module):
#     """在通道维度上计算自注意力，适合光谱通道数较少的情况"""
#     def __init__(self, dim, num_heads=4, qkv_bias=True):
#         super().__init__()
#         self.num_heads = num_heads
#         self.dim = dim
#         self.head_dim = dim // num_heads
#         self.scale = self.head_dim ** -0.5
#
#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.proj = nn.Linear(dim, dim)
#
#     def forward(self, x):
#         B, C, H, W = x.shape
#         # 将空间维度合并，得到 (B, C, N) 其中 N=H*W
#         x = x.view(B, C, -1).permute(0, 2, 1)  # (B, N, C)
#         N = x.shape[1]
#
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]  # (B, num_heads, N, head_dim)
#
#         # 在通道维度上计算注意力，即对head_dim进行点积（每个头内部）
#         attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, num_heads, N, N)
#         attn = attn.softmax(dim=-1)
#
#         x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = x.permute(0, 2, 1).reshape(B, C, H, W)  # 恢复为 (B, C, H, W)
#         return x

class ChannelTransformerBlock(nn.Module):
    """包含窗口自注意力和MLP的Transformer块"""
    def __init__(self, dim, num_heads, window_size=8, mlp_ratio=4., qkv_bias=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowSelfAttention(dim, num_heads, window_size, qkv_bias)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        # LayerNorm 需要 (N, C) 形状
        x_ln = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
        x_ln = self.norm1(x_ln).reshape(B, H, W, C).permute(0, 3, 1, 2)
        x = x + self.attn(x_ln)

        x_ln2 = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
        x_ln2 = self.norm2(x_ln2).reshape(B, H, W, C).permute(0, 3, 1, 2)
        x = x + self.mlp(x_ln2.permute(0, 2, 3, 1).reshape(B * H * W, C)).reshape(B, H, W, C).permute(0, 3, 1, 2)
        return x

class WindowSelfAttention(nn.Module):
    """基于窗口的自注意力（支持相对位置偏置）"""
    def __init__(self, dim, num_heads=4, window_size=8, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        # 相对位置偏置参数表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        # 计算窗口内每个 token 对的相对位置索引
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # (2, ws, ws)
        coords_flatten = torch.flatten(coords, 1)  # (2, ws^2)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, ws^2, ws^2)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (ws^2, ws^2, 2)
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        self.relative_position_index = relative_coords.sum(-1)  # (ws^2, ws^2)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x):
        B, C, H, W = x.shape
        # 确保 H, W 能被 window_size 整除，否则进行 padding
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='constant', value=0)
            Hp, Wp = H + pad_h, W + pad_w
        else:
            Hp, Wp = H, W

        # 将特征图划分为窗口
        x = x.view(B, C, Hp // self.window_size, self.window_size,
                   Wp // self.window_size, self.window_size)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()  # (B, num_win_h, num_win_w, ws, ws, C)
        num_windows = (Hp // self.window_size) * (Wp // self.window_size)
        x = x.view(B * num_windows, self.window_size * self.window_size, C)  # (B*nW, N, C)

        # 计算 QKV
        qkv = self.qkv(x).reshape(B * num_windows, -1, 3, self.num_heads, self.dim // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*nW, nH, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # 添加相对位置偏置
        relative_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1)
        relative_bias = relative_bias.permute(2, 0, 1).contiguous()  # (nH, N, N)
        attn = attn + relative_bias.unsqueeze(0)

        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B * num_windows, self.window_size * self.window_size, C)
        x = self.proj(x)

        # 合并回原始形状
        x = x.view(B, Hp // self.window_size, Wp // self.window_size, self.window_size, self.window_size, C)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()  # (B, C, num_win_h, ws, num_win_w, ws)
        x = x.view(B, C, Hp, Wp)

        # 去除 padding
        if pad_h > 0 or pad_w > 0:
            x = x[:, :, :H, :W]
        return x

# class ChannelTransformerBlock(nn.Module):
#     """一个Transformer块，包含通道自注意力和MLP"""
#     def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(dim)
#         self.attn = ChannelSelfAttention(dim, num_heads, qkv_bias)
#         self.norm2 = nn.LayerNorm(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = nn.Sequential(
#             nn.Linear(dim, mlp_hidden_dim),
#             nn.GELU(),
#             nn.Linear(mlp_hidden_dim, dim)
#         )
#
#     def forward(self, x):
#         B, C, H, W = x.shape
#         # 保存原始形状，因为LayerNorm需要(N, C)
#         x_ln = x.permute(0, 2, 3, 1).reshape(B * H * W, C)  # (BHW, C)
#         x_ln = self.norm1(x_ln).reshape(B, H, W, C).permute(0, 3, 1, 2)  # (B, C, H, W)
#         x = x + self.attn(x_ln)
#         # MLP部分也需要处理形状
#         x_ln2 = x.permute(0, 2, 3, 1).contiguous().reshape(B * H * W, C)
#         x_ln2 = self.norm2(x_ln2).reshape(B, H, W, C).permute(0, 3, 1, 2)
#         x = x + self.mlp(x_ln2.permute(0, 2, 3, 1).reshape(B * H * W, C)).reshape(B, H, W, C).permute(0, 3, 1, 2)
#         return x


class CrossAttentionDecoder(nn.Module):
    """
    使用MS特征作为Query，PAN特征作为Key/Value进行交叉注意力。
    这里简化实现：直接将编码后的特征与PAN浅层特征融合。
    """
    def __init__(self, embed_dim=64, num_heads=4):
        super().__init__()
        # 这里使用一个简单的卷积融合，实际可替换为更复杂的交叉注意力
        self.fusion = nn.Sequential(
            nn.Conv2d(embed_dim*2, embed_dim, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, ms_feat, pan_shallow_feat):
        # ms_feat: 经过Transformer编码后的MS特征 (B, embed_dim, H, W)
        # pan_shallow_feat: 来自PAN的浅层特征 (B, embed_dim, H, W)
        combined = torch.cat([ms_feat, pan_shallow_feat], dim=1)
        out = self.fusion(combined)
        return out


class Reconstruction(nn.Module):
    """默认重建：若干卷积层后输出多光谱图像"""
    def __init__(self, in_dim=64, out_channels=9, num_layers=3, kernel_size=3):
        super().__init__()
        layers = []
        for i in range(num_layers-1):
            layers.append(nn.Conv2d(in_dim, in_dim, kernel_size, padding=kernel_size//2))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_dim, out_channels, kernel_size, padding=kernel_size//2))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class SpectralSelfAttention(nn.Module):
    """在光谱通道维度上计算自注意力（适用于通道数较少的MS）"""
    def __init__(self, dim, num_heads=4, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        # 将空间维度合并，得到 (B, C, N) 其中 N=H*W
        x = x.view(B, C, -1)  # (B, C, N)
        # 交换维度，使通道维度作为序列长度： (B, N, C)
        x = x.permute(0, 2, 1)  # (B, N, C)

        qkv = self.qkv(x).reshape(B, -1, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, num_heads, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, num_heads, N, N)
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, -1, C)
        x = self.proj(x)
        x = x.permute(0, 2, 1).reshape(B, C, H, W)  # 恢复形状
        return x
