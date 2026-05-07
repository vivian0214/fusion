# 定义 PanFormer 风格模型中可复用的神经网络模块。
import torch
from einops import rearrange
from torch import einsum, nn


def conv3x3(in_channels, out_channels, stride=1, padding=1, *args, **kwargs):
    return nn.Conv2d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=3,
        stride=stride,
        padding=padding,
        *args,
        **kwargs,
    )


class CyclicShift(nn.Module):
    def __init__(self, displacement):
        super().__init__()
        self.displacement = displacement

    def forward(self, x):
        return torch.roll(x, shifts=(self.displacement, self.displacement), dims=(1, 2))


def _create_mask(window_size, displacement, upper_lower, left_right):
    mask = torch.zeros(window_size ** 2, window_size ** 2)

    if upper_lower:
        mask[-displacement * window_size:, :-displacement * window_size] = float("-inf")
        mask[:-displacement * window_size, -displacement * window_size:] = float("-inf")

    if left_right:
        mask = rearrange(mask, "(h1 w1) (h2 w2) -> h1 w1 h2 w2", h1=window_size, h2=window_size)
        mask[:, -displacement:, :, :-displacement] = float("-inf")
        mask[:, :-displacement, :, -displacement:] = float("-inf")
        mask = rearrange(mask, "h1 w1 h2 w2 -> (h1 w1) (h2 w2)")

    return mask


def _relative_distances(window_size):
    indices = torch.tensor([[x, y] for x in range(window_size) for y in range(window_size)])
    return indices[None, :, :] - indices[:, None, :]


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class PatchMerging(nn.Module):
    def __init__(self, in_channels, out_channels, downscaling_factor):
        super().__init__()
        if downscaling_factor <= 0:
            raise ValueError(f"downscaling_factor should > 0, got {downscaling_factor}")
        self.downscaling_factor = downscaling_factor
        self.patch_merge = nn.Unfold(
            kernel_size=downscaling_factor,
            stride=downscaling_factor,
            padding=0,
        )
        self.linear = nn.Linear(in_channels * downscaling_factor ** 2, out_channels)

    def forward(self, x):
        b, _, h, w = x.shape
        if h % self.downscaling_factor != 0 or w % self.downscaling_factor != 0:
            raise ValueError(
                f"Input spatial size {(h, w)} must be divisible by "
                f"downscaling_factor={self.downscaling_factor}"
            )

        new_h = h // self.downscaling_factor
        new_w = w // self.downscaling_factor
        x = self.patch_merge(x).view(b, -1, new_h, new_w).permute(0, 2, 3, 1)
        return self.linear(x)


class WindowAttention(nn.Module):
    def __init__(self, dim, heads, head_dim, shifted, window_size, relative_pos_embedding, cross_attn):
        super().__init__()
        if window_size <= 0:
            raise ValueError(f"window_size should > 0, got {window_size}")
        if heads <= 0:
            raise ValueError(f"heads should > 0, got {heads}")

        inner_dim = head_dim * heads
        self.heads = heads
        self.scale = head_dim ** -0.5
        self.shifted = shifted
        self.window_size = window_size
        self.relative_pos_embedding = relative_pos_embedding
        self.cross_attn = cross_attn

        if shifted:
            displacement = window_size // 2
            self.cyclic_shift = CyclicShift(-displacement)
            self.cyclic_back_shift = CyclicShift(displacement)
            self.register_buffer(
                "upper_lower_mask",
                _create_mask(window_size, displacement, upper_lower=True, left_right=False),
                persistent=False,
            )
            self.register_buffer(
                "left_right_mask",
                _create_mask(window_size, displacement, upper_lower=False, left_right=True),
                persistent=False,
            )

        if cross_attn:
            self.to_q = nn.Linear(dim, inner_dim, bias=False)
            self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        else:
            self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        if relative_pos_embedding:
            relative_indices = _relative_distances(window_size) + window_size - 1
            self.register_buffer("relative_indices", relative_indices, persistent=False)
            self.pos_embedding = nn.Parameter(torch.randn(2 * window_size - 1, 2 * window_size - 1))
        else:
            self.pos_embedding = nn.Parameter(torch.randn(window_size ** 2, window_size ** 2))

        self.to_out = nn.Linear(inner_dim, dim)

    def _check_window_size(self, x):
        _, h, w, _ = x.shape
        if h % self.window_size != 0 or w % self.window_size != 0:
            raise ValueError(
                f"Feature spatial size {(h, w)} must be divisible by window_size={self.window_size}"
            )

    def forward(self, x, context=None):
        self._check_window_size(x)
        if self.cross_attn:
            if context is None:
                raise ValueError("cross attention requires context")
            self._check_window_size(context)
            if x.shape[:3] != context.shape[:3]:
                raise ValueError("cross attention target and context must share B/H/W")

        if self.shifted:
            x = self.cyclic_shift(x)
            if self.cross_attn:
                context = self.cyclic_shift(context)

        b, n_h, n_w, _, h = *x.shape, self.heads
        if self.cross_attn:
            q = self.to_q(x)
            k, v = self.to_kv(context).chunk(2, dim=-1)
        else:
            q, k, v = self.to_qkv(x).chunk(3, dim=-1)

        nw_h = n_h // self.window_size
        nw_w = n_w // self.window_size
        q, k, v = map(
            lambda t: rearrange(
                t,
                "b (nw_h w_h) (nw_w w_w) (h d) -> b h (nw_h nw_w) (w_h w_w) d",
                h=h,
                w_h=self.window_size,
                w_w=self.window_size,
            ),
            (q, k, v),
        )

        dots = einsum("b h w i d, b h w j d -> b h w i j", q, k) * self.scale

        if self.relative_pos_embedding:
            dots = dots + self.pos_embedding[
                self.relative_indices[:, :, 0],
                self.relative_indices[:, :, 1],
            ]
        else:
            dots = dots + self.pos_embedding

        if self.shifted:
            dots[:, :, -nw_w:] += self.upper_lower_mask
            dots[:, :, nw_w - 1::nw_w] += self.left_right_mask

        attn = dots.softmax(dim=-1)
        out = einsum("b h w i j, b h w j d -> b h w i d", attn, v)
        out = rearrange(
            out,
            "b h (nw_h nw_w) (w_h w_w) d -> b (nw_h w_h) (nw_w w_w) (h d)",
            h=h,
            w_h=self.window_size,
            w_w=self.window_size,
            nw_h=nw_h,
            nw_w=nw_w,
        )
        out = self.to_out(out)

        if self.shifted:
            out = self.cyclic_back_shift(out)
        return out


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, head_dim, mlp_dim, shifted, window_size, relative_pos_embedding, cross_attn):
        super().__init__()
        self.cross_attn = cross_attn
        self.attention_block = Residual(
            PreNorm(
                dim,
                WindowAttention(
                    dim=dim,
                    heads=heads,
                    head_dim=head_dim,
                    shifted=shifted,
                    window_size=window_size,
                    relative_pos_embedding=relative_pos_embedding,
                    cross_attn=cross_attn,
                ),
            )
        )
        self.mlp_block = Residual(PreNorm(dim, FeedForward(dim=dim, hidden_dim=mlp_dim)))

    def forward(self, x, context=None):
        if self.cross_attn:
            x = self.attention_block(x, context=context)
        else:
            x = self.attention_block(x)
        return self.mlp_block(x)


class SwinModule(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_dimension,
        layers,
        downscaling_factor,
        num_heads,
        head_dim,
        window_size,
        relative_pos_embedding=True,
        cross_attn=False,
    ):
        super().__init__()
        if layers % 2 != 0:
            raise ValueError("SwinModule layers must be divisible by 2")

        self.cross_attn = cross_attn
        self.patch_partition = PatchMerging(
            in_channels=in_channels,
            out_channels=hidden_dimension,
            downscaling_factor=downscaling_factor,
        )
        self.layers = nn.ModuleList()
        for _ in range(layers // 2):
            self.layers.append(
                nn.ModuleList(
                    [
                        SwinBlock(
                            dim=hidden_dimension,
                            heads=num_heads,
                            head_dim=head_dim,
                            mlp_dim=hidden_dimension * 4,
                            shifted=False,
                            window_size=window_size,
                            relative_pos_embedding=relative_pos_embedding,
                            cross_attn=cross_attn,
                        ),
                        SwinBlock(
                            dim=hidden_dimension,
                            heads=num_heads,
                            head_dim=head_dim,
                            mlp_dim=hidden_dimension * 4,
                            shifted=True,
                            window_size=window_size,
                            relative_pos_embedding=relative_pos_embedding,
                            cross_attn=cross_attn,
                        ),
                    ]
                )
            )

    def forward(self, x, context=None):
        x = self.patch_partition(x)
        if self.cross_attn:
            if context is None:
                raise ValueError("SwinModule cross attention requires context")
            context = self.patch_partition(context)

        for regular_block, shifted_block in self.layers:
            if self.cross_attn:
                x = regular_block(x, context=context)
                x = shifted_block(x, context=context)
            else:
                x = regular_block(x)
                x = shifted_block(x)
        return x.permute(0, 3, 1, 2).contiguous()


class PanFormerReconstructionHead(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, scale_factor):
        super().__init__()
        if scale_factor <= 0:
            raise ValueError(f"scale_factor should > 0, got {scale_factor}")
        self.scale_factor = scale_factor
        self.head = nn.Sequential(
            conv3x3(in_channels, hidden_channels * scale_factor ** 2),
            nn.PixelShuffle(scale_factor),
            nn.ReLU(True),
            conv3x3(hidden_channels, hidden_channels),
            nn.ReLU(True),
            conv3x3(hidden_channels, out_channels),
        )

    def forward(self, x):
        return self.head(x)


class PhysicsConditioner(nn.Module):
    def __init__(self, descriptor_dim, hidden_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(descriptor_dim, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels * 4),
        )

    def forward(self, descriptor, pan_feat, ms_feat):
        # 物理曲线条件化：由滤光片/探测器响应生成PAN与MS特征的FiLM调制参数。
        params = self.net(descriptor).view(1, -1, 1, 1)
        pan_gamma, pan_beta, ms_gamma, ms_beta = params.chunk(4, dim=1)
        pan_feat = pan_feat * (1.0 + pan_gamma) + pan_beta
        ms_feat = ms_feat * (1.0 + ms_gamma) + ms_beta
        return pan_feat, ms_feat
