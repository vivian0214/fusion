# 定义全色锐化模型的顶层网络结构。
import torch
import torch.nn as nn

from modules import PanFormerReconstructionHead, PhysicsConditioner, SwinModule
from myfunction.physics_functions import load_curve_matrix, physics_descriptor


class PansharpeningNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        n_feats = config.panformer_n_feats
        n_heads = config.panformer_n_heads
        head_dim = config.panformer_head_dim
        win_size = config.panformer_win_size
        n_blocks = config.panformer_n_blocks
        self.cross_module = tuple(config.panformer_cross_module)
        self.cat_feat = tuple(config.panformer_cat_feat)
        self.output_clamp = bool(config.output_clamp)
        self.use_physics_conditioning = bool(config.use_physics_conditioning)

        if config.wald_scale != 2:
            raise ValueError(f"PanFormer rewrite expects wald_scale=2, got {config.wald_scale}")
        if config.pan_channels != 1:
            raise ValueError(f"PanFormer rewrite expects pan_channels=1, got {config.pan_channels}")
        if config.ms_channels <= 0:
            raise ValueError(f"ms_channels should > 0, got {config.ms_channels}")
        if n_feats <= 0:
            raise ValueError(f"panformer_n_feats should > 0, got {n_feats}")
        if n_heads <= 0:
            raise ValueError(f"panformer_n_heads should > 0, got {n_heads}")
        if head_dim <= 0:
            raise ValueError(f"panformer_head_dim should > 0, got {head_dim}")
        if win_size <= 0:
            raise ValueError(f"panformer_win_size should > 0, got {win_size}")
        if n_blocks < 0:
            raise ValueError(f"panformer_n_blocks should >= 0, got {n_blocks}")
        if not self.cat_feat:
            raise ValueError("panformer_cat_feat should not be empty")

        valid_feat_names = {"pan", "ms"}
        unknown_cross = set(self.cross_module) - valid_feat_names
        unknown_cat = set(self.cat_feat) - valid_feat_names
        if unknown_cross:
            raise ValueError(f"Unsupported panformer_cross_module values: {sorted(unknown_cross)}")
        if unknown_cat:
            raise ValueError(f"Unsupported panformer_cat_feat values: {sorted(unknown_cat)}")

        pan_encoder = [
            SwinModule(
                in_channels=config.pan_channels,
                hidden_dimension=n_feats,
                layers=2,
                downscaling_factor=config.wald_scale,
                num_heads=n_heads,
                head_dim=head_dim,
                window_size=win_size,
                relative_pos_embedding=True,
                cross_attn=False,
            ),
            SwinModule(
                in_channels=n_feats,
                hidden_dimension=n_feats,
                layers=2,
                downscaling_factor=1,
                num_heads=n_heads,
                head_dim=head_dim,
                window_size=win_size,
                relative_pos_embedding=True,
                cross_attn=False,
            ),
        ]
        ms_encoder = [
            SwinModule(
                in_channels=config.ms_channels,
                hidden_dimension=n_feats,
                layers=2,
                downscaling_factor=1,
                num_heads=n_heads,
                head_dim=head_dim,
                window_size=win_size,
                relative_pos_embedding=True,
                cross_attn=False,
            ),
            SwinModule(
                in_channels=n_feats,
                hidden_dimension=n_feats,
                layers=2,
                downscaling_factor=1,
                num_heads=n_heads,
                head_dim=head_dim,
                window_size=win_size,
                relative_pos_embedding=True,
                cross_attn=False,
            ),
        ]

        if "pan" not in self.cross_module and config.panformer_sa_fusion:
            pan_encoder.append(
                SwinModule(
                    in_channels=n_feats,
                    hidden_dimension=n_feats,
                    layers=2,
                    downscaling_factor=1,
                    num_heads=n_heads,
                    head_dim=head_dim,
                    window_size=win_size,
                    relative_pos_embedding=True,
                    cross_attn=False,
                )
            )
        if "ms" not in self.cross_module and config.panformer_sa_fusion:
            ms_encoder.append(
                SwinModule(
                    in_channels=n_feats,
                    hidden_dimension=n_feats,
                    layers=2,
                    downscaling_factor=1,
                    num_heads=n_heads,
                    head_dim=head_dim,
                    window_size=win_size,
                    relative_pos_embedding=True,
                    cross_attn=False,
                )
            )

        self.pan_encoder = nn.Sequential(*pan_encoder)
        self.ms_encoder = nn.Sequential(*ms_encoder)
        if self.use_physics_conditioning:
            # 物理信息入口：注册9通道滤光片透过率与两个探测器响应的压缩描述量。
            filter_curves = load_curve_matrix(config.filter_transmittance_path, expected_rows=config.ms_channels)
            detector_curves = load_curve_matrix(config.detector_response_path, expected_rows=2)
            descriptor = torch.from_numpy(physics_descriptor(filter_curves, detector_curves))
            self.register_buffer("physics_descriptor", descriptor)
            self.physics_conditioner = PhysicsConditioner(descriptor.numel(), n_feats)
        self.cross_decoders = nn.ModuleDict()
        if "pan" in self.cross_module:
            self.cross_decoders["pan_cross_ms"] = nn.ModuleList(
                [
                    SwinModule(
                        in_channels=n_feats,
                        hidden_dimension=n_feats,
                        layers=2,
                        downscaling_factor=1,
                        num_heads=n_heads,
                        head_dim=head_dim,
                        window_size=win_size,
                        relative_pos_embedding=True,
                        cross_attn=True,
                    )
                    for _ in range(n_blocks)
                ]
            )
        if "ms" in self.cross_module:
            self.cross_decoders["ms_cross_pan"] = nn.ModuleList(
                [
                    SwinModule(
                        in_channels=n_feats,
                        hidden_dimension=n_feats,
                        layers=2,
                        downscaling_factor=1,
                        num_heads=n_heads,
                        head_dim=head_dim,
                        window_size=win_size,
                        relative_pos_embedding=True,
                        cross_attn=True,
                    )
                    for _ in range(n_blocks)
                ]
            )

        self.reconstruction = PanFormerReconstructionHead(
            in_channels=n_feats * len(self.cat_feat),
            hidden_channels=n_feats,
            out_channels=config.ms_channels,
            scale_factor=config.wald_scale,
        )

    def forward(self, pan, ms):
        if pan.shape[-2] != ms.shape[-2] * self.config.wald_scale:
            raise ValueError("PAN height must be wald_scale times MS height")
        if pan.shape[-1] != ms.shape[-1] * self.config.wald_scale:
            raise ValueError("PAN width must be wald_scale times MS width")

        pan_feat = self.pan_encoder(pan)
        ms_feat = self.ms_encoder(ms)
        if pan_feat.shape != ms_feat.shape:
            raise ValueError(
                f"PAN/MS encoded feature shapes must match, got {tuple(pan_feat.shape)} and {tuple(ms_feat.shape)}"
            )
        if self.use_physics_conditioning:
            descriptor = self.physics_descriptor.to(dtype=pan_feat.dtype)
            pan_feat, ms_feat = self.physics_conditioner(descriptor, pan_feat, ms_feat)

        last_pan_feat = pan_feat
        last_ms_feat = ms_feat
        for i in range(self.config.panformer_n_blocks):
            pan_cross_ms_feat = None
            ms_cross_pan_feat = None
            if "pan" in self.cross_module:
                pan_cross_ms_feat = self.cross_decoders["pan_cross_ms"][i](last_pan_feat, last_ms_feat)
            if "ms" in self.cross_module:
                ms_cross_pan_feat = self.cross_decoders["ms_cross_pan"][i](last_ms_feat, last_pan_feat)
            if pan_cross_ms_feat is not None:
                last_pan_feat = pan_cross_ms_feat
            if ms_cross_pan_feat is not None:
                last_ms_feat = ms_cross_pan_feat

        cat_list = []
        if "pan" in self.cat_feat:
            cat_list.append(last_pan_feat)
        if "ms" in self.cat_feat:
            cat_list.append(last_ms_feat)

        output = self.reconstruction(torch.cat(cat_list, dim=1))
        if self.output_clamp:
            output = torch.clamp(output, 0.0, 1.0)
        return output
