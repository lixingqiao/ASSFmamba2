import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba2


class ChannelShuffle(nn.Module):
    def __init__(self, groups: int = 4):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        b, c, h, w = x.shape
        g = self.groups if c % self.groups == 0 else 1
        if g == 1:
            return x
        x = x.view(b, g, c // g, h, w).transpose(1, 2).contiguous()
        return x.view(b, c, h, w)


class SpeMamba(nn.Module):
    def __init__(self, in_channels, token_num=4, use_residual=True, channel_shuffle=True, group_num=4, chunk_size: int = 4096):
        super().__init__()
        assert in_channels % token_num == 0, \
            f"in_channels({in_channels}) must be divisible by token_num({token_num})"
        self.use_residual = use_residual
        self.token_num = token_num
        self.channel_shuffle = channel_shuffle
        self.group_channel_num = in_channels // token_num
        self.channel_num = in_channels
        self.chunk_size = chunk_size

        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)

        self.spectral_gate = nn.Parameter(torch.ones(1, in_channels, 1, 1))

        self.pre_mix = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        if self.channel_shuffle:
            self.shuffle = ChannelShuffle(group_num)

        self.mamba = Mamba2(d_model=self.group_channel_num, d_state=128, headdim=8)

        self.post_mix = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)

    @torch.no_grad()
    def _chunk_indices(self, total):
        # Generate chunking index
        for s in range(0, total, self.chunk_size):
            e = min(s + self.chunk_size, total)
            yield s, e

    def forward(self, x):
        res = x
        # =================
        x = self.downsample(x)                      # [B,C,H',W']
        x = self.pre_mix(x)                           # Pre mix
        if self.channel_shuffle:
            x = self.shuffle(x)
        x = x * self.spectral_gate
        # =================

        B, C, H, W = x.shape
        # [B,H,W,C] -> [B*H*W, token_num, group_channel_num]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, H, W, self.token_num, self.group_channel_num).contiguous()
        x = x.view(B * H * W, self.token_num, self.group_channel_num).contiguous()

        outs = []
        for s, e in self._chunk_indices(x.size(0)):
            y = self.mamba(x[s:e].contiguous())     # [chunk, token_num, group_channel_num]
            outs.append(y)
        x = torch.cat(outs, dim=0)

        # back [B,C,H,W]
        x = x.view(B, H, W, self.token_num, self.group_channel_num).contiguous()
        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        x = self.post_mix(x)

        x = self.act(x)

        if self.use_residual:
            res = F.interpolate(res, size=x.shape[-2:], mode='bilinear', align_corners=False)
            x = x + res
        return x


class SpaMamba(nn.Module):
    def __init__(self, in_channels, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        self.project = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.mamba = Mamba2(d_model=in_channels, d_state=128, headdim=32)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        res = x
        x = self.downsample(x)
        b, c, h, w = x.shape
        x = self.project(x)
        x = x.view(b, c, -1).transpose(1, 2)  # B, N, C
        x = self.mamba(x)
        x = x.transpose(1, 2).view(b, c, h, w)
        x = self.act(x)
        if self.use_residual:
            res = F.interpolate(res, size=x.shape[-2:], mode='bilinear', align_corners=False)
            x = x + res
        return x


class SpatialMixGate(nn.Module):
    """
    逐像素软混合门：从 [spe, spa] → 每个像素位置的 (λ_spe, λ_spa)，softmax 保证和为 1
    结构：2C→mid→(DW 3x3)→2，末层零初始化，初始等权(0.5/0.5)
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, mid, kernel_size=1, bias=False),
            nn.GroupNorm(1, mid),      # LN 风格，batch=1 稳定
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),  # depthwise
            nn.GroupNorm(1, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 2, kernel_size=1, bias=True)   # 输出 logits: [B,2,H,W]
        )
        # 末层零初始化，确保一开始 λ≈(0.5,0.5)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

        # 学习型温度，限制范围避免过激
        self.tau = nn.Parameter(torch.tensor(1.0))

    def forward(self, spe_n, spa_n):
        fused = torch.cat([spe_n, spa_n], dim=1)              # [B,2C,H,W]
        logits = self.gate(fused) / self.tau.clamp(0.5, 2.0)  # 温控，防止过锐
        w = torch.softmax(logits, dim=1)                      # [B,2,H,W]
        return w[:, 0:1], w[:, 1:2]                           # λ_spe, λ_spa


class ReCal(nn.Module):
    """
    0-均值的通道重标定（不缩放整体幅度）：out = out + s * out * tanh(MLP(pool(out)))
    末层零初始化，初始接近恒等映射
    """
    def __init__(self, channels, reduction=4, scale=0.1):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.scale = scale
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        nn.init.zeros_(self.se[-1].weight)  # 初始不动输出

    def forward(self, x):
        g = torch.tanh(self.se(x))
        return x + self.scale * x * g


class BothMamba(nn.Module):
    def __init__(self, channels, mamba_type: str = "full"):
        super().__init__()
        self.ablation = mamba_type

        if self.ablation in ['spe']:
            self.spe_mamba = SpeMamba(channels)
            # self.align = nn.GroupNorm(1, channels)

        elif self.ablation in ['spa']:
            self.spa_mamba = SpaMamba(channels)
            # self.align = nn.GroupNorm(1, channels)

        elif self.ablation in ['full']:
            self.spe_mamba = SpeMamba(channels)
            self.spa_mamba = SpaMamba(channels)

            self.align_spe = nn.GroupNorm(1, channels)
            self.align_spa = nn.GroupNorm(1, channels)
            # 逐像素混合门 + 轻交互 + 细微重标定
            self.mix_gate = SpatialMixGate(channels, reduction=2)

            # 轻交互：在对齐后的逐通道乘积上做深度可分离卷积，末层零初始化，初始不干预
            self.cross = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.GroupNorm(1, channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            )
            nn.init.zeros_(self.cross[-1].weight)
            # self.cross_scale = nn.Parameter(torch.tensor(1.)) # 交互残差的系数，避免盖过主分支
            self.cross_scale = 1
            self.recal_fuse = ReCal(channels, reduction=1, scale=0.1)
            self.recal_spe = ReCal(channels, reduction=1, scale=0.1)
            self.recal_spa = ReCal(channels, reduction=1, scale=0.1)

            self.fuse = nn.Sequential(
                nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
                nn.GroupNorm(1, channels),
                nn.SiLU(inplace=True)
            )

        elif self.ablation in ['sum']:
            self.spe_mamba = SpeMamba(channels)
            self.spa_mamba = SpaMamba(channels)

            self.align_spe = nn.GroupNorm(1, channels)
            self.align_spa = nn.GroupNorm(1, channels)
            self.alpha = nn.Parameter(torch.tensor(0.0))
        else:
            raise ValueError(f"ablation must be one of ['spa','spe','sum','full'], got {self.ablation}")

    def forward(self, x):
        if self.ablation == 'spe':
            out = self.spe_mamba(x)      # [B,C,H,W]
            # out = self.align(out)
            return out

        elif self.ablation == 'spa':
            out = self.spa_mamba(x)
            # out = self.align(out)
            return out

        elif self.ablation == 'sum':
            spe = self.spe_mamba(x)
            spa = self.spa_mamba(x)

            spe_n = self.align_spe(spe)
            spa_n = self.align_spa(spa)

            a = torch.sigmoid(self.alpha)
            out = a * spe_n + (1.0 - a) * spa_n
            return out

        elif self.ablation == "full":

            spe = self.spe_mamba(x)    # [B,C,H,W]
            spa = self.spa_mamba(x)    # [B,C,H,W]

            spe_n = self.align_spe(spe)
            spa_n = self.align_spa(spa)

            # 逐像素软混合（空间自适应，而非全局常数）
            w_spe, w_spa = self.mix_gate(spe_n, spa_n)   # [B,1,H,W], [B,1,H,W]
            out = w_spe * spe + w_spa * spa

            # 轻交互（零初始化 + 小系数，稳定注入互补项）
            cross_in = spe_n * spa_n
            out = out + self.cross_scale * self.cross(cross_in)

            # 细微的通道重标定（零初始化，初始近似恒等）
            out = self.recal_fuse(out)
            spe_n = self.recal_spe(spe_n)
            spa_n = self.recal_spa(spa_n)

            out = torch.cat([out, spe_n, spa_n], dim=1)  # [B,3C,H,W]
            out = self.fuse(out)                                     # [B,C,H,W]
        else:
            raise ValueError(f"ablation must be one of ['spa','spe','sum','full'], got {self.ablation}")
        return out


class ResidualClassifier(nn.Module):
    def __init__(self, in_channels, mid_channels, num_classes):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels)
        )
        self.shortcut = nn.Identity()
        self.act = nn.GELU()
        self.out_proj = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x):
        res = self.shortcut(x)
        x = self.block(x)
        x = self.act(x + res)
        x = self.out_proj(x)
        return x


class ASSFmamba2(nn.Module):
    """
    ablation ∈ { "spa", "spe", "sum", "full" }
      - "spa" : only SpaMamba
      - "spe" : only SpeMamba
      - "sum" : Spe+Spa (learnable α), w/o SEFusion
      - "full": Spe+Spa + SEFusion
    """
    def __init__(self, in_channels=128, num_classes=9, hidden_dim=128, depth=1, mamba_type: str = "full"):
        super().__init__()
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.GroupNorm(4, hidden_dim),
            nn.SiLU(inplace=True)
        )

        self.downsample = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2),  # 替代 stride=2 的卷积
            nn.GELU()
        )

        self.fusion = nn.Sequential(
            *[BothMamba(hidden_dim, mamba_type=mamba_type) for _ in range(depth)]
        )

        self.classifier = ResidualClassifier(hidden_dim, hidden_dim // 2, num_classes)

    def forward(self, x):
        x = self.expand(x)            # [B, C=103, H, W] -> [B, base_channels, H, W]
        x = self.downsample(x)
        x = self.fusion(x)            # fusion
        x = self.classifier(x)  # cls
        return x
