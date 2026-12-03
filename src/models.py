"""Arquiteturas de Segmentação Sísmica em PyTorch puro: 3D U-Net, 2D U-Net e 3D UNETR."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FastMaxPool3d2x2(nn.Module):
    """
    Equivalente matemático exato a `nn.MaxPool3d(kernel_size=2, stride=2)`,
    implementado de forma separável (2D + 1D) quando em Apple Metal (MPS) para rodar
    100% nativamente na GPU sem fallback para CPU.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "mps":
            return F.max_pool3d(x, kernel_size=2, stride=2)
        b, c, d, h, w = x.shape
        x = F.max_pool2d(x.reshape(b * c, d, h, w), kernel_size=2, stride=2)
        x = F.max_pool2d(x.reshape(b, c, d, x.shape[-2] * x.shape[-1]), kernel_size=(2, 1), stride=(2, 1))
        return x.reshape(b, c, d // 2, h // 2, w // 2)


def conv_block_3d(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
        nn.Conv3d(cout, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
    )


class UNet3D(nn.Module):
    """
    3D U-Net fiel ao benchmark de Pham et al. (arXiv:2608.14058):
    - 5 estágios de encoder: (16, 32, 64, 128, 128) com MaxPool 2x2x2 após os 4 primeiros
    - 4 estágios de decoder: (64, 32, 16, 16) com upsampling trilinear + concatenação skip
    - Cabeça final Conv3d 1x1x1 -> 6 fácies
    - Total exato com base_channels=16: 2.511.574 parâmetros (2.51M reportados no artigo).
    """

    def __init__(
        self,
        in_ch: int = 1,
        n_classes: int = 6,
        base_channels: int = 16,
    ):
        super().__init__()
        b = base_channels
        enc: Tuple[int, ...] = (b, b * 2, b * 4, b * 8, b * 8)
        dec: Tuple[int, ...] = (b * 4, b * 2, b, b)

        self.enc = nn.ModuleList()
        c = in_ch
        for out_c in enc:
            self.enc.append(conv_block_3d(c, out_c))
            c = out_c

        self.pool = FastMaxPool3d2x2()
        self.dec = nn.ModuleList()
        for skip_c, out_c in zip(list(enc[:-1])[::-1], dec):
            self.dec.append(conv_block_3d(c + skip_c, out_c))
            c = out_c

        self.head = nn.Conv3d(c, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        for idx, blk in enumerate(self.enc):
            x = blk(x if idx == 0 else self.pool(x))
            feats.append(x)

        x = feats[-1]
        for blk, skip in zip(self.dec, feats[:-1][::-1]):
            up = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = blk(torch.cat([up, skip], dim=1))

        return self.head(x)


def conv_block_2d(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class UNet2D(nn.Module):
    """
    2D U-Net equivalente para segmentação fatia-a-fatia (slice-by-slice).
    Permite demonstrar experimentalmente a perda de coerência espacial inter-fatias
    (efeito serrilhado/descontínuo em crosslines) discutida por Pham et al. (2026).
    """

    def __init__(self, in_ch: int = 1, n_classes: int = 6, base_channels: int = 16):
        super().__init__()
        b = base_channels
        enc = (b, b * 2, b * 4, b * 8, b * 8)
        dec = (b * 4, b * 2, b, b)

        self.enc = nn.ModuleList()
        c = in_ch
        for out_c in enc:
            self.enc.append(conv_block_2d(c, out_c))
            c = out_c

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dec = nn.ModuleList()
        for skip_c, out_c in zip(list(enc[:-1])[::-1], dec):
            self.dec.append(conv_block_2d(c + skip_c, out_c))
            c = out_c

        self.head = nn.Conv2d(c, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        for idx, blk in enumerate(self.enc):
            x = blk(x if idx == 0 else self.pool(x))
            feats.append(x)

        x = feats[-1]
        for blk, skip in zip(self.dec, feats[:-1][::-1]):
            up = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([up, skip], dim=1))

        return self.head(x)


class UNETR3D(nn.Module):
    """
    Implementação limpa em PyTorch puro da arquitetura UNETR (Hatamizadeh et al., 2022;
    avaliada em Pham et al., 2026), sem depender de MONAI ou extensões CUDA externas:
      1. Patch Embedding 3D não-sobreposto (patch_size=16 -> grade 8×8×8 = 512 tokens para cubo 128³)
      2. Positional Embedding 3D aprendível + Encoder Transformer Multi-Head Self-Attention
      3. Extrações multi-escala das camadas intermediárias do Transformer projetadas em 3D
      4. Decoder convolucional 3D hierárquico com skip connections residuais.
    """

    def __init__(
        self,
        in_ch: int = 1,
        n_classes: int = 6,
        img_size: int = 128,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 8,
        num_heads: int = 6,
        base_channels: int = 16,
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) deve ser múltiplo de patch_size ({patch_size}).")

        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        num_patches = self.grid_size ** 3

        # Tokenização volumétrica 3D
        self.patch_embed = nn.Conv3d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Camadas Transformer (divididas em 4 blocos para extrair skip features em 4 níveis)
        assert depth % 4 == 0, "depth deve ser múltiplo de 4."
        self.stage_depth = depth // 4
        self.transformer_stages = nn.ModuleList([
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 3,
                    dropout=0.1,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=self.stage_depth,
            )
            for _ in range(4)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        b = base_channels
        # Stem espacial direto na resolução original (captura bordas finas de refletores)
        self.stem = conv_block_3d(in_ch, b)

        # Projeções das saídas do Transformer (resolução 1/16) para pirâmide 3D (1/8, 1/4, 1/2)
        self.proj_bottleneck = conv_block_3d(embed_dim, b * 8)   # 1/16
        self.proj_z3 = conv_block_3d(embed_dim, b * 4)           # -> upsample para 1/8
        self.proj_z2 = conv_block_3d(embed_dim, b * 2)           # -> upsample para 1/4
        self.proj_z1 = conv_block_3d(embed_dim, b)               # -> upsample para 1/2

        # Decoder U-Net 3D
        self.dec4 = conv_block_3d(b * 8 + b * 4, b * 4)          # 1/8
        self.dec3 = conv_block_3d(b * 4 + b * 2, b * 2)          # 1/4
        self.dec2 = conv_block_3d(b * 2 + b, b)                  # 1/2
        self.dec1 = conv_block_3d(b + b, b)                      # 1/1
        self.head = nn.Conv3d(b, n_classes, kernel_size=1)

    def _tokens_to_3d(self, z: torch.Tensor) -> torch.Tensor:
        bsz, _, dim = z.shape
        g = self.grid_size
        return z.transpose(1, 2).contiguous().reshape(bsz, dim, g, g, g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d0, h0, w0 = x.shape[2:]
        s0 = self.stem(x)  # (B, b, D, H, W)

        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        z_outs = []
        for stage in self.transformer_stages:
            tokens = stage(tokens)
            z_outs.append(tokens)
        z1, z2, z3, z4 = [self._tokens_to_3d(self.norm(z)) for z in z_outs]

        # Reconstrução hierárquica
        bn = self.proj_bottleneck(z4)  # 1/16

        u4 = F.interpolate(bn, scale_factor=2, mode="trilinear", align_corners=False)   # 1/8
        sk3 = F.interpolate(self.proj_z3(z3), size=u4.shape[2:], mode="trilinear", align_corners=False)
        d4 = self.dec4(torch.cat([u4, sk3], dim=1))

        u3 = F.interpolate(d4, scale_factor=2, mode="trilinear", align_corners=False)   # 1/4
        sk2 = F.interpolate(self.proj_z2(z2), size=u3.shape[2:], mode="trilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, sk2], dim=1))

        u2 = F.interpolate(d3, scale_factor=2, mode="trilinear", align_corners=False)   # 1/2
        sk1 = F.interpolate(self.proj_z1(z1), size=u2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, sk1], dim=1))

        u1 = F.interpolate(d2, size=(d0, h0, w0), mode="trilinear", align_corners=False)  # 1/1
        d1 = self.dec1(torch.cat([u1, s0], dim=1))
        return self.head(d1)


def build_model(model_name: str, n_classes: int = 6, base_channels: int = 16, cube_size: int = 128) -> nn.Module:
    """Fábrica unificada de arquiteturas."""
    name = model_name.lower()
    if name == "unet3d":
        return UNet3D(in_ch=1, n_classes=n_classes, base_channels=base_channels)
    if name == "unet2d":
        return UNet2D(in_ch=1, n_classes=n_classes, base_channels=base_channels)
    if name in ("unetr", "unetr3d"):
        patch_sz = 16 if cube_size % 16 == 0 else 8
        return UNETR3D(
            in_ch=1,
            n_classes=n_classes,
            img_size=cube_size,
            patch_size=patch_sz,
            base_channels=base_channels,
        )
    raise ValueError(f"Modelo desconhecido: {model_name}. Opções: 'unet3d', 'unet2d', 'unetr3d'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
