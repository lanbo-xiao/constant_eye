import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def reparameterize(mu, logsigma):
    std = torch.exp(0.5 * logsigma).clamp(min=1e-8)
    return mu + std * torch.randn_like(std)


class ConvNormAct(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, norm="batch", act=True):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding, bias=norm is None)
        if norm == "group":
            self.norm = nn.GroupNorm(min(32, out_c), out_c)
        elif norm == "batch":
            self.norm = nn.BatchNorm2d(out_c)
        else:
            self.norm = nn.Identity()
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        return self.act(x)


class ResBlock(nn.Module):
    def __init__(self, channels, stride=1):
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels, 3, stride)
        self.conv2 = ConvNormAct(channels, channels, 3, act=False)
        self.down = nn.Identity() if stride == 1 else nn.AvgPool2d(2, 2)

    def forward(self, x):
        h = self.conv1(x)
        h = self.conv2(h)
        return F.silu(h + self.down(x))


class ResStage(nn.Module):
    def __init__(self, in_c, out_c, num_blocks, stride=2):
        super().__init__()
        self.proj = ConvNormAct(in_c, out_c, 1, stride=stride)
        self.blocks = nn.Sequential(*[ResBlock(out_c, 1) for _ in range(num_blocks - 1)])

    def forward(self, x):
        x = self.proj(x)
        return self.blocks(x)


class Encoder(nn.Module):
    def __init__(self, class_latent_size=256, content_channels=256, content_spatial=(8, 8), in_channel=3):
        super().__init__()
        self.class_latent_size = class_latent_size
        self.content_channels = content_channels
        self.content_spatial = content_spatial

        self.stem = ConvNormAct(in_channel, 64, 7, stride=2)
        self.stage1 = ResStage(64, 64, 2, stride=2)
        self.stage2 = ResStage(64, 128, 2, stride=2)
        self.stage3 = ResStage(128, 256, 2, stride=2)
        self.stage4 = ResStage(256, content_channels, 2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(content_spatial)

        self.mu_head = nn.Conv2d(content_channels, content_channels, 1)
        self.logsigma_head = nn.Conv2d(content_channels, content_channels, 1)
        flat_size = content_channels * content_spatial[0] * content_spatial[1]
        self.class_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, max(512, class_latent_size * 2)),
            nn.SiLU(),
            nn.Linear(max(512, class_latent_size * 2), class_latent_size),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)

        mu = self.mu_head(x)
        logsigma = self.logsigma_head(x)
        classcode = self.class_head(x)
        return mu, logsigma, classcode


class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c, scale=2):
        super().__init__()
        self.scale = scale
        self.conv = nn.Sequential(
            ConvNormAct(in_c, out_c, 3),
            ConvNormAct(out_c, out_c, 3),
        )
        self.proj = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        if self.scale > 1:
            x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return self.conv(x) + self.proj(x)


class Decoder(nn.Module):
    def __init__(self, content_channels=256, class_latent_size=128, out_channel=3, content_spatial=(8, 8)):
        super().__init__()
        in_c = content_channels + class_latent_size
        self.inject = nn.Conv2d(in_c, 256, 1)

        self.block1 = DecoderBlock(256, 256, scale=2)
        self.block2 = DecoderBlock(256, 128, scale=2)
        self.block3 = DecoderBlock(128, 64, scale=2)
        self.block4 = DecoderBlock(64, 32, scale=2)
        self.block5 = DecoderBlock(32, 32, scale=2)
        self.final = nn.Sequential(
            nn.Conv2d(32, out_channel, 3, padding=1),
            nn.Sigmoid(),
        )
        self._target_hw = (256, 1024)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, content, classcode):
        B, C, H, W = content.shape
        classcode = classcode.view(B, -1, 1, 1).expand(B, -1, H, W)
        x = torch.cat([content, classcode], dim=1)
        x = self.inject(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = F.interpolate(x, size=self._target_hw, mode="bilinear", align_corners=False)
        return self.final(x)


class LUSR_VAE(nn.Module):
    def __init__(
        self,
        class_latent_size=256,
        content_channels=256,
        content_spatial=(8, 8),
        in_channel=3,
    ):
        super().__init__()
        self.encoder = Encoder(
            class_latent_size=class_latent_size,
            content_channels=content_channels,
            content_spatial=content_spatial,
            in_channel=in_channel,
        )
        self.decoder = Decoder(
            content_channels=content_channels,
            class_latent_size=class_latent_size,
            out_channel=in_channel,
            content_spatial=content_spatial,
        )

    def forward(self, x):
        mu, logsigma, classcode = self.encoder(x)
        content = reparameterize(mu, logsigma)
        recon = self.decoder(content, classcode)
        return mu, logsigma, classcode, recon
