import torch
import torch.nn as nn
import torch.nn.functional as F


class DWConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, padding=1,
            groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.act(self.bn1(self.depthwise(x)))
        x = self.act(self.bn2(self.pointwise(x)))
        return x


class InvertedResidual(nn.Module):
    def __init__(self, in_ch, out_ch, stride, expand_ratio):
        super().__init__()
        hidden = int(in_ch * expand_ratio)
        self.use_res = (stride == 1 and in_ch == out_ch)

        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(in_ch, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
            ]

        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res:
            return x + self.conv(x)
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )

        self.b1 = InvertedResidual(32, 16, 1, 1)
        self.b2 = InvertedResidual(16, 24, 2, 6)
        self.b3 = InvertedResidual(24, 24, 1, 6)
        self.b4 = InvertedResidual(24, 32, 2, 6)
        self.b5 = InvertedResidual(32, 32, 1, 6)
        self.b6 = InvertedResidual(32, 64, 2, 6)
        self.b7 = InvertedResidual(64, 64, 1, 6)

    def forward(self, x):
        x = self.stem(x)
        s1 = self.b1(x)
        x = self.b2(s1)
        s2 = self.b3(x)
        x = self.b4(s2)
        s3 = self.b5(x)
        x = self.b6(s3)
        x = self.b7(x)
        return x, s3, s2, s1


class Decoder(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # concat するので in_ch が増える
        self.up1 = DWConvBlock(64 + 32, 32)  # x(64) + s3(32) -> 96
        self.up2 = DWConvBlock(32 + 24, 24)  # x(32) + s2(24) -> 56
        self.up3 = DWConvBlock(24 + 16, 16)  # x(24) + s1(16) -> 40
        self.cls = nn.Conv2d(16, num_classes, 1)

    def _match_hw(self, x, s):
        # H,W を揃える（大きい方を crop）
        _, _, hx, wx = x.shape
        _, _, hs, ws = s.shape
        h = min(hx, hs)
        w = min(wx, ws)

        def center_crop(t, th, tw):
            _, _, h0, w0 = t.shape
            y0 = (h0 - th) // 2
            x0 = (w0 - tw) // 2
            return t[:, :, y0:y0+th, x0:x0+tw]

        return center_crop(x, h, w), center_crop(s, h, w)

    def forward(self, x, s3, s2, s1):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x, s3 = self._match_hw(x, s3)
        x = torch.cat([x, s3], dim=1)
        x = self.up1(x)

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x, s2 = self._match_hw(x, s2)
        x = torch.cat([x, s2], dim=1)
        x = self.up2(x)

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x, s1 = self._match_hw(x, s1)
        x = torch.cat([x, s1], dim=1)
        x = self.up3(x)

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.cls(x)


class DrivableAreaNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder(num_classes)

    def forward(self, x):
        x, s3, s2, s1 = self.encoder(x)
        return self.decoder(x, s3, s2, s1)
