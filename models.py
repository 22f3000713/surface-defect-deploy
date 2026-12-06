"""Model architectures copied from the notebook (section 3).
They must stay identical to the notebook so the trained weights load."""
import torch
import torch.nn as nn


class SE(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, max(ch // r, 4), 1), nn.ReLU(inplace=True),
            nn.Conv2d(max(ch // r, 4), ch, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(drop),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch))
        self.se = SE(out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.se(self.conv(x)) + self.skip(x))


class CustomUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=4, base=32, drop=0.1):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8]
        self.encs = nn.ModuleList()
        prev = in_channels
        for c in ch:
            self.encs.append(ResBlock(prev, c)); prev = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResBlock(ch[-1], ch[-1] * 2, drop=drop)

        self.ups, self.decs = nn.ModuleList(), nn.ModuleList()
        prev = ch[-1] * 2
        for c in reversed(ch):
            self.ups.append(nn.ConvTranspose2d(prev, c, 2, stride=2))
            self.decs.append(ResBlock(c * 2, c))
            prev = c
        self.final = nn.Conv2d(ch[0], out_channels, 1)
        self.cls_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1] * 2 * 2, out_channels))

    def forward(self, x):
        skips = []
        for enc in self.encs:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        feat = torch.cat([x.mean((2, 3)), x.amax((2, 3))], dim=1)
        cls_logits = self.cls_head(feat)
        for up, dec, skip in zip(self.ups, self.decs, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.final(x), cls_logits


class PretrainedUNet(nn.Module):
    def __init__(self, encoder='resnet34', weights=None):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.net = smp.Unet(encoder_name=encoder, encoder_weights=weights,
                            encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16),
                            in_channels=3, classes=4, aux_params=dict(classes=4, dropout=0.3))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class PretrainedSeg(nn.Module):
    def __init__(self, arch='DeepLabV3Plus', encoder='resnet50', weights=None, **kw):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.net = getattr(smp, arch)(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=4,
                                      aux_params=dict(classes=4, dropout=0.3), **kw)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


# weights=None everywhere: we load our own trained weights, no ImageNet download needed
BUILDERS = {
    'scratch':    lambda: CustomUNet(),
    'pretrained': lambda: PretrainedUNet('resnet34', None),
    'deeplab':    lambda: PretrainedSeg('DeepLabV3Plus', 'resnet50', None,
                                        encoder_output_stride=8, decoder_atrous_rates=(4, 8, 12)),
}
