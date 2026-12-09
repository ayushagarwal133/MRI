"""CNN backbones. Contract: forward(x) -> feature map (B, C, h, w);
expose .target_layer for Grad-CAM."""
import torch, torch.nn as nn, torchvision


def _cb(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SimpleCNNBody(nn.Module):
    def __init__(self, in_ch=3, width=32):
        super().__init__()
        w = [width, width * 2, width * 4, width * 8]
        self.blocks = nn.Sequential(
            _cb(in_ch, w[0]), _cb(w[0], w[0]), nn.MaxPool2d(2),
            _cb(w[0], w[1]), _cb(w[1], w[1]), nn.MaxPool2d(2),
            _cb(w[1], w[2]), _cb(w[2], w[2]), nn.MaxPool2d(2),
            _cb(w[2], w[3]), _cb(w[3], w[3]), nn.MaxPool2d(2))
        self.out_channels = w[-1]

    def forward(self, x):            # (B, C, H/16, W/16)
        return self.blocks(x)

    @property
    def target_layer(self):
        return self.blocks[-2]       # last conv block -> Grad-CAM hook


class ResNetBody(nn.Module):
    def __init__(self, arch="resnet18", pretrained=True, freeze=False):
        super().__init__()
        try:
            net = torchvision.models.get_model(
                arch, weights="IMAGENET1K_V2" if pretrained else None)
        except Exception:
            net = getattr(torchvision.models, arch)(pretrained=pretrained)
        self.body = nn.Sequential(*list(net.children())[:-2])   # drop avgpool + fc
        self.out_channels = 512 if arch == "resnet18" else 2048
        if freeze:
            for p in self.body.parameters():
                p.requires_grad = False

    def forward(self, x):            # (B, 512, H/32, W/32)
        return self.body(x)

    @property
    def target_layer(self):
        return self.body[-1]         # layer4


def build_cnn_backbone(cfg: dict):
    arch = cfg.get("backbone", "simple")
    if arch == "simple":
        return SimpleCNNBody(in_ch=cfg.get("in_ch", 3), width=cfg.get("width", 32))
    return ResNetBody(arch=arch, pretrained=cfg.get("pretrained", False),
                      freeze=cfg.get("freeze", False))


class CNNClassifier(nn.Module):
    """Baseline 1/2: CNN with GAP head. forward -> (logits, feature_map)."""
    def __init__(self, body, num_classes, dropout=0.2):
        super().__init__()
        self.body = body
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(body.out_channels, num_classes))

    def forward(self, x):
        fmap = self.body(x)
        logits = self.head(fmap.mean(dim=(2, 3)))
        return logits, fmap

    @property
    def target_layer(self):
        return self.body.target_layer