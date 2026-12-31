"""The v2 notebook's three models, used by the v2 Streamlit app.

The model classes match autoencoder_v2.ipynb exactly, so the notebook's saved autoencoders_v2.pt loads into them.
Images here are float tensors of shape N x 3 x 32 x 32 with values from 0 to 1. The image helpers (loading, Lab colors,
damage, PSNR, SSIM, display) are the same as in version 1 and come from the main folder's autoencoder_models.py.
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Version 1's helpers, loaded under their own name so they do not clash with this file's name.
_spec = importlib.util.spec_from_file_location("autoencoder_models_v1",
                                               Path(__file__).resolve().parent.parent / "autoencoder_models.py")
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)
SIZE, color_strength, damage, grayscale, is_grayscale = v1.SIZE, v1.color_strength, v1.damage, v1.grayscale, v1.is_grayscale
load_image, psnr, ssim, to_lab, to_pil, to_rgb = v1.load_image, v1.psnr, v1.ssim, v1.to_lab, v1.to_pil, v1.to_rgb
open_rgb = v1.open_rgb


class ResBlock(nn.Module):
    # Two 3x3 convolutions whose result is added to the input (a residual block). The shortcut lets each block learn a
    # correction, which keeps deep networks easy to train. With stride 2 the block also halves the image size.
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(cout),
                                  nn.ReLU(inplace=True),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class FeatureAutoencoder(nn.Module):
    # Feature extraction: a supervised autoencoder. A residual encoder turns each image into `latent` numbers, a
    # decoder redraws the image from them, and a small classifier predicts the class from the same numbers.
    def __init__(self, latent=128, width=64):
        super().__init__()
        w = width
        self.encoder = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
            ResBlock(w, w), ResBlock(w, w),                          # 32 x 32
            ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w),           # 16 x 16
            ResBlock(2 * w, 4 * w, 2), ResBlock(4 * w, 4 * w),       # 8 x 8
            ResBlock(4 * w, 8 * w, 2), ResBlock(8 * w, 8 * w),       # 4 x 4
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8 * w, latent))

        def up(cin, cout):     # doubles the image size
            return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True))

        self.decoder = nn.Sequential(nn.Linear(latent, 256 * 4 * 4), nn.Unflatten(1, (256, 4, 4)),
                                     up(256, 128), up(128, 64),                     # 4 -> 8 -> 16
                                     nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1), nn.Sigmoid())   # -> 32
        self.classifier = nn.Linear(latent, 10)   # predicts the class from the 128 numbers

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ResUNet(nn.Module):
    # Colorization and enhancement: a U-Net built from residual blocks. The encoder halves the size three times
    # (32 -> 16 -> 8 -> 4), the decoder grows it back, and skip connections join each size with its match.
    # With `classes`, a small head also predicts the image's class from the middle, which helps the colorizer pick
    # colors that suit the object.
    def __init__(self, cin, cout, ch=64, classes=0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.d1 = nn.Sequential(ResBlock(ch, ch), ResBlock(ch, ch))                              # 32
        self.d2 = nn.Sequential(ResBlock(ch, 2 * ch, 2), ResBlock(2 * ch, 2 * ch))               # 16
        self.d3 = nn.Sequential(ResBlock(2 * ch, 4 * ch, 2), ResBlock(4 * ch, 4 * ch))           # 8
        self.mid = nn.Sequential(ResBlock(4 * ch, 8 * ch, 2), ResBlock(8 * ch, 8 * ch))          # 4
        self.up3, self.u3 = nn.ConvTranspose2d(8 * ch, 4 * ch, 2, stride=2), ResBlock(8 * ch, 4 * ch)
        self.up2, self.u2 = nn.ConvTranspose2d(4 * ch, 2 * ch, 2, stride=2), ResBlock(4 * ch, 2 * ch)
        self.up1, self.u1 = nn.ConvTranspose2d(2 * ch, ch, 2, stride=2), ResBlock(2 * ch, ch)
        self.out = nn.Conv2d(ch, cout, 1)
        self.classify = nn.Linear(8 * ch, classes) if classes else None

    def forward(self, x, with_classes=False):
        h1 = self.d1(self.stem(x))
        h2 = self.d2(h1)
        h3 = self.d3(h2)
        m = self.mid(h3)
        h = self.u3(torch.cat([self.up3(m), h3], dim=1))   # the shortcuts: join each size with its match
        h = self.u2(torch.cat([self.up2(h), h2], dim=1))
        h = self.u1(torch.cat([self.up1(h), h1], dim=1))
        out = self.out(h)
        if with_classes:
            return out, self.classify(m.mean((2, 3)))
        return out


class MaskUNet(nn.Module):
    # Background removal: a U-Net of residual blocks that gives one score per pixel (above 0: the animal). It matches
    # background_removal_v2.ipynb exactly, so the notebook's saved background_remover_v2.pt loads into it.
    def __init__(self, width=32, levels=4):
        super().__init__()
        ch = [width * 2 ** i for i in range(levels + 1)]
        self.stem = nn.Sequential(nn.Conv2d(3, ch[0], 3, padding=1, bias=False), nn.BatchNorm2d(ch[0]), nn.ReLU(inplace=True))
        self.down = nn.ModuleList([nn.Sequential(ResBlock(ch[0], ch[0]), ResBlock(ch[0], ch[0]))] +
                                  [nn.Sequential(ResBlock(ch[i - 1], ch[i], 2), ResBlock(ch[i], ch[i]))
                                   for i in range(1, levels + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(levels, 0, -1)])
        self.merge = nn.ModuleList([ResBlock(2 * ch[i - 1], ch[i - 1]) for i in range(levels, 0, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        h = self.stem(x)
        sizes = []
        for stage in self.down:
            h = stage(h)
            sizes.append(h)
        h = sizes.pop()
        for up, merge in zip(self.up, self.merge):
            h = merge(torch.cat([up(h), sizes.pop()], dim=1))   # the shortcut: join each size with its match
        return self.out(h)


class BackgroundRemover:
    """Loads the trained background removal model from the notebook's background_remover_v2.pt and runs it."""

    def __init__(self, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        self.device = device
        self.size = int(checkpoint["image_size"])
        self.results = dict(checkpoint["results"])
        self.model = MaskUNet(checkpoint["width"], checkpoint["levels"])
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in checkpoint["model"].items()})
        self.model.to(device).eval()

    @torch.no_grad()
    def alpha(self, image):
        # image: 1 x 3 x H x W, values 0 to 1, at any size. The model sees it at its training size, and the chance
        # that each pixel belongs to the animal is then resized back to H x W: 1 x 1 x H x W, values 0 to 1.
        h, w = image.shape[-2:]
        small = F.interpolate(image.to(self.device), size=self.size, mode="bilinear", antialias=True, align_corners=False)
        chance = torch.sigmoid(self.model(small))
        return F.interpolate(chance, size=(h, w), mode="bilinear", align_corners=False).cpu()


def colors_from_bins(logits, bins, temperature=0.38):
    # Turns the colorizer's scores for each color bin into one (a, b) color per pixel. Sharpening the probabilities
    # (temperature below 1) before averaging keeps colors vivid, while the average still avoids speckles.
    p = F.softmax(logits.float() / temperature, dim=1)
    return torch.einsum("nqhw,qc->nchw", p, bins.to(p.device, p.dtype))


class Autoencoders:
    """Loads the three trained v2 models from the notebook's autoencoders_v2.pt and runs them."""

    def __init__(self, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        self.device = device
        self.class_names = list(checkpoint["class_names"])
        self.noise_level = float(checkpoint["noise_level"])
        self.temperature = float(checkpoint["color_temperature"])
        self.bins = checkpoint["color_bins"].float()
        self.autoencoder = FeatureAutoencoder(checkpoint["latent_size"], checkpoint["feature_width"])
        self.colorizer = ResUNet(1, len(self.bins), checkpoint["unet_width"], classes=len(self.class_names))
        self.enhancer = ResUNet(3, 3, checkpoint["unet_width"])
        for name in ("autoencoder", "colorizer", "enhancer"):
            model = getattr(self, name)
            model.load_state_dict(checkpoint[name])
            model.to(device).eval()

    @torch.no_grad()
    def raw_features(self, x):
        # The encoder's 128 numbers for each image, as the classifier receives them.
        return self.autoencoder.encode(x.to(self.device)).cpu()

    @torch.no_grad()
    def features(self, x):
        # The 128 numbers for each image, scaled to length 1 so that similarity is the angle between them.
        return F.normalize(self.autoencoder.encode(x.to(self.device)), dim=1).cpu()

    @torch.no_grad()
    def class_probabilities(self, x):
        # Averages the classifier over 10 views of each image: the image and its mirror image, and four shifts of
        # 2 pixels of each, as in version 1.
        x = x.to(self.device)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [x, x.flip(3)]
        for dy, dx in ((0, 0), (0, 4), (4, 0), (4, 4)):
            shifted = padded[:, :, dy:dy + SIZE, dx:dx + SIZE]
            views += [shifted, shifted.flip(3)]
        probabilities = [F.softmax(self.autoencoder.classifier(self.autoencoder.encode(v)), dim=1) for v in views]
        return torch.stack(probabilities).mean(0).cpu()

    @torch.no_grad()
    def colorize(self, x):
        # Keeps the brightness (L) of x and predicts the color (a, b) from the color-bin scores.
        L = to_lab(x)[:, :1]
        ab = colors_from_bins(self.colorizer(L.to(self.device)), self.bins, self.temperature).cpu()
        return to_rgb(L, ab)

    @torch.no_grad()
    def enhance(self, x):
        x = x.to(self.device)
        return (x + self.enhancer(x)).clamp(0, 1).cpu()
