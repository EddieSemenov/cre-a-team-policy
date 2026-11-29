"""The crop classifier and its input, shared by training (torch) and described for inference (numpy + cv2.dnn).

Input [N, 6, 96, 96] float32:
  0-2  RGB / 255 of the 48 x 48 window round the blob's bounding-box centre, scaled x2 (bilinear)
  3    the blob's own pixels (1.0) in the same window, scaled the same way
  4    the window centre's column / 640, a constant plane      (where the part is in the look image tells the
  5    the window centre's row / 360, a constant plane          net how far it is from the camera: its scale)
Output [N, 20]: 14 part logits (crops.PARTS), 6 pose logits (crops.POSES).
"""
import torch, torch.nn as nn, torch.nn.functional as F

CROP, FOV, NET = 64, 48, 96


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CropNet(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        self.b1, self.b2, self.b3, self.b4 = _block(6, w), _block(w, 2 * w), _block(2 * w, 4 * w), _block(4 * w, 6 * w)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(6 * w, 128), nn.ReLU(inplace=True), nn.Linear(128, 20))

    def forward(self, x):
        x = self.pool(self.b1(x)); x = self.pool(self.b2(x)); x = self.pool(self.b3(x))
        return self.fc(self.gap(self.b4(x)))


def batch_input(crops, masks, uv, train):
    """uint8 crops [n, 64, 64, 3], masks [n, 64, 64], centres [n, 2] (on the model's device) -> [n, 6, 96, 96].
    Training shifts the window up to 6 px, and varies brightness, contrast, colour balance and noise."""
    n, dev = len(crops), crops.device
    x = torch.cat([crops.permute(0, 3, 1, 2).float() / 255.0, (masks.float() / 255.0)[:, None]], 1)
    off = (CROP - FOV) // 2
    if train:
        dx = torch.randint(-6, 7, (n,), device=dev); dy = torch.randint(-6, 7, (n,), device=dev)
        ar = torch.arange(FOV, device=dev)
        yi = (off + dy)[:, None, None] + ar[None, :, None]
        xi = (off + dx)[:, None, None] + ar[None, None, :]
        x = x[torch.arange(n, device=dev)[:, None, None], :, yi, xi].permute(0, 3, 1, 2)
        uv = uv + torch.stack([dx, dy], 1).float()
        rgb = x[:, :3]
        gain = 1.0 + 0.25 * (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1)            # brightness
        bal = 1.0 + 0.06 * (torch.rand(n, 3, 1, 1, device=dev) * 2 - 1)             # colour balance
        con = 1.0 + 0.2 * (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1)              # contrast about the window mean
        mean = rgb.mean((1, 2, 3), keepdim=True)
        rgb = ((rgb - mean) * con + mean) * gain * bal + 0.015 * torch.randn_like(rgb)
        x = torch.cat([rgb.clamp(0, 1), x[:, 3:]], 1)
    else:
        x = x[:, :, off:off + FOV, off:off + FOV]
    x = F.interpolate(x, size=(NET, NET), mode="bilinear", align_corners=False)
    pos = torch.stack([uv[:, 0] / 640.0, uv[:, 1] / 360.0], 1)[:, :, None, None].expand(n, 2, NET, NET)
    return torch.cat([x, pos], 1)
