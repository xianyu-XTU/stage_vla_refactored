import torch
from torch import Tensor, nn


class CompactRGBDNetwork(nn.Module):
    OUTPUT_DIM = 8

    def __init__(self, hidden_dim=128) -> None:
        super().__init__()
        if int(hidden_dim) < 16:
            raise ValueError("hidden_dim must be at least 16")

        self.backbone = nn.Sequential(
            nn.Conv2d(4, 24, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 8 * 8, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.OUTPUT_DIM),
        )

    def forward(self, rgbd: Tensor) -> Tensor:
        if rgbd.ndim != 4 or rgbd.shape[1] != 4:
            raise ValueError("CompactRGBDNetwork expects [batch, 4, height, width]")
        return self.head(self.backbone(rgbd))


def pack_rgbd(rgb, depth_m, device=None) -> Tensor:
    rgb = torch.as_tensor(rgb, dtype=torch.float32, device=device)
    depth = torch.as_tensor(depth_m, dtype=torch.float32, device=device)

    if rgb.ndim != 4 or rgb.shape[-1] < 3:
        raise ValueError(
            f"rgb must have shape [batch, height, width, 3+], got {tuple(rgb.shape)}"
        )
    if depth.ndim == 3:
        depth = depth.unsqueeze(-1)
    if depth.shape[:3] != rgb.shape[:3] or depth.shape[-1] != 1:
        raise ValueError(
            f"depth shape {tuple(depth.shape)} is incompatible with RGB "
            f"{tuple(rgb.shape)}"
        )

    rgb = rgb[..., :3] / 255.0
    rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    depth = torch.nan_to_num(depth, nan=4.0, posinf=4.0, neginf=0.0)
    depth = depth.clamp(0.0, 4.0) / 4.0
    rgbd = torch.cat((rgb, depth), dim=-1)
    return rgbd.permute(0, 3, 1, 2).contiguous()


def decode_output(output: Tensor) -> tuple[Tensor, Tensor]:
    if output.ndim != 2 or output.shape[1] != CompactRGBDNetwork.OUTPUT_DIM:
        raise ValueError(
            f"Detector output must have shape [batch, {CompactRGBDNetwork.OUTPUT_DIM}], "
            f"got {tuple(output.shape)}"
        )
    positions = output[:, :6].reshape(-1, 2, 3)
    confidence = output[:, 6:8].sigmoid()
    return positions, confidence
