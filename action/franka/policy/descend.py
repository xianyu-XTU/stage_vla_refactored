from pathlib import Path

import torch
from torch import Tensor, nn

from action.franka.network.descend_network import DescendNetwork

class DescendPolicy(nn.Module):
    OBSERVATION_DIM = 55
    ACTION_DIM = 5

    def __init__(self, weight_path=None, device=None) -> None:
        super().__init__()

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.network = DescendNetwork().to(self.device)

        if weight_path is None:
            weight_path = Path("action/franka/weight/descend.pt")

        weights = torch.load(
            weight_path,
            map_location=self.device,
            weights_only=True,
        )

        self.network.load_state_dict(weights, strict=True)

    def forward(self, observation: Tensor) -> Tensor:
        observation = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=self.device,
        )

        motion = self.network(observation[:, :3])
        zero_yaw = torch.zeros_like(motion[:, :1])
        closed_grip = -torch.ones_like(motion[:, :1])
        action = torch.cat((motion, zero_yaw, closed_grip), dim=1)

        return torch.clamp(action, min=-1.0, max=1.0)