from pathlib import Path

import torch
from torch import Tensor, nn

from action.franka.network.gripper_network import GripperNetwork

class ReleaseStabilizePolicy(nn.Module):
    OBSERVATION_DIM = 55
    ACTION_DIM = 5

    def __init__(self, weight_path=None, device=None) -> None:
        super().__init__()

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.network = GripperNetwork().to(self.device)

        if weight_path is None:
            weight_path = Path("action/franka/weight/release_stabilize.pt")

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

        grip = self.network(observation)
        zero_motion = torch.zeros(
            (observation.shape[0], 4),
            dtype=observation.dtype,
            device=self.device,
        )
        action = torch.cat((zero_motion, grip), dim=1)

        return torch.clamp(action, min=-1.0, max=1.0)