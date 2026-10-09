from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


@dataclass(frozen=True)
class ActionDataset:
    observations: Tensor
    actions: Tensor

    @classmethod
    def load(cls, path, observation_dim) -> "ActionDataset":
        payload = torch.load(
            Path(path),
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(payload, dict):
            raise TypeError("Dataset must be a mapping")
        if not {"observations", "actions"}.issubset(payload):
            raise ValueError(
                "Dataset needs 'observations' and 'actions' tensors"
            )

        observations = torch.as_tensor(
            payload["observations"],
            dtype=torch.float32,
        )
        actions = torch.as_tensor(
            payload["actions"],
            dtype=torch.float32,
        )
        dataset = cls(observations, actions)
        dataset.validate(observation_dim)
        return dataset

    def validate(self, observation_dim) -> None:
        if self.observations.ndim != 2:
            raise ValueError("observations must have shape [samples, features]")
        if self.actions.ndim != 2 or self.actions.shape[1] != 5:
            raise ValueError("actions must have shape [samples, 5]")
        if self.observations.shape[0] != self.actions.shape[0]:
            raise ValueError("observations and actions need equal sample counts")
        if self.observations.shape[0] == 0:
            raise ValueError("dataset cannot be empty")
        if self.observations.shape[1] != int(observation_dim):
            raise ValueError(
                f"dataset needs {observation_dim} observation features"
            )
        if not torch.isfinite(self.observations).all():
            raise ValueError("observations contain NaN or Inf")
        if not torch.isfinite(self.actions).all():
            raise ValueError("actions contain NaN or Inf")
        if bool((self.actions.abs() > 1.0).any()):
            raise ValueError("normalized actions must stay between -1 and 1")

