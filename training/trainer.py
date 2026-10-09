from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from action import get_action_binding
from training.dataset import ActionDataset


ACTION_ROOT = Path(__file__).resolve().parents[1] / "action"


def _load_reference(reference):
    module_name, separator, object_name = reference.partition(":")
    if not separator:
        raise ValueError(f"Invalid Python reference: {reference!r}")
    return getattr(import_module(module_name), object_name)


def _network_batch(action_name, observations, actions):
    if action_name == "DESCEND":
        return observations[:, :3], actions[:, :3]
    if action_name == "RELEASE_STABILIZE":
        return observations, actions[:, 4:5]
    if action_name == "RETREAT":
        return observations[:, 5:6], actions[:, 2:3]
    return observations, actions


@dataclass(frozen=True)
class TrainingResult:
    action_name: str
    output_path: Path
    samples: int
    epochs: int
    final_loss: float


class BehaviorCloningTrainer:
    def __init__(self, action_name, device=None) -> None:
        self.action_name = str(action_name).strip().upper()
        self.binding = get_action_binding(self.action_name)
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

    def train(
        self,
        dataset: ActionDataset,
        output_path,
        *,
        start_weight=None,
        epochs=20,
        batch_size=256,
        learning_rate=1.0e-4,
        overwrite=False,
    ) -> TrainingResult:
        dataset.validate(self.binding["observation_dim"])
        output_path = Path(output_path).resolve()
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_path}. "
                "Use overwrite=True only when replacement is intentional."
            )
        if int(epochs) < 1 or int(batch_size) < 1:
            raise ValueError("epochs and batch_size must be positive")
        if float(learning_rate) <= 0.0:
            raise ValueError("learning_rate must be positive")

        network_class = _load_reference(self.binding["network"])
        network = network_class().to(self.device)
        if start_weight is None:
            start_weight = ACTION_ROOT / self.binding["weight"]
        state_dict = torch.load(
            Path(start_weight),
            map_location=self.device,
            weights_only=True,
        )
        network.load_state_dict(state_dict, strict=True)
        network.train()

        loader = DataLoader(
            TensorDataset(dataset.observations, dataset.actions),
            batch_size=min(int(batch_size), len(dataset.observations)),
            shuffle=True,
        )
        optimizer = torch.optim.Adam(
            network.parameters(),
            lr=float(learning_rate),
        )
        loss_function = torch.nn.MSELoss()
        final_loss = 0.0

        for _epoch in range(int(epochs)):
            total_loss = 0.0
            sample_count = 0

            for observations, target_actions in loader:
                observations = observations.to(self.device)
                target_actions = target_actions.to(self.device)
                network_input, target = _network_batch(
                    self.action_name,
                    observations,
                    target_actions,
                )

                prediction = network(network_input)
                loss = loss_function(prediction, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                count = len(observations)
                total_loss += float(loss.detach().cpu()) * count
                sample_count += count

            final_loss = total_loss / sample_count

        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), output_path)
        return TrainingResult(
            action_name=self.action_name,
            output_path=output_path,
            samples=len(dataset.observations),
            epochs=int(epochs),
            final_loss=final_loss,
        )

