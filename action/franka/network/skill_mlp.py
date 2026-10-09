from torch import nn

class SkillMLP(nn.Sequential):
    INPUT_DIM = 55
    OUTPUT_DIM = 5

    # 55 -> 256 -> 128 -> 64 -> 5
    def __init__(self) -> None:
        super().__init__(
            nn.Linear(self.INPUT_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, self.OUTPUT_DIM),
        )