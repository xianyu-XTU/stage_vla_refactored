from torch import nn

class DescendNetwork(nn.Sequential):
    INPUT_DIM = 3
    OUTPUT_DIM = 3

    # 3 -> 64 -> 64 -> 3
    def __init__(self) -> None:
        super().__init__(
            nn.Linear(self.INPUT_DIM, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, self.OUTPUT_DIM),
            nn.Tanh(),
        )