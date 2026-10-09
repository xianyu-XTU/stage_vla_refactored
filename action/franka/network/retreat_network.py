from torch import nn

class RetreatNetwork(nn.Sequential):
    INPUT_DIM = 1
    OUTPUT_DIM = 1

    # 1 -> 64 -> 32 -> 1
    def __init__(self) -> None:
        super().__init__(
            nn.Linear(self.INPUT_DIM, 64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Linear(32, self.OUTPUT_DIM),
            nn.Tanh(),
        )