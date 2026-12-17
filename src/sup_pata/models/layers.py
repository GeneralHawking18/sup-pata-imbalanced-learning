"""Small building blocks: activation variants (notebook cell 26) and the MLP head (cell 29)."""
from torch import nn


class ActivationFunction(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = self.__class__.__name__
        self.configs = {"name": self.name}

class ReLU(ActivationFunction):
    def forward(self, x):
        return x * (x > 0).float() # * (x > 0) if true, return 1, therefore x * 1 = x if x > 0


class ReLU_04(ActivationFunction):
    def forward(self, x):
        x = x * (x > 0).float()
        # * (x > 0) if true, return 1, therefore x * 1 = x, x <= 0 true then x > 0 = 1 then it is 0
        # If x >=4 then (x >= 4) = 1 and (x < 4) = 0; then it choose one of x or 4
        return ((x >= 4) * 4 + (x < 4) * x).float()

class UpBound_ReLU(ActivationFunction):
    def __init__(self, beta = 4):
        super().__init__()
        self.configs["beta"] = beta

    def forward(self, x):
        x = x * (x > 0).float() # * (x > 0) if true, return 1, therefore x * 1 =
        return ((x >= self.configs['beta']) * self.configs['beta'] + (x < self.configs['beta']) * x).float()



class MLP(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=1024, output_dim=5, last_gelu = False):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        self.projector = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        if last_gelu:
            self.projector.add_module("gelu", nn.GELU())

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.projector(x)
        return x
