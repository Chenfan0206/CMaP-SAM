import torch
import torch.nn as nn


# def modulate(x, shift, scale):
#     return x * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)

def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class AdaIN(nn.Module):
    def __init__(
        self,
        x_dim,
        y_dim,
    ):
        super().__init__()
        # self.fcs = nn.Sequential(
        #     nn.SiLU(),
        #     nn.Linear(y_dim, 2 * x_dim, bias=True)
        # )

        self.fcs = nn.Sequential(
            nn.Linear(y_dim, y_dim//4 ,bias=True),
            nn.SiLU(),
            nn.Linear(y_dim//4, 2 * x_dim, bias=True)
        )

    def forward(self, x, y):
        shift, scale = self.fcs(y).chunk(2, dim=1)
        return modulate(x, shift, scale)