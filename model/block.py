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


class SpatialNorm(nn.Module):
    def __init__(
        self,
        f_channels,
        zq_channels,
    ):
        super().__init__()
        self.norm_layer = nn.GroupNorm(num_channels=f_channels, num_groups=16, eps=1e-6, affine=True)
        self.fcs = nn.Sequential(
                nn.Linear(zq_channels, zq_channels//4 ,bias=True),
                nn.SiLU(),
                nn.Linear(zq_channels//4, 2 * f_channels, bias=True)
                )


    def forward(self, f, zq):
        shift, scale = self.fcs(zq).chunk(2, dim=1)
        norm_f = self.norm_layer(f)
        new_f = norm_f * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)
        return new_f