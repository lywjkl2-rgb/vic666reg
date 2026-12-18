import torch
from torch import nn


class SetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU()
        )

    def forward(self, x, mask):
        encoded = self.net(x.masked_fill(~mask[..., None], 0))
        return (encoded * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(
            1
        )


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.map = nn.Sequential(
            nn.Conv2d(14, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(800, 256),
            nn.SiLU(),
        )
        self.cities = SetEncoder()
        self.units = SetEncoder()
        self.scalar = nn.Sequential(nn.Linear(64, 128), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.Linear(640, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            nn.Linear(768, 512),
            nn.SiLU(),
        )
        self.actor = nn.Linear(512, 96)
        self.critic = nn.Linear(512, 1)

    def forward(self, x):
        mask = x["action_mask"]
        if not mask.any(-1).all():
            raise ValueError("no legal action")
        h = self.trunk(
            torch.cat(
                [
                    self.map(x["local_map"].permute(0, 3, 1, 2)),
                    self.cities(x["cities"], x["cities_mask"]),
                    self.units(x["units"], x["units_mask"]),
                    self.scalar(torch.cat((x["global"], x["tech_civic"]), -1)),
                ],
                -1,
            )
        )
        return self.actor(h).float().masked_fill(~mask, -1e9), self.critic(h).float()
