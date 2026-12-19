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


def map_encoder():
    return nn.Sequential(
        nn.Conv2d(14, 24, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(800, 256),
        nn.SiLU(),
    )


class Policy(nn.Module):
    arch = "v1"

    def __init__(self):
        super().__init__()
        self.map = map_encoder()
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


class EntityAttention(nn.Module):
    """One query per decision, with a separate masked set for keys and values."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(16, 128), nn.LayerNorm(128), nn.SiLU())
        self.attention = nn.MultiheadAttention(128, 4, batch_first=True)

    def embed(self, x, mask):
        invalid = ~mask.unsqueeze(-1)
        return self.embedding(x.masked_fill(invalid, 0)).masked_fill(invalid, 0)

    def forward(self, query, entities, mask):
        empty = ~mask.any(1, keepdim=True)
        # Expose one zero slot only for empty sets to avoid an all-masked softmax.
        padding = ~mask
        padding[:, :1] &= ~empty
        attended, _ = self.attention(
            query[:, None],
            entities,
            entities,
            key_padding_mask=padding,
            need_weights=False,
        )
        maximum = entities.masked_fill(
            ~mask.unsqueeze(-1), torch.finfo(entities.dtype).min
        ).amax(1)
        mean = entities.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return torch.cat((attended[:, 0], maximum, mean), -1).masked_fill(empty, 0)


class EntityAttentionPolicy(nn.Module):
    arch = "v2"

    def __init__(self):
        super().__init__()
        self.map = map_encoder()
        self.center = nn.Sequential(nn.Linear(126, 64), nn.SiLU())
        self.cities = EntityAttention()
        self.units = EntityAttention()
        self.scalar = nn.Sequential(nn.Linear(64, 128), nn.SiLU())
        self.query = nn.Sequential(nn.Linear(384, 128), nn.LayerNorm(128), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.Linear(256 + 64 + 128 + 128 + 2 * 384, 768),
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
        local = x["local_map"]
        scalar = self.scalar(torch.cat((x["global"], x["tech_civic"]), -1))
        cities = self.cities.embed(x["cities"], x["cities_mask"])
        units = self.units.embed(x["units"], x["units_mask"])
        query = self.query(torch.cat((units[:, 0], cities[:, 0], scalar), -1))
        features = (
            self.map(local.permute(0, 3, 1, 2)),
            self.center(local[:, 7:10, 7:10, :].flatten(1)),
            scalar,
            query,
            self.cities(query, cities, x["cities_mask"]),
            self.units(query, units, x["units_mask"]),
        )
        h = self.trunk(torch.cat(features, -1))
        return self.actor(h).float().masked_fill(~mask, -1e9), self.critic(h).float()


def build_policy(arch: str = "v1") -> nn.Module:
    if arch == "v1":
        return Policy()
    if arch == "v2":
        return EntityAttentionPolicy()
    raise ValueError(f"Unknown policy architecture: {arch!r}")
