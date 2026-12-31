import torch
from torch import nn

from .obs_layout import validate_cities_columns, validate_units_columns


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


def _distance(offset):
    r, c = offset.unbind(-1)
    return torch.maximum(torch.maximum(r.abs(), c.abs()), (r + c).abs())


class SpatialEntityPolicy(nn.Module):
    """Pointwise spatial encoder with invariant trunk and shared readouts."""

    arch = "v3"
    pooled_width = 64

    def __init__(self, obs_cities_columns=16, obs_units_columns=16):
        super().__init__()
        validate_cities_columns(obs_cities_columns)
        validate_units_columns(obs_units_columns)
        from sim.hexgrid import DIRS, RANGED_OFFSETS

        self.register_buffer(
            "directions", torch.tensor(DIRS, dtype=torch.float32), persistent=False
        )
        offsets = torch.tensor(RANGED_OFFSETS) + 8
        self.register_buffer(
            "targets", offsets[:, 0] * 17 + offsets[:, 1], persistent=False
        )
        axis = torch.arange(-8, 9)
        disk = _distance(torch.cartesian_prod(axis, axis)) <= 8
        self.register_buffer("disk", disk.nonzero().flatten(), persistent=False)
        self.cities = nn.Sequential(nn.Linear(obs_cities_columns, 24), nn.SiLU())
        self.units = nn.Sequential(nn.Linear(obs_units_columns, 24), nn.SiLU())
        self.map = nn.Sequential(nn.Conv2d(14 + 48, 32, 1), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(24 + 3, 32), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.Linear(64 + 32 * 3 + 24 * 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
        )
        # Joint local feature = terrain, both entity planes, and pointwise convolution.
        local_width = 14 + 2 * 24 + 32
        self.actor = nn.Linear(128, 96 - 6 - 18)
        self.critic = nn.Linear(128, 1)
        self.move = nn.Sequential(
            nn.Linear(128 + local_width + self.pooled_width, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.ranged = nn.Sequential(
            nn.Linear(128 + local_width, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    @staticmethod
    def _entities(features, valid, start, encoder):
        clean = features.masked_fill(~valid[..., None], 0)
        offset = (clean[..., start : start + 2] * 16).round()
        dist = _distance(offset)
        # Replace oriented components with invariant radial features.
        radial = torch.stack((dist / 16, 1 / (1 + dist)), -1)
        emb = encoder(
            torch.cat((clean[..., :start], radial, clean[..., start + 2 :]), -1)
        )
        emb = emb.masked_fill(~valid[..., None], 0)
        inside = valid & (offset.abs() <= 8).all(-1)
        r, c = (offset.long() + 8).unbind(-1)
        index = (17 * r + c).masked_fill(~inside, 0)
        grid = emb.new_zeros((len(emb), 289, 24)).scatter_add(
            1, index[..., None].expand_as(emb), emb.masked_fill(~inside[..., None], 0)
        )
        return grid, emb, offset, dist

    def forward(self, x):
        logits, h = self._actor(x)
        return logits, self.critic(h).float()

    def relay_logits(self, x):
        """Inference only. Relay needs no critic or universally masked ranged scores."""
        return self._actor(x, skip_masked_ranged=True)[0]

    def _actor(self, x, *, skip_masked_ranged=False):
        mask = x["action_mask"]
        if not mask.any(-1).all():
            raise ValueError("no legal action")
        city, unit = [
            self._entities(x[key], x[key + "_mask"], start, encoder)
            for key, start, encoder in (
                ("cities", 4, self.cities),
                ("units", 9, self.units),
            )
        ]
        raw = torch.cat((x["local_map"].flatten(1, 2), city[0], unit[0]), -1)
        spatial = (
            self.map(raw.transpose(1, 2).unflatten(2, (17, 17)))
            .flatten(2)
            .transpose(1, 2)
        )
        # Only the inscribed disk survives all rotations of a square patch.
        disk = spatial.index_select(1, self.disk)
        h = self.trunk(
            torch.cat(
                (
                    x["global"],
                    x["tech_civic"],
                    spatial[:, 8 * 17 + 8],
                    disk.mean(1),
                    disk.amax(1),
                    self._summary(city[1], x["cities_mask"]),
                    self._summary(unit[1], x["units_mask"]),
                    city[1].sum(1),
                    unit[1].sum(1),
                ),
                -1,
            )
        )
        local = torch.cat(
            (
                raw.index_select(1, self.targets),
                spatial.index_select(1, self.targets),
                h[:, None].expand(-1, 18, -1),
            ),
            -1,
        )

        # All public entities contribute, including those beyond the patch.
        emb, offset, dist = (torch.cat((a, b), 1) for a, b in zip(city[1:], unit[1:]))
        valid = torch.cat((x["cities_mask"], x["units_mask"]), 1)[:, None, :, None]
        entities = (emb, offset, dist, valid, city[1].size(1))
        pooled = self._target_context(self.directions, *entities)
        move = self.move(torch.cat((local[:, :6], *pooled), -1)).squeeze(-1)
        if skip_masked_ranged and not mask[:, 7:25].any():
            # All 18 entries will be overwritten by the unchanged final mask.
            ranged = move.new_zeros((len(move), 18))
        else:
            ranged = self._ranged_logits(local, pooled, *entities).squeeze(-1)
        other = self.actor(h)
        logits = torch.cat((other[:, :1], move, ranged, other[:, 1:]), 1)
        return logits.float().masked_fill(~mask, -1e9), h

    def _ranged_logits(self, local, move_pooled, *entities):
        return self.ranged(local)

    def _target_context(self, targets, emb, offset, dist, valid, city_count):
        after = _distance(offset[:, None] - targets[:, None])
        geometry = torch.stack(
            (
                after - dist[:, None],
                (after == 0).float(),
                (1 / (1 + dist[:, None])).expand_as(after),
            ),
            -1,
        )
        context = self.context(
            torch.cat((emb[:, None].expand(-1, len(targets), -1, -1), geometry), -1)
        )
        return self._pool_context(context, valid, city_count)

    @staticmethod
    def _summary(emb, valid):
        return emb[:, 0]

    def _pool_context(self, context, valid, city_count):
        return self._mean_peak(context, valid)

    @staticmethod
    def _mean_peak(context, valid):
        mean = context.masked_fill(~valid, 0).sum(2) / valid.sum(2).clamp_min(1)
        peak = (
            context.masked_fill(~valid, torch.finfo(context.dtype).min)
            .amax(2)
            .masked_fill(~valid.any(2), 0)
        )
        return mean, peak


class SplitSpatialEntityPolicy(SpatialEntityPolicy):
    """Share geometry across entities but normalize each public set independently."""

    arch = "v4"
    pooled_width = 128

    @staticmethod
    def _summary(emb, valid):
        # No privileged slot in the invariant trunk either. Padding is already zero.
        return emb.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    def _pool_context(self, context, valid, city_count):
        return (
            *self._mean_peak(context[:, :, :city_count], valid[:, :, :city_count]),
            *self._mean_peak(context[:, :, city_count:], valid[:, :, city_count:]),
        )


class HybridSpatialEntityPolicy(SplitSpatialEntityPolicy):
    """Keep v3's active slots alongside v4's split directional context."""

    arch = "v5"
    _summary = staticmethod(SpatialEntityPolicy._summary)


class InvariantCritic(nn.Module):
    """Value depends only on public scalars and unordered, origin-free sets."""

    def __init__(self, obs_cities_columns=16, obs_units_columns=16):
        super().__init__()
        validate_cities_columns(obs_cities_columns)
        validate_units_columns(obs_units_columns)
        self.cities = nn.Sequential(
            nn.Linear(obs_cities_columns - 3, 32), nn.SiLU(), nn.Linear(32, 32)
        )
        self.units = nn.Sequential(
            nn.Linear(obs_units_columns - 3, 32), nn.SiLU(), nn.Linear(32, 32)
        )
        self.head = nn.Sequential(
            nn.Linear(64 + 6 * 32, 128), nn.SiLU(), nn.Linear(128, 1)
        )

    @staticmethod
    def _pool(rows, mask, offset, encoder):
        # Drop active flag and both relative coordinates before encoding.
        features = torch.cat((rows[..., 1:offset], rows[..., offset + 2 :]), -1)
        valid = mask.unsqueeze(-1)
        emb = encoder(features.masked_fill(~valid, 0)).float()
        total = emb.masked_fill(~valid, 0).sum(1)
        count = valid.sum(1)
        peak = emb.masked_fill(~valid, -torch.inf).amax(1).masked_fill(count == 0, 0)
        return total / count.clamp_min(1), total, peak

    def forward(self, x):
        state = (
            x["global"],
            x["tech_civic"],
            *self._pool(x["cities"], x["cities_mask"], 4, self.cities),
            *self._pool(x["units"], x["units_mask"], 9, self.units),
        )
        return self.head(torch.cat(state, -1)).float()


class InvariantCriticHybridPolicy(HybridSpatialEntityPolicy):
    arch = "v6"

    def __init__(self, obs_cities_columns=16, obs_units_columns=16):
        super().__init__(obs_cities_columns, obs_units_columns)
        self.critic = InvariantCritic(obs_cities_columns, obs_units_columns)

    def forward(self, x):
        logits, _ = self._actor(x)
        return logits, self.critic(x)


class SymmetricRangedHybridPolicy(InvariantCriticHybridPolicy):
    """Share MOVE's public entity geometry with all 18 ranged targets."""

    arch = "v7"

    def __init__(self, obs_cities_columns=16, obs_units_columns=16):
        super().__init__(obs_cities_columns, obs_units_columns)
        from sim.hexgrid import RANGED_OFFSETS

        self.register_buffer(
            "ranged_offsets",
            torch.tensor(RANGED_OFFSETS, dtype=torch.float32),
            persistent=False,
        )
        self.ranged = nn.Sequential(
            nn.Linear(self.move[0].in_features, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def _ranged_logits(self, local, move_pooled, *entities):
        # Ring one is exactly DIRS. Keep ring-two temporaries MOVE-sized under AMP.
        chunks = [torch.cat(move_pooled, -1)]
        for targets in self.ranged_offsets[6:].split(6):
            chunks.append(torch.cat(self._target_context(targets, *entities), -1))
        return self.ranged(torch.cat((local, torch.cat(chunks, 1)), -1))


class SplitRangedContextHybridPolicy(SymmetricRangedHybridPolicy):
    """Encode all ranged targets independently of MOVE's context projection."""

    arch = "v8"

    def __init__(self, obs_cities_columns=16, obs_units_columns=16):
        super().__init__(obs_cities_columns, obs_units_columns)
        self.ranged_context = nn.Sequential(nn.Linear(24 + 3, 32), nn.SiLU())

    def _ranged_logits(self, local, move_pooled, *entities):
        emb, offset, dist, valid, city_count = entities
        chunks = []
        # Match public MOVE geometry, recomputing even ring one in six-target chunks.
        for targets in self.ranged_offsets.split(6):
            after = _distance(offset[:, None] - targets[:, None])
            geometry = torch.stack(
                (
                    after - dist[:, None],
                    (after == 0).float(),
                    (1 / (1 + dist[:, None])).expand_as(after),
                ),
                -1,
            )
            context = self.ranged_context(
                torch.cat((emb[:, None].expand(-1, len(targets), -1, -1), geometry), -1)
            )
            chunks.append(torch.cat(self._pool_context(context, valid, city_count), -1))
        return self.ranged(torch.cat((local, torch.cat(chunks, 1)), -1))


def build_policy(
    arch: str = "v1", obs_cities_columns=16, obs_units_columns=16
) -> nn.Module:
    validate_cities_columns(obs_cities_columns)
    validate_units_columns(obs_units_columns)
    if obs_units_columns == 18 and arch in ("v1", "v2"):
        raise ValueError("obs_units_columns=18 requires v3 or later")
    if obs_cities_columns == 20 and arch in ("v1", "v2"):
        raise ValueError("obs_cities_columns=20 requires v3 or later")
    if arch == "v1":
        return Policy()
    if arch == "v2":
        return EntityAttentionPolicy()
    if arch == "v3":
        return SpatialEntityPolicy(obs_cities_columns, obs_units_columns)
    if arch == "v4":
        return SplitSpatialEntityPolicy(obs_cities_columns, obs_units_columns)
    if arch == "v5":
        return HybridSpatialEntityPolicy(obs_cities_columns, obs_units_columns)
    if arch == "v6":
        return InvariantCriticHybridPolicy(obs_cities_columns, obs_units_columns)
    if arch == "v7":
        return SymmetricRangedHybridPolicy(obs_cities_columns, obs_units_columns)
    if arch == "v8":
        return SplitRangedContextHybridPolicy(obs_cities_columns, obs_units_columns)
    raise ValueError(f"Unknown policy architecture: {arch!r}")
