"""Era terminal rewards. No action or build-order features."""


def validate_draw_penalty(value):
    if not -0.9 <= value <= 0:
        raise ValueError("draw_penalty must be in [-0.9, 0]")
    return value


def terminal(metrics, mode="sparse", progress=0.0, *, draw_penalty=-0.25):
    validate_draw_penalty(draw_penalty)
    if mode not in (
        "sparse",
        "stage1_neutral_end",
        "anneal",
        "stage3_conquest_anneal",
        "conquest_draw_penalty",
    ):
        raise ValueError(mode)
    if metrics is None:
        return 0.0
    if metrics.get("captured_ai_capitals", 0) >= 1:
        return 1.0
    if not metrics["survived"]:
        return -1.0
    if mode == "conquest_draw_penalty":
        return draw_penalty
    if mode == "sparse":
        return 0.0
    scale = (
        1 - min(1.0, max(0.0, progress))
        if mode in ("anneal", "stage3_conquest_anneal")
        else 1.0
    )
    total = sum(
        metrics["cumulative_" + k] for k in ("science", "culture", "production", "gold")
    )
    neutral = total / (total + 10 * metrics["ended_turn"])
    if mode == "stage3_conquest_anneal":
        captures = min(metrics["captured_enemy_cities"], 2)
        return scale * (0.05 + 0.1 * captures + 0.1 * neutral)
    return scale * neutral


def known_capital_hp(obs):
    """Minimum remembered foreign major capital HP in one public observation."""
    if obs is None or "cities" not in obs or "cities_mask" not in obs:
        return None
    # S16 encodes known_cities in rows [own, city-state, capital] and HP / 200.
    return min(
        (
            float(row[7]) * 200.0
            for row in obs["cities"][obs["cities_mask"]]
            if not row[1] and not row[2] and row[3]
        ),
        default=None,
    )


def potential(obs):
    return -(known_capital_hp(obs) or 0.0) / 200.0


def shaping_rewards(obs, next_obs, infos, done, bootstrap, gamma, coef):
    """Use pre-reset observations for bootstraps and zero for absorbing states."""
    import numpy as np

    def hp(batch, i):
        if batch is None or "cities" not in batch or "cities_mask" not in batch:
            return None
        return known_capital_hp({k: batch[k][i] for k in ("cities", "cities_mask")})

    result = np.zeros(len(infos), dtype=np.float32)
    if not coef:
        return result
    for i, info in enumerate(infos):
        current = hp(obs, i)
        if current is None:
            continue
        if done[i] and not bootstrap[i]:
            future = 0.0
        else:
            future = known_capital_hp(info["final_obs"]) if done[i] else hp(next_obs, i)
            if future is None:
                continue
        result[i] = coef * (gamma * (-future / 200.0) + current / 200.0)
    return result
