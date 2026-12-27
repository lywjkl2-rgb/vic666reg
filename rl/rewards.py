"""Era terminal rewards. No action or build-order features."""


def episode_metrics(info):
    """Carry an explicit step result into metrics without mutating the environment."""
    metrics = info.get("episode_metrics")
    if metrics is not None and info.get("won") is not None:
        return {**metrics, "won": info["won"]}
    return metrics


def conquest_won(metrics):
    """S44 may continue after a capture. Only legacy environments lack won."""
    if metrics.get("won") is not None:
        return bool(metrics["won"])
    return metrics.get("captured_ai_capitals", 0) >= 1


def validate_eval_score_mode(mode, eval_score_mode):
    if eval_score_mode not in ("sparse", "draw_penalty"):
        raise ValueError("Unknown eval_score_mode")
    if eval_score_mode == "draw_penalty" and mode != "conquest_draw_penalty":
        raise ValueError(
            "--eval-score-mode draw_penalty requires --mode conquest_draw_penalty"
        )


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
    if conquest_won(metrics):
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


def default_bootstrap(stage, mode):
    return stage in ("classical", "medieval") and mode != "conquest_draw_penalty"


def validate_resume_objective(previous, stage, mode, bootstrap, entropy_coef):
    legacy = default_bootstrap(previous.get("stage", stage), previous.get("mode", mode))
    if previous.get("bootstrap_on_truncation", legacy) != bootstrap:
        raise ValueError("Resume requires matching bootstrap_on_truncation")
    if previous.get("entropy_coef_override") != entropy_coef:
        raise ValueError("Resume requires matching entropy_coef_override")


def shaping_rewards(
    obs, next_obs, infos, done, bootstrap, gamma, coef, terminated=None, *, gammas=None
):
    """Only absorbing states have zero potential. Legacy callers signal cuts via bootstrap."""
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
        if done[i] and (terminated[i] if terminated is not None else not bootstrap[i]):
            future = 0.0
        else:
            future = (
                known_capital_hp(info.get("final_obs")) if done[i] else hp(next_obs, i)
            )
            if future is None:
                continue
        discount = gamma if gammas is None else gammas[i]
        result[i] = coef * (discount * (-future / 200.0) + current / 200.0)
    return result
