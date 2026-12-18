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
