"""Stage 1 terminal rewards. No action or build-order features."""


def terminal(metrics, mode="sparse", progress=0.0):
    if mode not in ("sparse", "stage1_neutral_end", "anneal"):
        raise ValueError(mode)
    if metrics is None:
        return 0.0
    if not metrics["survived"]:
        return -1.0
    if mode == "sparse":
        return 0.0
    scale = 1 - min(1.0, max(0.0, progress)) if mode == "anneal" else 1.0
    total = sum(
        metrics["cumulative_" + k] for k in ("science", "culture", "production", "gold")
    )
    return scale * total / (total + 10 * metrics["ended_turn"])
