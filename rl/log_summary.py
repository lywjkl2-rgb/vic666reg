"""Render evaluated PPO updates and an optional MAP-Elites archive as Markdown."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from .map_elites import Archive


def read_log(path):
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {number} contains invalid JSON") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{path} line {number} requires a JSON object")
            yield row


def number(value):
    return "—" if value is None else f"{value:.6g}"


def pool_totals(rows, metric):
    counts = Counter()
    for row in rows:
        counts.update(row.get("rollout_pool_" + metric) or {})
    return dict(counts)


def siege_table(rows):
    episodes = pool_totals(rows, "episodes")
    if not any("rollout_pool_burst_conquests" in row for row in rows) or not episodes:
        return ""
    totals = [
        pool_totals(rows, k)
        for k in ("conquests", "burst_conquests", "sustained_conquests")
    ]
    last = rows[-1]
    lines = [
        "",
        "| 풀 | 완료 | 정복 | 폭발 ≤3턴 | 지속 ≥4턴 | 미함락 HP 감소 평균 | 최종 SIL |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, n in sorted(episodes.items()):
        weighted = count = 0
        for r in rows:
            value = (r.get("rollout_pool_hp_delta_mean") or {}).get(key)
            if value is not None:
                size = (r.get("rollout_pool_hp_delta_count") or {}).get(key, 1)
                count += size
                weighted += size * value
        stem = (last.get("relay_pool_stems") or {}).get(key, "")
        countdowns = last.get("relay_pool_countdowns") or []
        if key.isdecimal() and int(key) < len(countdowns) and countdowns[int(key)]:
            stem += " (k=" + ",".join(map(str, countdowns[int(key)])) + ")"
        cols = [
            key + " " + stem,
            str(n),
            *(str(d.get(key, 0)) for d in totals),
            number(weighted / count if count else None),
            str((last.get("sil_pool_sizes") or {}).get(key, 0)),
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines) + "\n"


def rollout_summary(rows):
    """Weight by completed games or decisions, including non-evaluation updates."""
    lines = []
    for key in (
        "sil_eviction",
        "sil_ep_len_median",
        "sil_ep_len_max",
        "sil_min_score",
        "sil_pass_frac",
    ):
        if rows and key in rows[-1]:
            value = rows[-1][key]
            lines.append(
                f"| {key} (최종) | {value if key == 'sil_eviction' else number(value)} |"
            )
    drops = [
        r["sil_pending_dropped_steps"] for r in rows if "sil_pending_dropped_steps" in r
    ]
    if drops:
        lines.append(f"| sil_pending_dropped_steps (누적) | {sum(drops)} |")
    for key, count in (
        ("rollout_mean_ep_steps", "completed_episodes"),
        ("rollout_v_mean", "rollout_transitions"),
        ("rollout_v_timeout_end", "rollout_timeouts"),
        ("rollout_unit_phase_ratio", "rollout_transitions"),
        ("rollout_frontline_unit_ratio", "rollout_unit_decisions"),
    ):
        if not any(key in row for row in rows):
            continue
        samples = [
            (row[key], row.get(count, 1)) for row in rows if row.get(key) is not None
        ]
        total = sum(n for _, n in samples)
        mean = sum(value * n for value, n in samples) / total if total else None
        lines.append(
            f"| {key} (최종 / 누적 평균) | {number(rows[-1].get(key))} / {number(mean)} |"
        )
    return lines


def summarize(rows):
    rows = list(rows)
    siege = siege_table(rows)
    evaluated = [row for row in rows if row.get("evaluated", True)]
    density = rollout_summary(rows)
    if not evaluated:
        table = (
            "\n".join(["| 지표 | 값 |", "|---|---:|", *density, ""]) if density else ""
        )
        return "평가 완료 행이 없습니다.\n" + table + siege

    def values(key):
        return [r[key] for r in evaluated if r.get(key) is not None]

    last = evaluated[-1]
    scored = [r for r in evaluated if r.get("fitness") is not None]
    best = max(scored, key=lambda r: r["fitness"], default={})
    lines = [
        "| 지표 | 값 |",
        "|---|---:|",
        f"| 평가 횟수 | {len(evaluated)} |",
        f"| 최고 fitness (회차) | {number(best.get('fitness'))} ({best.get('iteration', '—')}) |",
        f"| 최종 fitness (회차) | {number(last.get('fitness'))} ({last.get('iteration', '—')}) |",
    ]
    lines.extend(density)
    total = pool_totals(rows, "episodes").get("0", 0)
    best_fitness = max(values("best_ppo_fitness"), default=best.get("fitness"))
    if total and best_fitness is not None:
        rate = pool_totals(rows, "conquests").get("0", 0) / total
        lines.append(
            f"| train_conq_rate − best_fitness = overfit_gap | {number(rate)} − {number(best_fitness)} = {number(rate - best_fitness)} |"
        )
    if "sil_unique_seeds" in rows[-1]:
        lines.append(f"| sil_unique_seeds (최종) | {rows[-1]['sil_unique_seeds']} |")
    for key in (
        "survival_rate",
        "zero_city_rate",
        "legions_trained",
        "captured_ai_capitals",
        "kl_batch_fraction",
    ):
        samples = values(key)
        mean = number(fmean(samples)) if samples else "—"
        lines.append(f"| {key} (최종 / 평균) | {number(last.get(key))} / {mean} |")
    workers = []
    for flags in values("worker_torch"):
        workers.extend(flags if isinstance(flags, list) else [flags])
    status = json.dumps(any(workers)) if workers else "—"
    lines.append(f"| worker_torch (한 번이라도 로드) | {status} |")
    for key in ("rss_bytes", "cuda_peak_reserved"):
        peak = max(values(key), default=None)
        label = "—" if peak is None else f"{peak} B ({peak / 2**20:.2f} MiB)"
        lines.append(f"| {key} (피크) | {label} |")
    return "\n".join(lines) + "\n" + siege


def grid(archive):
    if archive.axes != (0, 1) or archive.bins != 8:
        raise ValueError("Expected an 8×8 expansion × military share archive")
    stats = archive.stats()
    lines = [
        f"### MAP-Elites · {len(archive.cells)}/64 ({stats['coverage']:.2%}) · QD {number(stats['qd_score'])}",
        "",
        "셀별 fitness · 각 축의 구간 폭은 0.125이며 마지막 구간은 1을 포함합니다. — 표시는 빈 셀입니다.",
        "",
        "| 군사 ↓ / 확장 → | " + " | ".join(f"{i / 8:g}" for i in range(8)) + " |",
        "|---|" + "---:|" * 8,
    ]
    for y in range(8):
        cells = [number(archive.cells.get((x, y), {}).get("fitness")) for x in range(8)]
        lines.append(f"| {y / 8:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--archive", type=Path, help="Optional 8×8 archive.json")
    args = parser.parse_args(argv)
    try:
        report = summarize(read_log(args.log))
        if args.archive:
            report += "\n" + grid(Archive.load(args.archive))
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    try:
        print(report, end="")
    except UnicodeEncodeError:
        # Windows CP949 pipes cannot represent the missing-value or minus glyph.
        print(report.replace("—", "-").replace("−", "-"), end="")


if __name__ == "__main__":
    main()
