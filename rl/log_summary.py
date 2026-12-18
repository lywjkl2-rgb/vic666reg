"""Render evaluated PPO updates and an optional MAP-Elites archive as Markdown."""

import argparse
import json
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


def summarize(rows):
    evaluated = [row for row in rows if row.get("evaluated", True)]
    if not evaluated:
        return "평가 완료 행이 없습니다.\n"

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
    return "\n".join(lines) + "\n"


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
    print(report, end="")


if __name__ == "__main__":
    main()
