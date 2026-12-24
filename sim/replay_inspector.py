"""Read-only strategy replay inspector (sim/replay_inspector.py, S08).

Plays one episode with a policy and extracts *what the player did*: production / purchase order, tech and
civic order, city founding turns, war declarations, chops, unit counts and upgrades, and the episode outcome.
The result is a JSON-safe dict (a "strategy trace") and a short Markdown "strategy card" for humans comparing
candidate strategies (VIC-Zero / VIC-Diversity / VIC-Classic, ...).

Read-only by construction:

- the inspector only calls ``env.reset`` / ``env.step`` with the policy's own actions and reads the agent's own
  state (own cities, own units, own techs / civics, own counters) between steps; it never calls a world method
  that caches or mutates anything, so a recorded episode follows exactly the same trajectory as an unrecorded
  one (``tests/sim/test_s08_perf_and_inspector.py`` checks the ``state_hash`` sequence);
- nothing private to the AI players is recorded (no AI units, cities, production, yields, RNG state):
  only the agent's own actions and public facts about its own empire.

Usage::

    python -m sim.replay_inspector --stage classical --policy classic --seed 0
    python -m sim.replay_inspector --stage medieval --policy conquest --seed 3 --json trace.json
    python -m sim.replay_inspector --stage classical --policy conquest --seeds 0:10   # S09 multi-seed summary
    python -m sim.replay_inspector --stage medieval --policy conquest --seeds 0:10 \
        --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1        # S34 v0.4 bundle (opt-in)

S09 adds ``summarize_traces`` / ``format_multi_seed_card``: the strategy tendency of one policy over N seeds
(city timing, war timing, most common openings, siege/legion/chop counts, survival and conquest rates),
computed from the traces alone.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from sim.env import (
    A_BUY,
    A_CHOP,
    A_CITY_STRIKE,
    A_DECLARE_WAR,
    A_FARM_HILLS,
    A_FORTIFY,
    A_IMPROVE,
    A_MOVE,
    A_PASS,
    A_PEACE,
    A_PRODUCE,
    A_PROMOTE,
    A_RANGED,
    A_SETTLE,
    A_UPGRADE,
    OBS_CITIES_LAYOUTS,
    OBS_UNITS_LAYOUTS,
    PH_CITY,
    PH_UNIT,
    Civ6EraEnv,
)
from sim.rules import DIFFICULTY_CHOICES
from sim.world import PLAYER, World

TRACE_SCHEMA = "vic666reg.strategy_trace/1"
SUMMARY_SCHEMA = "vic666reg.strategy_summary/1"
# units whose per-episode counts the multi-seed summary reports (trained = produced + bought)
SUMMARY_UNITS = ("LEGION", "TREBUCHET", "SIEGE_TOWER", "BATTERING_RAM", "CATAPULT", "KNIGHT", "MAN_AT_ARMS")
POLICIES = ("random", "classic", "conquest")

# Keys that must never appear in a trace (hidden / AI-private state); checked by the L1 tests.
FORBIDDEN_KEYS = frozenset({
    "rng", "seed_state", "players", "units", "cities", "camps", "known_cities", "ai_units", "ai_cities",
    "ai_production", "ai_yields", "tile_owner", "terrain", "resource", "mil", "civ", "sup", "arrays",
})

PolicyFn = Callable[[Mapping[str, np.ndarray]], int]


def _action_kind(a: int, phase: int) -> str:
    """Human label of an action index given the decision phase it was taken in."""
    if phase == PH_UNIT:
        if a == A_PASS:
            return "unit_pass"
        if A_MOVE <= a < A_MOVE + 6:
            return "move"
        if A_RANGED <= a < A_RANGED + 18:
            return "ranged_attack"
        return {A_SETTLE: "settle", A_IMPROVE: "improve", A_CHOP: "chop", A_FORTIFY: "fortify",
                A_PROMOTE: "promote", A_FARM_HILLS: "farm_hills", A_UPGRADE: "upgrade"}.get(a, f"unit_{a}")
    if phase == PH_CITY:
        if a == A_PASS:
            return "city_pass"
        if A_PRODUCE <= a < A_PRODUCE + 16:
            return "produce"
        if a == A_BUY + 5:
            return "buy_tile"
        if A_BUY <= a < A_BUY + 5:
            return "buy"
        return {A_PEACE: "propose_peace", A_DECLARE_WAR: "declare_war", A_CITY_STRIKE: "city_strike"}.get(a, f"city_{a}")
    return {0: "tech", 1: "civic", 2: "policy", 3: "pantheon"}.get(phase, f"phase{phase}")


class _OwnView:
    """Snapshot of the agent's own public state, used to diff consecutive steps."""

    __slots__ = ("bld", "cities", "civics", "pantheon", "techs", "units")

    def __init__(self, w: World) -> None:
        # plain reads of the agent's own entries (no World helper that fills a cache)
        self.units = {uid: u["type"] for uid, u in w.units.items() if u["owner"] == PLAYER}
        own = sorted(cid for cid, ct in w.cities.items() if ct["owner"] == PLAYER)
        self.cities = {cid: (w.cities[cid]["orig_owner"], w.cities[cid]["founded"]) for cid in own}
        self.bld = {cid: list(w.cities[cid]["bld"]) for cid in own}
        self.techs = [bool(x) for x in w.p["tech_done"]]
        self.civics = [bool(x) for x in w.p["civic_done"]]
        self.pantheon = int(w.p["pantheon"])


def record_episode_trace(env: Civ6EraEnv, policy_fn: PolicyFn, seed: int, *, policy_name: str = "",
                         max_steps: int | None = None) -> dict[str, Any]:
    """Play one episode from ``env.reset(seed=seed)`` with ``policy_fn`` and return its strategy trace.

    ``turn`` of an entry is the game turn in which it was observed: purchases, settling, war declarations,
    chops and upgrades happen during the agent's turn; production and research complete at the end of that
    turn (end-of-turn processing).
    """
    obs, info = env.reset(seed=int(seed))
    w = env.world
    assert w is not None
    r = w.r
    item_key = [it["key"] for it in r.items]
    item_kind = [it["kind"] for it in r.items]
    tech_key = [t["key"] for t in r.techs]
    civic_key = [cv["key"] for cv in r.civics]

    build_order: list[dict[str, Any]] = []
    tech_order: list[dict[str, Any]] = []
    civic_order: list[dict[str, Any]] = []
    founded: list[dict[str, Any]] = []
    captured: list[dict[str, Any]] = []
    upgrades: list[dict[str, Any]] = []
    wars: list[int] = []
    actions: Counter[str] = Counter()
    produced: Counter[str] = Counter()
    bought: Counter[str] = Counter()
    pantheon_pick: dict[str, Any] | None = None
    chops = 0

    prev = _OwnView(w)
    steps = 0
    reward = 0.0
    done = False
    while not done and (max_steps is None or steps < max_steps):
        phase = env.phase
        turn_before = int(w.turn)
        upg_unit = env.active_unit if phase == PH_UNIT else -1
        upg_from = prev.units.get(upg_unit)
        a = int(policy_fn(obs))
        kind = _action_kind(a, phase)
        buy_key = None
        if kind == "buy":  # the purchased item resolves like CITY_PRODUCE (unique / medieval tiers)
            buy_key = item_key[w.slot_item(PLAYER, r.buy_units[a - A_BUY], w.cities[env.active_city])]
        obs, reward, term, trunc, info = env.step(a)
        steps += 1
        done = bool(term or trunc)
        actions[kind] += 1
        w = env.world
        cur = _OwnView(w)
        t_end = turn_before

        def via_of(key: str) -> str:
            nonlocal buy_key
            if key == buy_key:
                buy_key = None  # exactly one purchased item per buy action
                return "bought"
            return "produced"
        if kind == "declare_war":
            wars.append(turn_before)
        if kind == "chop":
            chops += 1
        if kind == "upgrade" and upg_from is not None and cur.units.get(upg_unit) not in (None, upg_from):
            upgrades.append({"turn": turn_before, "from": item_key[upg_from], "to": item_key[cur.units[upg_unit]]})
        # new own units (trained or bought; settling consumes a settler, captures add none)
        for uid in sorted(set(cur.units) - set(prev.units)):
            key = item_key[cur.units[uid]]
            via = via_of(key)
            build_order.append({"turn": turn_before, "item": key, "category": item_kind[cur.units[uid]], "via": via})
            (bought if via == "bought" else produced)[key] += 1
        # new buildings / districts in cities we already held
        for cid in sorted(cur.bld):
            if cid not in prev.bld:
                continue
            for b in cur.bld[cid][len(prev.bld[cid]):]:
                cat = item_kind[r.item_by_key[b]] if b in r.item_by_key else "building"
                via = via_of(b)
                build_order.append({"turn": turn_before, "item": b, "category": cat, "via": via, "city": cid})
                (bought if via == "bought" else produced)[b] += 1
        # cities gained this step
        for cid in sorted(set(cur.cities) - set(prev.cities)):
            orig, fturn = cur.cities[cid]
            if orig == PLAYER:
                founded.append({"turn": int(fturn), "city": cid})
            else:
                captured.append({"turn": turn_before, "city": cid, "capital": bool(w.cities[cid]["orig_capital"])})
        for i, (was, now) in enumerate(zip(prev.techs, cur.techs)):
            if now and not was:
                tech_order.append({"turn": t_end, "tech": tech_key[i]})
        for i, (was, now) in enumerate(zip(prev.civics, cur.civics)):
            if now and not was:
                civic_order.append({"turn": t_end, "civic": civic_key[i]})
        if cur.pantheon >= 0 and prev.pantheon < 0:
            pantheon_pick = {"turn": turn_before, "pantheon": r.pantheons[cur.pantheon]["key"]}
        prev = cur

    metrics = info.get("episode_metrics") if done else env.episode_metrics()
    bd = info.get("behavior_descriptor") if done else env.behavior_descriptor()
    founded_turns = [f["turn"] for f in founded]
    return {
        "schema": TRACE_SCHEMA,
        "stage": env.stage,
        "difficulty": str(env.config["difficulty"]).lower(),
        "seed": int(seed),
        "policy": policy_name,
        "steps": steps,
        "complete": bool(done),
        "build_order": build_order,
        "tech_order": tech_order,
        "civic_order": civic_order,
        "pantheon": pantheon_pick,
        "cities_founded": founded,
        "second_city_turn": founded_turns[1] if len(founded_turns) > 1 else None,
        "third_city_turn": founded_turns[2] if len(founded_turns) > 2 else None,
        "cities_captured": captured,
        "first_war_declared_turn": wars[0] if wars else None,
        "war_declarations": len(wars),
        "chops": chops,
        "units_produced": dict(sorted(produced.items())),
        "units_bought": dict(sorted(bought.items())),
        "upgrades": upgrades,
        "action_counts": dict(sorted(actions.items())),
        "outcome": {
            "won": bool(metrics["won"]),
            "survived": bool(metrics["survived"]),
            "ended_turn": int(metrics["ended_turn"]),
            "terminal_reward": float(reward) if done else 0.0,
            "behavior_descriptor": [float(x) for x in bd],
            "cities_count": int(metrics["cities_count"]),
            "captured_ai_capitals": int(metrics["captured_ai_capitals"]),
            "techs_completed": int(metrics["techs_completed"]),
            "civics_completed": int(metrics["civics_completed"]),
            "era_score": int(metrics["era_score"]),
            "military_strength": int(metrics["military_strength"]),
        },
    }


def _fmt_order(entries: list[dict[str, Any]], key: str, limit: int) -> str:
    if not entries:
        return "—"
    parts = [f"{e[key]} (T{e['turn']})" for e in entries[:limit]]
    more = len(entries) - limit
    return " → ".join(parts) + (f" … (+{more})" if more > 0 else "")


def _fmt_counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))) or "—"


def _diff_label(items: Sequence[Mapping[str, Any]]) -> str:
    """S11: ' · prince' style suffix for non-deity cards (deity cards keep their pre-S11 text)."""
    diffs = sorted({str(it.get("difficulty", "deity")) for it in items} - {"deity"})
    return f" · {'/'.join(diffs)}" if diffs else ""


def format_strategy_card(trace: Mapping[str, Any], *, order_limit: int = 12) -> str:
    """Compact Markdown card of a strategy trace (one screen, comparable side by side)."""
    o = trace["outcome"]
    res = "승리" if o["won"] else ("생존" if o["survived"] else "패배")
    bd = ", ".join(f"{x:.2f}" for x in o["behavior_descriptor"])
    title = f"{trace.get('policy') or 'policy'} · {trace['stage']}{_diff_label([trace])} · seed {trace['seed']}"

    def t(v: Any) -> str:
        return "—" if v is None else f"T{v}"

    builds = [b for b in trace["build_order"]]
    lines = [
        f"### 전략 카드 — {title}",
        "",
        "| 항목 | 값 |",
        "|---|---|",
        f"| 결과 | {res} (종료 T{o['ended_turn']}, 보상 {o['terminal_reward']:+.1f}) |",
        f"| BD (확장·군사·벌목·탐험) | [{bd}] |",
        (f"| 도시 | {o['cities_count']}개 · 2번째 {t(trace['second_city_turn'])} · 3번째 {t(trace['third_city_turn'])}"
         f" · 점령 {len(trace['cities_captured'])} (AI 수도 {o['captured_ai_capitals']}) |"),
        f"| 첫 선전포고 | {t(trace['first_war_declared_turn'])} (총 {trace['war_declarations']}회) |",
        f"| 벌목 | {trace['chops']}회 |",
        f"| 판테온 | {trace['pantheon']['pantheon'] + ' (T' + str(trace['pantheon']['turn']) + ')' if trace['pantheon'] else '—'} |",
        f"| 생산 집계 | {_fmt_counts(trace['units_produced'])} |",
        f"| 구매 집계 | {_fmt_counts(trace['units_bought'])} |",
        f"| 업그레이드 | {_fmt_counts(Counter(u['from'] + '→' + u['to'] for u in trace['upgrades']))} |",
        "",
        f"- **빌드 순서**: {_fmt_order(builds, 'item', order_limit)}",
        f"- **기술 순서**: {_fmt_order(trace['tech_order'], 'tech', order_limit)}",
        f"- **사회제도 순서**: {_fmt_order(trace['civic_order'], 'civic', order_limit)}",
        (f"- 스텝 {trace['steps']} · 기술 {o['techs_completed']} · 사회제도 {o['civics_completed']}"
         f" · 시대 점수 {o['era_score']} · 군사력 {o['military_strength']}"),
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- S09: multi-seed summary
def _walk_keys(obj: Any) -> Iterator[str]:
    """Every dict key in a nested JSON-like structure."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_keys(v)


def forbidden_keys_in(obj: Any) -> list[str]:
    """Sorted forbidden (hidden / AI-private) keys found anywhere in ``obj``; empty for a valid trace/summary."""
    return sorted({k for k in _walk_keys(obj) if k in FORBIDDEN_KEYS})


def _stats(values: Sequence[float], n_total: int) -> dict[str, Any]:
    """count / rate / mean / median / min / max of the non-missing values (None when there are none)."""
    vals = sorted(float(v) for v in values)
    out: dict[str, Any] = {"n": len(vals), "rate": round(len(vals) / n_total, 4) if n_total else 0.0}
    if vals:
        out.update(mean=round(statistics.fmean(vals), 2), median=round(float(statistics.median(vals)), 2),
                   min=round(vals[0], 2), max=round(vals[-1], 2))
    else:
        out.update(mean=None, median=None, min=None, max=None)
    return out


def _turn_histogram(turns: Sequence[int], width: int = 10) -> dict[str, int]:
    """Counts per ``width``-turn bucket, labelled ``T1-10``, ``T11-20``, ... (only non-empty buckets)."""
    hist: Counter[int] = Counter((int(t) - 1) // width for t in turns)
    return {f"T{b * width + 1}-{(b + 1) * width}": hist[b] for b in sorted(hist)}


def _top_openings(seqs: Sequence[Sequence[str]], k: int, top: int) -> list[dict[str, Any]]:
    """Most common first-``k`` sequences (ties: lexicographic), with their counts and share."""
    cnt: Counter[tuple[str, ...]] = Counter(tuple(sq[:k]) for sq in seqs if sq)
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    n = len(seqs)
    return [{"opening": list(o), "count": c, "share": round(c / n, 4) if n else 0.0} for o, c in ranked]


def _seed_label(seeds: Sequence[int]) -> str:
    ss = sorted(seeds)
    if ss and ss == list(range(ss[0], ss[-1] + 1)):
        return f"{ss[0]}–{ss[-1]}" if len(ss) > 1 else str(ss[0])
    return ", ".join(str(x) for x in ss)


def summarize_traces(traces: Sequence[Mapping[str, Any]], *, opening_len: int = 4, tech_opening_len: int = 3,
                     top: int = 5) -> dict[str, Any]:
    """Aggregate N strategy traces (``record_episode_trace`` outputs) into one policy-level tendency summary.

    Uses only fields of the traces themselves (the player's own actions and outcomes), so it inherits their
    public-information guarantee; a trace carrying any ``FORBIDDEN_KEYS`` entry is rejected with ValueError.
    """
    if not traces:
        raise ValueError("summarize_traces needs at least one trace")
    for t in traces:
        if t.get("schema") != TRACE_SCHEMA:
            raise ValueError(f"not a strategy trace (schema {t.get('schema')!r})")
        bad = forbidden_keys_in(t)
        if bad:
            raise ValueError(f"trace seed {t.get('seed')} carries forbidden keys {bad}")
    n = len(traces)
    outs = [t["outcome"] for t in traces]

    def trained(t: Mapping[str, Any], key: str) -> int:
        return int(t["units_produced"].get(key, 0)) + int(t["units_bought"].get(key, 0))

    war_turns = [int(t["first_war_declared_turn"]) for t in traces if t["first_war_declared_turn"] is not None]
    bd_len = max(len(o["behavior_descriptor"]) for o in outs)
    bd_mean = [round(statistics.fmean(o["behavior_descriptor"][i] for o in outs), 4) for i in range(bd_len)]
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "episodes": n,
        "stages": sorted({str(t["stage"]) for t in traces}),
        "difficulties": sorted({str(t.get("difficulty", "deity")) for t in traces}),
        "policies": sorted({str(t.get("policy") or "") for t in traces}),
        "seeds": sorted(int(t["seed"]) for t in traces),
        "complete_rate": round(sum(1 for t in traces if t["complete"]) / n, 4),
        "second_city_turn": _stats([t["second_city_turn"] for t in traces if t["second_city_turn"] is not None], n),
        "third_city_turn": _stats([t["third_city_turn"] for t in traces if t["third_city_turn"] is not None], n),
        "first_war_declared_turn": {**_stats(war_turns, n), "histogram": _turn_histogram(war_turns)},
        "war_declarations_mean": round(statistics.fmean(t["war_declarations"] for t in traces), 3),
        "top_build_openings": _top_openings([[b["item"] for b in t["build_order"]] for t in traces],
                                            opening_len, top),
        "top_tech_openings": _top_openings([[x["tech"] for x in t["tech_order"]] for t in traces],
                                           tech_opening_len, top),
        "top_civic_openings": _top_openings([[x["civic"] for x in t["civic_order"]] for t in traces],
                                            tech_opening_len, top),
        "per_episode_mean": {
            "chops": round(statistics.fmean(t["chops"] for t in traces), 3),
            **{f"trained_{k.lower()}": round(statistics.fmean(trained(t, k) for t in traces), 3)
               for k in SUMMARY_UNITS},
            "upgrades": round(statistics.fmean(len(t["upgrades"]) for t in traces), 3),
            "cities_count": round(statistics.fmean(o["cities_count"] for o in outs), 3),
            "cities_captured": round(statistics.fmean(len(t["cities_captured"]) for t in traces), 3),
            "captured_ai_capitals": round(statistics.fmean(o["captured_ai_capitals"] for o in outs), 3),
            "ended_turn": round(statistics.fmean(o["ended_turn"] for o in outs), 2),
            "techs_completed": round(statistics.fmean(o["techs_completed"] for o in outs), 3),
            "military_strength": round(statistics.fmean(o["military_strength"] for o in outs), 2),
        },
        "rates": {
            "survived": round(sum(1 for o in outs if o["survived"]) / n, 4),
            "won": round(sum(1 for o in outs if o["won"]) / n, 4),
            "conquest": round(sum(1 for t in traces if t["cities_captured"]) / n, 4),  # >= 1 city captured
            "ai_capital_captured": round(sum(1 for o in outs if o["captured_ai_capitals"] > 0) / n, 4),
            "declared_war": round(len(war_turns) / n, 4),
            "pantheon": round(sum(1 for t in traces if t["pantheon"]) / n, 4),
        },
        "behavior_descriptor_mean": bd_mean,
    }
    summary["forbidden_keys"] = len(forbidden_keys_in(summary))
    return summary


def format_multi_seed_card(summary: Mapping[str, Any]) -> str:
    """Short Markdown card of a ``summarize_traces`` result (fits ``eval/discovery_report.py --strategy-card``)."""
    n = summary["episodes"]
    r = summary["rates"]
    m = summary["per_episode_mean"]

    def pct(x: float) -> str:
        return f"{100.0 * x:.0f}%"

    def turn_stats(st: Mapping[str, Any]) -> str:
        if not st["n"]:
            return f"없음 (0/{n}판)"
        return f"평균 T{st['mean']:.1f} · 중앙값 T{st['median']:g} · 범위 T{st['min']:g}–T{st['max']:g} ({st['n']}/{n}판)"

    def openings(rows: Sequence[Mapping[str, Any]]) -> str:
        if not rows:
            return "—"
        return " / ".join(f"{' → '.join(o['opening'])} ({o['count']}판)" for o in rows)

    war = summary["first_war_declared_turn"]
    hist = ", ".join(f"{k}: {v}" for k, v in war["histogram"].items()) or "—"
    title = (f"{'/'.join(p or 'policy' for p in summary['policies'])} · {'/'.join(summary['stages'])}"
             f"{_diff_label([{'difficulty': d} for d in summary.get('difficulties', [])])}"
             f" · seeds {_seed_label(summary['seeds'])} ({n}판)")
    bd = ", ".join(f"{x:.2f}" for x in summary["behavior_descriptor_mean"])
    lines = [
        f"### 다중 시드 전략 요약 — {title}",
        "",
        "| 항목 | 값 |",
        "|---|---|",
        (f"| 결과 | 생존 {pct(r['survived'])} · 승리 {pct(r['won'])} · 도시 점령 {pct(r['conquest'])}"
         f" · AI 수도 점령 {pct(r['ai_capital_captured'])} · 평균 종료 T{m['ended_turn']:.1f} |"),
        f"| 도시 | 평균 {m['cities_count']:.2f}개 · 점령 {m['cities_captured']:.2f}개/판 |",
        f"| 2번째 도시 | {turn_stats(summary['second_city_turn'])} |",
        f"| 3번째 도시 | {turn_stats(summary['third_city_turn'])} |",
        f"| 첫 선전포고 | {turn_stats(war)} · 분포 {hist} |",
        (f"| 판당 평균 | 벌목 {m['chops']:.2f} · 군단병 {m['trained_legion']:.2f} · 트레뷰셋 {m['trained_trebuchet']:.2f}"
         f" · 공성탑 {m['trained_siege_tower']:.2f} · 공성추 {m['trained_battering_ram']:.2f}"
         f" · 업그레이드 {m['upgrades']:.2f} |"),
        f"| BD 평균 (확장·군사·벌목·탐험) | [{bd}] |",
        "",
        f"- **빌드 오프닝 상위 {len(summary['top_build_openings'])}**: {openings(summary['top_build_openings'])}",
        f"- **기술 오프닝 상위 {len(summary['top_tech_openings'])}**: {openings(summary['top_tech_openings'])}",
        f"- 공개 행동 기록만 집계 (금지 키 {summary['forbidden_keys']}건)",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- S18: two-summary comparison card
DIFF_SCHEMA = "vic666reg.strategy_diff/1"

# (key, kind, getter) — kind: "rate" (0..1), "turn" (mean turn of the episodes where it happened) or "count"
_DIFF_METRICS: tuple[tuple[str, str, Callable[[Mapping[str, Any]], Any]], ...] = (
    ("win_rate", "rate", lambda s: s["rates"]["won"]),
    ("survival_rate", "rate", lambda s: s["rates"]["survived"]),
    ("capital_capture_rate", "rate", lambda s: s["rates"]["ai_capital_captured"]),
    ("conquest_rate", "rate", lambda s: s["rates"]["conquest"]),
    ("declared_war_rate", "rate", lambda s: s["rates"]["declared_war"]),
    ("mean_cities", "count", lambda s: s["per_episode_mean"]["cities_count"]),
    ("cities_captured_per_game", "count", lambda s: s["per_episode_mean"]["cities_captured"]),
    ("city2_turn_mean", "turn", lambda s: s["second_city_turn"]),
    ("city3_turn_mean", "turn", lambda s: s["third_city_turn"]),
    ("first_war_turn_mean", "turn", lambda s: s["first_war_declared_turn"]),
    ("ended_turn_mean", "count", lambda s: s["per_episode_mean"]["ended_turn"]),
    ("chops_per_game", "count", lambda s: s["per_episode_mean"]["chops"]),
    ("legions_per_game", "count", lambda s: s["per_episode_mean"]["trained_legion"]),
    ("trebuchets_per_game", "count", lambda s: s["per_episode_mean"]["trained_trebuchet"]),
    ("battering_rams_per_game", "count", lambda s: s["per_episode_mean"]["trained_battering_ram"]),
    ("siege_towers_per_game", "count", lambda s: s["per_episode_mean"]["trained_siege_tower"]),
    ("upgrades_per_game", "count", lambda s: s["per_episode_mean"]["upgrades"]),
    ("techs_completed_per_game", "count", lambda s: s["per_episode_mean"]["techs_completed"]),
)
_DIFF_LABELS = {
    "win_rate": "승리율", "survival_rate": "생존율", "capital_capture_rate": "AI 수도 점령률",
    "conquest_rate": "도시 점령(≥1)율", "declared_war_rate": "선전포고율", "mean_cities": "평균 도시 수",
    "cities_captured_per_game": "판당 점령 도시", "city2_turn_mean": "2번째 도시 턴",
    "city3_turn_mean": "3번째 도시 턴", "first_war_turn_mean": "첫 선전포고 턴",
    "ended_turn_mean": "평균 종료 턴", "chops_per_game": "판당 벌목", "legions_per_game": "판당 군단병",
    "trebuchets_per_game": "판당 트레뷰셋", "battering_rams_per_game": "판당 공성추",
    "siege_towers_per_game": "판당 공성탑", "upgrades_per_game": "판당 업그레이드",
    "techs_completed_per_game": "판당 완료 기술",
}


def _check_summary(s: Mapping[str, Any], who: str) -> None:
    if s.get("schema") != SUMMARY_SCHEMA:
        raise ValueError(f"{who} is not a strategy summary (schema {s.get('schema')!r})")
    bad = forbidden_keys_in(s)
    if bad:
        raise ValueError(f"{who} carries forbidden keys {bad}")


def _opening_diff(base: Sequence[Mapping[str, Any]], cand: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    b = [list(o["opening"]) for o in base]
    c = [list(o["opening"]) for o in cand]
    return {
        "baseline_top": b[0] if b else None,
        "candidate_top": c[0] if c else None,
        "baseline_top_share": base[0]["share"] if base else None,
        "candidate_top_share": cand[0]["share"] if cand else None,
        "top1_match": bool(b and c and b[0] == c[0]),
        "shared": [o for o in b if o in c],
    }


def _bd_mean(s: Mapping[str, Any], who: str) -> list[float]:
    """``behavior_descriptor_mean`` (``summarize_traces``); S19: also the ``bd_mean`` alias that the
    ``eval/discovery_report.py`` fallback renderer and its fixtures use."""
    v = s.get("behavior_descriptor_mean", s.get("bd_mean"))
    if v is None:
        raise ValueError(f"{who} summary has no behavior_descriptor_mean / bd_mean")
    return [float(x) for x in v]


def _openings(s: Mapping[str, Any], kind: str) -> list[Mapping[str, Any]]:
    """``top_<kind>_openings``; S19: also ``openings[<kind>]`` (the ``eval/discovery_report.py`` fixture shape)."""
    if f"top_{kind}_openings" in s:
        return list(s[f"top_{kind}_openings"])
    return list((s.get("openings") or {}).get(kind) or [])


def compare_summary_cards(baseline: Mapping[str, Any], candidate: Mapping[str, Any], *,
                          baseline_name: str = "baseline", candidate_name: str = "candidate") -> dict[str, Any]:
    """Structured difference ``candidate - baseline`` of two ``summarize_traces`` results (S18).

    Pure and read-only: it only reads the two summaries (themselves built from the player's own public actions
    and outcomes), so it touches no observation, rule or RNG; summaries carrying ``FORBIDDEN_KEYS`` are rejected.
    Rates are fractions (delta in fraction points); turn metrics are the mean over the episodes where the event
    happened (``None`` when it never did, with the episode count in ``*_n``); ``bd`` also gives the Euclidean
    (L2) distance between the two mean behaviour descriptors.
    """
    _check_summary(baseline, "baseline")
    _check_summary(candidate, "candidate")
    metrics: dict[str, dict[str, Any]] = {}
    for key, kind, get in _DIFF_METRICS:
        b, c = get(baseline), get(candidate)
        row: dict[str, Any] = {"kind": kind}
        if key == "ended_turn_mean":
            row["unit"] = "turn"
        if kind == "turn":
            row.update(baseline_n=int(b["n"]), candidate_n=int(c["n"]))
            b, c = b["mean"], c["mean"]
        row.update(baseline=b, candidate=c,
                   delta=None if b is None or c is None else round(float(c) - float(b), 4))
        metrics[key] = row
    bb = _bd_mean(baseline, "baseline")
    cc = _bd_mean(candidate, "candidate")
    if len(bb) != len(cc):
        raise ValueError(f"behaviour descriptor sizes differ ({len(bb)} vs {len(cc)})")
    bd_delta = [round(y - x, 4) for x, y in zip(bb, cc)]
    l2 = float(np.sqrt(sum((y - x) ** 2 for x, y in zip(bb, cc))))

    def side(s: Mapping[str, Any], name: str) -> dict[str, Any]:
        return {"name": name, "episodes": int(s["episodes"]), "policies": list(s["policies"]),
                "stages": list(s["stages"]), "difficulties": list(s.get("difficulties", ["deity"])),
                "seeds": [int(x) for x in s["seeds"]]}

    diff: dict[str, Any] = {
        "schema": DIFF_SCHEMA,
        "baseline": side(baseline, baseline_name),
        "candidate": side(candidate, candidate_name),
        "same_seeds": sorted(baseline["seeds"]) == sorted(candidate["seeds"]),
        "same_setting": (list(baseline["stages"]) == list(candidate["stages"])
                         and list(baseline.get("difficulties", ["deity"]))
                         == list(candidate.get("difficulties", ["deity"]))),
        "metrics": metrics,
        "bd": {"baseline": bb, "candidate": cc, "delta": bd_delta, "l2": round(l2, 4)},
        "openings": {k: _opening_diff(_openings(baseline, k), _openings(candidate, k))
                     for k in ("build", "tech", "civic")},
    }
    diff["forbidden_keys"] = len(forbidden_keys_in(diff))
    return diff


def _fmt_metric(row: Mapping[str, Any], which: str) -> str:
    v = row[which]
    if v is None:
        return "없음" if row["kind"] == "turn" else "—"
    if row["kind"] == "rate":
        return f"{100.0 * v:.0f}%"
    if row["kind"] == "turn":
        return f"T{v:.1f} ({row[which + '_n']}판)"
    if row.get("unit") == "turn":
        return f"T{v:.1f}"
    return f"{v:.2f}"


def _fmt_delta(row: Mapping[str, Any]) -> str:
    d = row["delta"]
    if d is None:
        return "—"
    if row["kind"] == "rate":
        return f"{100.0 * d:+.0f}%p"
    if row["kind"] == "turn" or row.get("unit") == "turn":
        return f"{d:+.1f}턴"
    return f"{d:+.2f}"


def format_comparison_card(diff: Mapping[str, Any]) -> str:
    """Markdown comparison card of a ``compare_summary_cards`` result (L3 briefing / discovery report ready)."""
    if diff.get("schema") != DIFF_SCHEMA:
        raise ValueError(f"not a strategy diff (schema {diff.get('schema')!r})")
    b, c = diff["baseline"], diff["candidate"]
    bn = b["name"] or "/".join(b["policies"])
    cn = c["name"] or "/".join(c["policies"])
    setting = (f"{'/'.join(b['stages'])}{_diff_label([{'difficulty': d} for d in b['difficulties']])}"
               f" · seeds {_seed_label(b['seeds'])} ({b['episodes']}판)")
    if not (diff["same_seeds"] and diff["same_setting"]):
        setting += (f" vs {'/'.join(c['stages'])}{_diff_label([{'difficulty': d} for d in c['difficulties']])}"
                    f" · seeds {_seed_label(c['seeds'])} ({c['episodes']}판) ⚠️ 조건 다름")
    lines = [
        f"### 전략 비교 — {cn} vs {bn} · {setting}",
        "",
        f"| 지표 | {bn} | {cn} | Δ ({cn} − {bn}) |",
        "|---|---|---|---|",
    ]
    for key, row in diff["metrics"].items():
        lines.append(f"| {_DIFF_LABELS.get(key, key)} | {_fmt_metric(row, 'baseline')} | "
                     f"{_fmt_metric(row, 'candidate')} | {_fmt_delta(row)} |")
    bd = diff["bd"]

    def vec(v: Sequence[float]) -> str:
        return "[" + ", ".join(f"{x:.2f}" for x in v) + "]"

    lines.append(f"| BD 평균 (확장·군사·벌목·탐험) | {vec(bd['baseline'])} | {vec(bd['candidate'])} | "
                 f"{'[' + ', '.join(f'{x:+.2f}' for x in bd['delta']) + ']'} · L2 {bd['l2']:.3f} |")
    lines.append("")
    names = {"build": "빌드", "tech": "기술", "civic": "사회제도"}
    for kind, od in diff["openings"].items():
        if od["baseline_top"] is None and od["candidate_top"] is None:
            continue

        def op(seq: Sequence[str] | None, share: float | None) -> str:
            return "—" if not seq else f"{' → '.join(seq)} ({100.0 * (share or 0.0):.0f}%)"

        lines.append(f"- **{names[kind]} 오프닝 1위**: {bn} {op(od['baseline_top'], od['baseline_top_share'])}"
                     f" · {cn} {op(od['candidate_top'], od['candidate_top_share'])}"
                     f" — {'일치' if od['top1_match'] else '불일치'} (상위 공통 {len(od['shared'])}개)")
    lines.append(f"- 공개 행동 기록 요약만 비교 (금지 키 {diff['forbidden_keys']}건)")
    return "\n".join(lines) + "\n"


def parse_seeds(spec: str) -> list[int]:
    """``"0:10"`` (start:stop, like ``range``) or ``"0,3,7"`` -> list of seeds."""
    spec = spec.strip()
    if ":" in spec:
        a, b = spec.split(":", 1)
        seeds = list(range(int(a), int(b)))
    else:
        seeds = [int(x) for x in spec.split(",") if x.strip()]
    if not seeds:
        raise ValueError(f"empty seed spec {spec!r}")
    return seeds


def builtin_policy(name: str, seed: int) -> PolicyFn:
    """``random`` (VIC-Random), ``classic`` (VIC-Classic) or ``conquest`` (VIC-Classic conquest line)."""
    if name == "random":
        from sim.random_agent import VICRandomPolicy

        return VICRandomPolicy(seed).select_action
    if name == "classic":
        from bridge.classic_policy import VICClassicPolicy

        return VICClassicPolicy().select_action
    if name == "conquest":
        from bridge.classic_policy import VICClassicConquestPolicy

        return VICClassicConquestPolicy().select_action
    raise ValueError(f"unknown policy {name!r}; expected one of {POLICIES}")


def _summary_name(summary: Mapping[str, Any], path: str) -> str:
    pols = [str(p) for p in summary.get("policies") or [] if p]
    if pols:
        return "/".join(pols)
    from pathlib import Path

    return Path(path).stem


def _compare_json_main(paths: Sequence[str], out_json: str | None) -> int:
    """S20 ``--compare-json BASE CAND``: read two saved summaries and print their comparison card (read-only)."""
    sums = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            sums.append(json.load(fh))
    names = [_summary_name(s, p) for s, p in zip(sums, paths)]
    if names[0] == names[1]:
        names = [f"{names[0]} (base)", f"{names[1]} (cand)"]
    diff = compare_summary_cards(sums[0], sums[1], baseline_name=names[0], candidate_name=names[1])
    sys.stdout.write(format_comparison_card(diff))
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(diff, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


def add_layout_args(ap: argparse.ArgumentParser) -> None:
    """S34: the opt-in observation layout flags shared by the L2 runner and the replay inspector (default legacy)."""
    ap.add_argument("--obs-units-layout", default="legacy", type=str.lower, choices=OBS_UNITS_LAYOUTS,
                    help="S34 opt-in obs['units'] layout (CONTRACT v0.4: nearest_14_10); default legacy (L2 continuity)")
    ap.add_argument("--obs-cities-layout", default="legacy", type=str.lower, choices=OBS_CITIES_LAYOUTS,
                    help="S34 opt-in obs['cities'] layout (CONTRACT v0.4: cap_reserve_1); default legacy")


def layout_config(args: argparse.Namespace) -> dict[str, str]:
    """Both layout keys, always named (``"legacy"`` included) so the CLI does not follow the env default."""
    return {"obs_units_layout": args.obs_units_layout, "obs_cities_layout": args.obs_cities_layout}


def layout_tag(args: argparse.Namespace) -> dict[str, str]:
    """The keys an opted-in run adds to its JSON output: ``{}`` for legacy + legacy (byte-identical to pre-S34)."""
    cfg = layout_config(args)
    return {} if all(v == "legacy" for v in cfg.values()) else cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract a read-only strategy card from one episode (or N seeds).")
    ap.add_argument("--stage", default="classical", choices=("ancient", "classical", "medieval"))
    ap.add_argument("--policy", default="classic", choices=POLICIES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None,
                    help="S09: seed range 'start:stop' (e.g. 0:10) or list '0,3,7' -> multi-seed summary card")
    ap.add_argument("--json", default=None, help="also write the full trace (or the summary) to this JSON file")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--difficulty", default="deity", type=str.lower, choices=DIFFICULTY_CHOICES,
                    help="S11 curriculum difficulty (CONTRACT v0.3.2 §5.3); default deity")
    ap.add_argument("--compare", default=None, metavar="BASE,CAND",
                    help="S18: two policies 'baseline,candidate' (e.g. classic,conquest) -> comparison card over "
                         "--seeds (default: --seed); --policy is ignored")
    ap.add_argument("--compare-json", nargs=2, default=None, metavar=("BASE_JSON", "CAND_JSON"),
                    help="S20: compare two saved summarize_traces JSON files (e.g. from --seeds ... --json) without "
                         "running the simulator; --json writes the diff")
    add_layout_args(ap)
    args = ap.parse_args(argv)
    if args.compare_json is not None:
        if args.compare is not None:
            ap.error("--compare-json and --compare are mutually exclusive")
        return _compare_json_main(args.compare_json, args.json)
    # S33: strategy cards stay comparable with the pre-v0.4 reports -- "legacy" observation layouts explicitly.
    # S34: --obs-units-layout / --obs-cities-layout open the v0.4 bundle as an opt-in (default legacy, unchanged).
    env = Civ6EraEnv({"stage": args.stage, "difficulty": args.difficulty, **layout_config(args)})
    if args.compare is not None:
        names = [x.strip() for x in args.compare.split(",")]
        if len(names) != 2 or any(n not in POLICIES for n in names):
            ap.error(f"--compare expects two of {POLICIES} as 'baseline,candidate', got {args.compare!r}")
        seeds = parse_seeds(args.seeds) if args.seeds is not None else [args.seed]
        sums = [summarize_traces([record_episode_trace(env, builtin_policy(n, sd), sd, policy_name=n,
                                                       max_steps=args.max_steps) for sd in seeds])
                for n in names]
        out = compare_summary_cards(sums[0], sums[1], baseline_name=names[0], candidate_name=names[1])
        sys.stdout.write(format_comparison_card(out))
    elif args.seeds is not None:
        traces = [record_episode_trace(env, builtin_policy(args.policy, sd), sd, policy_name=args.policy,
                                       max_steps=args.max_steps) for sd in parse_seeds(args.seeds)]
        out: dict[str, Any] = summarize_traces(traces)
        sys.stdout.write(format_multi_seed_card(out))
    else:
        out = record_episode_trace(env, builtin_policy(args.policy, args.seed), args.seed,
                                   policy_name=args.policy, max_steps=args.max_steps)
        sys.stdout.write(format_strategy_card(out))
    tag = layout_tag(args)
    if tag:  # opted in: say which layouts the card was played with (legacy + legacy output is unchanged)
        out.update(tag)
        bad = forbidden_keys_in(out)
        if bad:
            raise ValueError(f"forbidden keys in inspector output: {bad}")
        sys.stdout.write(f"- obs layouts: units `{tag['obs_units_layout']}`, cities `{tag['obs_cities_layout']}`\n")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
