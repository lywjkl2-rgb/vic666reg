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
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Any, Callable, Mapping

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
    A_PRODUCE,
    A_PROMOTE,
    A_RANGED,
    A_SETTLE,
    A_UPGRADE,
    PH_CITY,
    PH_UNIT,
    Civ6EraEnv,
)
from sim.world import PLAYER, World

TRACE_SCHEMA = "vic666reg.strategy_trace/1"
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
        return {A_DECLARE_WAR: "declare_war", A_CITY_STRIKE: "city_strike"}.get(a, f"city_{a}")
    return {0: "tech", 1: "civic", 2: "policy", 3: "pantheon"}.get(phase, f"phase{phase}")


class _OwnView:
    """Snapshot of the agent's own public state, used to diff consecutive steps."""

    __slots__ = ("units", "cities", "bld", "techs", "civics", "pantheon")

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


def format_strategy_card(trace: Mapping[str, Any], *, order_limit: int = 12) -> str:
    """Compact Markdown card of a strategy trace (one screen, comparable side by side)."""
    o = trace["outcome"]
    res = "승리" if o["won"] else ("생존" if o["survived"] else "패배")
    bd = ", ".join(f"{x:.2f}" for x in o["behavior_descriptor"])
    title = f"{trace.get('policy') or 'policy'} · {trace['stage']} · seed {trace['seed']}"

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
        f"| 도시 | {o['cities_count']}개 · 2번째 {t(trace['second_city_turn'])} · 3번째 {t(trace['third_city_turn'])}"
        f" · 점령 {len(trace['cities_captured'])} (AI 수도 {o['captured_ai_capitals']}) |",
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
        f"- 스텝 {trace['steps']} · 기술 {o['techs_completed']} · 사회제도 {o['civics_completed']}"
        f" · 시대 점수 {o['era_score']} · 군사력 {o['military_strength']}",
    ]
    return "\n".join(lines) + "\n"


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract a read-only strategy card from one episode.")
    ap.add_argument("--stage", default="classical", choices=("ancient", "classical", "medieval"))
    ap.add_argument("--policy", default="classic", choices=POLICIES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="also write the full trace to this JSON file")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args(argv)
    env = Civ6EraEnv({"stage": args.stage})
    trace = record_episode_trace(env, builtin_policy(args.policy, args.seed), args.seed,
                                 policy_name=args.policy, max_steps=args.max_steps)
    sys.stdout.write(format_strategy_card(trace))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(trace, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
