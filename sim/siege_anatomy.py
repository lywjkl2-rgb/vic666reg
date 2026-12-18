"""Read-only siege anatomy diagnostic (S12): why does a conquest line take an AI capital on one difficulty
and stall on another?

``record_siege_anatomy(env, policy_fn, seed)`` plays one episode and records, from the *hidden* world state:
- the player's techs in research order (with turns), units trained (produced or bought) / upgraded by type
- war declarations, every player attack that hit an AI-major city (melee / ram-breach / siege-tower /
  ranged / bombard), wall and city HP damage dealt, AI capitals' wall level and defence at first contact
- the player's unit losses by cause (attacking a unit / a city, defending, ranged fire, city strikes)
  and by killer (AI major / city-state / barbarian)

DIAGNOSTIC ONLY. It reads hidden simulator state (AI city walls, HP, garrisons) for the developer
report; it is never part of an observation, reward, action mask or policy input (AGENTS.md §1.1),
and it changes nothing in the game: the hooks are per-instance wrappers around world methods that
call the original methods with the same arguments and draw no random numbers, so the episode
(``state_hash`` per step) is identical with and without them (tests/sim/test_s12_king_difficulty.py).

    python -m sim.siege_anatomy --stage medieval --policy conquest --seeds 3,6,8,16,29 \
        --difficulties prince,king,emperor
    python -m sim.siege_anatomy --stage medieval --difficulty prince --policy conquest --seeds 0:10   # S13
    python -m sim.siege_anatomy --stage medieval --difficulties prince,king,emperor,deity --seeds 0:60 --summary
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from sim.env import Civ6EraEnv
from sim.replay_inspector import POLICIES, builtin_policy, parse_seeds
from sim.rules import DIFFICULTY_CHOICES
from sim.world import PLAYER, World

ANATOMY_SCHEMA = "vic666reg.siege_anatomy/1"
SIEGE_UNITS = ("LEGION", "BATTERING_RAM", "CATAPULT", "TREBUCHET", "SIEGE_TOWER", "MAN_AT_ARMS", "KNIGHT",
               "HEAVY_CHARIOT", "SPEARMAN", "ARCHER", "CROSSBOWMAN", "WARRIOR", "SLINGER")
LOSS_CAUSES = ("attack_unit", "attack_city", "defend_melee", "ranged_fire", "city_strike", "other")


def _owner_kind(w: World, owner: int) -> str:
    if owner == PLAYER:
        return "player"
    if 1 <= owner < w.n_major:
        return "ai"
    if owner == w.BARB:
        return "barbarian"
    if owner >= 0:
        return "city_state"
    return "city"


class _Recorder:
    """Per-instance method wrappers on one ``World`` (``Civ6EraEnv.reset`` builds a new one each episode)."""

    def __init__(self, w: World) -> None:
        self.w = w
        self.ctx: list[tuple[str, int, int]] = []  # (kind, attacker owner, victim-side owner)
        self.begin()
        self._install()

    def begin(self) -> None:
        self.produced: Counter[str] = Counter()
        self.upgraded: Counter[str] = Counter()
        self.losses: Counter[str] = Counter()
        self.loss_killers: Counter[str] = Counter()
        self.wars: list[dict[str, Any]] = []
        self.hits: Counter[str] = Counter()
        self.wall_damage = 0
        self.city_damage = 0
        self.captures: list[dict[str, Any]] = []
        self.capitals: dict[int, dict[str, Any]] = {}
        self.ctx = []

    # ------------------------------------------------------------- hooks
    def _install(self) -> None:
        w = self.w
        rec = self

        spawn, upgrade, kill = w.spawn_unit, w.upgrade_unit, w._kill
        melee_unit, melee_city, ranged, strike = w._melee_unit, w._melee_city, w.ranged_attack, w._strike
        damage_city, capture, declare = w._damage_city, w._capture_city, w.declare_war_nearest

        def spawn_unit(owner: int, ut: int, *a: Any, **k: Any) -> int:
            uid = spawn(owner, ut, *a, **k)
            if owner == PLAYER and uid >= 0:
                rec.produced[w.r.items[ut]["key"]] += 1
            return uid

        def upgrade_unit(u: dict[str, Any]) -> None:
            upgrade(u)
            rec.upgraded[w.r.items[u["type"]]["key"]] += 1

        def _ctx(kind: str, fn: Callable[..., Any], att_owner: int, def_owner: int, *a: Any) -> Any:
            rec.ctx.append((kind, att_owner, def_owner))
            try:
                return fn(*a)
            finally:
                rec.ctx.pop()

        def _melee_unit(att: dict[str, Any], dfn: dict[str, Any]) -> None:
            _ctx("melee_unit", melee_unit, att["owner"], dfn["owner"], att, dfn)

        def _melee_city(att: dict[str, Any], city: dict[str, Any]) -> None:
            _ctx("melee_city", melee_city, att["owner"], city["owner"], att, city)

        def ranged_attack(att: dict[str, Any], tr: int, tc: int) -> None:
            _ctx("ranged", ranged, att["owner"], -1, att, tr, tc)

        def _strike(city: dict[str, Any], target: dict[str, Any]) -> None:
            _ctx("strike", strike, city["owner"], target["owner"], city, target)

        def _kill(victim: dict[str, Any], killer_owner: int, killer: dict[str, Any] | None) -> None:
            if victim["owner"] == PLAYER:
                kind, att_owner, _ = rec.ctx[-1] if rec.ctx else ("", -1, -1)
                if kind == "melee_unit":
                    cause = "attack_unit" if att_owner == PLAYER else "defend_melee"
                elif kind == "melee_city":
                    cause = "attack_city" if att_owner == PLAYER else "defend_melee"
                elif kind == "ranged":
                    cause = "ranged_fire"
                elif kind == "strike":
                    cause = "city_strike"
                else:
                    cause = "other"
                rec.losses[cause] += 1
                rec.loss_killers[_owner_kind(w, killer_owner)] += 1
            kill(victim, killer_owner, killer)

        def _damage_city(city: dict[str, Any], dmg: float, attacker: int, ranged: bool,
                         bombard: bool = False) -> None:
            ranged_ = ranged
            owner = city["owner"]
            if attacker != PLAYER or not (1 <= owner < w.n_major):
                damage_city(city, dmg, attacker, ranged=ranged_, bombard=bombard)
                return
            if bombard:
                kind = "bombard"
            elif ranged_:
                kind = "ranged"
            elif w.medieval and w.tower_adjacent(attacker, city):
                kind = "melee_siege_tower"
            elif w.classical and city.get("wall_hp", 0) > 0 and w.siege_breach(attacker, city):
                kind = "melee_ram_breach"
            else:
                kind = "melee"
            rec.hits[kind] += 1
            wall0, hp0 = int(city.get("wall_hp", 0)), int(city["hp"])
            if city.get("orig_capital"):
                cap = rec.capitals.get(city["id"])
                if cap is None:
                    cap = rec.capitals[city["id"]] = {
                        "owner": int(city["orig_owner"]), "first_hit_turn": int(w.turn),
                        "wall_level_at_first_hit": w.wall_level(city), "wall_hp_at_first_hit": wall0,
                        "hp_at_first_hit": hp0, "strength_at_first_hit": round(w.city_strength(city), 1),
                        "hits": 0, "wall_damage": 0, "city_damage": 0, "min_wall_hp": wall0, "min_hp": hp0,
                    }
            else:
                cap = None
            damage_city(city, dmg, attacker, ranged=ranged_, bombard=bombard)
            dw = max(0, wall0 - int(city.get("wall_hp", 0)))
            dh = max(0, hp0 - int(city["hp"]))
            rec.wall_damage += dw
            rec.city_damage += dh
            if cap is not None:
                cap["hits"] += 1
                cap["wall_damage"] += dw
                cap["city_damage"] += dh
                cap["min_wall_hp"] = min(cap["min_wall_hp"], int(city.get("wall_hp", 0)))
                cap["min_hp"] = min(cap["min_hp"], max(0, int(city["hp"])))

        def _capture_city(new_owner: int, city: dict[str, Any]) -> None:
            if new_owner == PLAYER:
                rec.captures.append({"turn": int(w.turn), "from": _owner_kind(w, city["owner"]),
                                     "ai_capital": bool(city.get("orig_capital")
                                                        and 1 <= int(city["orig_owner"]) < w.n_major)})
            capture(new_owner, city)

        def declare_war_nearest(r: int, c: int) -> int:
            pid = declare(r, c)
            cap = w.players[pid]["capital"]
            cc = w.cities.get(cap) if cap >= 0 else None
            rec.wars.append({
                "turn": int(w.turn), "target": int(pid),
                "capital_wall_level": None if cc is None else w.wall_level(cc),
                "capital_strength": None if cc is None else round(w.city_strength(cc), 1),
            })
            return pid

        w.spawn_unit = spawn_unit
        w.upgrade_unit = upgrade_unit
        w._kill = _kill
        w._melee_unit = _melee_unit
        w._melee_city = _melee_city
        w.ranged_attack = ranged_attack
        w._strike = _strike
        w._damage_city = _damage_city
        w._capture_city = _capture_city
        w.declare_war_nearest = declare_war_nearest


def record_siege_anatomy(env: Civ6EraEnv, policy_fn: Callable[[Mapping[str, np.ndarray]], int], seed: int, *,
                         policy_name: str = "") -> dict[str, Any]:
    """Play one episode of ``env`` from ``seed`` and return the siege anatomy record (diagnostic only)."""
    obs, info = env.reset(seed=seed)  # a fresh World per reset: the hooks see this episode only
    w = env.world
    rec = _Recorder(w)
    tech_keys = [t["key"] for t in w.r.techs]
    done_before = list(w.p["tech_done"])
    techs: list[dict[str, Any]] = []
    at_war = {pid: bool(w.players[pid]["at_war"]) for pid in range(1, w.n_major)}
    war_starts: list[dict[str, Any]] = []
    done = False
    steps = 0
    while not done:
        turn = int(w.turn)
        obs, reward, term, trunc, info = env.step(int(policy_fn(obs)))
        steps += 1
        done = bool(term or trunc)
        for pid, was in at_war.items():
            if not was and w.players[pid]["at_war"]:
                at_war[pid] = True
                by = "player" if any(x["target"] == pid and x["turn"] == turn for x in rec.wars) else "ai"
                cap = w.players[pid]["capital"]
                cc = w.cities.get(cap) if cap >= 0 else None
                war_starts.append({"turn": turn, "with": pid, "declared_by": by,
                                   "capital_wall_level": None if cc is None else w.wall_level(cc),
                                   "capital_strength": None if cc is None else round(w.city_strength(cc), 1)})
        now = w.p["tech_done"]
        if now != done_before:
            for i, (a, b) in enumerate(zip(done_before, now)):
                if b and not a:
                    techs.append({"turn": turn, "tech": tech_keys[i]})
            done_before = list(now)
    m = info["episode_metrics"]
    return {
        "schema": ANATOMY_SCHEMA,
        "diagnostic_only": True,
        "stage": env.stage,
        "difficulty": str(env.config["difficulty"]).lower(),
        "policy": policy_name,
        "seed": int(seed),
        "steps": steps,
        "outcome": {"won": bool(m["won"]), "survived": bool(m["survived"]), "ended_turn": int(env.ended_turn),
                    "reward": float(reward),
                    "captured_enemy_cities": int(m["captured_enemy_cities"]),
                    "captured_ai_capitals": int(m["captured_ai_capitals"]),
                    "units_lost": int(m["units_lost"]), "enemies_killed": int(m["enemies_killed"])},
        "techs": techs,
        "units_trained": dict(sorted(rec.produced.items())),  # produced or bought (every new player unit)
        "units_upgraded": dict(sorted(rec.upgraded.items())),
        "wars": list(rec.wars),  # declared by the player (action 93)
        "war_starts": war_starts,  # any major AI war start (declared by the player or by the AI)
        "hits_on_ai_cities": {k: int(rec.hits.get(k, 0)) for k in
                              ("melee", "melee_ram_breach", "melee_siege_tower", "ranged", "bombard")},
        "wall_damage_dealt": int(rec.wall_damage),
        "city_damage_dealt": int(rec.city_damage),
        "ai_capitals_attacked": [dict(v, city_id=int(k)) for k, v in sorted(rec.capitals.items())],
        "captures": list(rec.captures),
        "losses_by_cause": {k: int(rec.losses.get(k, 0)) for k in LOSS_CAUSES},
        "losses_by_killer": dict(sorted(rec.loss_killers.items())),
    }


def _tech_turn(rec: Mapping[str, Any], key: str) -> str:
    for t in rec["techs"]:
        if t["tech"] == key:
            return f"T{t['turn']}"
    return "—"


def format_anatomy_table(records: Sequence[Mapping[str, Any]]) -> str:
    """Markdown tables: outcome / siege tech & units / damage & capitals / losses, one row per record."""
    out = [("| 시드 | 난이도 | 결과 | 첫 전쟁 시작 (선포 주체, 상대 수도 성벽 단계·방어력) | 공성 기술 (석공·공학·기계·성) "
            "| 훈련(생산·구매) 군단병/공성추/투석기/트레뷰셋/공성탑/중보병 | 업그레이드 |"),
           "|---|---|---|---|---|---|---|"]
    for r in records:
        o = r["outcome"]
        res = f"승리 T{o['ended_turn']}" if o["won"] else ("생존" if o["survived"] else f"패배 T{o['ended_turn']}")
        war = r["war_starts"][0] if r["war_starts"] else None
        war_s = "—" if war is None else (f"T{war['turn']} {'플레이어' if war['declared_by'] == 'player' else 'AI'}"
                                         f" (L{war['capital_wall_level']}·{war['capital_strength']})")
        p = r["units_trained"]
        units = "/".join(str(p.get(k, 0)) for k in
                         ("LEGION", "BATTERING_RAM", "CATAPULT", "TREBUCHET", "SIEGE_TOWER", "MAN_AT_ARMS"))
        up = ", ".join(f"{k}×{v}" for k, v in r["units_upgraded"].items()) or "—"
        techs = " · ".join(_tech_turn(r, k) for k in ("MASONRY", "ENGINEERING", "MACHINERY", "CASTLES"))
        out.append(f"| {r['seed']} | {r['difficulty']} | {res} | {war_s} | {techs} | {units} | {up} |")
    out += ["", ("| 시드 | 난이도 | AI 도시 타격 (근접/공성추/공성탑/원거리/포격) | 성벽 피해 · 도시 피해 "
                 "| 공격한 AI 수도 (첫 타격 턴 · 성벽 단계 · 방어력 · 최저 성벽HP/도시HP) | 점령 (AI 수도) "
                 "| 손실 원인 (유닛 공격/도시 공격/방어/원거리/도시 포격/기타) | 처치자 |"),
            "|---|---|---|---|---|---|---|---|"]
    for r in records:
        h = r["hits_on_ai_cities"]
        hits = "/".join(str(h[k]) for k in ("melee", "melee_ram_breach", "melee_siege_tower", "ranged", "bombard"))
        caps = "; ".join(f"T{c['first_hit_turn']} · L{c['wall_level_at_first_hit']} · {c['strength_at_first_hit']}"
                         f" · {c['min_wall_hp']}/{c['min_hp']}" for c in r["ai_capitals_attacked"]) or "—"
        cap_n = sum(1 for c in r["captures"] if c["ai_capital"])
        loss = "/".join(str(r["losses_by_cause"][k]) for k in LOSS_CAUSES)
        killers = ", ".join(f"{k} {v}" for k, v in r["losses_by_killer"].items()) or "—"
        out.append(f"| {r['seed']} | {r['difficulty']} | {hits} | {r['wall_damage_dealt']} · "
                   f"{r['city_damage_dealt']} | {caps} | {len(r['captures'])} ({cap_n}) | {loss} | {killers} |")
    return "\n".join(out) + "\n"


def fisher_exact_two_sided(a: int, n1: int, b: int, n2: int) -> float:
    """Two-sided Fisher exact p-value for successes ``a``/``n1`` vs ``b``/``n2`` (sum of tables no likelier
    than the observed one; pure Python, no SciPy)."""
    from math import comb

    k, n = a + b, n1 + n2
    total = comb(n, k)

    def prob(x: int) -> float:
        return comb(n1, x) * comb(n2, k - x) / total

    p0 = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, k - n2), min(k, n1) + 1) if prob(x) <= p0 * (1 + 1e-9)))


def summarize_anatomy(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """S13: one row per difficulty (ladder order): capital conquest rate, mean final reward, survival,
    mean siege hits / wall damage / losses, and the Fisher p-value against the next easier difficulty."""
    order = {d: i for i, d in enumerate(DIFFICULTY_CHOICES)}
    by: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        by.setdefault(str(r["difficulty"]), []).append(r)
    rows: list[dict[str, Any]] = []
    for d in sorted(by, key=lambda x: order.get(x, len(order))):
        rs = by[d]
        n = len(rs)
        wins = sum(1 for r in rs if r["outcome"]["captured_ai_capitals"] >= 1)
        row: dict[str, Any] = {
            "difficulty": d, "episodes": n, "capital_conquests": wins,
            "capital_conquest_rate": round(wins / n, 4),
            "mean_reward": round(sum(float(r["outcome"].get("reward", 0.0)) for r in rs) / n, 4),
            "survived": sum(1 for r in rs if r["outcome"]["survived"]),
            "mean_ram_breach_hits": round(sum(r["hits_on_ai_cities"]["melee_ram_breach"] for r in rs) / n, 3),
            "mean_wall_damage": round(sum(r["wall_damage_dealt"] for r in rs) / n, 2),
            "mean_units_lost": round(sum(r["outcome"]["units_lost"] for r in rs) / n, 3),
            "fisher_p_vs_easier": None,
        }
        if rows:
            prev = rows[-1]
            row["fisher_p_vs_easier"] = round(
                fisher_exact_two_sided(prev["capital_conquests"], prev["episodes"], wins, n), 4)
        rows.append(row)
    return rows


def format_anatomy_summary(rows: Sequence[Mapping[str, Any]]) -> str:
    out = ["| 난이도 | 판 | 수도 정복 | 평균 보상 | 생존 | 공성추 돌파 타격 | 성벽 피해 | 손실 | Fisher p (한 단계 쉬운 난이도 대비) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = "—" if r["fisher_p_vs_easier"] is None else f"{r['fisher_p_vs_easier']:.4f}"
        out.append(f"| {r['difficulty']} | {r['episodes']} | {r['capital_conquests']} "
                   f"({100 * r['capital_conquest_rate']:.1f}%) | {r['mean_reward']:+.3f} | {r['survived']} | "
                   f"{r['mean_ram_breach_hits']} | {r['mean_wall_damage']} | {r['mean_units_lost']} | {p} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Siege anatomy (diagnostic only: reads hidden simulator state; "
                                             "never an observation, reward, mask or policy input).")
    ap.add_argument("--stage", default="medieval", choices=("ancient", "classical", "medieval"))
    ap.add_argument("--policy", default="conquest", choices=POLICIES)
    ap.add_argument("--seeds", default="3,6,8,16,29", help="'start:stop' (e.g. 0:10) or '0,3,7'")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--difficulty", default=None, type=str.lower, choices=DIFFICULTY_CHOICES,
                     help="one difficulty (S13)")
    grp.add_argument("--difficulties", default=None,
                     help=f"comma list from {', '.join(DIFFICULTY_CHOICES)} (default prince,king,emperor)")
    ap.add_argument("--summary", action="store_true",
                    help="S13: print only the per-difficulty summary (conquest rate, reward, Fisher p)")
    ap.add_argument("--json", default=None, help="also write the records to this JSON file")
    args = ap.parse_args(argv)
    if args.difficulty is not None:
        diffs = [args.difficulty]
    else:
        diffs = [d.strip().lower() for d in (args.difficulties or "prince,king,emperor").split(",") if d.strip()]
    bad = [d for d in diffs if d not in DIFFICULTY_CHOICES]
    if bad:
        ap.error(f"unknown difficulty {bad[0]!r}")
    seeds = parse_seeds(args.seeds)
    records = []
    for d in diffs:
        env = Civ6EraEnv({"stage": args.stage, "difficulty": d})
        for sd in seeds:
            records.append(record_siege_anatomy(env, builtin_policy(args.policy, sd), sd, policy_name=args.policy))
    records.sort(key=lambda r: (seeds.index(r["seed"]), DIFFICULTY_CHOICES.index(r["difficulty"])))
    if not args.summary:
        sys.stdout.write(format_anatomy_table(records))
        sys.stdout.write("\n")
    sys.stdout.write(format_anatomy_summary(summarize_anatomy(records)))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
