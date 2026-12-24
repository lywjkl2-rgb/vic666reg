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
from itertools import pairwise
from typing import Any

import numpy as np

from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.hexgrid import DIRS, dist
from sim.replay_inspector import POLICIES, builtin_policy, parse_seeds
from sim.rules import DIFFICULTY_CHOICES
from sim.world import IMP_NONE, PLAYER, World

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


def _cause(kind: str, att_owner: int) -> str:
    """Loss cause of a player unit from the combat context (see ``LOSS_CAUSES``)."""
    if kind == "melee_unit":
        return "attack_unit" if att_owner == PLAYER else "defend_melee"
    if kind == "melee_city":
        return "attack_city" if att_owner == PLAYER else "defend_melee"
    if kind == "ranged":
        return "ranged_fire"
    if kind == "strike":
        return "city_strike"
    return "other"


def _combat_units(w: World, owner: int, city: Mapping[str, Any] | None = None, radius: int = 0) -> int:
    """Combat units of ``owner`` (within hex ``radius`` of ``city`` if given). Read only."""
    if city is None:
        return sum(1 for u in w.units_of(owner).values() if w.is_combat(u["type"]))
    r0, c0 = city["r"], city["c"]
    return sum(1 for u in w.units_of(owner).values()
               if w.is_combat(u["type"]) and dist(u["r"], u["c"], r0, c0) <= radius)


class _Recorder:
    """Per-instance method wrappers on one ``World`` (``Civ6EraEnv.reset`` builds a new one each episode)."""

    def __init__(self, w: World) -> None:
        self.w = w
        self.ctx: list[tuple[str, int, int]] = []  # (kind, attacker owner, victim-side owner)
        self.scope: set[int] | None = None  # S15: count only these player unit ids (siege probe army)
        self.begin()
        self._install()

    def begin(self) -> None:
        self.produced: Counter[str] = Counter()
        self.upgraded: Counter[str] = Counter()
        self.losses: Counter[str] = Counter()
        self.hp_lost: Counter[str] = Counter()  # S15: player unit HP lost by cause (a killed unit counts its HP)
        self.killed: set[int] = set()  # S15: player unit ids killed in combat
        self.disbanded = 0  # S15: player units removed at the end of a turn without a combat kill (bankruptcy)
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
        end_turn = w.end_turn

        def spawn_unit(owner: int, ut: int, *a: Any, **k: Any) -> int:
            uid = spawn(owner, ut, *a, **k)
            if owner == PLAYER and uid >= 0:
                rec.produced[w.r.items[ut]["key"]] += 1
            return uid

        def upgrade_unit(u: dict[str, Any]) -> None:
            upgrade(u)
            rec.upgraded[w.r.items[u["type"]]["key"]] += 1

        def _ctx(kind: str, fn: Callable[..., Any], att_owner: int, def_owner: int, *a: Any) -> Any:
            outer = not rec.ctx
            before = {uid: u["hp"] for uid, u in w.units_of(PLAYER).items()
                      if rec.scope is None or uid in rec.scope} if outer else None
            rec.ctx.append((kind, att_owner, def_owner))
            try:
                return fn(*a)
            finally:
                rec.ctx.pop()
                if before is not None:  # S15: HP the player's units lost in this combat (read only)
                    units = w.units
                    lost = sum(max(0, hp - (units[uid]["hp"] if uid in units else 0)) for uid, hp in before.items())
                    if lost:
                        rec.hp_lost[_cause(kind, att_owner)] += lost

        def _melee_unit(att: dict[str, Any], dfn: dict[str, Any]) -> None:
            _ctx("melee_unit", melee_unit, att["owner"], dfn["owner"], att, dfn)

        def _melee_city(att: dict[str, Any], city: dict[str, Any]) -> None:
            _ctx("melee_city", melee_city, att["owner"], city["owner"], att, city)

        def ranged_attack(att: dict[str, Any], tr: int, tc: int) -> None:
            _ctx("ranged", ranged, att["owner"], -1, att, tr, tc)

        def _strike(city: dict[str, Any], target: dict[str, Any]) -> None:
            _ctx("strike", strike, city["owner"], target["owner"], city, target)

        def _kill(victim: dict[str, Any], killer_owner: int, killer: dict[str, Any] | None) -> None:
            if victim["owner"] == PLAYER and (rec.scope is None or victim["id"] in rec.scope):
                rec.killed.add(victim["id"])
                kind, att_owner, _ = rec.ctx[-1] if rec.ctx else ("", -1, -1)
                rec.losses[_cause(kind, att_owner)] += 1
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
                        # S15: armies at the first hit (hidden state, diagnostic only)
                        "ai_army_total_at_first_hit": _combat_units(w, owner),
                        "ai_army_near_at_first_hit": _combat_units(w, owner, city, 3),
                        "player_army_near_at_first_hit": _combat_units(w, PLAYER, city, 3),
                        "peak_player_near": _combat_units(w, PLAYER, city, 3), "exhausted_turn": None,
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

        def end_turn_() -> dict[str, Any]:
            before = [uid for uid in w.units_of(PLAYER) if rec.scope is None or uid in rec.scope]
            out = end_turn()
            units = w.units
            rec.disbanded += sum(1 for uid in before if uid not in units and uid not in rec.killed)
            return out

        w.end_turn = end_turn_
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


def _track_exhaustion(w: World, rec: _Recorder, turn: int) -> None:
    """S15: per attacked AI capital still not taken, the peak number of player combat units within 3 tiles and
    the first turn after the first hit with none left there (``exhausted_turn``). Read only."""
    for cid, cap in rec.capitals.items():
        city = w.cities.get(cid)
        if city is None or city["owner"] == PLAYER or cap["exhausted_turn"] is not None:
            continue
        n = _combat_units(w, PLAYER, city, 3)
        cap["peak_player_near"] = max(cap["peak_player_near"], n)
        if n == 0 and turn > cap["first_hit_turn"]:
            cap["exhausted_turn"] = turn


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
    last_turn = -1
    peak_army = peak_ai = 0
    while not done:
        turn = int(w.turn)
        if turn != last_turn:  # S15: army sizes and attack-force exhaustion (once per turn, read only)
            last_turn = turn
            _track_exhaustion(w, rec, turn)
            peak_army = max(peak_army, _combat_units(w, PLAYER))
            peak_ai = max(peak_ai, max(_combat_units(w, pid) for pid in range(1, w.n_major)))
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
        "hp_lost_by_cause": {k: int(rec.hp_lost.get(k, 0)) for k in LOSS_CAUSES},  # S15
        "disbanded": int(rec.disbanded),  # S15: player units removed at a turn end without a kill (bankruptcy)
        "peak_player_army": int(peak_army),  # S15: most player combat units alive at a turn start
        "peak_ai_army": int(peak_ai),  # S15: most combat units of any one AI major at a turn start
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


# ============================================================ S15 siege probe (diagnostic only)
WHAT_IFS = ("promotion", "pillage", "flanking", "walls200")
PROBE_ARMIES = {
    "A": "TREBUCHET:4,MAN_AT_ARMS:8,SIEGE_TOWER:1",
    "B": "TREBUCHET:3,KNIGHT:6,CROSSBOWMAN:3,SIEGE_TOWER:1",
    "C": "TREBUCHET:4,MAN_AT_ARMS:6,KNIGHT:4,CROSSBOWMAN:4,SIEGE_TOWER:2",
}


def parse_army(spec: str) -> list[tuple[str, int]]:
    """``"TREBUCHET:4,MAN_AT_ARMS:8,SIEGE_TOWER:1"`` (or a ``PROBE_ARMIES`` name) -> [(unit key, count)]."""
    spec = PROBE_ARMIES.get(spec, spec)
    out = []
    for part in spec.split(","):
        key, n = part.split(":")
        out.append((key.strip().upper(), int(n)))
    return out


def _free(w: World, r: int, c: int) -> bool:
    return bool(w.grid.onmap[r, c] and w.passable[w.terrain[r, c]] and w.civ[r, c] < 0 and w.mil[r, c] < 0
                and w.city_at[r, c] < 0)


def _install_what_ifs(w: World, what_if: Sequence[str], counts: Counter[str]) -> None:
    """Probe-only counterfactual rules on ONE World instance (never used by the env / training / evaluation).

    - ``flanking``: Civ6 flanking (+2 per other unit of the attacker's side adjacent to the defending unit,
      melee only) and support (+2 per unit of the defender's side adjacent to it, melee and ranged); unit
      vs unit only (no bonus against or for cities), every owner.
    - ``walls200``: medieval walls hold 200 HP in total (AI cities, at the probe start). Since CONTRACT v0.3.5
      (S16) this is the rule itself, so the switch changes nothing; kept for the S15 comparison.
    ``promotion`` and ``pillage`` are probe-army behaviours (see :func:`siege_probe`).
    """
    if "walls200" in what_if:
        for city in w.cities.values():
            if city["owner"] != PLAYER and "MEDIEVAL_WALLS" in city["bld"]:
                city["walls_hp"] = 200
                city["wall_hp"] = min(200, int(city.get("wall_hp", 0)))
    if "flanking" in what_if:
        bonus: dict[int, float] = {}
        strength, melee_unit, ranged_fn = w.unit_strength, w._melee_unit, w.ranged_attack

        def adjacent(owner: int, r: int, c: int, skip: int) -> int:
            n = 0
            for dr, dc in DIRS:
                mid = int(w.mil[r + dr, c + dc])
                if mid >= 0 and mid != skip and w.units[mid]["owner"] == owner and w.is_combat(w.units[mid]["type"]):
                    n += 1
            return n

        def unit_strength(u: dict[str, Any], defending: bool, vs_owner: int, ranged: bool = False) -> float:
            return strength(u, defending, vs_owner, ranged) + bonus.get(u["id"], 0.0)

        def _melee_unit(att: dict[str, Any], dfn: dict[str, Any]) -> None:
            r, c = dfn["r"], dfn["c"]
            fl = 2.0 * adjacent(att["owner"], r, c, att["id"])
            sp = 2.0 * adjacent(dfn["owner"], r, c, dfn["id"])
            counts["flanking_bonus_total"] += int(fl)
            counts["support_bonus_total"] += int(sp)
            bonus.clear()
            bonus[att["id"]], bonus[dfn["id"]] = fl, sp
            try:
                melee_unit(att, dfn)
            finally:
                bonus.clear()

        def ranged_attack(att: dict[str, Any], tr: int, tc: int) -> None:
            mid = int(w.mil[tr, tc])
            bonus.clear()
            if mid >= 0 and int(w.city_at[tr, tc]) < 0:
                dfn = w.units[mid]
                bonus[dfn["id"]] = 2.0 * adjacent(dfn["owner"], tr, tc, mid)
                counts["support_bonus_total"] += int(bonus[dfn["id"]])
            try:
                ranged_fn(att, tr, tc)
            finally:
                bonus.clear()

        w.unit_strength = unit_strength
        w._melee_unit = _melee_unit
        w.ranged_attack = ranged_attack


def siege_probe(seed: int, *, army: Sequence[tuple[str, int]], start_turn: int = 65, horizon: int = 15,
                difficulty: str = "deity", what_if: Sequence[str] = (),
                cover_upkeep: bool = True) -> dict[str, Any] | None:
    """S15 T60~T65 capital siege probe (diagnostic only; hidden state, scripted, never a training input).

    VIC-Classic plays ``seed`` (stage='medieval') to ``start_turn``; then the nearest AI-major capital is put at
    war with the player and ``army`` is spawned around it (melee/cavalry on ring 1, ranged/bombard on ring 2,
    each SIEGE_TOWER stacked under a ring-1 melee escort). Every turn for ``horizon`` turns the ranged units
    fire at the city, melee units attack it at >= 50 HP (or when the city is at 0 HP) and otherwise
    fortify; then the normal end of turn runs (AI units, city strikes, healing). With ``cover_upkeep`` (default)
    the player's gold is raised to 5000 so the free army's upkeep never triggers bankruptcy disbanding (one
    unit per turn at negative gold); ``cover_upkeep=False`` keeps the S06/S07 probe set-up. ``what_if`` switches on
    probe-only counterfactuals (``WHAT_IFS``): ``promotion`` (a unit that can promote does so instead of acting:
    +1 level, +50 HP -- the existing A_PROMOTE rule), ``pillage`` (a melee unit below 50 HP next to an improved
    tile of the target AI pillages it instead of fortifying: +50 HP, improvement removed -- not a sim rule),
    ``flanking`` and ``walls200`` (see ``_install_what_ifs``). Returns ``None`` if the game ended earlier.
    """
    from sim.world import MK_ATTACK_CITY, MK_CAPTURE_CITY

    bad = [x for x in what_if if x not in WHAT_IFS]
    if bad:
        raise ValueError(f"unknown what-if {bad[0]!r}; expected some of {WHAT_IFS}")
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    pol = builtin_policy("classic", seed)
    obs, _ = env.reset(seed=seed)
    while env.world.turn < start_turn and not env.done:
        obs, *_ = env.step(int(pol(obs)))
    if env.done:
        return None
    w = env.world
    rec = _Recorder(w)
    counts: Counter[str] = Counter()
    _install_what_ifs(w, what_if, counts)
    home = w.cities[w.players[PLAYER]["capital"]]
    pids = [q for q in range(1, w.n_major) if w.players[q]["alive"] and w.players[q]["capital"] >= 0]
    pid = min(pids, key=lambda q: (dist(w.cities[w.players[q]["capital"]]["r"], w.cities[w.players[q]["capital"]]["c"],
                                        home["r"], home["c"]), q))
    tgt = w.cities[w.players[pid]["capital"]]
    w.players[pid]["met"] = True
    w.players[pid]["at_war"] = True
    rows, cols = w.grid.disk(tgt["r"], tgt["c"], 2)
    ring = {k: [(r, c) for r, c in zip(rows.tolist(), cols.tolist()) if dist(r, c, tgt["r"], tgt["c"]) == k]
            for k in (1, 2)}

    def place(ut: int, k: int) -> int:
        for r, c in ring[k]:
            if _free(w, r, c):
                return w.spawn_unit(PLAYER, ut, r, c, near=False)
        return w.spawn_unit(PLAYER, ut, tgt["r"], tgt["c"], near=True, radius=3)

    ids: list[int] = []
    towers: list[int] = []
    n_towers = 0
    for key, n in army:
        ut = w.r.item_by_key[key]
        if ut == w.TOWER:
            n_towers += n
            continue
        for _ in range(n):
            ids.append(place(ut, 2 if w.it_ranged[ut] > 0 else 1))
    ids = [u for u in ids if u >= 0]
    escorts = [u for u in ids if w.it_ranged[w.units[u]["type"]] == 0
               and dist(w.units[u]["r"], w.units[u]["c"], tgt["r"], tgt["c"]) == 1]
    for i in range(n_towers):
        if i < len(escorts):
            e = w.units[escorts[i]]
            towers.append(w.spawn_unit(PLAYER, w.TOWER, e["r"], e["c"], near=False))
        else:
            towers.append(place(w.TOWER, 1))
    ids.sort(key=lambda u: (-w.it_ranged[w.units[u]["type"]], u))
    rec.scope = set(ids) | {x for x in towers if x >= 0}
    # the spawned army is free: cover its upkeep so that bankruptcy disbanding does not thin it out
    gold0 = float(w.p["gold"])
    if cover_upkeep:
        w.p["gold"] = max(gold0, 5000.0)
    start = {
        "wall_level": w.wall_level(tgt), "wall_hp": int(tgt.get("wall_hp", 0)), "city_hp": int(tgt["hp"]),
        "city_max_hp": w.city_max_hp(tgt), "city_strength": round(w.city_strength(tgt), 1),
        "ai_army_total": _combat_units(w, pid), "ai_army_near": _combat_units(w, pid, tgt, 3),
        "player_army": len(ids), "gold": round(gold0, 1),
    }
    took = wall_down = None
    sieged = 0
    pillaged: set[tuple[int, int]] = set()
    t = 0
    for t in range(1, horizon + 1):
        w.refresh_vision()
        for uid in ids:
            u = w.units.get(uid)
            if u is None or tgt["owner"] == PLAYER:
                continue
            if "promotion" in what_if and w.can_promote(u):
                u["lvl"] += 1
                u["hp"] = min(100, u["hp"] + int(w.combat["promotion_heal"]))
                u["mp"] = 0
                u["acted"] = True
                counts["promotions"] += 1
                continue
            if w.it_ranged[u["type"]] > 0:
                if any((x[1], x[2]) == (tgt["r"], tgt["c"]) for x in w.ranged_targets(u)):
                    w.ranged_attack(u, tgt["r"], tgt["c"])
                elif dist(u["r"], u["c"], tgt["r"], tgt["c"]) > 2:
                    w._step_toward(u, tgt["r"], tgt["c"])
                continue
            if dist(u["r"], u["c"], tgt["r"], tgt["c"]) != 1:
                w._step_toward(u, tgt["r"], tgt["c"])
                continue
            if tgt["hp"] <= 0 or u["hp"] >= 50:
                k = w.move_kind(u, tgt["r"], tgt["c"])
                if k in (MK_ATTACK_CITY, MK_CAPTURE_CITY):
                    w.do_move(u, tgt["r"], tgt["c"], k)
                    continue
            if "pillage" in what_if and u["hp"] < 50:
                spot = next(((u["r"] + dr, u["c"] + dc) for dr, dc in ((0, 0),) + tuple(DIRS)
                             if (u["r"] + dr, u["c"] + dc) not in pillaged
                             and int(w.tile_owner[u["r"] + dr, u["c"] + dc]) == pid
                             and int(w.improvement[u["r"] + dr, u["c"] + dc]) != IMP_NONE
                             and int(w.city_at[u["r"] + dr, u["c"] + dc]) < 0), None)
                if spot is not None:
                    pillaged.add(spot)
                    w.improvement[spot] = IMP_NONE
                    w._tile_changed(*spot)
                    u["hp"] = min(100, u["hp"] + 50)
                    u["mp"] = 0
                    u["acted"] = True
                    counts["pillages"] += 1
                    continue
            u["fort"] = True
        if wall_down is None and tgt["walls"] and int(tgt.get("wall_hp", 0)) <= 0:
            wall_down = t
        if tgt["owner"] == PLAYER:
            took = t
            break
        if w.under_siege(tgt):
            sieged += 1
        w.end_turn()
        if tgt["owner"] == PLAYER:
            took = t
            break
    alive = [w.units[u] for u in ids if u in w.units]
    return {
        "schema": ANATOMY_SCHEMA, "diagnostic_only": True, "probe": "siege", "seed": int(seed),
        "difficulty": difficulty, "start_turn": int(start_turn), "horizon": int(horizon),
        "army": [[k, n] for k, n in army], "what_if": sorted(what_if), "target": int(pid), "start": start,
        "taken_turn": took, "wall_down_turn": wall_down, "turns_played": t,
        "under_siege_turns": sieged, "units_lost": len(ids) - len(alive),
        "towers_alive": sum(1 for x in towers if x in w.units),
        "end": {"wall_hp": int(tgt.get("wall_hp", 0)), "city_hp": int(tgt["hp"]),
                "ai_army_near": _combat_units(w, pid, tgt, 3),
                "player_mean_hp": round(sum(u["hp"] for u in alive) / len(alive), 1) if alive else 0.0},
        "losses_by_cause": {k: int(rec.losses.get(k, 0)) for k in LOSS_CAUSES},
        "hp_lost_by_cause": {k: int(rec.hp_lost.get(k, 0)) for k in LOSS_CAUSES},
        "city_damage_dealt": int(rec.city_damage), "wall_damage_dealt": int(rec.wall_damage),
        "what_if_counts": dict(sorted(counts.items())), "cover_upkeep": bool(cover_upkeep),
        "disbanded": int(rec.disbanded),  # removed at a turn end without a combat kill (bankruptcy)
    }


def summarize_probe(records: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Capture count, wall-down count, mean losses and HP lost by cause over the probe seeds."""
    rs = [r for r in records if r is not None]
    n = len(rs) or 1
    caps = sorted(r["taken_turn"] for r in rs if r["taken_turn"] is not None)
    return {
        "episodes": len(rs), "captured": len(caps), "taken_turns": caps,
        "wall_down": sum(1 for r in rs if r["wall_down_turn"] is not None),
        "mean_units_lost": round(sum(r["units_lost"] for r in rs) / n, 2),
        "mean_disbanded": round(sum(r["disbanded"] for r in rs) / n, 2),
        "mean_end_city_hp": round(sum(r["end"]["city_hp"] for r in rs) / n, 1),
        "mean_end_wall_hp": round(sum(r["end"]["wall_hp"] for r in rs) / n, 1),
        "mean_ai_army_near_start": round(sum(r["start"]["ai_army_near"] for r in rs) / n, 2),
        "mean_ai_army_total_start": round(sum(r["start"]["ai_army_total"] for r in rs) / n, 2),
        "wall_levels": dict(sorted(Counter(r["start"]["wall_level"] for r in rs).items())),
        "hp_lost_by_cause": {k: round(sum(r["hp_lost_by_cause"][k] for r in rs) / n, 1) for k in LOSS_CAUSES},
        "under_siege_share": round(sum(r["under_siege_turns"] for r in rs) / max(1, sum(r["turns_played"] for r in rs)), 3),
    }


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
    ap.add_argument("--probe", default=None,
                    help="S15: capital siege probe instead of full episodes; army 'KEY:n,...' or A/B/C "
                         f"({'; '.join(f'{k}={v}' for k, v in PROBE_ARMIES.items())}); VIC-Classic plays to "
                         "--probe-turn, --difficulty defaults to deity")
    ap.add_argument("--probe-turn", type=int, default=65)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--what-if", default="", help=f"S15 probe-only counterfactuals, comma list of {WHAT_IFS}")
    ap.add_argument("--no-cover-upkeep", action="store_true",
                    help="S15 probe: keep the player's gold (bankruptcy may disband the free army, S06/S07 set-up)")
    ap.add_argument("--cliff", action="store_true",
                    help="S19: hp75/hp100/hp125/hp150/contact cliff physics (medieval, conquest-built starts, "
                         "--difficulty defaults to prince)")
    ap.add_argument("--cliff-n", type=int, default=25, help="S19: starts per cliff point")
    ap.add_argument("--cliff-seed-start", type=int, default=1_400_000)
    ap.add_argument("--cliff-max-seeds", type=int, default=800)
    ap.add_argument("--cliff-horizon", type=int, default=30)
    ap.add_argument("--random-repeats", type=int, default=10)
    ap.add_argument("--cliff-set", default="hp", choices=("hp", "countdown", "assembly"),
                    help="S20: hp = S19 hp75..contact ladder; countdown = k=1,2,4,8 turns before the conquest "
                         "line's capture; assembly = contact vs the public assembled start vs hp150")
    ap.add_argument("--assembly-min-units", type=int, default=4)
    ap.add_argument("--assembly-max-dist", type=int, default=2)
    ap.add_argument("--tower-probe", action="store_true",
                    help="S23: siege tower / ram / trebuchet breach probe on the medieval-walls (level 2) public "
                         "assembly starts of --seeds (--difficulty defaults to emperor)")
    ap.add_argument("--breach-base", type=int, default=6, help="S23: MAN_AT_ARMS spawned on ring 1")
    ap.add_argument("--breach-horizon", type=int, default=15)
    ap.add_argument("--yield-json", default=None,
                    help="S22: also write the collection yield per pool (seeds tried, hits, hit seeds) to this file")
    ap.add_argument("--gate-anatomy", action="store_true",
                    help="S34: read-only Gate ladder anatomy (--difficulty king = Gate-H [default], prince = Gate-G, "
                         "emperor = Gate-I [S36]): "
                         "wall / siege-train start physics, burst vs sustained wins, SIL fit, legacy vs v0.4 cut")
    ap.add_argument("--gate-n-tr", type=int, default=64, help="S34: starts per training-band pool")
    ap.add_argument("--gate-n-va", type=int, default=32, help="S34: starts per validation-band pool")
    ap.add_argument("--gate-pools", default=None, help="S34: comma list of cd,hp150,assembly,contact (default all)")
    ap.add_argument("--gate-policies", default=",".join(GATE_POLICIES))
    ap.add_argument("--gate-layouts", default="legacy,bundle", help="S34: comma list of legacy,bundle")
    ap.add_argument("--gate-repeats", type=int, default=4, help="S34: seeds per start for random / epsNN")
    ap.add_argument("--gate-max-seeds", type=int, default=None, help="S34: override the Gate seed budget per pool")
    ap.add_argument("--gate-keep-runs", action="store_true", help="S34: keep per-run records in --json")
    ap.add_argument("--gate-extra-limits", default=None,
                    help="S34: extra relay deadlines per stage, e.g. 'assembly:30,38;contact:38' (Gate one always)")
    ap.add_argument("--jobs", type=int, default=1, help="S34: processes for --gate-anatomy (same result)")
    ap.add_argument("--tactical-geometry", action="store_true",
                    help="S35: H39 tactical geometry (CAPTURE_CAP, MELEE_ADJ, ranged, march by distance, ping-pong, "
                         "a1..a6) of --gate-policies on one Gate stage (--difficulty prince [default] or king)")
    ap.add_argument("--tactics-stage", default="k8", help="S35: Gate stage label (k1..k8, hp150, assembly, contact)")
    ap.add_argument("--tactics-layout", default="legacy", choices=("legacy", "bundle"))
    ap.add_argument("--assembly-failures", action="store_true",
                    help="S35: also decompose the failures of each policy by primary cause (with --what-ifs arms)")
    ap.add_argument("--what-ifs", default="none",
                    help=f"S35: comma list of {WHAT_IF_ARMS + L2_WHAT_IFS} (counterfactual probes)")
    ap.add_argument("--l2-whatif", action="store_true",
                    help=f"S36: R18 / R16 counterfactual sensitivity ({', '.join(L2_ARMS)}) on prince k8, king "
                         "assembly (Gate seed bands) and deity full episodes")
    ap.add_argument("--l2-scenarios", default=",".join(L2_SCENARIOS),
                    help=f"S36: comma list of {', '.join(L2_SCENARIOS)}")
    ap.add_argument("--l2-arms", default=",".join(L2_ARMS))
    ap.add_argument("--l2-relay-policies", default="conquest,eps25")
    ap.add_argument("--l2-deity-policies", default="conquest,classic")
    ap.add_argument("--l2-deity-seeds", default="0:30", help="S36: deity full-episode seeds ('start:stop' or list)")
    ap.add_argument("--failure-split", action="store_true",
                    help="S37: k8 failure split (vanguard burn-out vs follow-up stall) of --gate-policies on "
                         "--tactics-stage (--difficulty prince [default], king or emperor), with the S35 tactics table")
    ap.add_argument("--v05-gate-table", action="store_true",
                    help="S37: CONTRACT v0.5 (R16 + R18) impact on the Gate-G / H / I pass lines (none vs "
                         "l2_v05_bundle)")
    ap.add_argument("--v05-stages", default=",".join(f"{d}/{s}" for d, s in V05_GATE_STAGES),
                    help="S37: comma list of difficulty/stage")
    ap.add_argument("--v05-policies", default="conquest,eps25")
    ap.add_argument("--v05-max-seeds", default="", help="S37: per-difficulty budget override, e.g. 'emperor:4200'")
    ap.add_argument("--v05-sizes-from-gate-n", dest="v05_gate_sizes", action="store_false",
                    help="S37: use --gate-n-tr / --gate-n-va for every difficulty (default: prince / king 64 / 32, "
                         "emperor 32 / 16)")
    ap.add_argument("--contact-anatomy", action="store_true",
                    help="S39: read-only prince contact anatomy (start walls / distance / siege train / melee vs "
                         "defenders, baselines with h = win / theta, S37 split, S35 causes and tactics, strata, "
                         "minimum condition) next to k8 and assembly; sizes from --gate-n-tr / --gate-n-va")
    ap.add_argument("--contact-stages", default=",".join(CONTACT_STAGES),
                    help="S39: comma list of Gate stages (default k8,assembly,contact)")
    ap.add_argument("--horizon-whatif", action="store_true",
                    help="S40: read-only Gate-H (king) contact table next to prince (S39 tables per difficulty) and "
                         "the CONTRACT v0.5 horizon filter what-if (turn <= 80 - limit + 1) on the assembly / "
                         "contact pools: gate / full / short split, seed yield, measured filtered pools, pass line")
    ap.add_argument("--horizon-difficulties", default=",".join(HORIZON_DIFFICULTIES),
                    help="S40: comma list of Gate difficulties (first = the comparison base)")
    ap.add_argument("--horizon-no-measure", action="store_true",
                    help="S40: skip the measured filtered pools (re-filter + yield estimate only)")
    ap.add_argument("--pool-cache", default=None, metavar="PATH",
                    help="S41: store the collected Gate pools in PATH (.gz = gzip) and reuse them on the next run "
                         "(--gate-anatomy, --failure-split, --v05-gate-table, --contact-anatomy, --horizon-whatif, "
                         "--v05-horizon-table); the output is the same with or without it")
    ap.add_argument("--v05-max-turn", default="79",
                    help="S41: --v05-gate-table pool search cap: an int, 'pool:turn,...' (others 79) or 'horizon' "
                         "(80 - limit + 1 per non-countdown stage)")
    ap.add_argument("--v05-horizon-table", action="store_true",
                    help="S41: read-only CONTRACT v0.5 (R16 + R18) x horizon filter (max_turn 80 - limit + 1) pass "
                         "line table on --v05-horizon-stages of --difficulty (default king), sizes --gate-n-tr / "
                         "--gate-n-va")
    ap.add_argument("--v05-horizon-stages", default=",".join(V05_HORIZON_STAGES))
    ap.add_argument("--v05-horizon-policies", default=",".join(V05_HORIZON_POLICIES))
    ap.add_argument("--v05-wall-strata", action="store_true",
                    help="S42: with --v05-horizon-table, add the start-wall strata (wall_standing / wall_open) games, "
                         "wins and win rate per cell (opt-in; without it the report is the S41 one)")
    ap.add_argument("--render-from", default=None, metavar="JSON",
                    help="S42: read-only re-render of the Markdown tables of a saved --json report (.gz ok) without "
                         "collecting or playing; schemas: " + ", ".join(RENDER_SCHEMAS) + ". Other options are ignored")
    args = ap.parse_args(argv)
    if args.render_from is not None:
        return _render_main(args)
    if args.v05_horizon_table:
        return _v05_horizon_main(args)
    if args.horizon_whatif:
        return _horizon_main(args)
    if args.contact_anatomy:
        return _contact_main(args)
    if args.v05_gate_table:
        return _v05_main(args)
    if args.failure_split:
        return _split_main(args)
    if args.l2_whatif:
        return _l2_main(args)
    if args.tactical_geometry:
        return _tactics_main(args)
    if args.gate_anatomy:
        return _gate_main(args)
    if args.cliff:
        return _cliff_main(args)
    if args.tower_probe:
        return _tower_main(args)
    if args.probe is not None:
        return _probe_main(args)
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
        env = Civ6EraEnv({"stage": args.stage, "difficulty": d, **LEGACY_OBS_LAYOUTS})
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


def format_probe_summary(label: str, summ: Mapping[str, Any]) -> str:
    h = summ["hp_lost_by_cause"]
    return (f"| {label} | {summ['captured']}/{summ['episodes']} | {summ['taken_turns']} | "
            f"{summ['wall_down']}/{summ['episodes']} | {summ['mean_units_lost']} | {summ['mean_disbanded']} | "
            f"{summ['mean_end_wall_hp']} / {summ['mean_end_city_hp']} | {summ['mean_ai_army_near_start']} / "
            f"{summ['mean_ai_army_total_start']} | " + "/".join(f"{h[k]:.0f}" for k in LOSS_CAUSES) + " |")


PROBE_HEADER = ("| 설정 | 함락 | 함락 턴 | 성벽 붕괴 | 평균 손실 | 파산 해산 | 종료 성벽/도시 HP | AI 군 (수도 3칸/전체) "
                "| 잃은 HP (유닛 공격/도시 공격/방어/원거리/도시 포격/기타) |\n"
                "|---|---|---|---|---|---|---|---|---|\n")


def _probe_main(args: argparse.Namespace) -> int:
    army = parse_army(args.probe)
    what_if = tuple(x.strip() for x in args.what_if.split(",") if x.strip())
    bad = [x for x in what_if if x not in WHAT_IFS]
    if bad:
        raise SystemExit(f"unknown --what-if {bad[0]!r}; expected some of {WHAT_IFS}")
    diff = args.difficulty or "deity"
    seeds = parse_seeds(args.seeds)
    recs = [siege_probe(sd, army=army, start_turn=args.probe_turn, horizon=args.horizon, difficulty=diff,
                        what_if=what_if, cover_upkeep=not args.no_cover_upkeep) for sd in seeds]
    label = f"{diff} T{args.probe_turn} {args.probe}" + (f" +{'+'.join(what_if)}" if what_if else "")
    sys.stdout.write(PROBE_HEADER + format_probe_summary(label, summarize_probe(recs)) + "\n")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(recs, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


# ---------------------------------------------------------------- S19: hp75 -> contact cliff physics
CLIFF_SCHEMA = "vic666reg.hp_cliff/1"
CLIFF_POINTS: tuple[int | None, ...] = (75, 100, 125, 150, None)  # max_known_hp of the reverse-curriculum pools
CLIFF_WINDOWS = (10, 14, 18, 22, 30)  # relay_max_turns used by the Gate-D/E/F ladders, and the 30-turn cap
BOMBARD_UNITS = ("CATAPULT", "TREBUCHET")


def cliff_label(point: int | None) -> str:
    return "contact" if point is None else f"hp{point}"


def collect_cliff_snapshots(*, difficulty: str = "prince", n: int = 25, seed_start: int = 1_400_000,
                            max_seeds: int = 800, points: Sequence[int | None] = CLIFF_POINTS,
                            max_turn: int = 79, min_units: int = 2, max_dist: int = 3,
                            stats: dict[str, Any] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Reverse-curriculum starts exactly as ``python -m rl.relay --target siege_contact --policies conquest
    --max-known-hp <t>`` builds them (medieval, ``max_turn=79``, live and in-horizon only), one ladder pass per
    seed (``play_to_siege_ladder`` is byte-identical to per-threshold ``play_to_siege_contact``).

    Returns ``{"hp75": [...], ..., "contact": [...]}`` with up to ``n`` snapshots each (seeds ascending).

    S22: if ``stats`` is a dict it receives the collection yield per label (``_yield_stats``); the snapshots are
    unchanged."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.snapshot_pool import play_to_siege_ladder

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    out: dict[int | None, list[dict[str, Any]]] = {t: [] for t in points}
    tally = {cliff_label(t): _YieldTally(seed_start) for t in points}
    for seed in range(seed_start, seed_start + max_seeds):
        pending = [t for t in points if len(out[t]) < n]
        if not pending:
            break
        hits = play_to_siege_ladder(env, VICClassicConquestPolicy().select_action, seed, thresholds=pending,
                                    max_turn=max_turn, min_units=min_units, max_dist=max_dist)
        for t in pending:
            snap = hits.get(t)
            ok = snap is not None and not snap["decision"]["done"] and snap["turn"] < int(env.max_turns)
            tally[cliff_label(t)].add(seed, snap["turn"] if ok and snap is not None else None)
            if ok and snap is not None:
                out[t].append(snap)
    if stats is not None:
        stats.update({k: v.as_dict() for k, v in tally.items()})
    return {cliff_label(t): v for t, v in out.items()}


def collect_countdown_snapshots(*, difficulty: str = "prince", n: int = 25, seed_start: int = 1_400_000,
                                max_seeds: int = 800, ks: Sequence[int] = (1, 2, 4, 8),
                                max_turn: int = 79, stats: dict[str, Any] | None = None,
                                ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[int]]]:
    """S20: ``play_to_capture_countdown`` starts of the conquest line (medieval) -> ``({"k1": [...], ...},
    {"k1": [captured city id, ...], ...})``, up to ``n`` per ``k`` (seeds ascending, ``max_turn=79``).

    S22: if ``stats`` is a dict it receives the yield per ``k`` label and ``"capture"`` (seeds whose conquest
    line took an AI capital by ``max_turn``, with the capture turn)."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.snapshot_pool import play_to_capture_countdown

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    snaps: dict[int, list[dict[str, Any]]] = {int(k): [] for k in ks}
    cids: dict[int, list[int]] = {int(k): [] for k in ks}
    tally = {f"k{k}": _YieldTally(seed_start) for k in snaps}
    tally["capture"] = _YieldTally(seed_start)
    for seed in range(seed_start, seed_start + max_seeds):
        if all(len(v) >= n for v in snaps.values()):
            break
        info: dict[str, Any] = {}
        out = play_to_capture_countdown(env, VICClassicConquestPolicy().select_action, seed,
                                        turns_before_capture=ks, max_turn=max_turn, info=info)
        tally["capture"].add(seed, info.get("capture_turn"))
        for k, snap in out.items():
            if len(snaps[k]) >= n:
                continue
            tally[f"k{k}"].add(seed, None if snap is None else snap["turn"])
            if snap is None:
                continue
            snaps[k].append(snap)
            cids[k].append(int(info["city_id"]))
    if stats is not None:
        stats.update({k: v.as_dict() for k, v in tally.items()})
    return {f"k{k}": v for k, v in snaps.items()}, {f"k{k}": v for k, v in cids.items()}


class _YieldTally:
    """S22: seeds played while a pool was still collecting, and the seeds (with turns) that produced a start."""

    def __init__(self, seed_start: int) -> None:
        self.seed_start = int(seed_start)
        self.tried = 0
        self.hit_seeds: list[int] = []
        self.hit_turns: list[int] = []

    def add(self, seed: int, turn: int | None) -> None:
        self.tried += 1
        if turn is not None:
            self.hit_seeds.append(int(seed))
            self.hit_turns.append(int(turn))

    def as_dict(self) -> dict[str, Any]:
        hits = len(self.hit_seeds)
        return {"seed_start": self.seed_start, "seeds_tried": self.tried, "hits": hits,
                "yield": round(hits / self.tried, 4) if self.tried else None,
                "hit_seeds": list(self.hit_seeds), "turn_mean": _mean(self.hit_turns)}


def seeds_needed(rate: float | None, n: int, *, confidence: float = 0.95) -> int | None:
    """S22 budget helper: smallest ``m`` with :math:`P(\\mathrm{Bin}(m, p) \\ge n) \\ge` ``confidence``
    (``None`` when ``rate`` is 0 or unknown)."""
    if not rate or rate <= 0:
        return None
    p = min(1.0, float(rate))
    m = n
    while True:
        # P(X >= n) = 1 - sum_{i<n} C(m,i) p^i (1-p)^(m-i), computed with a running term
        term = (1.0 - p) ** m
        cdf = 0.0
        for i in range(n):
            cdf += term
            term *= (m - i) / (i + 1) * p / (1.0 - p) if p < 1.0 else 0.0
        if 1.0 - cdf >= confidence:
            return m
        m += 1


def _unit_key(w: World, u: Mapping[str, Any]) -> str:
    return str(w.r.items[u["type"]]["key"])


def cliff_state(w: World, point: int | None, *, min_units: int = 2, max_dist: int = 3,
                city_id: int | None = None) -> dict[str, Any] | None:
    """Physics of a cliff start (DIAGNOSTIC ONLY: reads the target capital's true HP and the AI's units).

    The target is the capital that made the start a ``siege_contact`` start (public ``known_cities`` memory,
    same bound); everything else is hidden state for the developer report. S20: ``min_units`` / ``max_dist``
    select the contact condition (assembly starts), and ``city_id`` names the target directly (capture-countdown
    starts, where the player may not have reached contact yet; ``known_hp`` is then ``None`` if unseen)."""
    from sim.snapshot_pool import siege_contact
    from sim.world import UNIT_CLASS_CAVALRY, UNIT_CLASS_MELEE

    if city_id is None:
        hit = siege_contact(w, min_units, max_dist, point)
        if hit is None:
            return None
        cid = int(hit["city_id"])
    else:
        cid = int(city_id)
        if cid not in w.cities:
            return None
    city = w.cities[cid]
    kc = w.known_cities.get(cid)
    r0, c0 = city["r"], city["c"]
    own = [u for u in w.units_of(PLAYER).values() if w.is_combat(u["type"])]
    near = [u for u in own if dist(u["r"], u["c"], r0, c0) <= 3]
    melee_adj = [u for u in own if dist(u["r"], u["c"], r0, c0) == 1
                 and w.it_class[u["type"]] in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY)]
    support = Counter(_unit_key(w, u) for u in w.units_of(PLAYER).values()
                      if dist(u["r"], u["c"], r0, c0) <= 3)
    owned = Counter(_unit_key(w, u) for u in w.units_of(PLAYER).values())
    owner = int(city["owner"])
    return {
        "city_id": cid,
        "target": owner,
        "turn": int(w.turn),
        "known_hp": None if kc is None else float(kc["hp"]),
        "city_hp": int(city["hp"]),
        "wall_hp": int(city.get("wall_hp", 0)),
        "total_hp": int(w.city_total_hp(city)),
        "max_total_hp": int(w.city_max_hp(city)),
        "wall_level": int(w.wall_level(city)),
        "under_siege": bool(w.under_siege(city)),
        "own_combat_r3": len(near),
        "own_combat_total": len(own),
        "own_melee_adjacent": len(melee_adj),
        "own_hp_r3": int(sum(int(u["hp"]) for u in near)),
        "siege_tower_r3": int(support.get("SIEGE_TOWER", 0)),
        "ram_r3": int(support.get("BATTERING_RAM", 0)),
        "bombard_r3": int(sum(support.get(k, 0) for k in BOMBARD_UNITS)),
        "catapult_r3": int(support.get("CATAPULT", 0)),
        "wall_max_hp": int(city.get("walls_hp", 0)) if city.get("walls") else 0,
        "ram_owned": int(owned.get("BATTERING_RAM", 0)),
        "catapult_owned": int(owned.get("CATAPULT", 0)),
        "siege_tower_owned": int(owned.get("SIEGE_TOWER", 0)),
        "ai_combat_r3": _combat_units(w, owner, city, 3),
        "ai_combat_total": _combat_units(w, owner),
    }


def cliff_rollout(env: Civ6EraEnv, snap: Mapping[str, Any], policy_fn: Callable[[Mapping[str, np.ndarray]], int],
                  point: int | None, *, horizon: int = 30, min_units: int = 2, max_dist: int = 3,
                  city_id: int | None = None) -> dict[str, Any] | None:
    """Load ``snap`` and play ``policy_fn`` for at most ``horizon`` turns (or to the episode end).

    Records the target capital's fall (owner -> player, or razed) and its HP budget: damage the player dealt
    (city / wall HP), damage from others, and end-of-turn regeneration. Read-only: per-instance wrappers call
    the original ``_damage_city`` / ``_heal_city`` with the same arguments and draw no random numbers, so the
    trajectory is identical with or without them."""
    obs, _ = env.load_snapshot(dict(snap))
    w = env.world
    st = cliff_state(w, point, min_units=min_units, max_dist=max_dist, city_id=city_id)
    if st is None:
        return None
    cid, t0 = st["city_id"], int(w.turn)
    acc = Counter()
    orig_damage, orig_heal = w._damage_city, w._heal_city

    def damage(city: dict[str, Any], dmg: float, attacker: int, *args: Any, **kw: Any) -> None:
        if city["id"] != cid:
            return orig_damage(city, dmg, attacker, *args, **kw)
        hp0, wall0 = int(city["hp"]), int(city.get("wall_hp", 0))
        orig_damage(city, dmg, attacker, *args, **kw)
        who = "player" if attacker == PLAYER else "other"
        acc[f"{who}_city_dmg"] += hp0 - int(city["hp"])
        acc[f"{who}_wall_dmg"] += wall0 - int(city.get("wall_hp", 0))
        acc[f"{who}_hits"] += 1

    def heal(city: dict[str, Any]) -> None:
        if city["id"] != cid:
            return orig_heal(city)
        hp0, wall0 = int(city["hp"]), int(city.get("wall_hp", 0))
        sieged = w.medieval and w.under_siege(city)
        orig_heal(city)
        acc["city_heal"] += int(city["hp"]) - hp0
        acc["wall_heal"] += int(city.get("wall_hp", 0)) - wall0
        acc["heal_turns"] += 1
        acc["sieged_turns"] += int(sieged)

    w._damage_city, w._heal_city = damage, heal  # type: ignore[method-assign]
    fell_turn: int | None = None
    hp_by_turn = [st["total_hp"]]
    last_turn = t0
    try:
        while not env.done and w.turn - t0 < horizon:
            obs, *_ = env.step(int(policy_fn(obs)))
            city = w.cities.get(cid)
            if city is None or int(city["owner"]) != st["target"]:  # taken (or razed / lost to someone else)
                fell_turn = int(w.turn) - t0
                break
            if w.turn != last_turn:
                hp_by_turn.append(int(w.city_total_hp(city)))
                last_turn = int(w.turn)
    finally:
        del w._damage_city, w._heal_city
    city = w.cities.get(cid)
    taken = city is not None and int(city["owner"]) == PLAYER
    elapsed = max(1, int(w.turn) - t0 + (1 if taken else 0))
    return {
        **st,
        "fell": bool(taken),
        "fell_turn": fell_turn if taken else None,
        "turns_played": int(w.turn) - t0,
        "remaining_turns": int(env.max_turns) - t0 + 1,
        "end_total_hp": None if taken or city is None else int(w.city_total_hp(city)),
        "end_wall_hp": None if taken or city is None else int(city.get("wall_hp", 0)),
        "player_city_dmg": int(acc["player_city_dmg"]),
        "player_wall_dmg": int(acc["player_wall_dmg"]),
        "player_hits": int(acc["player_hits"]),
        "other_dmg": int(acc["other_city_dmg"] + acc["other_wall_dmg"]),
        "city_heal": int(acc["city_heal"]),
        "wall_heal": int(acc["wall_heal"]),
        "heal_turns": int(acc["heal_turns"]),
        "sieged_turns": int(acc["sieged_turns"]),
        "dmg_per_turn": round((acc["player_city_dmg"] + acc["player_wall_dmg"]) / elapsed, 3),
        "heal_per_turn": round((acc["city_heal"] + acc["wall_heal"]) / elapsed, 3),
        "hp_by_turn": hp_by_turn,
    }


def _mean(xs: Sequence[float]) -> float | None:
    return round(float(np.mean(xs)), 3) if xs else None


def _median(xs: Sequence[float]) -> float | None:
    return round(float(np.median(xs)), 3) if xs else None


def _elapsed(r: Mapping[str, Any]) -> int:
    """Turns over which ``cliff_rollout`` averaged its per-turn rates (same definition)."""
    return max(1, int(r["turns_played"]) + (1 if r["fell"] else 0))


def _walls_down(r: Mapping[str, Any]) -> bool:
    """Walls broken during the rollout (or the city fell, which resets them): last wall HP of the target 0."""
    return bool(r["fell"]) or int(r.get("end_wall_hp") or 0) == 0


def summarize_cliff(starts: Sequence[Mapping[str, Any]], runs: Mapping[str, Sequence[Mapping[str, Any]]],
                    *, windows: Sequence[int] = CLIFF_WINDOWS) -> dict[str, Any]:
    """Per-point start physics (``starts``: ``cliff_state`` dicts) and per-policy outcome rows."""
    def frac(xs: Sequence[bool]) -> float | None:
        return round(sum(1 for x in xs if x) / len(xs), 4) if xs else None

    phys = {
        "n": len(starts),
        "turn_mean": _mean([s["turn"] for s in starts]),
        "remaining_turns_mean": _mean([80 - s["turn"] + 1 for s in starts]),
        "known_hp_mean": _mean([s["known_hp"] for s in starts if s["known_hp"] is not None]),
        "known_rate": frac([s["known_hp"] is not None for s in starts]),
        "total_hp_mean": _mean([s["total_hp"] for s in starts]),
        "total_hp_median": _median([s["total_hp"] for s in starts]),
        "city_hp_mean": _mean([s["city_hp"] for s in starts]),
        "wall_hp_mean": _mean([s["wall_hp"] for s in starts]),
        "walls_standing_rate": frac([s["wall_hp"] > 0 for s in starts]),
        "medieval_walls_rate": frac([s["wall_level"] >= 2 for s in starts]),
        "known_vs_true_gap_mean": _mean([s["total_hp"] - s["known_hp"] for s in starts
                                         if s["known_hp"] is not None]),
        "own_combat_r3_mean": _mean([s["own_combat_r3"] for s in starts]),
        "own_melee_adjacent_mean": _mean([s["own_melee_adjacent"] for s in starts]),
        "under_siege_rate": frac([s["under_siege"] for s in starts]),
        "siege_tower_rate": frac([s["siege_tower_r3"] > 0 for s in starts]),
        "bombard_rate": frac([s["bombard_r3"] > 0 for s in starts]),
        # S21 (king: ancient capital walls from T35) -- additive keys
        "walls_built_rate": frac([s.get("wall_level", 0) >= 1 for s in starts]),
        "wall_max_hp_mean": _mean([s.get("wall_max_hp", 0) for s in starts]),
        "ram_rate": frac([s.get("ram_r3", 0) > 0 for s in starts]),
        "catapult_rate": frac([s.get("catapult_r3", 0) > 0 for s in starts]),
        "ram_owned_rate": frac([s.get("ram_owned", 0) > 0 for s in starts]),
        "catapult_owned_rate": frac([s.get("catapult_owned", 0) > 0 for s in starts]),
        # S22 (emperor: medieval walls ignore rams, only an adjacent siege tower lifts melee) -- additive keys
        "siege_tower_owned_rate": frac([s.get("siege_tower_owned", 0) > 0 for s in starts]),
        "ai_combat_r3_mean": _mean([s["ai_combat_r3"] for s in starts]),
        "ai_combat_total_mean": _mean([s["ai_combat_total"] for s in starts]),
    }
    pol: dict[str, Any] = {}
    for name, rs in runs.items():
        rs = [r for r in rs if r is not None]
        fell = [r for r in rs if r["fell"]]
        pol[name] = {
            "runs": len(rs),
            "fell": len(fell),
            "fall_rate": frac([r["fell"] for r in rs]),
            "fall_within": {str(k): frac([r["fell"] and r["fell_turn"] is not None and r["fell_turn"] <= k
                                          for r in rs]) for k in windows},
            "fall_turn_median": _median([r["fell_turn"] for r in fell if r["fell_turn"] is not None]),
            "dmg_per_turn_mean": _mean([r["dmg_per_turn"] for r in rs]),
            "heal_per_turn_mean": _mean([r["heal_per_turn"] for r in rs]),
            "net_per_turn_mean": _mean([r["dmg_per_turn"] - r["heal_per_turn"] for r in rs]),
            # S21: wall / city split of the per-turn ledger (additive keys)
            "wall_dmg_per_turn_mean": _mean([r["player_wall_dmg"] / _elapsed(r) for r in rs]),
            "city_dmg_per_turn_mean": _mean([r["player_city_dmg"] / _elapsed(r) for r in rs]),
            "wall_heal_per_turn_mean": _mean([r["wall_heal"] / _elapsed(r) for r in rs]),
            "walls_down_rate": frac([_walls_down(r) for r in rs if r.get("wall_max_hp", 0) > 0]),
            "sieged_turn_share": (round(sum(r["sieged_turns"] for r in rs) / max(1, sum(r["heal_turns"] for r in rs)), 4)
                                  if rs else None),
            "fall_rate_by_start": {
                "melee_adjacent>=1": frac([r["fell"] for r in rs if r["own_melee_adjacent"] >= 1]),
                "melee_adjacent=0": frac([r["fell"] for r in rs if r["own_melee_adjacent"] == 0]),
                "under_siege": frac([r["fell"] for r in rs if r["under_siege"]]),
                "not_under_siege": frac([r["fell"] for r in rs if not r["under_siege"]]),
                "own_r3>=4": frac([r["fell"] for r in rs if r["own_combat_r3"] >= 4]),
                "own_r3<4": frac([r["fell"] for r in rs if r["own_combat_r3"] < 4]),
            },
            "wall_dmg_share": (round(sum(r["player_wall_dmg"] for r in rs)
                                     / max(1, sum(r["player_wall_dmg"] + r["player_city_dmg"] for r in rs)), 4)
                               if rs else None),
        }
    return {"schema": CLIFF_SCHEMA, "physics": phys, "policies": pol}


def run_cliff(snaps: Mapping[str, Sequence[Mapping[str, Any]]], *, difficulty: str = "prince",
              random_repeats: int = 10, horizon: int = 30,
              specs: Mapping[str, Mapping[str, Any]] | None = None,
              targets: Mapping[str, Sequence[int | None]] | None = None) -> dict[str, Any]:
    """``collect_cliff_snapshots`` output -> ``{label: summarize_cliff(...)}`` with VIC-Random (``random_repeats``
    seeds per start) and VIC-Classic conquest (one deterministic run per start).

    S20: ``specs[label]`` may give ``point`` / ``min_units`` / ``max_dist`` for labels that are not ``hpN`` /
    ``contact`` (e.g. an assembly pool), and ``targets[label]`` the target city id per snapshot (capture
    countdown)."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.random_agent import VICRandomPolicy

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    out: dict[str, Any] = {}
    for label, pool in snaps.items():
        spec = dict((specs or {}).get(label) or {})
        point = spec.pop("point") if "point" in spec else (int(label[2:]) if label.startswith("hp") else None)
        kw = {"min_units": int(spec.get("min_units", 2)), "max_dist": int(spec.get("max_dist", 3))}
        tgt = list((targets or {}).get(label) or [None] * len(pool))
        starts: list[dict[str, Any]] = []
        runs: dict[str, list[dict[str, Any] | None]] = {"conquest": [], "random": []}
        for snap, cid in zip(pool, tgt):
            env.load_snapshot(dict(snap))
            st = cliff_state(env.world, point, city_id=cid, **kw)
            if st is None:
                continue
            starts.append(st)
            runs["conquest"].append(cliff_rollout(env, snap, VICClassicConquestPolicy().select_action, point,
                                                  horizon=horizon, city_id=cid, **kw))
            for k in range(random_repeats):
                runs["random"].append(cliff_rollout(env, snap, VICRandomPolicy(k).select_action, point,
                                                    horizon=horizon, city_id=cid, **kw))
        out[label] = summarize_cliff(starts, runs)
    return out


def format_cliff_tables(res: Mapping[str, Mapping[str, Any]]) -> str:
    labels = list(res)
    p = {k: v["physics"] for k, v in res.items()}

    def f(x: Any, pct: bool = False) -> str:
        if x is None:
            return "—"
        return f"{100.0 * x:.0f}%" if pct else f"{x:g}"

    rows = [
        ("스냅샷 수", "n", False), ("시작 턴 평균", "turn_mean", False), ("남은 턴 평균", "remaining_turns_mean", False),
        ("공개 기억 HP 평균", "known_hp_mean", False), ("대상 수도 기억 비율", "known_rate", True),
        ("실제 총 HP 평균", "total_hp_mean", False),
        ("실제 총 HP 중앙값", "total_hp_median", False), ("도시 HP 평균", "city_hp_mean", False),
        ("성벽 HP 평균", "wall_hp_mean", False), ("성벽 잔존 비율", "walls_standing_rate", True),
        ("실제 − 기억 HP 평균", "known_vs_true_gap_mean", False),
        ("거리≤3 아군 전투 유닛", "own_combat_r3_mean", False), ("인접 근접/기병", "own_melee_adjacent_mean", False),
        ("포위(under_siege) 성립", "under_siege_rate", True), ("공성탑 동반", "siege_tower_rate", True),
        ("투석기/트레뷰셋 동반", "bombard_rate", True), ("성벽 건설됨", "walls_built_rate", True),
        ("성벽 최대 HP 평균", "wall_max_hp_mean", False), ("공성추 동반 (3칸)", "ram_rate", True),
        ("투석기 동반 (3칸)", "catapult_rate", True), ("공성추 보유", "ram_owned_rate", True),
        ("투석기 보유", "catapult_owned_rate", True), ("공성탑 보유", "siege_tower_owned_rate", True),
        ("AI 전투 유닛 (수도 3칸)", "ai_combat_r3_mean", False),
        ("AI 전투 유닛 (전체)", "ai_combat_total_mean", False),
    ]
    lines = ["| 시작 물리 | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for name, key, pct in rows:
        lines.append(f"| {name} | " + " | ".join(f(p[k][key], pct) for k in labels) + " |")
    lines.append("")
    for pol in ("conquest", "random"):
        lines.append(f"| {pol} | " + " | ".join(labels) + " |")
        lines.append("|---|" + "---|" * len(labels))
        q = {k: res[k]["policies"][pol] for k in labels}
        lines.append("| 함락 / 실행 | " + " | ".join(f"{q[k]['fell']}/{q[k]['runs']}" for k in labels) + " |")
        for wdw in CLIFF_WINDOWS:
            lines.append(f"| ≤{wdw}턴 함락률 | " + " | ".join(f(q[k]["fall_within"][str(wdw)], True)
                                                       for k in labels) + " |")
        for name, key, pct in (("함락 턴 중앙값", "fall_turn_median", False),
                               ("턴당 아군 피해량", "dmg_per_turn_mean", False),
                               ("턴당 회복량", "heal_per_turn_mean", False),
                               ("턴당 순감소 (피해−회복)", "net_per_turn_mean", False),
                               ("턴당 성벽 피해", "wall_dmg_per_turn_mean", False),
                               ("턴당 본체 피해", "city_dmg_per_turn_mean", False),
                               ("턴당 성벽 회복", "wall_heal_per_turn_mean", False),
                               ("성벽 붕괴율 (성벽 있던 시작)", "walls_down_rate", True),
                               ("포위로 회복 차단된 턴 비율", "sieged_turn_share", True),
                               ("피해 중 성벽 몫", "wall_dmg_share", True)):
            lines.append(f"| {name} | " + " | ".join(f(q[k][key], pct) for k in labels) + " |")
        lines.append("")
    return "\n".join(lines)


def collect_assembly_snapshots(*, difficulty: str = "prince", n: int = 25, seed_start: int = 1_400_000,
                               max_seeds: int = 800, min_units: int = 4,
                               max_dist: int = 3, stats: dict[str, Any] | None = None,
                               ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict]]:
    """S20 (S19 §6.1 #4): ``contact`` (2 units within 3), ``hp150`` and the public "assembled" start
    ``assembly`` (``min_units`` units within ``max_dist``, no HP bound) side by side -> ``(snaps, specs)``."""
    base = collect_cliff_snapshots(difficulty=difficulty, n=n, seed_start=seed_start, max_seeds=max_seeds,
                                   points=(150, None), stats=stats)
    asm_stats: dict[str, Any] = {}
    asm = collect_cliff_snapshots(difficulty=difficulty, n=n, seed_start=seed_start, max_seeds=max_seeds,
                                  points=(None,), min_units=min_units, max_dist=max_dist,
                                  stats=asm_stats)["contact"]
    if stats is not None:
        stats["assembly"] = asm_stats["contact"]
    snaps = {"contact": base["contact"], "assembly": asm, "hp150": base["hp150"]}
    specs = {"assembly": {"point": None, "min_units": min_units, "max_dist": max_dist}}
    return snaps, specs


def _cliff_main(args: argparse.Namespace) -> int:
    diff = args.difficulty or "prince"
    common = {"difficulty": diff, "n": args.cliff_n, "seed_start": args.cliff_seed_start,
              "max_seeds": args.cliff_max_seeds}
    specs: dict[str, Any] | None = None
    targets: dict[str, list[int]] | None = None
    stats: dict[str, Any] = {}
    if args.cliff_set == "countdown":
        snaps, targets = collect_countdown_snapshots(**common, stats=stats)
    elif args.cliff_set == "assembly":
        snaps, specs = collect_assembly_snapshots(**common, min_units=args.assembly_min_units,
                                                  max_dist=args.assembly_max_dist, stats=stats)
    else:
        snaps = collect_cliff_snapshots(**common, stats=stats)
    if args.yield_json:
        with open(args.yield_json, "w", encoding="utf-8") as fh:
            json.dump({"difficulty": diff, "cliff_set": args.cliff_set, "n": args.cliff_n, "pools": stats}, fh,
                      ensure_ascii=False, indent=1, sort_keys=True)
    res = run_cliff(snaps, difficulty=diff, random_repeats=args.random_repeats, horizon=args.cliff_horizon,
                    specs=specs, targets=targets)
    sys.stdout.write(format_cliff_tables(res) + "\n")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


# ============================================================ S23: siege tower vs medieval walls (emperor)
TOWER_ARMS: dict[str, tuple[tuple[str, int], ...]] = {
    "none": (),
    "ram": (("BATTERING_RAM", 1),),
    "tower": (("SIEGE_TOWER", 1),),
    "trebuchet": (("TREBUCHET", 1),),
    "trebuchet2": (("TREBUCHET", 2),),
    "tower+trebuchet": (("SIEGE_TOWER", 1), ("TREBUCHET", 1)),
}
BREACH_BASE: tuple[tuple[str, int], ...] = (("MAN_AT_ARMS", 6),)  # one per ring-1 tile


def _grant_tech(w: World, key: str) -> bool:
    """Diagnostic counterfactual: mark tech ``key`` researched for the player; returns whether it was already."""
    i = w.r.tech_by_key[key]
    had = bool(w.p["tech_done"][i])
    w.p["tech_done"][i] = True
    return had


def tower_mask_check(snap: Mapping[str, Any], *, difficulty: str = "emperor") -> dict[str, Any]:
    """S23 (diagnostic): the CITY_PRODUCE slot 9 (action 39) mask of every player city in ``snap``, through the
    env's own ``_compute_mask``, before and after a counterfactual CONSTRUCTION grant (state copy only).

    Returns per-city rows ``{city_id, before: {item, legal}, after: {item, legal}}`` plus ``construction_done``."""
    from sim.env import A_PRODUCE, PH_CITY

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    env.load_snapshot(dict(snap))
    w = env.world

    def slot9(ct: dict[str, Any]) -> dict[str, Any]:
        env.phase, env.active_city, env.active_unit = PH_CITY, ct["id"], -1
        m = env._compute_mask()
        return {"item": w.r.items[w.slot_item(PLAYER, 9, ct)]["key"], "legal": bool(m[A_PRODUCE + 9])}

    own = [w.cities[c] for c in w.owner_alive_cities(PLAYER)]
    rows = [{"city_id": int(ct["id"]), "before": slot9(ct)} for ct in own]
    had = _grant_tech(w, "CONSTRUCTION")
    for row, ct in zip(rows, own):
        row["after"] = slot9(ct)
    return {"seed": int(snap.get("seed", -1)), "turn": int(snap["turn"]), "construction_done": had, "cities": rows}


def tower_production_trace(snap: Mapping[str, Any], *, difficulty: str = "emperor", horizon: int = 30,
                           policy: str = "conquest") -> dict[str, Any]:
    """S23 (diagnostic): continue the conquest (or ``policy``) line from ``snap`` for ``horizon`` turns through
    ``env.step`` and record what it does with slot 9: the turn CONSTRUCTION is done, every city decision with
    action 39 legal (and what slot 9 builds then), how often 39 is chosen, and siege towers produced."""
    from sim.env import A_PRODUCE, PH_CITY

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    obs, _ = env.load_snapshot(dict(snap))
    w = env.world
    pol = (_conquest_select() if policy == "conquest" else builtin_policy(policy, 0))
    ci = w.r.tech_by_key["CONSTRUCTION"]
    t0 = int(w.turn)
    out: dict[str, Any] = {
        "seed": int(snap.get("seed", -1)), "turn": t0,
        "construction_at_start": bool(w.p["tech_done"][ci]), "construction_turn": None,
        "city_decisions": 0, "slot9_legal": 0, "slot9_legal_tower": 0, "slot9_chosen": 0, "slot9_chosen_tower": 0,
        "towers_produced": 0, "rams_produced": 0, "tech_chosen": [],
    }
    tower_ids = {u for u, x in w.units_of(PLAYER).items() if x["type"] == w.TOWER}
    ram_ids = {u for u, x in w.units_of(PLAYER).items() if x["type"] == w.RAM}
    while not env.done and int(w.turn) < t0 + horizon:
        if out["construction_turn"] is None and w.p["tech_done"][ci]:
            out["construction_turn"] = int(w.turn)
        a = int(pol(obs))
        if env.phase == PH_CITY:
            ct = w.cities[env.active_city]
            tower = w.slot_item(PLAYER, 9, ct) == w.TOWER
            out["city_decisions"] += 1
            if obs["action_mask"][A_PRODUCE + 9]:
                out["slot9_legal"] += 1
                out["slot9_legal_tower"] += int(tower)
            if a == A_PRODUCE + 9:
                out["slot9_chosen"] += 1
                out["slot9_chosen_tower"] += int(tower)
        elif env.phase == 0 and 52 <= a < 68:  # PH_TECH: record the research order (slot keys)
            out["tech_chosen"].append(w.r.techs[w.tech_for_slot(a - 52)]["key"])
        obs, *_ = env.step(a)
        for uid, u in w.units_of(PLAYER).items():
            if u["type"] == w.TOWER and uid not in tower_ids:
                tower_ids.add(uid)
                out["towers_produced"] += 1
            elif u["type"] == w.RAM and uid not in ram_ids:
                ram_ids.add(uid)
                out["rams_produced"] += 1
    if out["construction_turn"] is None and w.p["tech_done"][ci]:
        out["construction_turn"] = int(w.turn)
    out["turns_played"] = int(w.turn) - t0
    return out


def _conquest_select() -> Callable[[Mapping[str, np.ndarray]], int]:
    from bridge.classic_policy import VICClassicConquestPolicy

    return VICClassicConquestPolicy().select_action


def tower_escort_reach(snap: Mapping[str, Any], *, difficulty: str = "emperor", horizon: int = 12,
                       city_id: int | None = None, min_units: int = 4, max_dist: int = 2) -> dict[str, Any] | None:
    """S23 (diagnostic): can a siege tower reach a tile adjacent to the target through LEGAL actions only?

    Counterfactual start: CONSTRUCTION granted and one SIEGE_TOWER completed in the player's capital through
    the city completion path (``_complete_item``, as a purchase would). Then ``env.step`` runs as usual: the
    conquest policy decides for every unit except the tower, whose move is the legal step (action mask) that
    most reduces the distance to the target, preferring a tile it can share with a friendly combat unit
    (escort stacking). Records per turn the tower's distance, whether it is escorted, and its survival."""
    from sim.env import A_FORTIFY, A_MOVE, A_PASS, PH_UNIT

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    obs, _ = env.load_snapshot(dict(snap))
    w = env.world
    st = cliff_state(w, None, min_units=min_units, max_dist=max_dist, city_id=city_id)
    if st is None:
        return None
    tgt = w.cities[st["city_id"]]
    _grant_tech(w, "CONSTRUCTION")
    cap = w.cities[w.players[PLAYER]["capital"]] if w.players[PLAYER]["capital"] >= 0 else None
    if cap is None:
        return None
    before = set(w.units_of(PLAYER))
    w._complete_item(cap, 9)
    new = [u for u in w.units_of(PLAYER) if u not in before and w.units[u]["type"] == w.TOWER]
    if not new:
        return None
    tid = new[0]
    pol = _conquest_select()
    t0 = int(w.turn)
    start_dist = dist(w.units[tid]["r"], w.units[tid]["c"], tgt["r"], tgt["c"])
    track: list[dict[str, Any]] = []
    reached = None
    decisions = 0
    last_turn = t0 - 1
    while not env.done and int(w.turn) < t0 + horizon:
        if int(w.turn) != last_turn:
            last_turn = int(w.turn)
            u = w.units.get(tid)
            if u is None:
                track.append({"turn": last_turn, "alive": False})
            else:
                d = dist(u["r"], u["c"], tgt["r"], tgt["c"])
                track.append({"turn": last_turn, "alive": True, "dist": d,
                              "escorted": int(w.sup[u["r"], u["c"]]) == tid})
                if reached is None and d == 1:
                    reached = last_turn - t0
        if tgt["owner"] == PLAYER:
            break
        if env.phase == PH_UNIT and env.active_unit == tid:
            decisions += 1
            u = w.units[tid]
            mask = obs["action_mask"]
            best: tuple[int, int, int] | None = None
            for k, (dr, dc) in enumerate(DIRS):
                if not mask[A_MOVE + k]:
                    continue
                nr, nc = u["r"] + dr, u["c"] + dc
                d = dist(nr, nc, tgt["r"], tgt["c"])
                if d < 1:
                    continue
                stack = 0 if w.can_stack(u["type"], PLAYER, nr, nc) else 1
                cand = (d, stack, k)
                if best is None or cand < best:
                    best = cand
            cur = dist(u["r"], u["c"], tgt["r"], tgt["c"])
            if best is not None and (best[0] < cur or (best[0] == cur and best[1] == 0
                                                       and int(w.sup[u["r"], u["c"]]) != tid)):
                a = A_MOVE + best[2]
            else:
                a = A_FORTIFY if mask[A_FORTIFY] else A_PASS
        else:
            a = int(pol(obs))
        obs, *_ = env.step(a)
    u = w.units.get(tid)
    alive_rows = [r for r in track if r["alive"]]
    return {
        "seed": int(snap.get("seed", -1)), "turn": t0, "city_id": int(tgt["id"]),
        "wall_level": st["wall_level"], "start_dist": int(start_dist),
        "reached_adjacent_after": reached, "alive_end": u is not None,
        "min_dist": min((r["dist"] for r in alive_rows), default=None),
        "escorted_turns": sum(1 for r in alive_rows if r["escorted"]),
        "alone_turns": sum(1 for r in alive_rows if not r["escorted"]),
        "turns": len(track), "captured": int(tgt["owner"]) == PLAYER,
        "dist_by_turn": [r.get("dist") for r in track], "tower_decisions": decisions,
    }


def breach_expected(snap: Mapping[str, Any], *, difficulty: str = "emperor", city_id: int | None = None,
                    min_units: int = 4, max_dist: int = 2) -> dict[str, Any] | None:
    """S23 (diagnostic, RNG-free): expected damage of ONE attack on the target city of ``snap`` per mode, from the
    combat formula :math:`30 e^{0.04 (S_a - S_d)} \\bar U` (:math:`\\bar U` = mean of the random factor) and the
    v0.3.5 wall rules -- MAN_AT_ARMS melee (x0.15 to the walls; a ram changes nothing on medieval walls),
    MAN_AT_ARMS melee with an adjacent siege tower (85% city / 15% walls), TREBUCHET bombard (x1.0 to the walls,
    then the city). Strengths come from the world's own ``unit_strength`` / ``city_strength`` (no promotions)."""
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    env.load_snapshot(dict(snap))
    w = env.world
    st = cliff_state(w, None, min_units=min_units, max_dist=max_dist, city_id=city_id)
    if st is None:
        return None
    tgt = w.cities[st["city_id"]]
    cb, wd = w.combat, w.wall_dmg
    ubar = (float(cb["rand_low"]) + float(cb["rand_high"])) / 2.0

    def strength(key: str, ranged: bool) -> float:
        ut = w.r.item_by_key[key]
        u = {"id": -1, "owner": PLAYER, "type": ut, "hp": 100, "lvl": 0, "xp": 0, "fort": False,
             "r": tgt["r"], "c": tgt["c"]}
        s_ = w.unit_strength(u, False, int(tgt["owner"]), ranged=ranged)
        return float(s_)

    sd = float(w.city_strength(tgt))
    rows = {}
    for mode, key, ranged in (("melee", "MAN_AT_ARMS", False), ("melee+ram", "MAN_AT_ARMS", False),
                              ("melee+tower", "MAN_AT_ARMS", False), ("trebuchet", "TREBUCHET", True)):
        sa = strength(key, ranged)
        base = float(cb["base_damage"]) * float(np.exp(float(cb["exponent"]) * (sa - sd))) * ubar
        lvl = st["wall_level"]
        if mode == "melee+tower" and lvl >= 1:
            city, wall = float(wd["siege_tower_city_share"]) * base, float(wd["siege_tower_wall_share"]) * base
        elif mode == "trebuchet":
            city, wall = (0.0, float(wd["bombard"]) * base) if lvl >= 1 else (float(wd["bombard"]) * base, 0.0)
        elif mode == "melee+ram" and lvl == 1:
            city, wall = 0.0, float(wd["melee_with_ram"]) * base
        else:
            city, wall = (0.0, float(wd["melee"]) * base) if lvl >= 1 else (base, 0.0)
        counter = float(cb["base_damage"]) * float(np.exp(float(cb["exponent"]) * (sd - sa))) * ubar \
            if not ranged else 0.0
        rows[mode] = {"attacker": key, "s_att": round(sa, 2), "base": round(base, 2),
                      "city_per_hit": round(city, 2), "wall_per_hit": round(wall, 2),
                      "counter_per_hit": round(counter, 2)}
    return {"seed": int(snap.get("seed", -1)), "turn": int(snap["turn"]), "city_id": int(tgt["id"]),
            "wall_level": st["wall_level"], "wall_hp": st["wall_hp"], "city_hp": st["city_hp"],
            "city_strength": round(sd, 2), "rand_mean": ubar, "modes": rows}


def wall_breach_probe(snap: Mapping[str, Any], arm: str, *, difficulty: str = "emperor", horizon: int = 15,
                      city_id: int | None = None, base: Sequence[tuple[str, int]] = BREACH_BASE,
                      min_units: int = 4, max_dist: int = 2, cover_upkeep: bool = True) -> dict[str, Any] | None:
    """S23 (diagnostic, scripted -- never a training input): the S15 ``siege_probe`` driver started from a real
    snapshot. ``base`` (default 6 MAN_AT_ARMS) is spawned on ring 1 of the target, plus ``TOWER_ARMS[arm]``:
    support units (ram, siege tower) stacked under a ring-1 escort, TREBUCHETs on ring 2. Every turn the spawned
    ranged units fire at the city, the spawned melee units attack it at >= 50 HP (or at 0 city HP) and otherwise
    fortify; then the normal end of turn runs (AI turns, city strikes, healing, wall repair). The player's
    pre-existing units do not act. Every arm starts from the same state and RNG."""
    from sim.world import MK_ATTACK_CITY, MK_CAPTURE_CITY

    if arm not in TOWER_ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {tuple(TOWER_ARMS)}")
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    env.load_snapshot(dict(snap))
    w = env.world
    st = cliff_state(w, None, min_units=min_units, max_dist=max_dist, city_id=city_id)
    if st is None:
        return None
    tgt = w.cities[st["city_id"]]
    pid = int(tgt["owner"])
    w.players[pid]["met"] = True
    w.players[pid]["at_war"] = True
    rec = _Recorder(w)
    rows, cols = w.grid.disk(tgt["r"], tgt["c"], 2)
    ring = {k: [(r, c) for r, c in zip(rows.tolist(), cols.tolist()) if dist(r, c, tgt["r"], tgt["c"]) == k]
            for k in (1, 2)}

    def place(ut: int, k: int) -> int:
        for r, c in ring[k]:
            if _free(w, r, c):
                return w.spawn_unit(PLAYER, ut, r, c, near=False)
        return w.spawn_unit(PLAYER, ut, tgt["r"], tgt["c"], near=True, radius=3)

    ids: list[int] = []
    support: list[int] = []
    n_support: list[int] = []
    for key, n in list(base) + list(TOWER_ARMS[arm]):
        ut = w.r.item_by_key[key]
        if w.it_support[ut]:
            n_support.extend([ut] * n)
            continue
        for _ in range(n):
            ids.append(place(ut, 2 if w.it_ranged[ut] > 0 else 1))
    ids = [u for u in ids if u >= 0]
    escorts = [u for u in ids if w.it_ranged[w.units[u]["type"]] == 0
               and dist(w.units[u]["r"], w.units[u]["c"], tgt["r"], tgt["c"]) == 1]
    for i, ut in enumerate(n_support):
        if i < len(escorts):
            e = w.units[escorts[i]]
            support.append(w.spawn_unit(PLAYER, ut, e["r"], e["c"], near=False))
        else:
            support.append(place(ut, 1))
    support = [u for u in support if u >= 0]
    ids.sort(key=lambda u: (-w.it_ranged[w.units[u]["type"]], u))
    rec.scope = set(ids) | set(support)
    if cover_upkeep:
        w.p["gold"] = max(float(w.p["gold"]), 5000.0)
    start = {"wall_level": w.wall_level(tgt), "wall_hp": int(tgt.get("wall_hp", 0)), "city_hp": int(tgt["hp"]),
             "city_strength": round(w.city_strength(tgt), 1), "ai_army_near": _combat_units(w, pid, tgt, 3),
             "support_escorted": sum(1 for x in support if int(w.sup[w.units[x]["r"], w.units[x]["c"]]) == x)}
    took = wall_down = None
    hp_by_turn = [w.city_total_hp(tgt)]
    t = 0
    for t in range(1, horizon + 1):
        w.refresh_vision()
        for uid in ids:
            u = w.units.get(uid)
            if u is None or tgt["owner"] == PLAYER:
                continue
            if w.it_ranged[u["type"]] > 0:
                if any((x[1], x[2]) == (tgt["r"], tgt["c"]) for x in w.ranged_targets(u)):
                    w.ranged_attack(u, tgt["r"], tgt["c"])
                elif dist(u["r"], u["c"], tgt["r"], tgt["c"]) > 2:
                    w._step_toward(u, tgt["r"], tgt["c"])
                continue
            if dist(u["r"], u["c"], tgt["r"], tgt["c"]) != 1:
                w._step_toward(u, tgt["r"], tgt["c"])
                continue
            if tgt["hp"] <= 0 or u["hp"] >= 50:
                k = w.move_kind(u, tgt["r"], tgt["c"])
                if k in (MK_ATTACK_CITY, MK_CAPTURE_CITY):
                    w.do_move(u, tgt["r"], tgt["c"], k)
                    continue
            u["fort"] = True
        if wall_down is None and tgt["walls"] and int(tgt.get("wall_hp", 0)) <= 0:
            wall_down = t
        if tgt["owner"] == PLAYER:
            took = t
            break
        w.end_turn()
        hp_by_turn.append(w.city_total_hp(tgt) if tgt["owner"] != PLAYER else 0)
        if tgt["owner"] == PLAYER:
            took = t
            break
    played = t
    return {
        "schema": ANATOMY_SCHEMA, "diagnostic_only": True, "probe": "wall_breach", "arm": arm,
        "seed": int(snap.get("seed", -1)), "turn": int(snap["turn"]), "difficulty": difficulty,
        "horizon": int(horizon), "start": start, "taken_turn": took, "wall_down_turn": wall_down,
        "turns_played": played, "hits": dict(sorted(rec.hits.items())),
        "city_damage_dealt": int(rec.city_damage), "wall_damage_dealt": int(rec.wall_damage),
        "city_dmg_per_turn": round(rec.city_damage / max(1, played), 2),
        "wall_dmg_per_turn": round(rec.wall_damage / max(1, played), 2),
        "units_lost": len(rec.killed), "support_alive": sum(1 for x in support if x in w.units),
        "end": {"wall_hp": int(tgt.get("wall_hp", 0)), "city_hp": int(tgt["hp"]), "owner": int(tgt["owner"])},
        "hp_by_turn": hp_by_turn,
    }


def summarize_breach(records: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Per arm: starts, captures (rate), median capture turn, mean city / wall damage per turn, units lost."""
    out: dict[str, Any] = {}
    by: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        if r is not None:
            by.setdefault(r["arm"], []).append(r)
    for arm, rs in by.items():
        caps = [r["taken_turn"] for r in rs if r["taken_turn"] is not None]
        out[arm] = {
            "n": len(rs), "captured": len(caps), "capture_rate": round(len(caps) / len(rs), 4),
            "taken_turn_median": _median(caps), "wall_down": sum(1 for r in rs if r["wall_down_turn"] is not None),
            "city_dmg_per_turn_mean": _mean([r["city_dmg_per_turn"] for r in rs]),
            "wall_dmg_per_turn_mean": _mean([r["wall_dmg_per_turn"] for r in rs]),
            "units_lost_mean": _mean([r["units_lost"] for r in rs]),
            "support_alive_mean": _mean([r["support_alive"] for r in rs]),
            "tower_hits_mean": _mean([r["hits"].get("melee_siege_tower", 0) for r in rs]),
        }
    return out


def format_breach_table(summ: Mapping[str, Mapping[str, Any]]) -> str:
    arms = [a for a in TOWER_ARMS if a in summ]
    lines = ["| 지표 | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for name, key in (("시작 수", "n"), ("함락", "captured"), ("함락률", "capture_rate"),
                      ("함락 턴 중앙값", "taken_turn_median"), ("성벽 붕괴", "wall_down"),
                      ("턴당 본체 피해", "city_dmg_per_turn_mean"), ("턴당 성벽 피해", "wall_dmg_per_turn_mean"),
                      ("공성탑 경유 타격 (판당)", "tower_hits_mean"), ("잃은 유닛 (판당)", "units_lost_mean"),
                      ("지원 유닛 생존", "support_alive_mean")):
        vals = []
        for a in arms:
            v = summ[a][key]
            vals.append("—" if v is None else (f"{100 * v:.0f}%" if key == "capture_rate" else str(v)))
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _tower_main(args: argparse.Namespace) -> int:
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.snapshot_pool import play_to_siege_contact

    diff = args.difficulty or "emperor"
    env = Civ6EraEnv({"stage": "medieval", "difficulty": diff, **LEGACY_OBS_LAYOUTS})
    recs: list[dict[str, Any] | None] = []
    used: list[int] = []
    for seed in parse_seeds(args.seeds):
        snap = play_to_siege_contact(env, VICClassicConquestPolicy().select_action, seed, max_turn=79,
                                     min_units=args.assembly_min_units, max_dist=args.assembly_max_dist)
        if snap is None or snap["decision"]["done"]:
            continue
        env.load_snapshot(dict(snap))
        st = cliff_state(env.world, None, min_units=args.assembly_min_units, max_dist=args.assembly_max_dist)
        if st is None or st["wall_level"] < 2:
            continue
        used.append(seed)
        for arm in TOWER_ARMS:
            recs.append(wall_breach_probe(snap, arm, difficulty=diff, horizon=args.breach_horizon,
                                          base=(("MAN_AT_ARMS", args.breach_base),),
                                          min_units=args.assembly_min_units, max_dist=args.assembly_max_dist))
    summ = summarize_breach(recs)
    sys.stdout.write(f"medieval-walls starts: {len(used)} {used}\n" + format_breach_table(summ) + "\n")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"seeds": used, "summary": summ, "records": recs}, fh, ensure_ascii=False, indent=1,
                      sort_keys=True)
    return 0



# ---------------------------------------------------------------- S31: k4 -> k8 capture-countdown cliff anatomy
COUNTDOWN_SCHEMA = "vic666reg.countdown_anatomy/1"
K_RELAY_LIMITS = {1: 4, 2: 6, 4: 10, 6: 13, 8: 16}  # Gate-G relay_max_turns (k6 = the proposed 13-turn bridge)
GATE_G_SEEDS = {"tr": 4_100_000, "va": 4_200_000}  # Gate-G capture-countdown seed bands (rl/run_gate.py)
SIL_TAIL_STEPS = 155  # H32: decisions per episode that fit the A29 SIL pending buffer (rl/sil.py PENDING_BYTES)
ROLLOUT_CAP_STEPS = 512  # PPO --steps per worker env (an episode longer than this spans rollouts)
COUNTDOWN_POLICIES = ("conquest", "eps10", "eps25", "eps50", "random", "no_attack", "hold")
STOCHASTIC_POLICIES = ("random", "eps10", "eps25", "eps50")


def _unit_group(w: World, u: Mapping[str, Any]) -> str | None:
    """``"siege"`` (ram / tower / catapult / trebuchet), ``"ranged"``, ``"melee"`` (melee + cavalry) or ``None``
    (not a combat or siege-support unit)."""
    from sim.rules import UNIT_CLASS_CAVALRY, UNIT_CLASS_MELEE, UNIT_CLASS_RANGED

    key = _unit_key(w, u)
    if key in ("BATTERING_RAM", "SIEGE_TOWER") or key in BOMBARD_UNITS:
        return "siege"
    if not w.is_combat(u["type"]):
        return None
    cls = w.it_class[u["type"]]
    if cls == UNIT_CLASS_RANGED:
        return "ranged"
    if cls in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY):
        return "melee"
    return None


def public_capital_hp(obs: Mapping[str, np.ndarray]) -> float | None:
    """The public HP figure the RL shaping reads (same formula as ``rl/rewards.known_capital_hp``): minimum
    remembered HP of a foreign major capital row in ``obs["cities"]`` (``None`` when no such row is listed)."""
    rows = obs["cities"][obs["cities_mask"]]
    vals = [float(r[7]) * 200.0 for r in rows if not r[1] and not r[2] and r[3]]
    return min(vals) if vals else None


def countdown_start_state(w: World, city_id: int) -> dict[str, Any] | None:
    """S31 (DIAGNOSTIC ONLY: reads the target's true HP and the AI's units): ``cliff_state`` of a countdown start
    plus the own army split by group within 2 / 3 tiles, the nearest own combat unit, total own units and war."""
    st = cliff_state(w, None, city_id=city_id)
    if st is None:
        return None
    city = w.cities[city_id]
    r0, c0 = city["r"], city["c"]
    groups: Counter[str] = Counter()
    nearest: int | None = None
    for u in w.units_of(PLAYER).values():
        g = _unit_group(w, u)
        if g is None:
            continue
        d = dist(u["r"], u["c"], r0, c0)
        if g != "siege" or w.is_combat(u["type"]):
            nearest = d if nearest is None else min(nearest, d)
        for rad in (2, 3):
            if d <= rad:
                groups[f"{g}_r{rad}"] += 1
    owner = int(city["owner"])
    return {
        **st,
        "walls": bool(st["wall_level"] >= 1 and st["wall_hp"] > 0),
        "at_war": bool(w.players[owner]["at_war"]),
        "own_units_total": len(w.units_of(PLAYER)),
        "nearest_own_combat": nearest,
        **{f"{g}_r{rad}": int(groups[f"{g}_r{rad}"]) for g in ("melee", "ranged", "siege") for rad in (2, 3)},
    }


class _NoAttack:
    """Conquest baseline with every attack removed: ranged attacks, melee moves onto an enemy unit / city and city
    captures become ``A_FORTIFY`` (or ``A_PASS``). Units still march and stand around the target. Baseline only:
    it reads the world to classify the conquest policy's move (never an RL input)."""

    def __init__(self, env: Civ6EraEnv) -> None:
        from bridge.classic_policy import VICClassicConquestPolicy

        self.env = env
        self.inner = VICClassicConquestPolicy()
        self.replaced = 0

    def __call__(self, obs: Mapping[str, np.ndarray]) -> int:
        from sim.env import A_FORTIFY, A_MOVE, A_PASS, A_RANGED, PH_UNIT
        from sim.world import MK_ATTACK_CITY, MK_ATTACK_UNIT, MK_CAPTURE_CITY

        a = int(self.inner.select_action(obs))
        env, w = self.env, self.env.world
        if env.phase != PH_UNIT or env.active_unit not in w.units:
            return a
        attack = A_RANGED <= a < A_RANGED + 18
        if A_MOVE <= a < A_MOVE + 6:
            u = w.units[env.active_unit]
            dr, dc = DIRS[a - A_MOVE]
            attack = w.move_kind(u, u["r"] + dr, u["c"] + dc) in (MK_ATTACK_CITY, MK_ATTACK_UNIT, MK_CAPTURE_CITY)
        if not attack:
            return a
        self.replaced += 1
        mask = obs["action_mask"]
        return A_FORTIFY if mask[A_FORTIFY] else A_PASS


def _hold(env: Civ6EraEnv) -> Callable[[Mapping[str, np.ndarray]], int]:
    """Conquest baseline for cities / research, every unit decision ``A_FORTIFY`` (or ``A_PASS``): nothing moves."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.env import A_FORTIFY, A_PASS, PH_UNIT

    inner = VICClassicConquestPolicy()

    def act(obs: Mapping[str, np.ndarray]) -> int:
        if env.phase == PH_UNIT:
            m = obs["action_mask"]
            if m[A_FORTIFY]:
                return A_FORTIFY
            if m[A_PASS]:
                return A_PASS
        return int(inner.select_action(obs))

    return act


def _eps_conquest(eps: float, k: int) -> Callable[[Mapping[str, np.ndarray]], int]:
    """VIC-Classic-Conquest that plays a uniformly random legal action (VIC-Random) with probability ``eps``: a
    stand-in for an imperfect learner between the two baselines (seeded by ``k``)."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.random_agent import VICRandomPolicy

    inner, rnd = VICClassicConquestPolicy(), VICRandomPolicy(k)
    rng = np.random.default_rng(31_000 + k)

    def act(obs: Mapping[str, np.ndarray]) -> int:
        if rng.random() < eps:
            return int(rnd.select_action(obs))
        return int(inner.select_action(obs))

    return act


def countdown_policy(name: str, env: Civ6EraEnv, k: int = 0) -> Callable[[Mapping[str, np.ndarray]], int]:
    """A fresh policy function for :func:`countdown_rollout` (``k`` seeds the stochastic ones)."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.random_agent import VICRandomPolicy

    if name.startswith("eps") and name[3:].isdigit():
        return _eps_conquest(int(name[3:]) / 100.0, k)
    if name == "conquest":
        return VICClassicConquestPolicy().select_action
    if name == "random":
        return VICRandomPolicy(k).select_action
    if name == "no_attack":
        return _NoAttack(env)
    if name == "hold":
        return _hold(env)
    raise ValueError(f"unknown countdown policy {name!r} (expected one of {COUNTDOWN_POLICIES})")


def countdown_rollout(env: Civ6EraEnv, snap: Mapping[str, Any], policy_fn: Callable[[Mapping[str, np.ndarray]], int],
                      city_id: int, limit: int) -> dict[str, Any] | None:
    """S31: one Gate-G relay episode from a countdown start: play until a capital falls, the game ends or the
    turn reaches ``start + limit`` (``rl.vec_env.RelayEnv``'s deadline), with the :func:`cliff_rollout` HP ledger.

    Adds the decision count (SIL / rollout budget), the win as the relay counts it (any AI capital captured), the
    public HP drop the RL shaping sees (:func:`public_capital_hp` at start and end) next to the true one, and the
    first turn the player's army touched the target (own combat unit adjacent / two within 2 tiles)."""
    calls = {"n": 0, "adj": None, "near2": None}
    t_start = int(snap["turn"])

    def counted(obs: Mapping[str, np.ndarray]) -> int:
        w = env.world
        if calls["n"] == 0:
            calls["pub0"] = public_capital_hp(obs)
        calls["n"] += 1
        city = w.cities.get(city_id)
        if city is not None and (calls["adj"] is None or calls["near2"] is None):
            ds = [dist(u["r"], u["c"], city["r"], city["c"]) for u in w.units_of(PLAYER).values()
                  if w.is_combat(u["type"])]
            el = int(w.turn) - t_start
            if calls["adj"] is None and any(d <= 1 for d in ds):
                calls["adj"] = el
            if calls["near2"] is None and sum(d <= 2 for d in ds) >= 2:
                calls["near2"] = el
        return int(policy_fn(obs))

    before = int(snap["p"]["captured_ai_capitals"])
    r = cliff_rollout(env, snap, counted, None, horizon=limit, city_id=city_id)
    if r is None:
        return None
    w = env.world
    won = int(w.p["captured_ai_capitals"]) > before
    pub1 = None if won else public_capital_hp(env.get_observation())
    pub0 = calls.get("pub0")
    true_drop = None if r["fell"] or r["end_total_hp"] is None else r["total_hp"] - r["end_total_hp"]
    return {
        **{k: v for k, v in r.items() if k != "hp_by_turn"},
        "limit": int(limit),
        "won": bool(won),
        "decisions": int(calls["n"]),
        "true_hp_drop": true_drop,
        "min_total_hp": int(min(r["hp_by_turn"])),
        "max_true_drop": int(r["total_hp"] - min(r["hp_by_turn"])),
        "public_hp_start": pub0,
        "public_hp_end": pub1,
        "public_hp_drop": None if won or pub0 is None or pub1 is None else round(pub0 - pub1, 3),
        "first_adjacent_turn": calls["adj"],
        "first_two_within2_turn": calls["near2"],
        "no_attack_replaced": int(getattr(policy_fn, "replaced", 0)),
    }


def _q(xs: Sequence[float], q: float) -> float | None:
    return round(float(np.quantile(xs, q)), 3) if xs else None


def _frac(xs: Sequence[bool]) -> float | None:
    return round(sum(1 for x in xs if x) / len(xs), 4) if xs else None


def summarize_countdown(starts: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Start physics (``countdown_start_state`` dicts) and one policy's outcome row (``countdown_rollout``)."""
    rs = [r for r in runs if r is not None]
    fails = [r for r in rs if not r["won"]]
    dec = [r["decisions"] for r in rs]
    win_dec = [r["decisions"] for r in rs if r["won"]]
    phys = {
        "n": len(starts),
        "turn_mean": _mean([s["turn"] for s in starts]),
        "total_hp_median": _median([s["total_hp"] for s in starts]),
        "total_hp_mean": _mean([s["total_hp"] for s in starts]),
        "full_hp_rate": _frac([s["total_hp"] >= s["max_total_hp"] for s in starts]),
        "walls_rate": _frac([s["walls"] for s in starts]),
        "wall_hp_mean": _mean([s["wall_hp"] for s in starts]),
        "at_war_rate": _frac([s["at_war"] for s in starts]),
        "known_rate": _frac([s["known_hp"] is not None for s in starts]),
        "nearest_own_median": _median([s["nearest_own_combat"] for s in starts if s["nearest_own_combat"] is not None]),
        "nearest_own_mean": _mean([s["nearest_own_combat"] for s in starts if s["nearest_own_combat"] is not None]),
        "own_units_total_mean": _mean([s["own_units_total"] for s in starts]),
        "own_combat_total_mean": _mean([s["own_combat_total"] for s in starts]),
        "ai_combat_r3_mean": _mean([s["ai_combat_r3"] for s in starts]),
        "under_siege_rate": _frac([s["under_siege"] for s in starts]),
        **{f"{g}_r{rad}_mean": _mean([s[f"{g}_r{rad}"] for s in starts])
           for g in ("melee", "ranged", "siege") for rad in (2, 3)},
    }
    out = {
        "runs": len(rs),
        "won": sum(r["won"] for r in rs),
        "win_rate": _frac([r["won"] for r in rs]),
        "win_turn_median": _median([r["fell_turn"] for r in rs if r["won"] and r["fell_turn"] is not None]),
        "decisions_median": _median(dec),
        "decisions_p90": _q(dec, 0.9),
        "over_sil_rate": _frac([d > SIL_TAIL_STEPS for d in dec]),
        "over_rollout_rate": _frac([d > ROLLOUT_CAP_STEPS for d in dec]),
        "win_decisions_median": _median(win_dec),
        "win_over_sil_rate": _frac([d > SIL_TAIL_STEPS for d in win_dec]),
        "fail_true_drop_median": _median([r["true_hp_drop"] for r in fails if r["true_hp_drop"] is not None]),
        "fail_true_drop_zero_rate": _frac([(r["true_hp_drop"] or 0) <= 0 for r in fails]),
        "fail_public_drop_median": _median([r["public_hp_drop"] for r in fails if r["public_hp_drop"] is not None]),
        "fail_public_drop_zero_rate": _frac([(r["public_hp_drop"] or 0) <= 0 for r in fails]),
        "fail_public_none_rate": _frac([r["public_hp_drop"] is None for r in fails]),
        "fail_full_hp_end_rate": _frac([r["end_total_hp"] is not None and r["end_total_hp"] >= r["max_total_hp"]
                                        for r in fails]),
        "fail_max_drop_median": _median([r["max_true_drop"] for r in fails]),
        "fail_max_drop_zero_rate": _frac([r["max_true_drop"] <= 0 for r in fails]),
        "fail_no_hit_rate": _frac([r["player_hits"] == 0 for r in fails]),
        "fail_never_adjacent_rate": _frac([r["first_adjacent_turn"] is None for r in fails]),
        "fail_dmg_per_turn_mean": _mean([r["dmg_per_turn"] for r in fails]),
        "fail_heal_per_turn_mean": _mean([r["heal_per_turn"] for r in fails]),
        "first_adjacent_turn_median": _median([r["first_adjacent_turn"] for r in rs
                                               if r["first_adjacent_turn"] is not None]),
        "never_adjacent_rate": _frac([r["first_adjacent_turn"] is None for r in rs]),
        "fails": len(fails),
    }
    return {"physics": phys, "policy": out}


def collect_countdown_bands(*, n_tr: int = 64, n_va: int = 32, ks: Sequence[int] = (4, 6, 8),
                            difficulty: str = "prince") -> dict[str, Any]:
    """Countdown starts of both Gate-G seed bands (``collect_countdown_snapshots``, same ``play_to_capture_
    countdown`` call as ``rl.relay``): ``{"tr": (snaps, cids), "va": (snaps, cids)}`` plus collection stats.
    Every ``k`` of one seed comes from the same trajectory, so ``k4`` / ``k6`` / ``k8`` starts are paired."""
    out: dict[str, Any] = {}
    for band, n in (("tr", n_tr), ("va", n_va)):
        st: dict[str, Any] = {}
        snaps, cids = collect_countdown_snapshots(difficulty=difficulty, n=n, seed_start=GATE_G_SEEDS[band],
                                                  max_seeds=max(200, 10 * n), ks=ks, stats=st)
        out[band] = {"snaps": snaps, "cids": cids, "stats": st}
    return out


def run_countdown_anatomy(bands: Mapping[str, Any], *, difficulty: str = "prince", random_repeats: int = 4,
                          policies: Sequence[str] = COUNTDOWN_POLICIES,
                          limits: Mapping[int, Sequence[int]] | None = None) -> dict[str, Any]:
    """S31: ``{band: {"k8": {"physics": ..., "policies": {"conquest@16": ..., ...}}}}`` for the countdown starts of
    :func:`collect_countdown_bands`. ``limits[k]`` lists the relay deadlines to play from ``k`` starts (default:
    the Gate-G one, ``K_RELAY_LIMITS[k]``); stochastic policies (``random``, ``epsNN``) run ``random_repeats`` seeds per start, the other policies
    one deterministic run each. DIAGNOSTIC ONLY (true HP / AI units are read for the report)."""
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    res: dict[str, Any] = {"schema": COUNTDOWN_SCHEMA}
    for band, data in bands.items():
        res[band] = {}
        for label, pool in data["snaps"].items():
            k = int(label[1:])
            starts: list[dict[str, Any]] = []
            runs: dict[str, list[dict[str, Any] | None]] = {}
            for snap, cid in zip(pool, data["cids"][label]):
                env.load_snapshot(dict(snap))
                st = countdown_start_state(env.world, int(cid))
                if st is None:
                    continue
                starts.append(st)
                for lim in (limits or {}).get(k, (K_RELAY_LIMITS[k],)):
                    for name in policies:
                        for rep in range(random_repeats if name in STOCHASTIC_POLICIES else 1):
                            pol = countdown_policy(name, env, rep)
                            runs.setdefault(f"{name}@{lim}", []).append(
                                countdown_rollout(env, snap, pol, int(cid), int(lim)))
            per = {key: summarize_countdown(starts, rs) for key, rs in runs.items()}
            res[band][label] = {"physics": next(iter(per.values()))["physics"] if per else None,
                                "policies": {key: v["policy"] for key, v in per.items()},
                                "runs": runs, "starts": starts}
    return res



# ---------------------------------------------------------------- S32: Gate-G assembly / contact relay anatomy
RELAY_SCHEMA = "vic666reg.relay_anatomy/1"
# rl/run_gate.py gate_g (prince, read only): pool search flags, seed offset from the Gate-G band, relay deadline and
# min_best_fitness. ``contact`` uses rl.relay's defaults (--min-units 2 --max-dist 3).
RELAY_STAGES: dict[str, dict[str, Any]] = {
    "assembly": {"min_units": 4, "max_dist": 2, "seed_offset": 10_000, "limit": 22, "threshold": 0.25},
    "contact": {"min_units": 2, "max_dist": 3, "seed_offset": 20_000, "limit": 30, "threshold": 0.1875},
}
GATE_G_THRESHOLDS = {"k1": 0.50, "k2": 0.50, "k4": 0.45, "k8": 0.40, "assembly": 0.25, "contact": 0.1875}
# Decisions per episode that fit: the A29 SIL pending buffer (4 MB -> 155), PPO --steps 512, the A30 16 MB pending
# buffer (~620, H33 / A30 estimate), --steps 1024 and a 32 MB pending buffer (~1240, same bytes per decision).
DECISION_CAPS = (SIL_TAIL_STEPS, ROLLOUT_CAP_STEPS, 620, 1024, 1240)
NEAR_TARGET = 3  # a visible hostile unit within this hex distance of the target capital counts as a defender
BUNDLE_LAYOUTS = ("nearest_14_10", "cap_reserve_1")  # CONTRACT v0.4 candidate bundle (obs_units / obs_cities)
RELAY_POLICIES = ("conquest", "eps25", "eps50", "random")
_LAYOUT_PAIRS = {"legacy": ("legacy", "legacy"), "bundle": BUNDLE_LAYOUTS}


def relay_env(layouts: str = "legacy", *, difficulty: str = "prince") -> Civ6EraEnv:
    """A medieval env with the ``"legacy"`` or ``"bundle"`` observation layouts (the config ``rl.relay`` uses).
    Both layout keys are always named, ``"legacy"`` included, so the env keeps its layouts across the S33
    ``sim/env.py`` default promotion (CONTRACT v0.4 bundle); since S33 ``env.config`` keeps both keys."""
    units, cities = _LAYOUT_PAIRS[layouts]
    return Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, "reward_mode": "sparse", "max_turns": 80,
                       "obs_units_layout": units, "obs_cities_layout": cities})


def collect_relay_bands(*, n_tr: int = 64, n_va: int = 32, stages: Sequence[str] = ("assembly", "contact"),
                        difficulty: str = "prince", max_seeds: int | None = None) -> dict[str, Any]:
    """S32: Gate-G ``assembly`` / ``contact`` starts of both seed bands, built exactly as ``rl.relay --target
    siege_contact --policies conquest`` does for ``gate_g`` (seed ``GATE_G_SEEDS[band] + seed_offset``, the stage's
    ``--min-units`` / ``--max-dist``, ``max_turn = 79``, live and in-horizon only, budget ``10 * n`` seeds). Because
    the search is sequential, the first 32 / 16 starts are the unscaled Gate-G pools and larger ``n`` extend them.

    Returns ``{band: {stage: {"snaps": [...], "cids": [...], "stats": yield, "spec": RELAY_STAGES[stage]}}}``;
    ``cids`` is the capital that made the start a contact start (public ``known_cities`` memory)."""
    from sim.snapshot_pool import siege_contact

    env = relay_env(difficulty=difficulty)
    out: dict[str, Any] = {}
    for band, n in (("tr", n_tr), ("va", n_va)):
        out[band] = {}
        for label in stages:
            spec = RELAY_STAGES[label]
            st: dict[str, Any] = {}
            snaps = collect_cliff_snapshots(difficulty=difficulty, n=n,
                                            seed_start=GATE_G_SEEDS[band] + spec["seed_offset"],
                                            max_seeds=max_seeds or 10 * n, points=(None,),
                                            min_units=spec["min_units"], max_dist=spec["max_dist"],
                                            stats=st)["contact"]
            cids = []
            for snap in snaps:
                env.load_snapshot(dict(snap))
                hit = siege_contact(env.world, spec["min_units"], spec["max_dist"])
                cids.append(None if hit is None else int(hit["city_id"]))
            out[band][label] = {"snaps": snaps, "cids": cids, "stats": st["contact"], "spec": dict(spec)}
    return out


def relay_start_state(w: World, city_id: int) -> dict[str, Any] | None:
    """S32 (DIAGNOSTIC ONLY): :func:`countdown_start_state` plus the size of the ``obs["cities"]`` candidate list
    (own live cities + remembered foreign cities, cut at 8) and the remembered city count."""
    st = countdown_start_state(w, city_id)
    if st is None:
        return None
    own = len(w.owner_alive_cities(PLAYER))
    known_foreign = sum(1 for cid in w.known_cities if cid in w.cities and w.cities[cid]["owner"] != PLAYER)
    return {**st, "own_cities": own, "known_foreign_cities": known_foreign, "city_rows": own + known_foreign,
            "ai_combat_r2": _combat_units(w, st["target"], w.cities[city_id], 2)}


class ObsCutTally:
    """S32 policy wrapper: before every decision it grades, on the *current* state, which public rows the legacy and
    the v0.4 bundle layouts keep (``sim.obs_audit.layout_units`` ``"A"`` / ``"C"`` = ``legacy`` / ``nearest_14_10``,
    ``layout_cities`` ``"A"`` / ``"B"`` = ``legacy`` / ``cap_reserve_1``), then calls the policy with the same
    observation. Both layouts are graded on the same state, so the comparison is paired.

    Counts (``self.c``): visible foreign / hostile units and how many each layout cuts; whether the start target
    capital (``city_id``, while remembered and foreign) and any remembered major-AI capital survive the cities cut;
    ``units_match`` / ``cities_match`` check the env's own layout against its counterfactual rows byte for byte.
    DIAGNOSTIC ONLY: reads ``w.hostile`` for the report; it draws no random numbers and changes nothing."""

    def __init__(self, env: Civ6EraEnv, policy_fn: Callable[[Mapping[str, np.ndarray]], int], city_id: int) -> None:
        self.env, self.policy_fn, self.city_id = env, policy_fn, int(city_id)
        self.c: Counter[str] = Counter()
        self.own_units = {"legacy": "A", "nearest_14_10": "C"}[env.obs_units_layout]
        self.own_cities = {"legacy": "A", "cap_reserve_1": "B"}[env.obs_cities_layout]

    def __call__(self, obs: Mapping[str, np.ndarray]) -> int:
        self.record(obs)
        return int(self.policy_fn(obs))

    def record(self, obs: Mapping[str, np.ndarray]) -> None:
        from sim.obs_audit import (
            city_candidates,
            layout_cities,
            layout_units,
            unit_candidates,
        )

        env, w, c = self.env, self.env.world, self.c
        c["decisions"] += 1
        cands = unit_candidates(env)
        foreign = {x[0] for x in cands["foreign"]}
        hostile = {uid for uid in foreign if w.hostile(PLAYER, int(w.units[uid]["owner"]))}
        city = w.cities.get(self.city_id)
        near = set() if city is None else {uid for uid in hostile if dist(w.units[uid]["r"], w.units[uid]["c"],
                                                                         city["r"], city["c"]) <= NEAR_TARGET}
        c["near_visible"] += len(near)
        c["near_steps"] += int(bool(near))
        c["foreign_visible"] += len(foreign)
        c["hostile_visible"] += len(hostile)
        c["hostile_steps"] += int(bool(hostile))
        for name, lay in (("legacy", "A"), ("bundle", "C")):
            uids, arr, msk = layout_units(cands, lay)
            kept = set(uids)
            c[f"{name}:foreign_cut"] += len(foreign - kept)
            c[f"{name}:hostile_cut"] += len(hostile - kept)
            c[f"{name}:hostile_cut_steps"] += int(bool(hostile - kept))
            c[f"{name}:near_cut"] += len(near - kept)
            c[f"{name}:near_cut_steps"] += int(bool(near - kept))
            if lay == self.own_units:
                c["units_match"] += int(arr.tobytes() == np.ascontiguousarray(obs["units"]).tobytes()
                                        and msk.tobytes() == np.ascontiguousarray(obs["units_mask"]).tobytes())
        cc = city_candidates(env)
        rows = cc["rows"]
        tgt = [i for i, x in enumerate(rows) if x["cid"] == self.city_id and not x["own"]]
        caps = [i for i, x in enumerate(rows) if x["major_capital"]]
        c["city_rows"] += len(rows)
        c["city_over8_steps"] += int(len(rows) > 8)
        c["target_known_steps"] += int(bool(tgt))
        c["capital_known_steps"] += int(bool(caps))
        for name, lay in (("legacy", "A"), ("bundle", "B")):
            chosen, arr, msk = layout_cities(cc, lay)
            keep = set(chosen)
            c[f"{name}:target_cut_steps"] += int(bool(tgt) and tgt[0] not in keep)
            c[f"{name}:capital_cut_steps"] += int(bool(caps) and not keep.intersection(caps))
            c[f"{name}:own_city_cut_steps"] += int(any(x["own"] and i not in keep for i, x in enumerate(rows)))
            if lay == self.own_cities:
                c["cities_match"] += int(arr.tobytes() == np.ascontiguousarray(obs["cities"]).tobytes()
                                         and msk.tobytes() == np.ascontiguousarray(obs["cities_mask"]).tobytes())


def relay_rollout(env: Civ6EraEnv, snap: Mapping[str, Any], policy_fn: Callable[[Mapping[str, np.ndarray]], int],
                  city_id: int, limit: int, *, cut: bool = False) -> dict[str, Any] | None:
    """S32: :func:`countdown_rollout` (the ``RelayEnv`` deadline ``start + limit``, any AI capital = win) from an
    ``assembly`` / ``contact`` start, plus the end reason and, with ``cut=True``, the :class:`ObsCutTally` counts
    (key ``"cut"``)."""
    tally = ObsCutTally(env, policy_fn, city_id) if cut else None
    r = countdown_rollout(env, snap, tally if tally is not None else policy_fn, city_id, limit)
    if r is None:
        return None
    w = env.world
    r["horizon_cut"] = bool(not r["won"] and env.done and int(w.turn) - int(snap["turn"]) < limit)
    r["deadline_reached"] = bool(not r["won"] and int(w.turn) - int(snap["turn"]) >= limit)
    if tally is not None:
        r["cut"] = dict(tally.c)
    return r


def summarize_cut(runs: Sequence[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """Pool the :class:`ObsCutTally` counts of ``runs`` into rates (per visible unit / per decision)."""
    c: Counter[str] = Counter()
    for r in runs:
        if r is not None and "cut" in r:
            c.update(r["cut"])
    if not c["decisions"]:
        return None

    def per(a: str, b: str) -> float | None:
        return round(c[a] / c[b], 4) if c[b] else None

    out: dict[str, Any] = {"decisions": int(c["decisions"]),
                           "units_match_rate": per("units_match", "decisions"),
                           "cities_match_rate": per("cities_match", "decisions"),
                           "hostile_visible_per_step": per("hostile_visible", "decisions"),
                           "hostile_step_rate": per("hostile_steps", "decisions"),
                           "near_visible_per_step": per("near_visible", "decisions"),
                           "near_step_rate": per("near_steps", "decisions"),
                           "city_over8_rate": per("city_over8_steps", "decisions"),
                           "city_rows_mean": per("city_rows", "decisions"),
                           "target_known_rate": per("target_known_steps", "decisions"),
                           "capital_known_rate": per("capital_known_steps", "decisions")}
    for name in ("legacy", "bundle"):
        out[f"{name}:foreign_cut_rate"] = per(f"{name}:foreign_cut", "foreign_visible")
        out[f"{name}:hostile_cut_rate"] = per(f"{name}:hostile_cut", "hostile_visible")
        out[f"{name}:hostile_cut_step_rate"] = per(f"{name}:hostile_cut_steps", "hostile_steps")
        out[f"{name}:near_cut_rate"] = per(f"{name}:near_cut", "near_visible")
        out[f"{name}:near_cut_step_rate"] = per(f"{name}:near_cut_steps", "near_steps")
        out[f"{name}:target_cut_rate"] = per(f"{name}:target_cut_steps", "target_known_steps")
        out[f"{name}:capital_cut_rate"] = per(f"{name}:capital_cut_steps", "capital_known_steps")
        out[f"{name}:own_city_cut_rate"] = per(f"{name}:own_city_cut_steps", "decisions")
    return out


def summarize_relay(starts: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """:func:`summarize_countdown` plus S32 rows: start city-list size, every :data:`DECISION_CAPS` rate (all games
    and won games), the decomposition of failures with no net HP drop (recovered vs never damaged vs never
    adjacent), end reasons and the pooled observation-cut rates."""
    base = summarize_countdown(starts, runs)
    rs = [r for r in runs if r is not None]
    fails = [r for r in rs if not r["won"]]
    dec = [r["decisions"] for r in rs]
    win_dec = [r["decisions"] for r in rs if r["won"]]
    zero = [r for r in fails if (r["true_hp_drop"] or 0) <= 0]
    phys = {**base["physics"],
            "city_rows_mean": _mean([s["city_rows"] for s in starts]),
            "city_rows_over8_rate": _frac([s["city_rows"] > 8 for s in starts]),
            "known_foreign_cities_mean": _mean([s["known_foreign_cities"] for s in starts]),
            "own_cities_mean": _mean([s["own_cities"] for s in starts]),
            "ai_combat_r2_mean": _mean([s["ai_combat_r2"] for s in starts]),
            "ai_combat_total_mean": _mean([s["ai_combat_total"] for s in starts])}
    pol = {**base["policy"],
           "decisions_max": max(dec) if dec else None,
           "win_decisions_p90": _q(win_dec, 0.9),
           "win_decisions_max": max(win_dec) if win_dec else None,
           **{f"over_{cap}_rate": _frac([d > cap for d in dec]) for cap in DECISION_CAPS},
           **{f"win_over_{cap}_rate": _frac([d > cap for d in win_dec]) for cap in DECISION_CAPS},
           "fail_zero_drop": len(zero),
           "fail_zero_recovered_rate": _frac([r["max_true_drop"] > 0 for r in zero]),
           "fail_zero_never_hit_rate": _frac([r["max_true_drop"] <= 0 for r in zero]),
           "fail_zero_never_adjacent_rate": _frac([r["first_adjacent_turn"] is None for r in zero]),
           "fail_horizon_cut_rate": _frac([r["horizon_cut"] for r in fails]),
           "cut": summarize_cut(rs)}
    return {"physics": phys, "policy": pol}


def run_relay_anatomy(bands: Mapping[str, Any], *, difficulty: str = "prince", random_repeats: int = 4,
                      policies: Sequence[str] = RELAY_POLICIES, layouts: Sequence[str] = ("legacy", "bundle"),
                      limits: Mapping[str, Sequence[int]] | None = None,
                      cut_policies: Sequence[str] = RELAY_POLICIES) -> dict[str, Any]:
    """S32: ``{band: {stage: {"physics": ..., "policies": {"conquest@22/legacy": ..., ...}}}}`` for the starts of
    :func:`collect_relay_bands`. Each start is played under each ``layouts`` env (the policy reads that layout's
    observation, so trajectories may differ), for every deadline in ``limits[stage]`` (default: the Gate-G one);
    stochastic policies run ``random_repeats`` seeds per start. Policies in ``cut_policies`` also record
    :class:`ObsCutTally`. DIAGNOSTIC ONLY (true HP / AI units are read for the report)."""
    envs = {lay: relay_env(lay, difficulty=difficulty) for lay in layouts}
    res: dict[str, Any] = {"schema": RELAY_SCHEMA}
    for band, data in bands.items():
        res[band] = {}
        for label, pool in data.items():
            starts: list[dict[str, Any]] = []
            runs: dict[str, list[dict[str, Any] | None]] = {}
            lims = (limits or {}).get(label, (relay_limit(label),))
            for snap, cid in zip(pool["snaps"], pool["cids"]):
                if cid is None:
                    continue
                env0 = envs[layouts[0]]
                env0.load_snapshot(dict(snap))
                st = relay_start_state(env0.world, int(cid))
                if st is None:
                    continue
                starts.append(st)
                for lay in layouts:
                    env = envs[lay]
                    for lim in lims:
                        for name in policies:
                            for rep in range(random_repeats if name in STOCHASTIC_POLICIES else 1):
                                pol = countdown_policy(name, env, rep)
                                runs.setdefault(f"{name}@{lim}/{lay}", []).append(
                                    relay_rollout(env, snap, pol, int(cid), int(lim), cut=name in cut_policies))
            per = {key: summarize_relay(starts, rs) for key, rs in runs.items()}
            res[band][label] = {"physics": next(iter(per.values()))["physics"] if per else None,
                                "policies": {key: v["policy"] for key, v in per.items()},
                                "runs": runs, "starts": starts}
    return res


def relay_limit(label: str) -> int:
    """Gate-G ``relay_max_turns`` of a stage label (``k1`` .. ``k8`` or ``assembly`` / ``contact``)."""
    if label in RELAY_STAGES:
        return int(RELAY_STAGES[label]["limit"])
    return int(K_RELAY_LIMITS[int(label[1:])])


def countdown_as_relay_band(bands: Mapping[str, Any], ks: Sequence[int] = (8,)) -> dict[str, Any]:
    """Re-key :func:`collect_countdown_bands` output as :func:`run_relay_anatomy` input
    (``{band: {"k8": {"snaps", "cids"}}}``) so countdown and contact starts share one table."""
    return {band: {f"k{k}": {"snaps": d["snaps"][f"k{k}"], "cids": d["cids"][f"k{k}"]} for k in ks}
            for band, d in bands.items()}


def gate_headroom(win_rates: Mapping[str, float | None]) -> dict[str, float | None]:
    """``{stage: win_rate / GATE_G_THRESHOLDS[stage]}``: how far a policy's relay win rate sits above (> 1) or below
    (< 1) the Gate-G ``min_best_fitness`` of that stage. A drop of this ratio between consecutive stages is the
    cliff the curriculum has to climb (S31: ``k4 -> k8``)."""
    return {k: None if v is None else round(v / GATE_G_THRESHOLDS[k], 3) for k, v in win_rates.items()}



# ---------------------------------------------------------------- S34: Gate-H (king) relay ladder anatomy
GATE_ANATOMY_SCHEMA = "vic666reg.gate_anatomy/1"
# rl/run_gate.py gate_g / gate_h / gate_i (read only): seed bands (tr; va = tr + 100000), relay ladder (label,
# relay_max_turns, min_best_fitness) and pool order (pool i searches from band + i * 10000 with that pool's rl.relay
# flags). S36: Gate-I (emperor) trains only k1..hp150; its tr band searches only cd + hp150 (``band_pools``) while
# va also builds assembly + contact. ``probe_stages`` (read-only S36 checks, never a Gate stage) replays those two
# with the Gate-H deadlines; their thresholds are the Gate-H ones, as a reference for the headroom column only.
GATE_LADDERS: dict[str, dict[str, Any]] = {
    "prince": {
        "gate": "gate_g", "tag": "g20", "seeds": {"tr": 4_100_000, "va": 4_200_000},
        "stages": (("k1", 4, 0.50), ("k2", 6, 0.50), ("k4", 10, 0.45), ("k8", 16, 0.40), ("assembly", 22, 0.25),
                   ("contact", 30, 0.1875)),
        "pools": ("cd", "assembly", "contact"),
    },
    "king": {
        "gate": "gate_h", "tag": "h21", "seeds": {"tr": 5_100_000, "va": 5_200_000},
        "stages": (("k1", 4, 0.50), ("k2", 6, 0.50), ("k4", 10, 0.48), ("k8", 16, 0.47), ("hp150", 18, 0.20),
                   ("assembly", 22, 0.14), ("contact", 30, 0.08)),
        "pools": ("cd", "hp150", "assembly", "contact"),
    },
    "emperor": {
        "gate": "gate_i", "tag": "i22", "seeds": {"tr": 6_100_000, "va": 6_200_000},
        "stages": (("k1", 4, 0.50), ("k2", 6, 0.50), ("k4", 10, 0.50), ("k8", 16, 0.37), ("hp150", 18, 0.17)),
        "pools": ("cd", "hp150", "assembly", "contact"),
        "band_pools": {"tr": ("cd", "hp150"), "va": ("cd", "hp150", "assembly", "contact")},
        "probe_stages": (("assembly", 22, 0.14), ("contact", 30, 0.08)),
    },
}
# rl.relay search flags of each pool: (min_units, max_dist, max_known_hp); "cd" = capture_countdown k = 1, 2, 4, 8.
GATE_POOL_FLAGS: dict[str, tuple[int, int, float | None]] = {
    "hp150": (2, 3, 150.0), "assembly": (4, 2, None), "contact": (2, 3, None)}
COUNTDOWN_KS = (1, 2, 4, 8)
# rl/sil.py + rl/run_gate.py training_args (read only): the pending buffer is split per env
# (PENDING_BYTES // n_envs, n_envs = --workers 6 x --envs-per-worker 2), each step is charged zlib(level 1) of the
# observation bytes + OVERHEAD, and episode_uniform keeps at most max_per_episode steps of a finished episode.
SIL_PENDING_BYTES = 32_000_000
SIL_ENVS = 12
SIL_OVERHEAD = 320
SIL_MAX_PER_EPISODE = 64
BURST_MAX_TURNS = 3  # rl/vec_env.RelayEnv: burst_conquest = won and elapsed <= 3, sustained = won and elapsed >= 4
GATE_POLICIES = ("conquest", "eps25", "eps50", "random")


def gate_ladder(difficulty: str = "king") -> dict[str, Any]:
    """The Gate ladder of ``difficulty`` (``"prince"`` = Gate-G, ``"king"`` = Gate-H, ``"emperor"`` = Gate-I)."""
    return GATE_LADDERS[difficulty]


def gate_stages(difficulty: str = "king") -> tuple[tuple[str, int, float], ...]:
    """S36: the Gate stages of ``difficulty`` followed by its read-only ``probe_stages`` (emperor only)."""
    lad = GATE_LADDERS[difficulty]
    return tuple(lad["stages"]) + tuple(lad.get("probe_stages", ()))


def is_probe_stage(difficulty: str, label: str) -> bool:
    return any(lab == label for lab, _, _ in GATE_LADDERS[difficulty].get("probe_stages", ()))


def gate_stage_limit(difficulty: str, label: str) -> int:
    return int(next(lim for lab, lim, _ in gate_stages(difficulty) if lab == label))


def gate_thresholds(difficulty: str = "king") -> dict[str, float]:
    return {lab: float(th) for lab, _, th in gate_stages(difficulty)}


def gate_pool_stride(difficulty: str, band: str, n: int | None = None) -> int:
    """S38: seed distance between consecutive pools of a band (``rl/run_gate.countdown_gate``, A36):
    ``max(10000, cd budget, contact budget)`` for ``n`` starts; ``n = None`` -> the fixed 10000 (every
    Gate default size, e.g. emperor ``n <= 76``)."""
    if n is None:
        return 10_000
    lad = GATE_LADDERS[difficulty]
    pools = lad.get("band_pools", {}).get(band, lad["pools"])
    other = next((p for p in pools if p != "cd"), None)
    return max(10_000, gate_pool_budget(difficulty, band, "cd", n),
               gate_pool_budget(difficulty, band, other, n) if other else 0)


def gate_pool_seed(difficulty: str, band: str, pool: str, n: int | None = None) -> int:
    """First seed of ``pool`` in ``band``: band start + pool index x :func:`gate_pool_stride` (S38: pass ``n`` to get
    the A36 dynamic spacing; ``n = None`` keeps the fixed ``i * 10000``, identical for every default Gate size)."""
    lad = GATE_LADDERS[difficulty]
    return int(lad["seeds"][band] + gate_pool_stride(difficulty, band, n) * lad["pools"].index(pool))


def gate_pool_budget(difficulty: str, band: str, pool: str, n: int) -> int:
    """Seeds the Gate would search for a pool of ``n`` starts (``rl/run_gate.countdown_gate`` + ``rl.relay`` default
    budgets): king ``max(20 n, 600)``; emperor (A36 / S38) countdown ``max(130 n, 4200)``, other pools
    ``max(30 n, 1000)``; prince unscaled (32 / 16) countdown ``max(6 n, 200)``, scaled
    ``max(200, ceil(200 n / (32 | 16)))``, contact pools ``10 n``."""
    if difficulty == "emperor":
        return max(130 * n, 4200) if pool == "cd" else max(30 * n, 1000)
    if difficulty == "king":
        return max(20 * n, 600)
    if pool != "cd":
        return 10 * n
    base = 32 if band == "tr" else 16
    if n == base:
        return max(6 * n, 200)
    return max(200, -(-200 * n // base))


def collect_gate_pool(difficulty: str, band: str, pool: str, n: int, *,
                      max_seeds: int | None = None, max_turn: int = 79) -> dict[str, Any]:
    """Starts of one Gate pool, built as ``rl.relay`` builds them for ``rl/run_gate.py`` (conquest line, medieval,
    ``max_turn = 79``, legacy env, sequential seed search). Returns ``{label: {"snaps", "cids", "stats", "spec"}}``:
    ``k1`` .. ``k8`` for ``"cd"`` (``cids`` = the captured capital), else one label whose ``cids`` is the remembered
    capital that made the start a contact start.

    S40: ``max_turn`` (default 79 = the Gate pools, unchanged) is the read-only ``horizon`` what-if knob of a contact
    pool: the search takes each seed's first contact at turn <= ``max_turn``, so ``max_turn = 80 - limit + 1`` keeps
    exactly the starts with ``turns_left >= limit`` (``spec["max_turn"]`` is recorded only when it is not 79)."""
    from sim.snapshot_pool import siege_contact

    seed = gate_pool_seed(difficulty, band, pool, n)
    budget = max_seeds or gate_pool_budget(difficulty, band, pool, n)
    if pool == "cd":
        st: dict[str, Any] = {}
        snaps, cids = collect_countdown_snapshots(difficulty=difficulty, n=n, seed_start=seed, max_seeds=budget,
                                                  ks=COUNTDOWN_KS, max_turn=max_turn, stats=st)
        return {lab: {"snaps": snaps[lab], "cids": cids[lab], "stats": st[lab],
                      "spec": {"pool": "cd", "seed_start": seed, "budget": budget, "capture": st["capture"],
                               **({} if max_turn == 79 else {"max_turn": int(max_turn)})}}
                for lab in snaps}
    min_units, max_dist, hp = GATE_POOL_FLAGS[pool]
    point = None if hp is None else int(hp)
    st = {}
    label = cliff_label(point)
    snaps = collect_cliff_snapshots(difficulty=difficulty, n=n, seed_start=seed, max_seeds=budget, points=(point,),
                                    max_turn=max_turn, min_units=min_units, max_dist=max_dist, stats=st)[label]
    env = relay_env(difficulty=difficulty)
    cids: list[int | None] = []
    for snap in snaps:
        env.load_snapshot(dict(snap))
        hit = siege_contact(env.world, min_units, max_dist, hp)
        cids.append(None if hit is None else int(hit["city_id"]))
    return {pool: {"snaps": snaps, "cids": cids, "stats": st[label],
                   "spec": {"pool": pool, "seed_start": seed, "budget": budget, "min_units": min_units,
                            "max_dist": max_dist, "max_known_hp": hp,
                            **({} if max_turn == 79 else {"max_turn": int(max_turn)})}}}


def gate_start_state(w: World, city_id: int) -> dict[str, Any] | None:
    """S34 (DIAGNOSTIC ONLY: true wall / city HP and the player's whole army): :func:`relay_start_state` plus the
    ancient-wall and siege-train physics of a start -- walls standing (``wall_hp > 0``), owned rams / catapults /
    trebuchets and the hex distance of the nearest ram and nearest bombard (catapult / trebuchet) to the target.
    S36 (additive): medieval walls (``wall_level == 2``), owned siege towers, towers within 3 tiles, nearest tower."""
    st = relay_start_state(w, city_id)
    if st is None:
        return None
    city = w.cities[city_id]
    near: dict[str, int | None] = {"ram": None, "bombard": None, "tower": None}
    owned: Counter[str] = Counter()
    tower_r3 = 0
    for u in w.units_of(PLAYER).values():
        key = _unit_key(w, u)
        owned[key] += 1
        kind = ("ram" if key == "BATTERING_RAM" else "bombard" if key in BOMBARD_UNITS
                else "tower" if key == "SIEGE_TOWER" else None)
        if kind is not None:
            d = dist(u["r"], u["c"], city["r"], city["c"])
            near[kind] = d if near[kind] is None else min(near[kind], d)  # type: ignore[type-var]
            tower_r3 += int(kind == "tower" and d <= 3)
    return {**st,
            "walls_standing": bool(st["wall_hp"] > 0),
            "walls_built": bool(st["wall_max_hp"] > 0),
            "trebuchet_owned": int(owned.get("TREBUCHET", 0)),
            "bombard_owned": int(sum(owned.get(k, 0) for k in BOMBARD_UNITS)),
            "ram_nearest": near["ram"],
            "bombard_nearest": near["bombard"],
            "medieval_walls": bool(w.wall_level(city) >= 2),
            "tower_owned": int(owned.get("SIEGE_TOWER", 0)),
            "tower_r3": int(tower_r3),
            "tower_nearest": near["tower"]}


class SilMeter:
    """Policy wrapper that charges every decision the bytes ``rl/sil.SILBuffer`` would hold for it in the pending
    queue (``zlib.compress(obs bytes, 1) + SIL_OVERHEAD``, keys in observation order), then calls the policy with the
    same observation. Reads only the observation it is given; draws no random numbers."""

    def __init__(self, policy_fn: Callable[[Mapping[str, np.ndarray]], int]) -> None:
        self.policy_fn = policy_fn
        self.bytes = 0
        self.n = 0

    def __call__(self, obs: Mapping[str, np.ndarray]) -> int:
        import zlib

        self.bytes += len(zlib.compress(b"".join(np.ascontiguousarray(v).tobytes() for v in obs.values()), 1))
        self.bytes += SIL_OVERHEAD
        self.n += 1
        return int(self.policy_fn(obs))


def gate_rollout(env: Civ6EraEnv, snap: Mapping[str, Any], policy_fn: Callable[[Mapping[str, np.ndarray]], int],
                 city_id: int, limit: int, *, cut: bool = False) -> dict[str, Any] | None:
    """S34: :func:`relay_rollout` plus what ``rl.vec_env.RelayEnv`` logs for a win (``elapsed`` turns, ``burst`` =
    won within :data:`BURST_MAX_TURNS`, ``sustained`` = later) and the SIL pending bytes of the episode
    (:class:`SilMeter`; ``sil_front_cut`` = more than the per-env share ``SIL_PENDING_BYTES // SIL_ENVS``)."""
    meter = SilMeter(policy_fn)
    r = relay_rollout(env, snap, meter, city_id, limit, cut=cut)
    if r is None:
        return None
    elapsed = int(env.world.turn) - int(snap["turn"])
    r.update({
        "elapsed": elapsed,
        "burst": bool(r["won"] and elapsed <= BURST_MAX_TURNS),
        "sustained": bool(r["won"] and elapsed > BURST_MAX_TURNS),
        "sil_bytes": int(meter.bytes),
        "sil_front_cut": bool(meter.bytes > SIL_PENDING_BYTES // SIL_ENVS),
        "walls_standing": bool(r["wall_hp"] > 0),
        "walls_down": bool(r["fell"] or (r["end_wall_hp"] is not None and r["end_wall_hp"] <= 0)),
    })
    return r


def summarize_gate(starts: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """:func:`summarize_relay` plus the S34 rows: wall / siege-train start physics, burst vs sustained wins, the win
    length distribution and the SIL fit (bytes per decision, per-env pending capacity, front cut of won games,
    the share of a won game ``max_per_episode`` keeps)."""
    base = summarize_relay(starts, runs)
    rs = [r for r in runs if r is not None]
    wins = [r for r in rs if r["won"]]
    fails = [r for r in rs if not r["won"]]
    standing = [r for r in rs if r["walls_standing"]]
    dec = sum(r["decisions"] for r in rs)
    per_dec = sum(r["sil_bytes"] for r in rs) / dec if dec else None
    win_dec = [r["decisions"] for r in wins]
    phys = {**base["physics"],
            "walls_standing_rate": _frac([s["walls_standing"] for s in starts]),
            "walls_built_rate": _frac([s["walls_built"] for s in starts]),
            "wall_hp_standing_mean": _mean([s["wall_hp"] for s in starts if s["walls_standing"]]),
            "ram_owned_rate": _frac([s["ram_owned"] > 0 for s in starts]),
            "bombard_owned_rate": _frac([s["bombard_owned"] > 0 for s in starts]),
            "trebuchet_owned_rate": _frac([s["trebuchet_owned"] > 0 for s in starts]),
            "ram_r3_rate": _frac([s["ram_r3"] > 0 for s in starts]),
            "bombard_r3_rate": _frac([s["bombard_r3"] > 0 for s in starts]),
            "ram_nearest_median": _median([s["ram_nearest"] for s in starts if s["ram_nearest"] is not None]),
            "bombard_nearest_median": _median([s["bombard_nearest"] for s in starts
                                               if s["bombard_nearest"] is not None]),
            # S36 (additive; .get keeps pre-S36 start records readable)
            "medieval_walls_rate": _frac([bool(s.get("medieval_walls")) for s in starts]),
            "tower_owned_rate": _frac([s.get("tower_owned", 0) > 0 for s in starts]),
            "tower_r3_rate": _frac([s.get("tower_r3", 0) > 0 for s in starts])}
    pol = {**base["policy"],
           "burst_rate": _frac([r["burst"] for r in rs]),
           "sustained_rate": _frac([r["sustained"] for r in rs]),
           "burst_share_of_wins": _frac([r["burst"] for r in wins]),
           "win_elapsed_median": _median([r["elapsed"] for r in wins]),
           "win_decisions_p50": _median(win_dec),
           "walls_standing_runs": len(standing),
           "walls_down_rate": _frac([r["walls_down"] for r in standing]),
           "walls_standing_win_rate": _frac([r["won"] for r in standing]),
           "walls_fallen_win_rate": _frac([r["won"] for r in rs if not r["walls_standing"]]),
           "fail_walls_up_end_rate": _frac([(r["end_wall_hp"] or 0) > 0 for r in fails if r["walls_standing"]]),
           "sil_bytes_per_decision": None if per_dec is None else round(per_dec, 1),
           "sil_fit_decisions": None if not per_dec else int(SIL_PENDING_BYTES // SIL_ENVS // per_dec),
           "win_sil_front_cut_rate": _frac([r["sil_front_cut"] for r in wins]),
           "win_keep_ratio_median": _median([min(SIL_MAX_PER_EPISODE, d) / d for d in win_dec if d]),
           "win_kept_per_turn_median": _median([min(SIL_MAX_PER_EPISODE, r["decisions"]) / max(1, r["elapsed"])
                                                for r in wins])}
    return {"physics": phys, "policy": pol}


def run_gate_stage(pool: Mapping[str, Any], label: str, *, difficulty: str = "king",
                   policies: Sequence[str] = GATE_POLICIES, layouts: Sequence[str] = ("legacy", "bundle"),
                   random_repeats: int = 4, limit: int | None = None, keep_runs: bool = False) -> dict[str, Any]:
    """S34: play every start of one Gate stage (``pool`` = one :func:`collect_gate_pool` entry) under each
    ``layouts`` env (:func:`relay_env`; the policy reads that layout's observation) with the Gate deadline (or
    ``limit``); stochastic policies run ``random_repeats`` seeds per start, every run records :class:`ObsCutTally`.
    Returns ``{"physics", "policies": {"conquest@16/legacy": ...}}`` (+ ``"runs"`` / ``"starts"`` with
    ``keep_runs``). DIAGNOSTIC ONLY (true HP / AI units are read for the report)."""
    lim = int(limit if limit is not None else gate_stage_limit(difficulty, label))
    envs = {lay: relay_env(lay, difficulty=difficulty) for lay in layouts}
    starts: list[dict[str, Any]] = []
    runs: dict[str, list[dict[str, Any] | None]] = {}
    for snap, cid in zip(pool["snaps"], pool["cids"]):
        if cid is None:
            continue
        env0 = envs[layouts[0]]
        env0.load_snapshot(dict(snap))
        st = gate_start_state(env0.world, int(cid))
        if st is None:
            continue
        starts.append(st)
        for lay in layouts:
            env = envs[lay]
            for name in policies:
                for rep in range(random_repeats if name in STOCHASTIC_POLICIES else 1):
                    runs.setdefault(f"{name}@{lim}/{lay}", []).append(
                        gate_rollout(env, snap, countdown_policy(name, env, rep), int(cid), lim, cut=True))
    per = {key: summarize_gate(starts, rs) for key, rs in runs.items()}
    out: dict[str, Any] = {"limit": lim, "physics": next(iter(per.values()))["physics"] if per else None,
                           "policies": {key: v["policy"] for key, v in per.items()}}
    if keep_runs:
        out.update(runs=runs, starts=starts)
    return out


def _gate_stage_unit(pool: Mapping[str, Any], label: str, difficulty: str, layout: str, policy: str,
                     random_repeats: int, keep_runs: bool, limit: int | None = None) -> dict[str, Any]:
    return run_gate_stage(pool, label, difficulty=difficulty, policies=(policy,), layouts=(layout,),
                          random_repeats=random_repeats, keep_runs=keep_runs, limit=limit)


def _stage_limits(difficulty: str, label: str, extra: Mapping[str, Sequence[int]] | None) -> list[int]:
    """The Gate deadline of ``label`` first, then the distinct ``extra[label]`` ones."""
    gate = gate_stage_limit(difficulty, label)
    return [gate, *sorted({int(x) for x in (extra or {}).get(label, ()) if int(x) != gate})]


def parse_extra_limits(spec: str | None) -> dict[str, list[int]]:
    """``"assembly:30,38;contact:38"`` -> ``{"assembly": [30, 38], "contact": [38]}``."""
    out: dict[str, list[int]] = {}
    for part in (spec or "").split(";"):
        if part.strip():
            lab, _, vals = part.partition(":")
            out[lab.strip()] = [int(v) for v in vals.split(",") if v.strip()]
    return out


def _collect_unit(difficulty: str, band: str, pool: str, n: int, max_seeds: int | None, max_turn: int = 79
                  ) -> dict[str, Any]:
    return collect_gate_pool(difficulty, band, pool, n, max_seeds=max_seeds, max_turn=max_turn)


def run_gate_anatomy(*, difficulty: str = "king", n_tr: int = 64, n_va: int = 32,
                     pools: Sequence[str] | None = None, policies: Sequence[str] = GATE_POLICIES,
                     layouts: Sequence[str] = ("legacy", "bundle"), random_repeats: int = 4,
                     max_seeds: int | None = None, jobs: int = 1, keep_runs: bool = False,
                     extra_limits: Mapping[str, Sequence[int]] | None = None,
                     pool_cache: str | PoolCache | None = None) -> dict[str, Any]:
    """S34: the whole Gate ladder of ``difficulty`` (king = Gate-H, prince = Gate-G) for both seed bands:
    ``{"schema", "difficulty", "tr": {stage: {"limit", "physics", "policies", "yield", "spec"}}, "va": ...,
    "cliff": gate_cliff(...)}``. Work runs in two phases -- collect each (band, pool), then play each
    (band, stage, layout, policy) -- in a process pool when ``jobs > 1``; every unit is deterministic and
    independent, so the result does not depend on ``jobs``. ``extra_limits`` (``{stage: [turns, ...]}``) also plays
    those relay deadlines (keys ``"conquest@30/legacy"``, ...); ``limit`` and the cliff table stay on the Gate's.
    S41: ``pool_cache`` (a path or :class:`PoolCache`) stores / reuses the collected pools; same result."""
    lad = GATE_LADDERS[difficulty]
    units = [(band, pool, n) for band, n in (("tr", n_tr), ("va", n_va)) if n > 0 for pool in (pools or lad["pools"])]
    ex = None
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        ex = ProcessPoolExecutor(max_workers=jobs)
    try:
        cargs = [(difficulty, band, pool, n, max_seeds) for band, pool, n in units]
        collected = collect_gate_pools(cargs, ex, pool_cache)
        stage_pools = [(band, label, data) for (band, _p, _n), part in zip(units, collected)
                       for label, data in part.items()]
        lims = {label: _stage_limits(difficulty, label, extra_limits) for _b, label, _d in stage_pools}
        pargs = [(data, label, difficulty, lay, pol, random_repeats, keep_runs, lim)
                 for band, label, data in stage_pools for lim in lims[label] for lay in layouts for pol in policies]
        played = list(ex.map(_gate_stage_unit, *zip(*pargs)) if ex else (_gate_stage_unit(*a) for a in pargs))
    finally:
        if ex is not None:
            ex.shutdown()
    res: dict[str, Any] = {"schema": GATE_ANATOMY_SCHEMA, "difficulty": difficulty, "gate": lad["gate"],
                           "sizes": {"tr": n_tr, "va": n_va}, "policies": list(policies), "layouts": list(layouts),
                           "random_repeats": random_repeats}
    k = 0
    for band, label, data in stage_pools:
        out: dict[str, Any] = {"yield": data["stats"], "spec": data["spec"], "policies": {}}
        for _ in range(len(layouts) * len(policies) * len(lims[label])):
            part = played[k]
            k += 1
            out.setdefault("limit", part["limit"])
            if out.get("physics") is None:
                out["physics"] = part["physics"]
            out["policies"].update(part["policies"])
            if keep_runs:
                out.setdefault("runs", {}).update(part["runs"])
                out.setdefault("starts", part["starts"])
        res.setdefault(band, {})[label] = out
    order = [lab for lab, _, _ in gate_stages(difficulty)]
    for band in ("tr", "va"):
        if band in res:
            res[band] = {lab: res[band][lab] for lab in order if lab in res[band]}
    res["cliff"] = gate_cliff(res)
    return res


def gate_cliff(res: Mapping[str, Any]) -> dict[str, Any]:
    """Per band, layout and policy: the win rate of every stage in ladder order, its headroom over the Gate's
    ``min_best_fitness`` and the two-sided Fisher p between consecutive stages. The bottleneck is the stage with
    the lowest headroom; the cliff is the consecutive pair with the largest headroom drop. S36: read-only
    ``probe_stages`` (emperor ``assembly`` / ``contact``) get rows (``"probe": True``, headroom against the Gate-H
    reference threshold) but never decide the bottleneck or the cliff."""
    thr = gate_thresholds(res["difficulty"])
    out: dict[str, Any] = {}
    for band in ("tr", "va"):
        if band not in res:
            continue
        stages = [lab for lab, _, _ in gate_stages(res["difficulty"]) if lab in res[band]]
        for lay in res["layouts"]:
            for name in res["policies"]:
                rows = []
                for lab in stages:
                    p = res[band][lab]["policies"].get(f"{name}@{res[band][lab]['limit']}/{lay}")
                    if p is None or not p["runs"]:
                        continue
                    row = {"stage": lab, "won": int(p["won"]), "runs": int(p["runs"]),
                           "win_rate": p["win_rate"], "headroom": round(p["win_rate"] / thr[lab], 3)}
                    if is_probe_stage(res["difficulty"], lab):
                        row["probe"] = True
                    rows.append(row)
                for a, b in pairwise(rows):
                    b["fisher_p_prev"] = fisher_exact_two_sided(a["won"], a["runs"], b["won"], b["runs"])
                    b["headroom_drop"] = round(a["headroom"] - b["headroom"], 3)
                gate_rows = [x for x in rows if not x.get("probe")]
                if not gate_rows:
                    continue
                low = min(gate_rows, key=lambda x: x["headroom"])
                drop = max(gate_rows[1:], key=lambda x: x["headroom_drop"], default=None)
                out[f"{band}/{lay}/{name}"] = {
                    "rows": rows, "bottleneck": low["stage"], "bottleneck_headroom": low["headroom"],
                    "cliff": None if drop is None else drop["stage"],
                    "cliff_drop": None if drop is None else drop["headroom_drop"]}
    return out


def compare_difficulties(base: Mapping[str, Any], cand: Mapping[str, Any], *, layout: str = "legacy"
                         ) -> dict[str, Any]:
    """Stage-by-stage win rates of two :func:`run_gate_anatomy` results (e.g. prince Gate-G vs king Gate-H) for the
    stages both ladders share, with the two-sided Fisher p of each pair: ``{"band/policy": [row, ...]}``."""
    out: dict[str, Any] = {}
    for band in ("tr", "va"):
        if band not in base or band not in cand:
            continue
        for name in cand["policies"]:
            rows = []
            for lab, _, _ in gate_stages(cand["difficulty"]):
                if lab not in base[band] or lab not in cand[band]:
                    continue
                pb = base[band][lab]["policies"].get(f"{name}@{base[band][lab]['limit']}/{layout}")
                pc = cand[band][lab]["policies"].get(f"{name}@{cand[band][lab]['limit']}/{layout}")
                if not pb or not pc or not pb["runs"] or not pc["runs"]:
                    continue
                rows.append({"stage": lab, "base": pb["win_rate"], "cand": pc["win_rate"],
                             "delta": round(pc["win_rate"] - pb["win_rate"], 4),
                             "fisher_p": fisher_exact_two_sided(int(pb["won"]), int(pb["runs"]), int(pc["won"]),
                                                                int(pc["runs"]))})
            out[f"{band}/{name}"] = rows
    return out


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _num(x: Any) -> str:
    return "—" if x is None else f"{x:g}" if isinstance(x, float) else str(x)


def format_gate_tables(res: Mapping[str, Any]) -> str:
    """Markdown: start physics, policy outcomes (burst / sustained, win length, SIL fit) and the observation cut
    (legacy vs bundle) per band and stage, then the headroom / cliff ladder."""
    lines: list[str] = []
    for band in ("tr", "va"):
        if band not in res:
            continue
        lines += [f"### {res['difficulty']} · {band}", "",
                  ("| 단계 | 시작점 | 턴 | 성벽 잔존 | 성벽 HP | 총 HP 중앙 | 공성추 보유/3칸/최근접 | "
                   "투석·트레뷰셋 보유/3칸 | 공성탑 보유/3칸 | 중세 성벽 | 반경 2 근접 | 반경 2 AI 수비 |"),
                  "|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|"]
        for lab, d in res[band].items():
            ph = d["physics"]
            if ph is None:
                continue
            lines.append(f"| `{lab}` | {ph['n']} | {_num(ph['turn_mean'])} | {_pct(ph['walls_standing_rate'])} | "
                         f"{_num(ph['wall_hp_standing_mean'])} | {_num(ph['total_hp_median'])} | "
                         f"{_pct(ph['ram_owned_rate'])} / {_pct(ph['ram_r3_rate'])} / {_num(ph['ram_nearest_median'])} | "
                         f"{_pct(ph['bombard_owned_rate'])} / {_pct(ph['bombard_r3_rate'])} | "
                         f"{_pct(ph.get('tower_owned_rate'))} / {_pct(ph.get('tower_r3_rate'))} | "
                         f"{_pct(ph.get('medieval_walls_rate'))} | "
                         f"{_num(ph['melee_r2_mean'])} | {_num(ph['ai_combat_r2_mean'])} |")
        lines += ["", ("| 단계·정책 | 정복률 | burst / sustained | 승리 턴 중앙 | 승리판 결정 중앙 / 90% / 최대 | "
                       "결정당 바이트 · 32 MB 수용 | 승리판 앞부분 절단 | 64개 보존율 | 성벽 붕괴 |"),
                  "|---|---:|---|---:|---|---|---:|---:|---:|"]
        for lab, d in res[band].items():
            for key, p in d["policies"].items():
                lines.append(f"| `{lab}` {key} | {_pct(p['win_rate'])} ({p['won']}/{p['runs']}) | "
                             f"{_pct(p['burst_rate'])} / {_pct(p['sustained_rate'])} | {_num(p['win_elapsed_median'])} | "
                             f"{_num(p['win_decisions_p50'])} / {_num(p['win_decisions_p90'])} / "
                             f"{_num(p['win_decisions_max'])} | {_num(p['sil_bytes_per_decision'])} · "
                             f"{_num(p['sil_fit_decisions'])} | {_pct(p['win_sil_front_cut_rate'])} | "
                             f"{_num(p['win_keep_ratio_median'])} | {_pct(p['walls_down_rate'])} |")
        lines += ["", ("| 단계·정책 | 목표 3칸 수비 절단 legacy → bundle | 적대 유닛 절단 | 목표 수도 행 절단 | "
                       "AI 수도 전부 절단 |"), "|---|---|---|---|---|"]
        for lab, d in res[band].items():
            for key, p in d["policies"].items():
                c = p.get("cut")
                if not c or not key.endswith("/legacy"):
                    continue
                lines.append(f"| `{lab}` {key} | {_pct(c['legacy:near_cut_rate'])} → {_pct(c['bundle:near_cut_rate'])} | "
                             f"{_pct(c['legacy:hostile_cut_rate'])} → {_pct(c['bundle:hostile_cut_rate'])} | "
                             f"{_pct(c['legacy:target_cut_rate'])} → {_pct(c['bundle:target_cut_rate'])} | "
                             f"{_pct(c['legacy:capital_cut_rate'])} → {_pct(c['bundle:capital_cut_rate'])} |")
        lines.append("")
    st = gate_stages(res["difficulty"])
    lines += ["### 통과선 대비 여유 (정복률 / min_best_fitness)", "",
              "| 대역/레이아웃/정책 | " + " | ".join(lab + ("*" if is_probe_stage(res["difficulty"], lab) else "")
                                              for lab, _, _ in st)
              + " | 병목 | 최대 절벽 |", "|---|" + "---|" * (len(st) + 2)]
    for key, c in res["cliff"].items():
        by = {r["stage"]: r for r in c["rows"]}
        cells = [f"{_pct(by[lab]['win_rate'])} ({by[lab]['headroom']:.2f}×)" if lab in by else "—"
                 for lab, _, _ in st]
        lines.append(f"| {key} | " + " | ".join(cells) + f" | `{c['bottleneck']}` | `{c['cliff']}` "
                     f"(−{_num(c['cliff_drop'])}) |")
    return "\n".join(lines) + "\n"


def _gate_main(args: argparse.Namespace) -> int:
    diff = args.difficulty or "king"
    if diff not in GATE_LADDERS:
        raise SystemExit(f"--gate-anatomy supports {tuple(GATE_LADDERS)}, got {diff!r}")
    pools = [x.strip() for x in args.gate_pools.split(",") if x.strip()] if args.gate_pools else None
    bad = [x for x in pools or () if x not in GATE_LADDERS[diff]["pools"]]
    if bad:
        raise SystemExit(f"unknown --gate-pools {bad[0]!r} for {diff}; expected some of {GATE_LADDERS[diff]['pools']}")
    layouts = [x.strip() for x in args.gate_layouts.split(",") if x.strip()]
    pols = [x.strip() for x in args.gate_policies.split(",") if x.strip()]
    res = run_gate_anatomy(difficulty=diff, n_tr=args.gate_n_tr, n_va=args.gate_n_va, pools=pools, policies=pols,
                           layouts=layouts, random_repeats=args.gate_repeats, max_seeds=args.gate_max_seeds,
                           jobs=args.jobs, keep_runs=args.gate_keep_runs,
                           extra_limits=parse_extra_limits(args.gate_extra_limits), pool_cache=args.pool_cache)
    sys.stdout.write(format_gate_tables(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


# ============================================================================================ S35
# Read-only tactical geometry audit (H39 melee / march metrics for any policy_fn) and the Gate-H (king) ``assembly``
# failure decomposition. DIAGNOSTIC ONLY: the hooks read hidden state (true wall / city HP, AI units, the player's
# whole army) for the developer report and are never part of an observation, reward, action mask or policy input.
# Every hook calls the original method with the same arguments and draws no random numbers, so the episode
# (``state_hash`` per step) is identical with and without them (tests/sim/test_s35_king_walls_l2_and_tactical_geometry.py).

TACTICS_SCHEMA = "vic666reg.tactical_geometry/1"
ASSEMBLY_FAIL_SCHEMA = "vic666reg.assembly_failure/1"
MARCH_BANDS: tuple[tuple[str, int, int | None], ...] = (("2..3", 2, 3), ("4..8", 4, 8), (">=9", 9, None))
MARCH_KINDS = ("CLOSER", "SAME", "FARTHER", "ATTACK", "PASS", "FORT", "OTHER")
MELEE_ADJ_KINDS = ("ATK_CAP", "ATK_OTHER", "MOVE_AWAY", "MOVE_SAME", "MOVE_CLOSER", "PASS", "FORT", "OTHER")
TACTICS_POLICIES = ("conquest", "eps25", "eps50", "random")
# Exclusive primary cause of a failed relay episode (S35 §1.3, checked in this order).
FAIL_CAUSES = ("1a_no_siege_support", "2a_ram_destroyed", "2b_ram_never_adjacent", "1b_breach_insufficient",
               "3_attackers_lost", "4_city_regen")
WHAT_IF_ARMS = ("none", "no_walls", "walls_down", "ram_everywhere", "no_strike")
# S36: CONTRACT v0.5 candidate rule counterfactuals (L2 wiki gaps of S35 / H40), probe only -- see L2RuleHooks.
L2_WHAT_IFS = ("enemy_heal_5", "no_siege_wall_repair", "l2_v05_bundle")
L2_ARMS = ("none", *L2_WHAT_IFS)
RAM_BLOCKS = ("enemy", "friendly_full", "city", "impassable", "move_points")


def _march_band(d: int) -> str | None:
    for name, lo, hi in MARCH_BANDS:
        if d >= lo and (hi is None or d <= hi):
            return name
    return None


def known_capital_target(w: World, r: int, c: int) -> tuple[int, int, int] | None:
    """The march target of a unit at (r, c): the nearest remembered (public ``known_cities``) major-AI capital, at
    war first, as ``(city_id, row, col)``. Uses only the player's memory (position, owner, capital flag) plus the
    player's own war state, so a policy could know it too."""
    best = None
    for cid, kc in w.known_cities.items():
        owner = int(kc["owner"])
        if not kc.get("capital") or not (1 <= owner < w.n_major):
            continue
        key = (0 if w.players[owner]["at_war"] else 1, dist(r, c, int(kc["r"]), int(kc["c"])), int(cid))
        if best is None or key < best[0]:
            best = (key, (int(cid), int(kc["r"]), int(kc["c"])))
    return None if best is None else best[1]


class TacticalGeometry:
    """S35 policy wrapper: before every player combat-unit decision it grades the state, calls the policy with the
    same observation and files the chosen action under the H39 tactical geometry counters (``self.c``):

    - ``capture``: a legal ``a1..a6`` is ``MK_CAPTURE_CITY`` (any hostile city) -> was a capture chosen;
    - ``mac`` (melee adjacent capital): a legal ``a1..a6`` is ``MK_ATTACK_CITY`` on a major-AI capital -> chosen
      ``ATK_CAP`` / ``ATK_OTHER`` / ``MOVE_AWAY`` / ``MOVE_SAME`` / ``MOVE_CLOSER`` / ``PASS`` / ``FORT`` / ``OTHER``;
    - ``ranged``: any ``A_RANGED`` slot legal -> was a ranged attack chosen;
    - ``march:<band>``: the unit is 2+ hexes from :func:`known_capital_target` and some ``a1..a6`` is legal ->
      ``CLOSER`` / ``SAME`` / ``FARTHER`` (an ``MK_MOVE``), ``ATTACK`` (a melee move onto a unit / city),
      ``PASS``, ``FORT`` or ``OTHER``; bands ``2..3``, ``4..8``, ``>=9``;
    - ``pingpong``: an ``MK_MOVE`` of a combat unit that returns to the tile it left on its previous move
      (``pos[t] == pos[t-2]`` of that unit's move trail), over moves with a known previous move;
    - ``dir``: the ``a1..a6`` histogram of combat-unit decisions.

    Reads the world only to classify (``move_kind`` has no side effects); draws no random numbers."""

    def __init__(self, env: Civ6EraEnv, policy_fn: Callable[[Mapping[str, np.ndarray]], int]) -> None:
        self.env, self.policy_fn = env, policy_fn
        self.c: Counter[str] = Counter()
        self.trail: dict[int, list[tuple[int, int]]] = {}

    def __call__(self, obs: Mapping[str, np.ndarray]) -> int:
        st = self.grade(obs)
        a = int(self.policy_fn(obs))
        if st is not None:
            self.record(st, a)
        return a

    def grade(self, obs: Mapping[str, np.ndarray]) -> dict[str, Any] | None:
        from sim.env import A_MOVE, A_RANGED, PH_UNIT

        env, w = self.env, self.env.world
        if env.phase != PH_UNIT or env.active_unit not in w.units:
            return None
        u = w.units[env.active_unit]
        if u["owner"] != PLAYER or not w.is_combat(u["type"]):
            return None
        mask = obs["action_mask"]
        r, c = u["r"], u["c"]
        kinds: dict[int, int] = {}
        caps: dict[int, int] = {}
        for d, (dr, dc) in enumerate(DIRS):
            if mask[A_MOVE + d]:
                kinds[d] = w.move_kind(u, r + dr, c + dc)
                ca = w.city_at.item(r + dr, c + dc)
                if ca >= 0:
                    caps[d] = int(ca)
        tgt = known_capital_target(w, r, c)
        return {"uid": int(u["id"]), "pos": (r, c), "kinds": kinds, "cities": caps, "target": tgt,
                "ranged": bool(np.asarray(mask[A_RANGED:A_RANGED + 18]).any())}

    def _major_capital(self, cid: int) -> bool:
        w = self.env.world
        ct = w.cities[cid]
        return bool(ct["capital"]) and 1 <= int(ct["owner"]) < w.n_major

    def record(self, st: Mapping[str, Any], a: int) -> None:
        from sim.env import A_FORTIFY, A_MOVE, A_PASS, A_RANGED
        from sim.world import (
            MK_ATTACK_CITY,
            MK_ATTACK_UNIT,
            MK_CAPTURE_CITY,
            MK_CAPTURE_CIV,
            MK_MOVE,
        )

        c, kinds = self.c, st["kinds"]
        r, col = st["pos"]
        c["decisions"] += 1
        move = a - A_MOVE if A_MOVE <= a < A_MOVE + 6 else None
        kind = kinds.get(move) if move is not None else None
        new = None if move is None else (r + DIRS[move][0], col + DIRS[move][1])
        if move is not None:
            c[f"dir:a{move + 1}"] += 1
            c["dir_n"] += 1
        c["pass"] += int(a == A_PASS)
        c["fort"] += int(a == A_FORTIFY)
        # capture chance
        cap_dirs = [d for d, k in kinds.items() if k == MK_CAPTURE_CITY]
        if cap_dirs:
            c["capture_opp"] += 1
            c["capture_taken"] += int(move in cap_dirs)
        # melee adjacent to a major-AI capital
        mac = [d for d, k in kinds.items() if k == MK_ATTACK_CITY and self._major_capital(st["cities"][d])]
        if mac:
            cap = self.env.world.cities[st["cities"][mac[0]]]
            d0 = dist(r, col, cap["r"], cap["c"])
            if move in mac:
                cat = "ATK_CAP"
            elif kind in (MK_ATTACK_UNIT, MK_ATTACK_CITY, MK_CAPTURE_CITY, MK_CAPTURE_CIV):
                cat = "ATK_OTHER"
            elif kind == MK_MOVE and new is not None:
                d1 = dist(new[0], new[1], cap["r"], cap["c"])
                cat = "MOVE_AWAY" if d1 > d0 else "MOVE_CLOSER" if d1 < d0 else "MOVE_SAME"
            elif a == A_PASS:
                cat = "PASS"
            elif a == A_FORTIFY:
                cat = "FORT"
            else:
                cat = "OTHER"
            c["mac_opp"] += 1
            c[f"mac:{cat}"] += 1
        # ranged chance
        if st["ranged"]:
            c["ranged_opp"] += 1
            c["ranged_taken"] += int(A_RANGED <= a < A_RANGED + 18)
        # march toward the remembered capital
        tgt = st["target"]
        if tgt is not None and kinds:
            d0 = dist(r, col, tgt[1], tgt[2])
            band = _march_band(d0)
            if band is not None:
                if kind == MK_MOVE and new is not None:
                    d1 = dist(new[0], new[1], tgt[1], tgt[2])
                    cat = "CLOSER" if d1 < d0 else "FARTHER" if d1 > d0 else "SAME"
                elif kind in (MK_ATTACK_UNIT, MK_ATTACK_CITY, MK_CAPTURE_CITY, MK_CAPTURE_CIV):
                    cat = "ATTACK"
                elif a == A_PASS:
                    cat = "PASS"
                elif a == A_FORTIFY:
                    cat = "FORT"
                else:
                    cat = "OTHER"
                c[f"march:{band}:n"] += 1
                c[f"march:{band}:{cat}"] += 1
        # ping-pong (move trail of this unit)
        if kind == MK_MOVE and new is not None:
            uid = st["uid"]
            tr = self.trail.get(uid)
            if not tr or tr[-1] != (r, col):
                tr = [(r, col)]  # moved by other means (attack advance, first sight): restart the trail
            if len(tr) >= 2:
                c["pp_moves"] += 1
                c["pingpong"] += int(new == tr[-2])
            tr.append(new)
            self.trail[uid] = tr[-3:]
            c["unit_moves"] += 1


def _rate(a: int, b: int) -> float | None:
    return None if not b else round(a / b, 4)


def summarize_tactics(counts: Sequence[Mapping[str, int]] | Mapping[str, int]) -> dict[str, Any]:
    """Pool :class:`TacticalGeometry` counters (one or many runs) into the H39 rates."""
    tot: Counter[str] = Counter()
    for cc in ([counts] if isinstance(counts, Mapping) else counts):
        tot.update(cc)
    march = {}
    for band, _lo, _hi in MARCH_BANDS:
        n = tot[f"march:{band}:n"]
        mv = sum(tot[f"march:{band}:{k}"] for k in ("CLOSER", "SAME", "FARTHER"))
        march[band] = {"n": int(n), **{k: _rate(tot[f"march:{band}:{k}"], n) for k in MARCH_KINDS},
                       "closer_of_moves": _rate(tot[f"march:{band}:CLOSER"], mv)}  # H39 "random = 33%" basis
    n_all = sum(tot[f"march:{b}:n"] for b, _l, _h in MARCH_BANDS)
    mv_all = sum(tot[f"march:{b}:{k}"] for b, _l, _h in MARCH_BANDS for k in ("CLOSER", "SAME", "FARTHER"))
    march["all"] = {"n": int(n_all), **{k: _rate(sum(tot[f"march:{b}:{k}"] for b, _l, _h in MARCH_BANDS), n_all)
                                        for k in MARCH_KINDS},
                    "closer_of_moves": _rate(sum(tot[f"march:{b}:CLOSER"] for b, _l, _h in MARCH_BANDS), mv_all)}
    return {
        "decisions": int(tot["decisions"]),
        "capture_opp": int(tot["capture_opp"]),
        "capture_cap_rate": _rate(tot["capture_taken"], tot["capture_opp"]),
        "melee_adj_opp": int(tot["mac_opp"]),
        "melee_adj_cap_rate": _rate(tot["mac:ATK_CAP"], tot["mac_opp"]),
        "melee_adj": {k: _rate(tot[f"mac:{k}"], tot["mac_opp"]) for k in MELEE_ADJ_KINDS},
        "ranged_opp": int(tot["ranged_opp"]),
        "ranged_atk_rate": _rate(tot["ranged_taken"], tot["ranged_opp"]),
        "march_by_dist": march,
        "pingpong_moves": int(tot["pp_moves"]),
        "pingpong_rate": _rate(tot["pingpong"], tot["pp_moves"]),
        "dir_hist": {f"a{i}": _rate(tot[f"dir:a{i}"], tot["dir_n"]) for i in range(1, 7)},
        "pass_rate": _rate(tot["pass"], tot["decisions"]),
        "fort_rate": _rate(tot["fort"], tot["decisions"]),
    }


def tactical_rollout(env: Civ6EraEnv, snap: Mapping[str, Any], policy_fn: Callable[[Mapping[str, np.ndarray]], int],
                     city_id: int, limit: int) -> dict[str, Any] | None:
    """One relay episode (:func:`relay_rollout`, ``RelayEnv`` deadline) with the :class:`TacticalGeometry` counters
    under key ``"tactics"``."""
    tg = TacticalGeometry(env, policy_fn)
    r = relay_rollout(env, snap, tg, city_id, limit)
    if r is None:
        return None
    r["tactics"] = dict(tg.c)
    return r


def tactical_episode(env: Civ6EraEnv, seed: int, policy_fn: Callable[[Mapping[str, np.ndarray]], int]
                     ) -> dict[str, Any]:
    """Seed-list mode: a whole episode from ``env.reset(seed=seed)`` with the :class:`TacticalGeometry` counters."""
    obs, info = env.reset(seed=seed)
    tg = TacticalGeometry(env, policy_fn)
    done = False
    while not done:
        obs, _r, term, trunc, info = env.step(tg(obs))
        done = bool(term or trunc)
    m = info["episode_metrics"]
    return {"seed": int(seed), "won": bool(m["won"]), "captured_ai_capitals": int(m["captured_ai_capitals"]),
            "tactics": dict(tg.c)}


PolicyFactory = Callable[[Civ6EraEnv, int], Callable[[Mapping[str, np.ndarray]], int]]


def run_tactical_geometry(pool: Mapping[str, Any], label: str, *, difficulty: str = "prince",
                          policies: Sequence[str] = ("conquest", "eps50", "random"), random_repeats: int = 4,
                          layout: str = "legacy", limit: int | None = None,
                          extra: Mapping[str, PolicyFactory] | None = None) -> dict[str, Any]:
    """S35: every start of one Gate stage (``pool`` = one :func:`collect_gate_pool` entry) under ``layout`` with the
    Gate deadline (or ``limit``). ``policies`` are :func:`countdown_policy` names (stochastic ones run
    ``random_repeats`` seeds per start); ``extra`` adds any ``{name: factory(env, repeat) -> policy_fn(obs)}``
    (e.g. a learned checkpoint; run once per start). Returns ``{"limit", "starts", "policies": {name: {"runs",
    "won", "win_rate", **summarize_tactics}}}``."""
    lim = int(limit if limit is not None else gate_stage_limit(difficulty, label))
    env = relay_env(layout, difficulty=difficulty)
    facs: dict[str, tuple[PolicyFactory, int]] = {
        name: ((lambda e, k, _n=name: countdown_policy(_n, e, k)),
               random_repeats if name in STOCHASTIC_POLICIES else 1) for name in policies}
    facs.update({name: (f, 1) for name, f in (extra or {}).items()})
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in facs}
    starts = 0
    for snap, cid in zip(pool["snaps"], pool["cids"]):
        if cid is None:
            continue
        starts += 1
        for name, (fac, reps) in facs.items():
            for rep in range(reps):
                r = tactical_rollout(env, snap, fac(env, rep), int(cid), lim)
                if r is not None:
                    runs[name].append(r)
    out: dict[str, Any] = {"schema": TACTICS_SCHEMA, "difficulty": difficulty, "stage": label, "limit": lim,
                           "layout": layout, "starts": starts, "policies": {}}
    for name, rs in runs.items():
        won = sum(int(r["won"]) for r in rs)
        out["policies"][name] = {"runs": len(rs), "won": won, "win_rate": _rate(won, len(rs)),
                                 **summarize_tactics([r["tactics"] for r in rs])}
    return out


def format_tactics_table(results: Mapping[str, Mapping[str, Any]]) -> str:
    """Markdown rows of :func:`run_tactical_geometry` results keyed by a band label (e.g. ``{"tr": res, ...}``)."""
    lines = [("| 대역·정책 | 정복률 | `CAPTURE_CAP` | `MELEE_ADJ` ATK_CAP / MOVE_AWAY / PASS·FORT (n) | 원거리 ATK (n) | "
              "행군 2..3 C/S/F/P·F | 행군 4..8 C/S/F/P·F | 행군 ≥9 C/S/F/P·F | pingpong | a1..a6 |"),
             "|---|---:|---:|---|---:|---|---|---|---:|---|"]

    def pf(m: Mapping[str, Any], k: str) -> str:
        return _pct(m.get(k))

    for band, res in results.items():
        for name, p in res["policies"].items():
            mb = p["march_by_dist"]
            cells = []
            for b, _l, _h in MARCH_BANDS:
                m = mb[b]
                pfort = None if m["PASS"] is None else (m["PASS"] or 0) + (m["FORT"] or 0)
                cells.append(f"{pf(m, 'CLOSER')} / {pf(m, 'SAME')} / {pf(m, 'FARTHER')} / {_pct(pfort)} "
                             f"[이동 중 C {pf(m, 'closer_of_moves')}] (n={m['n']})")
            ma = p["melee_adj"]
            pfort = None if ma["PASS"] is None else (ma["PASS"] or 0) + (ma["FORT"] or 0)
            dh = " ".join(f"{_pct(p['dir_hist'][f'a{i}'])}" for i in range(1, 7))
            lines.append(f"| {band} {name} | {_pct(p['win_rate'])} ({p['won']}/{p['runs']}) | "
                         f"{_pct(p['capture_cap_rate'])} (n={p['capture_opp']}) | "
                         f"{_pct(ma['ATK_CAP'])} / {_pct(ma['MOVE_AWAY'])} / {_pct(pfort)} (n={p['melee_adj_opp']}) | "
                         f"{_pct(p['ranged_atk_rate'])} (n={p['ranged_opp']}) | " + " | ".join(cells)
                         + f" | {_pct(p['pingpong_rate'])} | {dh} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ S35 Gate-H assembly failure decomposition
def _support_kind(w: World, ut: int) -> str | None:
    if ut == w.RAM:
        return "ram"
    if ut == w.TOWER:
        return "tower"
    return None


def ram_ring_slots(w: World, city: Mapping[str, Any], owner: int = PLAYER) -> int:
    """Ring-1 tiles of ``city`` a battering ram of ``owner`` could stand on right now (passable land, no foreign
    unit, and empty or holding exactly one friendly combat unit without a support unit). Read only."""
    n = 0
    for dr, dc in DIRS:
        r, c = city["r"] + dr, city["c"] + dc
        if not w.grid.onmap[r, c] or not w.passable[w.terrain[r, c]] or w.city_at[r, c] >= 0:
            continue
        mid, civ = int(w.mil[r, c]), int(w.civ[r, c])
        if civ >= 0 and w.units[civ]["owner"] != owner:
            continue
        if mid < 0 or (w.units[mid]["owner"] == owner and w.sup[r, c] < 0 and w.is_combat(w.units[mid]["type"])):
            n += 1
    return n


class AssemblyLedger:
    """S35 policy wrapper + world hooks for one relay episode against ``city_id`` (DIAGNOSTIC ONLY).

    Installed lazily on the first decision (after :func:`cliff_rollout` has loaded the start) and removed by
    :meth:`uninstall`. Records, per turn start, the target's wall / city HP, Under Siege, ram / tower adjacency,
    the ring-1 tiles a ram could use, the nearest ram and the player's melee near the target; every player hit on
    the target by kind with its wall / city HP effect; every player unit lost (group, distance to the target,
    cause); each ram decision (could it step closer, did it); and the target's end-of-turn regeneration with the
    Under-Siege / wall-repair state at that moment. ``what_if`` (``"no_walls"`` / ``"ram_everywhere"``) turns the
    world into a counterfactual for the bound probe only -- never used on a real rollout: ``no_walls`` removes the
    target's Ancient Walls (no wall pool, no city strike, no wall strength) and turns off the king AI capital-walls
    rule for the probe (the prince start), ``walls_down`` sets the
    wall pool to 0 and keeps every other wall rule (strike, strength, 3-turn repair), ``ram_everywhere`` gives every
    player melee attack on the ancient-walled target the battering-ram breach, ``no_strike`` keeps the walls but the
    target city never fires its end-of-turn strike."""

    def __init__(self, env: Civ6EraEnv, policy_fn: Callable[[Mapping[str, np.ndarray]], int], city_id: int,
                 what_if: str = "none") -> None:
        if what_if not in WHAT_IF_ARMS + L2_WHAT_IFS:
            raise ValueError(f"unknown what_if {what_if!r} (expected one of {WHAT_IF_ARMS + L2_WHAT_IFS})")
        self.env, self.policy_fn, self.cid, self.what_if = env, policy_fn, int(city_id), what_if
        self.c: Counter[str] = Counter()
        self.turns: list[dict[str, Any]] = []
        self.losses: list[dict[str, Any]] = []
        self.support_ids: set[int] = set()
        self.ctx: list[tuple[str, int]] = []
        self.w: World | None = None
        self.strike_city = -1
        self._saved: dict[str, Any] = {}
        self._attrs: dict[str, Any] = {}  # plain world attributes a what-if overrides (restored by uninstall)
        # S36: the R18 / R16 rule hooks (``"none"`` only counts how often those rules fire; read only)
        self.l2 = L2RuleHooks(what_if if what_if in L2_WHAT_IFS else "none")

    # ----------------------------------------------------------------- hooks
    def install(self) -> None:
        w = self.w = self.env.world
        led = self
        names = ("_melee_city", "_melee_unit", "ranged_attack", "_strike", "_kill", "_city_turn")
        self._saved = {k: getattr(w, k) for k in names}
        melee_city, melee_unit, ranged = self._saved["_melee_city"], self._saved["_melee_unit"], \
            self._saved["ranged_attack"]
        strike, kill, city_turn = self._saved["_strike"], self._saved["_kill"], self._saved["_city_turn"]

        def _hit(kind: str, city: dict[str, Any], fn: Callable[..., Any], *a: Any) -> None:
            wall0, hp0 = int(city.get("wall_hp", 0)), int(city["hp"])
            fn(*a)
            led.c[f"hit:{kind}"] += 1
            led.c[f"hit_wall:{kind}"] += max(0, wall0 - int(city.get("wall_hp", 0)))
            led.c[f"hit_city:{kind}"] += max(0, hp0 - int(city["hp"]))

        def _melee_city(att: dict[str, Any], city: dict[str, Any]) -> None:
            led.ctx.append(("melee_city", int(att["owner"])))
            try:
                if att["owner"] == PLAYER and city["id"] == led.cid:
                    if city.get("wall_hp", 0) <= 0:
                        kind = "melee_open"
                    elif w.medieval and w.tower_adjacent(PLAYER, city):
                        kind = "melee_tower"
                    elif w.siege_breach(PLAYER, city):
                        kind = "melee_ram"
                    else:
                        kind = "melee_walls"
                    _hit(kind, city, melee_city, att, city)
                else:
                    melee_city(att, city)
            finally:
                led.ctx.pop()

        def ranged_attack(att: dict[str, Any], tr: int, tc: int) -> None:
            led.ctx.append(("ranged", int(att["owner"])))
            try:
                ca = int(w.city_at[tr, tc])
                mid = int(w.mil[tr, tc])
                city = w.cities.get(ca) if ca >= 0 else None
                on_city = city is not None and (mid < 0 or w.units[mid]["owner"] == city["owner"])
                if att["owner"] == PLAYER and on_city and ca == led.cid:
                    kind = "bombard" if w.it_bombard[att["type"]] else "ranged"
                    _hit(kind, city, ranged, att, tr, tc)  # type: ignore[arg-type]
                else:
                    ranged(att, tr, tc)
            finally:
                led.ctx.pop()

        def _melee_unit(att: dict[str, Any], dfn: dict[str, Any]) -> None:
            led.ctx.append(("melee_unit", int(att["owner"])))
            try:
                melee_unit(att, dfn)
            finally:
                led.ctx.pop()

        def _strike(city: dict[str, Any], target: dict[str, Any]) -> None:
            if led.what_if == "no_strike" and city["id"] == led.cid:
                led.c["what_if_strikes_skipped"] += 1
                return
            led.strike_city = int(city["id"])
            led.ctx.append(("strike", int(city["owner"])))
            try:
                strike(city, target)
            finally:
                led.ctx.pop()

        def _kill(victim: dict[str, Any], killer_owner: int, killer: dict[str, Any] | None) -> None:
            if victim["owner"] == PLAYER:
                tgt = w.cities.get(led.cid)
                kind, att_owner = led.ctx[-1] if led.ctx else ("", -1)
                g = _support_kind(w, victim["type"]) or _unit_group(w, victim) or "other"
                led.losses.append({
                    "turn": int(w.turn), "group": g, "cause": _cause(kind, att_owner),
                    "dist": None if tgt is None else int(dist(victim["r"], victim["c"], tgt["r"], tgt["c"])),
                    "by_target_city": bool(kind == "strike" and led.strike_city == led.cid)})
            kill(victim, killer_owner, killer)

        def _city_turn(city: dict[str, Any], y: dict[str, float]) -> None:
            if city["id"] != led.cid:
                return city_turn(city, y)
            hp0, wall0 = int(city["hp"]), int(city.get("wall_hp", 0))
            sieged = bool(w.medieval and w.under_siege(city))
            ready = bool(w.medieval and city["walls"] and w.wall_repair_ready(city))
            city_turn(city, y)
            dh, dw = int(city["hp"]) - hp0, int(city.get("wall_hp", 0)) - wall0
            led.c["regen_turns"] += 1
            led.c["regen_sieged_turns"] += int(sieged)
            led.c["regen_city_hp"] += max(0, dh)
            led.c["regen_wall_hp"] += max(0, dw)
            led.c["wall_repair_turns"] += int(dw > 0)
            led.c["wall_repair_sieged_turns"] += int(dw > 0 and sieged)
            led.c["wall_repair_blocked_turns"] += int(city["walls"] and not ready and wall0 < int(city["walls_hp"]))
            led.c["city_regen_while_wall_down"] += max(0, dh) if wall0 <= 0 else 0

        for k, fn in (("_melee_city", _melee_city), ("_melee_unit", _melee_unit), ("ranged_attack", ranged_attack),
                      ("_strike", _strike), ("_kill", _kill), ("_city_turn", _city_turn)):
            setattr(w, k, fn)
        if self.what_if == "ram_everywhere":
            breach = w.siege_breach
            self._saved["siege_breach"] = breach

            def siege_breach(owner: int, city: dict[str, Any]) -> bool:
                if owner == PLAYER and city["id"] == led.cid and w.wall_level(city) <= 1:
                    return True
                return breach(owner, city)

            w.siege_breach = siege_breach  # type: ignore[method-assign]
        elif self.what_if == "walls_down":
            city = w.cities[self.cid]
            if city.get("wall_hp", 0) > 0:
                self.c["what_if_wall_hp_removed"] = int(city["wall_hp"])
                city["wall_hp"] = 0
                city["last_damaged_turn"] = int(w.turn)  # as if breached this turn (normal 3-turn repair rule)
        elif self.what_if == "no_walls":
            city = w.cities[self.cid]
            if city["walls"]:
                self.c["what_if_wall_hp_removed"] = int(city.get("wall_hp", 0))
                city["walls"] = False
                city["walls_hp"] = 0
                city["wall_hp"] = 0
                city["bld"] = [b for b in city["bld"] if b not in ("ANCIENT_WALLS", "MEDIEVAL_WALLS")]
            self._attrs["_ai_cls_walls"] = w._ai_cls_walls
            w._ai_cls_walls = False  # the prince rule: AI capitals do not (re)build Ancient Walls in this probe
        self.l2.install(w)
        for uid, u in w.units_of(PLAYER).items():
            if _support_kind(w, u["type"]):
                self.support_ids.add(uid)

    def uninstall(self) -> None:
        w = self.w
        if w is None:
            return
        self.l2.uninstall()
        for k in self._saved:
            if k in w.__dict__:
                delattr(w, k)
        for k, v in self._attrs.items():
            setattr(w, k, v)
        self._saved, self._attrs = {}, {}

    # --------------------------------------------------------------- policy
    def __call__(self, obs: Mapping[str, np.ndarray]) -> int:
        if self.w is None:
            self.install()
        w = self.w
        assert w is not None
        city = w.cities.get(self.cid)
        if city is not None and (not self.turns or self.turns[-1]["turn"] != int(w.turn)):
            self._turn_start(w, city)
        a = int(self.policy_fn(obs))
        if city is not None:
            self._ram_decision(w, city, obs, a)
        return a

    def _turn_start(self, w: World, city: dict[str, Any]) -> None:
        from sim.world import UNIT_CLASS_CAVALRY, UNIT_CLASS_MELEE

        for uid, u in w.units_of(PLAYER).items():
            if _support_kind(w, u["type"]):
                self.support_ids.add(uid)
        rams = [u for u in w.units_of(PLAYER).values() if u["type"] == w.RAM]
        melee = [u for u in w.units_of(PLAYER).values() if w.is_combat(u["type"])
                 and w.it_class[u["type"]] in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY)]
        self.turns.append({
            "turn": int(w.turn), "wall_hp": int(city.get("wall_hp", 0)), "city_hp": int(city["hp"]),
            "under_siege": bool(w.under_siege(city)), "ram_adjacent": bool(w.ram_adjacent(PLAYER, city)),
            "tower_adjacent": bool(w.tower_adjacent(PLAYER, city)), "ram_slots": ram_ring_slots(w, city),
            "rams": len(rams),
            "ram_nearest": min((dist(u["r"], u["c"], city["r"], city["c"]) for u in rams), default=None),
            "melee_adj": sum(1 for u in melee if dist(u["r"], u["c"], city["r"], city["c"]) == 1),
            "melee_r2": sum(1 for u in melee if dist(u["r"], u["c"], city["r"], city["c"]) <= 2),
            "ai_r2": _combat_units(w, int(city["owner"]), city, 2)})

    def _ram_decision(self, w: World, city: dict[str, Any], obs: Mapping[str, np.ndarray], a: int) -> None:
        from sim.env import A_FORTIFY, A_MOVE, A_PASS, PH_UNIT
        from sim.world import MK_MOVE

        env = self.env
        if env.phase != PH_UNIT or env.active_unit not in w.units:
            return
        u = w.units[env.active_unit]
        if u["owner"] != PLAYER or u["type"] != w.RAM:
            return
        d0 = dist(u["r"], u["c"], city["r"], city["c"])
        c = self.c
        c["ram_decisions"] += 1
        if d0 <= 1:
            c["ram_dec_adjacent"] += 1
            c["ram_dec_adjacent_stay"] += int(a in (A_PASS, A_FORTIFY))
            return
        mask = obs["action_mask"]
        closer = []
        legal = 0
        blocks: set[str] = set()
        for d, (dr, dc) in enumerate(DIRS):
            nr, nc = u["r"] + dr, u["c"] + dc
            ok = bool(mask[A_MOVE + d]) and w.move_kind(u, nr, nc) == MK_MOVE
            legal += int(ok)
            if dist(nr, nc, city["r"], city["c"]) < d0:
                if ok:
                    closer.append(d)
                else:
                    blocks.add(self._block_reason(w, u, nr, nc))
        c["ram_dec_far"] += 1
        c["ram_dec_no_move"] += int(legal == 0)
        c["ram_dec_closer_blocked"] += int(legal > 0 and not closer)
        c["ram_dec_closer_open"] += int(bool(closer))
        c["ram_dec_closer_taken"] += int(bool(closer) and A_MOVE <= a < A_MOVE + 6 and a - A_MOVE in closer)
        c["ram_dec_pass_fort"] += int(a in (A_PASS, A_FORTIFY))
        if not closer:
            for b in RAM_BLOCKS:  # every reason that blocks one of the closer tiles (a decision can have several)
                c[f"ram_block:{b}"] += int(b in blocks)

    @staticmethod
    def _block_reason(w: World, u: Mapping[str, Any], r: int, c: int) -> str:
        """Why a ram cannot step onto (r, c) (read only): a city tile, impassable / off-map, a foreign unit,
        a friendly tile it cannot join (support already there, or no lone combat unit), else its move points."""
        if not w.grid.onmap[r, c] or not w.passable[w.terrain[r, c]]:
            return "impassable"
        if w.city_at[r, c] >= 0:
            return "city"
        for occ in (w.mil, w.civ):
            uid = int(occ[r, c])
            if uid >= 0 and w.units[uid]["owner"] != u["owner"]:
                return "enemy"
        if int(w.mil[r, c]) >= 0:  # friendly military there and it cannot take a support unit
            return "friendly_full"
        to = int(w.tile_owner[r, c])
        if to >= 0 and to != u["owner"] and w.is_major(to) and not w.hostile(u["owner"], to):
            return "impassable"  # closed borders
        return "move_points"


def assembly_failure_rollout(env: Civ6EraEnv, snap: Mapping[str, Any],
                             policy_fn: Callable[[Mapping[str, np.ndarray]], int], city_id: int, limit: int, *,
                             what_if: str = "none") -> dict[str, Any] | None:
    """S35: :func:`relay_rollout` with the :class:`AssemblyLedger` (key ``"ledger"``) and the primary failure cause
    (key ``"cause"``, :data:`FAIL_CAUSES`; ``None`` for a win). ``what_if`` != ``"none"`` is a counterfactual probe."""
    led = AssemblyLedger(env, policy_fn, city_id, what_if)
    try:
        r = relay_rollout(env, snap, led, city_id, limit)
    finally:
        led.uninstall()
    if r is None:
        return None
    return ledger_result(env, led, r)


def ledger_result(env: Civ6EraEnv, led: AssemblyLedger, r: dict[str, Any]) -> dict[str, Any]:
    """S35 (S39: split out of :func:`assembly_failure_rollout` unchanged so a combined rollout can reuse it): add the
    :class:`AssemblyLedger` keys and the primary failure cause (:data:`FAIL_CAUSES`) to the relay record ``r``."""
    what_if = led.what_if
    t = led.turns
    c = led.c
    support_lost = [x for x in led.losses if x["group"] in ("ram", "tower")]
    melee_lost_r3 = [x for x in led.losses if x["group"] == "melee" and x["dist"] is not None and x["dist"] <= 3]
    w = env.world
    support_alive_end = sum(1 for uid in led.support_ids if uid in w.units)
    breach_turns = sum(1 for x in t if x["ram_adjacent"] or x["tower_adjacent"])
    breach_hits = int(c["hit:melee_ram"] + c["hit:melee_tower"])
    walls_up_end = bool(not r["won"] and (r["end_wall_hp"] or 0) > 0)
    last = t[-1] if t else None
    cause = None
    if not r["won"]:
        if walls_up_end:
            if not led.support_ids:
                cause = "1a_no_siege_support"
            elif not breach_turns and not breach_hits:
                cause = "2a_ram_destroyed" if support_lost and support_alive_end == 0 else "2b_ram_never_adjacent"
            else:
                cause = "1b_breach_insufficient"
        elif last is not None and last["melee_r2"] == 0:
            cause = "3_attackers_lost"
        else:
            cause = "4_city_regen"
    hits = {k: int(c[f"hit:{k}"]) for k in ("melee_walls", "melee_ram", "melee_tower", "melee_open", "ranged",
                                            "bombard")}
    r.update({
        "what_if": what_if,
        "cause": cause,
        "walls_up_end": walls_up_end,
        "support_units": len(led.support_ids),
        "support_lost": len(support_lost),
        "support_alive_end": int(support_alive_end),
        "support_lost_causes": dict(Counter(x["cause"] for x in support_lost)),
        "breach_turns": int(breach_turns),
        "turns_seen": len(t),
        "ram_slots_zero_turns": sum(1 for x in t if x["rams"] and x["ram_slots"] == 0),
        "sieged_turn_starts": sum(1 for x in t if x["under_siege"]),
        "melee_adj_mean": None if not t else round(sum(x["melee_adj"] for x in t) / len(t), 3),
        "ram_nearest_min": min((x["ram_nearest"] for x in t if x["ram_nearest"] is not None), default=None),
        "hits": hits,
        "hit_wall_dmg": {k: int(c[f"hit_wall:{k}"]) for k in hits},
        "hit_city_dmg": {k: int(c[f"hit_city:{k}"]) for k in hits},
        "losses": len(led.losses),
        "losses_by_group": dict(Counter(x["group"] for x in led.losses)),
        "losses_by_cause": dict(Counter(x["cause"] for x in led.losses)),
        "melee_lost_r3": len(melee_lost_r3),
        "lost_to_target_strike": sum(1 for x in led.losses if x["by_target_city"]),
        "ledger": {k: int(v) for k, v in sorted(c.items())},
        "end_melee_r2": None if last is None else last["melee_r2"],
        "l2": led.l2.counts(),
    })
    return r


def summarize_failures(runs: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Pool :func:`assembly_failure_rollout` runs: win rate, the exclusive primary causes of the failures (share of
    failures and of all runs), the same split by end reason (``RelayEnv`` deadline vs the 80-turn horizon) and the
    physics behind each cause (wall damage per hit kind, ram decisions, losses, regeneration)."""
    rs = [r for r in runs if r is not None]
    fails = [r for r in rs if not r["won"]]
    n, nf = len(rs), len(fails)
    causes = Counter(r["cause"] for r in fails)
    by_end: dict[str, Counter[str]] = {"deadline": Counter(), "horizon": Counter(), "other": Counter()}
    for r in fails:
        end = "horizon" if r["horizon_cut"] else "deadline" if r["deadline_reached"] else "other"
        by_end[end][r["cause"]] += 1
    tot: Counter[str] = Counter()
    for r in rs:
        tot.update(r["ledger"])
    hits = Counter()
    wall = Counter()
    cityd = Counter()
    for r in rs:
        hits.update(r["hits"])
        wall.update(r["hit_wall_dmg"])
        cityd.update(r["hit_city_dmg"])
    loss_cause = Counter()
    loss_group = Counter()
    for r in fails:
        loss_cause.update(r["losses_by_cause"])
        loss_group.update(r["losses_by_group"])
    return {
        "runs": n, "won": n - nf, "win_rate": _rate(n - nf, n), "fails": nf,
        "causes": {k: int(causes.get(k, 0)) for k in FAIL_CAUSES},
        "cause_share_of_fails": {k: _rate(causes.get(k, 0), nf) for k in FAIL_CAUSES},
        "cause_by_end": {e: {k: int(v.get(k, 0)) for k in FAIL_CAUSES} for e, v in by_end.items()},
        "horizon_share_of_fails": _rate(sum(by_end["horizon"].values()), nf),
        "walls_up_end_share_of_fails": _rate(sum(r["walls_up_end"] for r in fails), nf),
        "hits": dict(hits), "wall_dmg_per_hit": {k: round(wall[k] / hits[k], 2) for k in hits if hits[k]},
        "city_dmg_per_hit": {k: round(cityd[k] / hits[k], 2) for k in hits if hits[k]},
        "fail_support_units_mean": _mean([r["support_units"] for r in fails]),
        "fail_support_lost_rate": _frac([r["support_lost"] > 0 for r in fails if r["support_units"]]),
        "fail_breach_turns_mean": _mean([r["breach_turns"] for r in fails]),
        "fail_ram_nearest_min_median": _median([r["ram_nearest_min"] for r in fails if r["ram_nearest_min"] is not None]),
        "fail_ram_slots_zero_turn_share": _rate(sum(r["ram_slots_zero_turns"] for r in fails),
                                                sum(r["turns_seen"] for r in fails)),
        "ram_decisions": int(tot["ram_decisions"]),
        "ram_dec_far": int(tot["ram_dec_far"]),
        "ram_closer_open_rate": _rate(tot["ram_dec_closer_open"], tot["ram_dec_far"]),
        "ram_closer_taken_rate": _rate(tot["ram_dec_closer_taken"], tot["ram_dec_closer_open"]),
        "ram_closer_blocked_rate": _rate(tot["ram_dec_closer_blocked"], tot["ram_dec_far"]),
        "ram_no_move_rate": _rate(tot["ram_dec_no_move"], tot["ram_dec_far"]),
        "ram_pass_fort_rate": _rate(tot["ram_dec_pass_fort"], tot["ram_dec_far"]),
        "ram_block_share": {b: _rate(tot[f"ram_block:{b}"], tot["ram_dec_far"] - tot["ram_dec_closer_open"])
                            for b in RAM_BLOCKS},
        "fail_losses_mean": _mean([r["losses"] for r in fails]),
        "fail_melee_lost_r3_mean": _mean([r["melee_lost_r3"] for r in fails]),
        "fail_lost_to_target_strike_mean": _mean([r["lost_to_target_strike"] for r in fails]),
        "fail_losses_by_cause": dict(loss_cause), "fail_losses_by_group": dict(loss_group),
        "fail_sieged_turn_share": _rate(sum(r["sieged_turn_starts"] for r in fails),
                                        sum(r["turns_seen"] for r in fails)),
        "regen_city_hp_per_turn": _rate(tot["regen_city_hp"], tot["regen_turns"]),
        "regen_wall_hp_per_turn": _rate(tot["regen_wall_hp"], tot["regen_turns"]),
        "regen_sieged_share": _rate(tot["regen_sieged_turns"], tot["regen_turns"]),
        "wall_repair_turns": int(tot["wall_repair_turns"]),
        "wall_repair_sieged_turns": int(tot["wall_repair_sieged_turns"]),
        "wall_repair_blocked_turns": int(tot["wall_repair_blocked_turns"]),
        "fail_dmg_per_turn_mean": _mean([r["dmg_per_turn"] for r in fails]),
        "fail_heal_per_turn_mean": _mean([r["heal_per_turn"] for r in fails]),
        "fail_min_total_hp_median": _median([r["min_total_hp"] for r in fails]),
    }


def run_assembly_failures(pool: Mapping[str, Any], label: str = "assembly", *, difficulty: str = "king",
                          policies: Sequence[str] = ("conquest",), what_ifs: Sequence[str] = ("none",),
                          random_repeats: int = 4, limit: int | None = None, keep_runs: bool = False
                          ) -> dict[str, Any]:
    """S35: every start of one Gate stage with the :class:`AssemblyLedger` for each policy and ``what_if`` arm
    (legacy env, Gate deadline). Returns ``{"schema", "limit", "starts", "arms": {"conquest/none": summary}}``."""
    lim = int(limit if limit is not None else gate_stage_limit(difficulty, label))
    env = relay_env("legacy", difficulty=difficulty)
    runs: dict[str, list[dict[str, Any] | None]] = {}
    starts = 0
    for snap, cid in zip(pool["snaps"], pool["cids"]):
        if cid is None:
            continue
        starts += 1
        for name in policies:
            for wi in what_ifs:
                for rep in range(random_repeats if name in STOCHASTIC_POLICIES else 1):
                    runs.setdefault(f"{name}/{wi}", []).append(
                        assembly_failure_rollout(env, snap, countdown_policy(name, env, rep), int(cid), lim,
                                                 what_if=wi))
    out: dict[str, Any] = {"schema": ASSEMBLY_FAIL_SCHEMA, "difficulty": difficulty, "stage": label, "limit": lim,
                           "starts": starts, "arms": {k: summarize_failures(v) for k, v in runs.items()}}
    if keep_runs:
        out["runs"] = {k: [None if r is None else {kk: vv for kk, vv in r.items() if kk != "cut"} for r in v]
                       for k, v in runs.items()}
    return out


def format_failure_table(results: Mapping[str, Mapping[str, Any]]) -> str:
    """Markdown: the primary-cause split per band / arm (share of failures) and the horizon share."""
    lines = ["| 대역·정책/가정 | 정복률 | 실패 | " + " | ".join(f"`{k}`" for k in FAIL_CAUSES) + " | 80턴 지평 종료 |",
             "|---|---:|---:|" + "---:|" * (len(FAIL_CAUSES) + 1)]
    for band, res in results.items():
        for arm, s in res["arms"].items():
            cells = [f"{s['causes'][k]} ({_pct(s['cause_share_of_fails'][k])})" for k in FAIL_CAUSES]
            lines.append(f"| {band} {arm} | {_pct(s['win_rate'])} ({s['won']}/{s['runs']}) | {s['fails']} | "
                         + " | ".join(cells) + f" | {_pct(s['horizon_share_of_fails'])} |")
    return "\n".join(lines) + "\n"


def _tactics_main(args: argparse.Namespace) -> int:
    diff = args.difficulty or "prince"
    if diff not in GATE_LADDERS:
        raise SystemExit(f"--tactical-geometry supports {tuple(GATE_LADDERS)}, got {diff!r}")
    label = args.tactics_stage
    stages = [lab for lab, _, _ in gate_stages(diff)]
    if label not in stages:
        raise SystemExit(f"unknown --tactics-stage {label!r} for {diff}; expected one of {stages}")
    pool = "cd" if label.startswith("k") else label
    pols = [x.strip() for x in args.gate_policies.split(",") if x.strip()]
    res: dict[str, Any] = {}
    for band, n in (("tr", args.gate_n_tr), ("va", args.gate_n_va)):
        if n <= 0:
            continue
        data = collect_gate_pool(diff, band, pool, n, max_seeds=args.gate_max_seeds)[label]
        res[band] = run_tactical_geometry(data, label, difficulty=diff, policies=pols,
                                          random_repeats=args.gate_repeats, layout=args.tactics_layout)
        if args.assembly_failures:
            res[band]["failures"] = run_assembly_failures(
                data, label, difficulty=diff, policies=pols, what_ifs=[x.strip() for x in args.what_ifs.split(",")
                                                                        if x.strip()],
                random_repeats=args.gate_repeats)
    sys.stdout.write(format_tactics_table(res))
    if args.assembly_failures:
        sys.stdout.write("\n" + format_failure_table({b: v["failures"] for b, v in res.items()}))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


# ============================================================================================ S36
# Read-only L2 counterfactuals for the two CONTRACT v0.5 candidates the S35 / H40 wiki check confirmed:
#   R18  units heal +5 (not +10) per turn in foreign territory       -> arm ``enemy_heal_5``
#   R16  walls are not repaired while the city is Under Siege          -> arm ``no_siege_wall_repair``
#   both                                                              -> arm ``l2_v05_bundle``
# PROBE ONLY: the hooks are per-instance overrides installed on the world of one probe episode after it was loaded
# and removed afterwards (``w.C`` is swapped for a copy, never mutated: the rules' shared constants stay v0.4). They
# are never used by a real rollout, ``rl/``, an observation, reward or action mask. The ``none`` arm installs the
# same hooks in counting mode only -- they call the original methods with the same arguments and draw no random
# numbers, so its trajectory (``state_hash`` per step) equals the plain one
# (tests/sim/test_s36_l2_whatif_and_emperor_gate_i.py).

L2_SCHEMA = "vic666reg.l2_whatif/1"
L2_ENEMY_HEAL = 5  # Civ 6 (GS): +5 HP per turn in enemy territory (CONTRACT v0.4 ``heal.enemy`` = 10)
# scenario -> (difficulty, Gate pool, Gate stage label)
L2_SCENARIOS: dict[str, tuple[str, str, str]] = {
    "prince_k8": ("prince", "cd", "k8"),
    "king_assembly": ("king", "assembly", "assembly"),
    "deity_t80": ("deity", "", ""),
}
L2_COUNT_KEYS = tuple(f"{k}:{who}" for k in ("enemy_heal_events", "enemy_heal_hp_at_stake", "wall_repair_due",
                                              "wall_repair_sieged", "wall_repair_blocked", "wall_repair_hp")
                      for who in ("player", "other"))


class L2RuleHooks:
    """S36: install / uninstall the R18 / R16 counterfactual on one world (``arm`` in :data:`L2_ARMS`).

    Every arm counts, per side (``player`` = the agent, ``other`` = AI majors, city-states, barbarians):
    ``enemy_heal_events`` -- a unit that heals at a turn end on a foreign tile (the CONTRACT ``heal.enemy`` case),
    ``enemy_heal_hp_at_stake`` -- the HP the +10 -> +5 change withholds from it (counted in every arm),
    ``wall_repair_due`` -- a medieval walled city below full walls whose 3-turn repair rule is met,
    ``wall_repair_sieged`` -- the same while it is Under Siege (a repair R16 forbids),
    ``wall_repair_blocked`` -- such a repair that did not happen, ``wall_repair_hp`` -- wall HP repaired."""

    def __init__(self, arm: str = "none") -> None:
        if arm not in L2_ARMS:
            raise ValueError(f"unknown L2 arm {arm!r} (expected one of {L2_ARMS})")
        self.arm = arm
        self.heal5 = arm in ("enemy_heal_5", "l2_v05_bundle")
        self.siege_block = arm in ("no_siege_wall_repair", "l2_v05_bundle")
        self.c: Counter[str] = Counter()
        self.w: World | None = None
        self._fns: dict[str, Any] = {}
        self._C: Any = None

    def install(self, w: World) -> None:
        if self.w is not None:
            raise RuntimeError("L2RuleHooks already installed")
        self.w = w
        c = self.c
        heal_reset, heal_city, ready = w._units_heal_reset, w._heal_city, w.wall_repair_ready
        base = int(w.C["heal"]["enemy"])
        if self.heal5:
            self._C = w.C
            w.C = {**w.C, "heal": {**w.C["heal"], "enemy": L2_ENEMY_HEAL}}  # a copy: rules.const stays v0.4

        def _units_heal_reset(owner: int) -> None:
            who = "player" if owner == PLAYER else "other"
            for u in w.units_of(owner).values():
                if u["acted"] or u["hp"] >= 100:
                    continue
                r, cc = u["r"], u["c"]
                ca = int(w.city_at[r, cc])
                if ca >= 0 and w.cities[ca]["owner"] == owner:
                    continue
                to = int(w.tile_owner[r, cc])
                if to == owner or to < 0:
                    continue
                c[f"enemy_heal_events:{who}"] += 1
                c[f"enemy_heal_hp_at_stake:{who}"] += min(100, u["hp"] + base) - min(100, u["hp"] + L2_ENEMY_HEAL)
            heal_reset(owner)

        def _heal_city(city: dict[str, Any]) -> None:
            if not (w.medieval and city["walls"]) or int(city.get("wall_hp", 0)) >= int(city["walls_hp"]):
                return heal_city(city)
            who = "player" if city["owner"] == PLAYER else "other"
            due = bool(ready(city))  # the v0.4 rule (3 undamaged turns), whatever the arm
            sieged = bool(due and w.under_siege(city))
            wall0 = int(city.get("wall_hp", 0))
            heal_city(city)
            dw = int(city.get("wall_hp", 0)) - wall0
            c[f"wall_repair_due:{who}"] += int(due)
            c[f"wall_repair_sieged:{who}"] += int(sieged)
            c[f"wall_repair_blocked:{who}"] += int(sieged and dw <= 0)
            c[f"wall_repair_hp:{who}"] += max(0, dw)

        self._fns = {"_units_heal_reset": _units_heal_reset, "_heal_city": _heal_city}
        if self.siege_block:
            def wall_repair_ready(city: dict[str, Any]) -> bool:
                return bool(ready(city)) and not w.under_siege(city)

            self._fns["wall_repair_ready"] = wall_repair_ready
        for k, fn in self._fns.items():
            setattr(w, k, fn)

    def uninstall(self) -> None:
        w = self.w
        if w is None:
            return
        for k, fn in self._fns.items():
            if w.__dict__.get(k) is fn:  # another probe (cliff_rollout) may already have dropped its own wrapper
                delattr(w, k)
        if self._C is not None:
            w.C = self._C
        self._fns, self._C, self.w = {}, None, None

    def counts(self) -> dict[str, int]:
        return {k: int(self.c.get(k, 0)) for k in L2_COUNT_KEYS}


class L2Probe:
    """S36 policy wrapper: installs :class:`L2RuleHooks` on ``env.world`` at the first decision (after the reset or
    snapshot load), then calls ``policy_fn`` with the same observation. Call :meth:`uninstall` when done."""

    def __init__(self, env: Civ6EraEnv, policy_fn: Callable[[Mapping[str, np.ndarray]], int], arm: str = "none"
                 ) -> None:
        self.env, self.policy_fn = env, policy_fn
        self.hooks = L2RuleHooks(arm)
        self._started = False

    def __call__(self, obs: Mapping[str, np.ndarray]) -> int:
        if not self._started:
            self._started = True
            self.hooks.install(self.env.world)
        return int(self.policy_fn(obs))

    def uninstall(self) -> None:
        self.hooks.uninstall()


def l2_episode(env: Civ6EraEnv, seed: int, policy: str, arm: str = "none") -> dict[str, Any]:
    """S36: one full episode (``env.reset(seed)`` to the end, VIC built-in ``policy``) under ``arm``."""
    probe = L2Probe(env, builtin_policy(policy, seed), arm)
    obs, info = env.reset(seed=seed)
    done = False
    try:
        while not done:
            obs, _r, term, trunc, info = env.step(int(probe(obs)))
            done = bool(term or trunc)
    finally:
        probe.uninstall()
    m = info["episode_metrics"]
    return {"seed": int(seed), "policy": policy, "arm": arm,
            "won": bool(int(m["captured_ai_capitals"]) >= 1),  # capital conquest (S13 summarize_anatomy)
            "victory": bool(m["won"]), "survived": bool(m["survived"]), "losses": int(m["units_lost"]),
            "captured_ai_capitals": int(m["captured_ai_capitals"]),
            "captured_enemy_cities": int(m["captured_enemy_cities"]), "ended_turn": int(env.ended_turn),
            "l2": probe.hooks.counts()}


def l2_relay_rollout(env: Civ6EraEnv, snap: Mapping[str, Any], policy_fn: Callable[[Mapping[str, np.ndarray]], int],
                     city_id: int, limit: int, arm: str = "none") -> dict[str, Any] | None:
    """S36: :func:`assembly_failure_rollout` under ``arm`` plus ``survived`` (the attack force: a won game or a
    player melee unit still within 2 tiles of the target at the last turn start)."""
    r = assembly_failure_rollout(env, snap, policy_fn, city_id, limit, what_if=arm)
    if r is None:
        return None
    r["survived"] = bool(r["won"] or (r["end_melee_r2"] or 0) > 0)
    return r


def summarize_l2_arm(runs: Sequence[Mapping[str, Any] | None], base: Sequence[Mapping[str, Any] | None] | None = None
                     ) -> dict[str, Any]:
    """Win / survival rates, mean unit losses and the R18 / R16 exposure of one arm. ``base`` (the ``none`` arm,
    same starts in the same order) adds ``delta``, the two-sided Fisher p and the paired flips (``gained`` = won
    here only, ``lost`` = won in ``none`` only)."""
    rs = [r for r in runs if r is not None]
    n = len(rs)
    won = sum(1 for r in rs if r["won"])
    tot: Counter[str] = Counter()
    for r in rs:
        tot.update(r["l2"])
    out: dict[str, Any] = {
        "runs": n, "won": won, "win_rate": _rate(won, n),
        "survival_rate": _rate(sum(1 for r in rs if r["survived"]), n),
        "losses_mean": _mean([r["losses"] for r in rs]),
        "exposure": {k: int(tot.get(k, 0)) for k in L2_COUNT_KEYS},
        "exposure_per_run": {k: (round(tot.get(k, 0) / n, 3) if n else None) for k in L2_COUNT_KEYS},
    }
    if rs and "cause" in rs[0]:
        out["causes"] = {k: sum(1 for r in rs if r["cause"] == k) for k in FAIL_CAUSES}
    if base is not None:
        bs = [r for r in base if r is not None]
        bw = sum(1 for r in bs if r["won"])
        pairs = [(a, b) for a, b in zip(base, runs) if a is not None and b is not None]
        out.update({
            "delta": None if not n or not bs else round(won / n - bw / len(bs), 4),
            "fisher_p": fisher_exact_two_sided(bw, len(bs), won, n) if n and bs else None,
            "gained": sum(1 for a, b in pairs if b["won"] and not a["won"]),
            "lost": sum(1 for a, b in pairs if a["won"] and not b["won"]),
            "survival_delta": None if not n or not bs else
            round(out["survival_rate"] - _rate(sum(1 for r in bs if r["survived"]), len(bs)), 4),
            "losses_delta": None if not n or not bs else round(out["losses_mean"] - _mean([r["losses"] for r in bs]), 3),
        })
    return out


def summarize_l2(runs: Mapping[str, Sequence[Mapping[str, Any] | None]]) -> dict[str, Any]:
    """``{"policy/arm": runs}`` -> ``{"policy/arm": summarize_l2_arm(...)}`` (each arm against its ``none``)."""
    out: dict[str, Any] = {}
    for key, rs in runs.items():
        pol, arm = key.split("/", 1)
        base = runs.get(f"{pol}/none")
        out[key] = summarize_l2_arm(rs, None if arm == "none" or base is None else base)
    return out


def _l2_relay_unit(pool: Mapping[str, Any], label: str, difficulty: str, policy: str, arm: str,
                   random_repeats: int, limit: int | None = None) -> list[dict[str, Any] | None]:
    lim = int(limit if limit is not None else gate_stage_limit(difficulty, label))
    env = relay_env("legacy", difficulty=difficulty)
    out: list[dict[str, Any] | None] = []
    for snap, cid in zip(pool["snaps"], pool["cids"]):
        if cid is None:
            continue
        for rep in range(random_repeats if policy in STOCHASTIC_POLICIES else 1):
            r = l2_relay_rollout(env, snap, countdown_policy(policy, env, rep), int(cid), lim, arm)
            out.append(None if r is None else {k: v for k, v in r.items() if k not in ("cut", "ledger")})
    return out


def _l2_deity_unit(policy: str, arm: str, seeds: Sequence[int], stage: str = "medieval") -> list[dict[str, Any]]:
    env = Civ6EraEnv({"stage": stage, "difficulty": "deity", **LEGACY_OBS_LAYOUTS})
    return [l2_episode(env, int(sd), policy, arm) for sd in seeds]


def run_l2_whatif(*, scenarios: Sequence[str] = tuple(L2_SCENARIOS), n_tr: int = 64, n_va: int = 32,
                  arms: Sequence[str] = L2_ARMS, relay_policies: Sequence[str] = ("conquest", "eps25"),
                  deity_policies: Sequence[str] = ("conquest", "classic"), deity_seeds: Sequence[int] = range(30),
                  random_repeats: int = 4, max_seeds: int | None = None, jobs: int = 1,
                  keep_runs: bool = False) -> dict[str, Any]:
    """S36: R18 / R16 sensitivity. Relay scenarios replay every start of the Gate pool (both seed bands, legacy env,
    Gate deadline) per policy and arm; ``deity_t80`` plays full deity medieval episodes (T1..T80) per policy, arm
    and seed. Every arm sees the same starts / seeds in the same order. Deterministic; independent of ``jobs``."""
    bad = [x for x in arms if x not in L2_ARMS]
    if bad or "none" not in arms:
        raise ValueError(f"arms must include 'none' and come from {L2_ARMS}, got {list(arms)}")
    ex = None
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        ex = ProcessPoolExecutor(max_workers=jobs)
    res: dict[str, Any] = {"schema": L2_SCHEMA, "arms": list(arms), "sizes": {"tr": n_tr, "va": n_va},
                           "relay_policies": list(relay_policies), "deity_policies": list(deity_policies),
                           "deity_seeds": [int(s) for s in deity_seeds], "random_repeats": random_repeats,
                           "enemy_heal": L2_ENEMY_HEAL}
    try:
        cunits = [(sc, band, n) for sc in scenarios if sc != "deity_t80"
                  for band, n in (("tr", n_tr), ("va", n_va)) if n > 0]
        cargs = [(L2_SCENARIOS[sc][0], band, L2_SCENARIOS[sc][1], n, max_seeds) for sc, band, n in cunits]
        collected = list(ex.map(_collect_unit, *zip(*cargs)) if ex and cargs else (_collect_unit(*a) for a in cargs))
        pools = {(sc, band): part[L2_SCENARIOS[sc][2]] for (sc, band, _n), part in zip(cunits, collected)}
        rargs = [(pools[(sc, band)], L2_SCENARIOS[sc][2], L2_SCENARIOS[sc][0], pol, arm, random_repeats)
                 for sc, band, _n in cunits for pol in relay_policies for arm in arms]
        dargs = [(pol, arm, list(deity_seeds)) for pol in deity_policies for arm in arms] \
            if "deity_t80" in scenarios else []
        rplayed = list(ex.map(_l2_relay_unit, *zip(*rargs)) if ex and rargs else (_l2_relay_unit(*a) for a in rargs))
        dplayed = list(ex.map(_l2_deity_unit, *zip(*dargs)) if ex and dargs else (_l2_deity_unit(*a) for a in dargs))
    finally:
        if ex is not None:
            ex.shutdown()
    k = 0
    for sc, band, _n in cunits:
        runs: dict[str, list[dict[str, Any] | None]] = {}
        for pol in relay_policies:
            for arm in arms:
                runs[f"{pol}/{arm}"] = rplayed[k]
                k += 1
        pool = pools[(sc, band)]
        out = {"difficulty": L2_SCENARIOS[sc][0], "stage": L2_SCENARIOS[sc][2],
               "limit": gate_stage_limit(L2_SCENARIOS[sc][0], L2_SCENARIOS[sc][2]),
               "starts": sum(1 for c in pool["cids"] if c is not None), "yield": pool["stats"],
               "arms": summarize_l2(runs)}
        if keep_runs:
            out["runs"] = runs
        res.setdefault(sc, {})[band] = out
    if dargs:
        druns = {f"{pol}/{arm}": rs for (pol, arm, _s), rs in zip(dargs, dplayed)}
        res["deity_t80"] = {"all": {"difficulty": "deity", "stage": "medieval", "episodes": len(deity_seeds),
                                    "arms": summarize_l2(druns), **({"runs": druns} if keep_runs else {})}}
    return res


def format_l2_tables(res: Mapping[str, Any]) -> str:
    """Markdown: per scenario / band / policy, every arm's win rate (delta, Fisher p, paired flips), survival,
    mean losses and the R18 / R16 exposure of the ``none`` arm."""
    lines = [("| 시나리오·대역 | 정책/가정 | 정복률 | Δ (Fisher p) | 뒤집힘 +/− | 생존률 (Δ) | 평균 손실 (Δ) | "
              "적 영토 회복: 아군 / 적군 (깎인 HP/판) | 포위 중 성벽 수리 허용: 아군 / 적군 (차단) |"),
             "|---|---|---:|---|---|---|---|---|---|"]
    for sc in L2_SCENARIOS:
        for band, d in (res.get(sc) or {}).items():
            for key, s in d["arms"].items():
                e = s["exposure"]
                n = max(1, s["runs"])
                dl = "—" if "delta" not in s else f"{100 * s['delta']:+.1f}%p ({_num(s['fisher_p'])})"
                fl = "—" if "gained" not in s else f"+{s['gained']} / −{s['lost']}"
                sv = _pct(s["survival_rate"]) + ("" if "survival_delta" not in s else
                                                 f" ({100 * s['survival_delta']:+.1f}%p)")
                ls = _num(s["losses_mean"]) + ("" if "losses_delta" not in s else f" ({s['losses_delta']:+g})")
                lines.append(
                    f"| {sc} {band} | {key} | {_pct(s['win_rate'])} ({s['won']}/{s['runs']}) | {dl} | {fl} | {sv} | "
                    f"{ls} | {e['enemy_heal_events:player'] / n:.2f} / {e['enemy_heal_events:other'] / n:.2f} "
                    f"({e['enemy_heal_hp_at_stake:player'] / n:.1f} / {e['enemy_heal_hp_at_stake:other'] / n:.1f}) | "
                    f"{e['wall_repair_sieged:player']} / {e['wall_repair_sieged:other']} "
                    f"({e['wall_repair_blocked:player'] + e['wall_repair_blocked:other']}) |")
    return "\n".join(lines) + "\n"


def _l2_main(args: argparse.Namespace) -> int:
    scen = [x.strip() for x in args.l2_scenarios.split(",") if x.strip()]
    bad = [x for x in scen if x not in L2_SCENARIOS]
    if bad:
        raise SystemExit(f"unknown --l2-scenarios {bad[0]!r}; expected some of {tuple(L2_SCENARIOS)}")
    arms = [x.strip() for x in args.l2_arms.split(",") if x.strip()]
    try:
        res = run_l2_whatif(scenarios=scen, n_tr=args.gate_n_tr, n_va=args.gate_n_va, arms=arms,
                            relay_policies=[x.strip() for x in args.l2_relay_policies.split(",") if x.strip()],
                            deity_policies=[x.strip() for x in args.l2_deity_policies.split(",") if x.strip()],
                            deity_seeds=parse_seeds(args.l2_deity_seeds), random_repeats=args.gate_repeats,
                            max_seeds=args.gate_max_seeds, jobs=args.jobs, keep_runs=args.gate_keep_runs)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    sys.stdout.write(format_l2_tables(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0



# ============================================================================================ S37
# (1) Read-only k8 failure split: was a failed relay episode lost because the vanguard burned out before the
#     follow-up arrived (mechanism ①), or because the follow-up never joined / oscillated (mechanism ②)?
# (2) CONTRACT v0.5 (R16 + R18 = ``l2_v05_bundle``) impact on the Gate-G / H / I pass lines.
# (3) Gate-I budget sync helpers (read only; S38: :func:`gate_pool_budget` now carries the A36 values).
# DIAGNOSTIC ONLY: the split reads true unit positions / deaths and the pool's target capital id for the developer
# report; it is never an observation, reward, mask or policy input, it draws no random numbers and it calls the
# policy with the very same observation (tests/sim/test_s37_k8_failure_split_and_v05_table.py).

SPLIT_SCHEMA = "vic666reg.k8_failure_split/1"
FRONT_RADIUS = 3  # "front" = within 3 hexes of the target capital (H39 / H41 "목표 3칸 내")
FOLLOW_BAND = (4, 8)  # "follow-up" = 4..8 hexes (the H41 ``dist 4..8`` march band)
ARRIVE_MIN = 2  # simultaneous melee within FRONT_RADIUS that counts as an assembled front
JOIN_MIN = 0.5  # share of the start's 4..8 melee that must reach the front for the follow-up to count as joined
# Exclusive primary mechanism of a failed episode = the cell of the ① x ② overlap (no ordering between the two):
#   ① vanguard_burn  -- the front (melee <= 3 hexes) was emptied by deaths at some turn start (``collapse_turn``);
#   ② followup_fail  -- fewer than JOIN_MIN of the start's 4..8 melee ever reached the front, or the front never
#                       held ARRIVE_MIN melee at once.
SPLIT_CAUSES = ("0_no_melee", "1_vanguard_burnt", "2_followup_stall", "12_both", "3_contact_no_capture")
SPLIT_FLAGS = ("vanguard_burn", "followup_fail", "front_attrition", "atk_then_lost", "followup_unjoined",
               "followup_pingpong", "support_exposed", "deadline_reached", "horizon_cut")


def _split_band(d: int) -> str:
    return "front" if d <= FRONT_RADIUS else "follow" if d <= FOLLOW_BAND[1] else "rear"


class FailureSplit:
    """S37 policy wrapper (composable with :class:`TacticalGeometry`): before every decision it diffs the player's
    units (a unit present at the previous decision and gone now is a loss, filed with its last position) and, at the
    first decision of a turn, takes a turn-start census of the player's melee (melee + cavalry) and siege-support
    units by distance to the target capital ``city_id``: ``front`` (<= 3), ``follow`` (4..8), ``rear`` (>= 9).
    A combat-unit ``a1..a6`` that is ``MK_ATTACK_CITY`` on the target counts as a capital attack; an ``MK_MOVE`` that
    returns to the tile left on that unit's previous move is a ping-pong, filed under the band it started from.

    Reads the world only (``move_kind`` has no side effects) and draws no random numbers."""

    def __init__(self, env: Civ6EraEnv, policy_fn: Callable[[Mapping[str, np.ndarray]], int], city_id: int) -> None:
        self.env, self.policy_fn, self.city_id = env, policy_fn, int(city_id)
        self.t0: int | None = None
        self.last_turn: int | None = None
        self.prev: dict[int, tuple[str | None, int]] = {}  # uid -> (group, distance) at the previous decision
        self.turns: list[dict[str, Any]] = []
        self.losses: list[dict[str, Any]] = []
        self.atk_turn: dict[int, int] = {}
        self.start_follow: set[int] = set()
        self.joined: set[int] = set()
        self.trail: dict[int, list[tuple[int, int]]] = {}
        self.c: Counter[str] = Counter()

    def _target(self) -> dict[str, Any] | None:
        return self.env.world.cities.get(self.city_id)

    def __call__(self, obs: Mapping[str, np.ndarray]) -> int:
        st = self.observe()
        a = int(self.policy_fn(obs))
        if st is not None:
            self.record(st, a)
        return a

    def observe(self) -> dict[str, Any] | None:
        from sim.env import PH_UNIT

        env, w = self.env, self.env.world
        city = self._target()
        if city is None:
            return None
        r0, c0 = int(city["r"]), int(city["c"])
        turn = int(w.turn)
        if self.t0 is None:
            self.t0 = turn
        el = turn - self.t0
        cur: dict[int, tuple[str | None, int]] = {}
        for uid, u in w.units_of(PLAYER).items():
            cur[int(uid)] = (_unit_group(w, u), dist(u["r"], u["c"], r0, c0))
        for uid in sorted(set(self.prev) - set(cur)):
            g, d = self.prev[uid]
            self.losses.append({"uid": uid, "group": g, "dist": d, "turn": el, "band": _split_band(d),
                                "after_atk": bool(uid in self.atk_turn and el - self.atk_turn[uid] <= 1)})
        self.prev = cur
        for uid, (g, d) in cur.items():
            if g == "melee" and uid in self.start_follow and d <= FRONT_RADIUS:
                self.joined.add(uid)
        if turn != self.last_turn:
            self.last_turn = turn
            melee = {uid: d for uid, (g, d) in cur.items() if g == "melee"}
            if not self.turns:
                self.start_follow = {uid for uid, d in melee.items() if FOLLOW_BAND[0] <= d <= FOLLOW_BAND[1]}
            sup = [(uid, w.units[uid]) for uid, (g, d) in cur.items() if g == "siege" and d <= 2]
            exposed = 0
            for _uid, su in sup:
                if not any(dist(su["r"], su["c"], w.units[m]["r"], w.units[m]["c"]) <= 1 for m in melee):
                    exposed += 1
            self.turns.append({"t": el, **{b: sum(1 for d in melee.values() if _split_band(d) == b)
                                           for b in ("front", "follow", "rear")},
                               "support_r2": len(sup), "support_exposed": exposed})
        if env.phase != PH_UNIT or env.active_unit not in w.units:
            return None
        u = w.units[env.active_unit]
        if u["owner"] != PLAYER or not w.is_combat(u["type"]):
            return None
        return {"uid": int(u["id"]), "pos": (int(u["r"]), int(u["c"])), "d": dist(u["r"], u["c"], r0, c0),
                "el": el, "target": (r0, c0)}

    def record(self, st: Mapping[str, Any], a: int) -> None:
        from sim.env import A_MOVE
        from sim.world import MK_ATTACK_CITY, MK_MOVE

        if not A_MOVE <= a < A_MOVE + 6:
            return
        w = self.env.world
        if st["uid"] not in w.units:  # pragma: no cover - the unit acted before being graded
            return
        u = w.units[st["uid"]]
        r, c = st["pos"]
        dr, dc = DIRS[a - A_MOVE]
        nr, nc = r + dr, c + dc
        if (int(u["r"]), int(u["c"])) != (r, c):  # pragma: no cover - the policy moved it already
            return
        kind = w.move_kind(u, nr, nc)
        if kind == MK_ATTACK_CITY and int(w.city_at.item(nr, nc)) == self.city_id:
            self.atk_turn[st["uid"]] = int(st["el"])
            self.c["capital_attacks"] += 1
        if kind == MK_MOVE:
            band = _split_band(int(st["d"]))
            tr = self.trail.get(st["uid"])
            if not tr or tr[-1] != (r, c):
                tr = [(r, c)]
            if len(tr) >= 2:
                self.c[f"pp_moves:{band}"] += 1
                self.c[f"pingpong:{band}"] += int((nr, nc) == tr[-2])
            tr.append((nr, nc))
            self.trail[st["uid"]] = tr[-3:]

    def summary(self, won: bool, deadline_reached: bool, horizon_cut: bool) -> dict[str, Any]:
        """Episode metrics, the overlap flags (:data:`SPLIT_FLAGS`) and, for a failure, the primary cause."""
        turns, losses = self.turns, self.losses
        first = turns[0] if turns else {"front": 0, "follow": 0, "rear": 0, "support_r2": 0, "support_exposed": 0}
        fronts = [t["front"] for t in turns]
        peak = max(fronts) if fronts else 0
        melee_loss = [x for x in losses if x["group"] == "melee"]
        front_loss = [x for x in melee_loss if x["band"] == "front"]
        collapse = None  # first turn start with no melee left in front, after front melee deaths since it last had one
        last_front: int | None = None
        for t in turns:
            if t["front"] > 0:
                last_front = t["t"]
            elif last_front is not None and any(last_front <= x["turn"] <= t["t"] for x in front_loss):
                collapse = t["t"]
                break
        arrive = next((t["t"] for t in turns if t["front"] >= ARRIVE_MIN), None)
        pp_follow = int(self.c["pingpong:follow"])
        flags = {
            "vanguard_burn": collapse is not None,
            "followup_fail": peak < ARRIVE_MIN or (bool(self.start_follow)
                                                   and len(self.joined) < JOIN_MIN * len(self.start_follow)),
            "front_attrition": bool(front_loss),
            "atk_then_lost": any(x["after_atk"] for x in melee_loss),
            "followup_unjoined": bool(self.start_follow) and len(self.joined) < len(self.start_follow),
            "followup_pingpong": pp_follow > 0,
            "support_exposed": any(t["support_exposed"] > 0 for t in turns),
            "deadline_reached": bool(deadline_reached),
            "horizon_cut": bool(horizon_cut),
        }
        cause = None
        if not won:
            if peak == 0 and not any(t["follow"] or t["rear"] for t in turns):
                cause = "0_no_melee"
            else:
                cause = {(True, True): "12_both", (True, False): "1_vanguard_burnt",
                         (False, True): "2_followup_stall", (False, False): "3_contact_no_capture"}[
                    (flags["vanguard_burn"], flags["followup_fail"])]
        return {
            "won": bool(won), "cause": cause, "flags": flags,
            "turns": len(turns), "melee_front0": int(first["front"]), "melee_follow0": int(first["follow"]),
            "melee_rear0": int(first["rear"]), "support_r2_0": int(first["support_r2"]),
            "front_peak": int(peak), "arrive_turn": arrive, "collapse_turn": collapse,
            "melee_losses": len(melee_loss), "front_losses": len(front_loss),
            "first_front_loss_turn": min((x["turn"] for x in front_loss), default=None),
            "losses_after_atk": sum(1 for x in melee_loss if x["after_atk"]),
            "support_losses": sum(1 for x in losses if x["group"] == "siege"),
            "support_exposed_turns": sum(1 for t in turns if t["support_exposed"] > 0),
            "follow_start": len(self.start_follow), "follow_joined": len(self.joined),
            "capital_attacks": int(self.c["capital_attacks"]),
            "pingpong": {b: {"moves": int(self.c[f"pp_moves:{b}"]), "pp": int(self.c[f"pingpong:{b}"])}
                         for b in ("front", "follow", "rear")},
        }


def split_rollout(env: Civ6EraEnv, snap: Mapping[str, Any], policy_fn: Callable[[Mapping[str, np.ndarray]], int],
                  city_id: int, limit: int) -> dict[str, Any] | None:
    """S37: :func:`tactical_rollout` (same keys, same ``"tactics"`` counters) plus the :class:`FailureSplit`
    summary under key ``"split"``. The split wrapper sits outside :class:`TacticalGeometry` and both call the
    policy with the same observation, so the trajectory equals the plain relay episode."""
    tg = TacticalGeometry(env, policy_fn)
    fs = FailureSplit(env, tg, city_id)
    r = relay_rollout(env, snap, fs, city_id, limit)
    if r is None:
        return None
    r["tactics"] = dict(tg.c)
    r["split"] = fs.summary(r["won"], r["deadline_reached"], r["horizon_cut"])
    return r


def summarize_split(runs: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Pool the ``"split"`` records of ``runs``: primary cause shares (of failures), overlap flag shares (of
    failures), the ①×② overlap matrix, per-cause physics means and the ping-pong rate per distance band."""
    rs = [r["split"] for r in runs if r is not None]
    fails = [s for s in rs if not s["won"]]
    nf = len(fails)
    causes = {k: sum(1 for s in fails if s["cause"] == k) for k in SPLIT_CAUSES}
    flags = {k: _rate(sum(1 for s in fails if s["flags"][k]), nf) for k in SPLIT_FLAGS}
    matrix = {f"{'B' if a else '-'}{'F' if b else '-'}": sum(1 for s in fails if s["cause"] != "0_no_melee"
                                                            and s["flags"]["vanguard_burn"] == a
                                                            and s["flags"]["followup_fail"] == b)
              for a in (True, False) for b in (True, False)}
    keys = ("melee_front0", "melee_follow0", "front_peak", "arrive_turn", "collapse_turn", "front_losses",
            "first_front_loss_turn", "losses_after_atk", "support_exposed_turns", "follow_start", "follow_joined",
            "capital_attacks")
    per: dict[str, Any] = {}
    for k in SPLIT_CAUSES:
        ss = [s for s in fails if s["cause"] == k]
        if ss:
            per[k] = {m: _mean([s[m] for s in ss if s[m] is not None]) for m in keys}
    pp = {}
    for b in ("front", "follow", "rear"):
        mv = sum(s["pingpong"][b]["moves"] for s in rs)
        pp[b] = {"moves": mv, "rate": _rate(sum(s["pingpong"][b]["pp"] for s in rs), mv)}
    won = [s for s in rs if s["won"]]
    return {"runs": len(rs), "won": len(won), "fails": nf, "causes": causes,
            "fail_front_losses": _mean([s["front_losses"] for s in fails]),
            "cause_share": {k: _rate(v, nf) for k, v in causes.items()}, "flags": flags, "matrix": matrix,
            "per_cause": per, "pingpong_by_band": pp,
            "won_physics": {m: _mean([s[m] for s in won if s[m] is not None]) for m in keys} if won else None}


def run_failure_split(pool: Mapping[str, Any], label: str = "k8", *, difficulty: str = "prince",
                      policies: Sequence[str] = TACTICS_POLICIES, random_repeats: int = 4, layout: str = "legacy",
                      limit: int | None = None, extra: Mapping[str, PolicyFactory] | None = None
                      ) -> dict[str, Any]:
    """S37: :func:`run_tactical_geometry` (same ``policies`` / ``extra`` factories / repeats, same output keys) with
    :func:`split_rollout`; each policy entry adds ``"split"`` = :func:`summarize_split` and ``"failed_starts"``
    (start indices lost in every repeat)."""
    lim = int(limit if limit is not None else gate_stage_limit(difficulty, label))
    env = relay_env(layout, difficulty=difficulty)
    facs: dict[str, tuple[PolicyFactory, int]] = {
        name: ((lambda e, k, _n=name: countdown_policy(_n, e, k)),
               random_repeats if name in STOCHASTIC_POLICIES else 1) for name in policies}
    facs.update({name: (f, 1) for name, f in (extra or {}).items()})
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in facs}
    lost: dict[str, list[int]] = {name: [] for name in facs}
    starts = 0
    for i, (snap, cid) in enumerate(zip(pool["snaps"], pool["cids"])):
        if cid is None:
            continue
        starts += 1
        for name, (fac, reps) in facs.items():
            got = []
            for rep in range(reps):
                r = split_rollout(env, snap, fac(env, rep), int(cid), lim)
                if r is not None:
                    runs[name].append(r)
                    got.append(r["won"])
            if got and not any(got):
                lost[name].append(i)
    out: dict[str, Any] = {"schema": SPLIT_SCHEMA, "tactics_schema": TACTICS_SCHEMA, "difficulty": difficulty,
                           "stage": label, "limit": lim, "layout": layout, "starts": starts, "policies": {}}
    for name, rs in runs.items():
        won = sum(int(r["won"]) for r in rs)
        out["policies"][name] = {"runs": len(rs), "won": won, "win_rate": _rate(won, len(rs)),
                                 **summarize_tactics([r["tactics"] for r in rs]),
                                 "split": summarize_split(rs), "failed_starts": lost[name]}
    return out


def format_split_table(results: Mapping[str, Mapping[str, Any]]) -> str:
    """Markdown rows of :func:`run_failure_split` results keyed by band label."""
    lines = [("| 대역·정책 | 정복률 | 실패 | ①만 `1` | ②만 `2` | ①∧② `12` | 접촉 후 미함락 `3` | 근접 없음 `0` | "
              "① 계 · ② 계 | 선봉 손실 있음 · 공격 직후 손실 (실패판당 선봉 손실) | 지원 단독 노출 | "
              "후속 미합류 판 | pingpong 3칸·4..8·≥9 | 마감 도달 |"),
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|---:|"]
    for band, res in results.items():
        for name, p in res["policies"].items():
            s = p["split"]
            cs, f = s["cause_share"], s["flags"]
            fl = s["fail_front_losses"]
            pp = s["pingpong_by_band"]
            lines.append(
                f"| {band} {name} | {_pct(p['win_rate'])} ({p['won']}/{p['runs']}) | {s['fails']} | "
                + " | ".join(f"{_pct(cs[k])} ({s['causes'][k]})" for k in
                             ("1_vanguard_burnt", "2_followup_stall", "12_both", "3_contact_no_capture", "0_no_melee"))
                + f" | {_pct(f['vanguard_burn'])} · {_pct(f['followup_fail'])} | {_pct(f['front_attrition'])} · "
                f"{_pct(f['atk_then_lost'])} ({_num(fl)}) | {_pct(f['support_exposed'])} | "
                f"{_pct(f['followup_unjoined'])} | "
                f"{_pct(pp['front']['rate'])} · {_pct(pp['follow']['rate'])} · {_pct(pp['rear']['rate'])} | "
                f"{_pct(f['deadline_reached'])} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- S37 (2): CONTRACT v0.5 pass-line impact table
V05_SCHEMA = "vic666reg.v05_gate_table/1"
V05_ARMS = ("none", "l2_v05_bundle")
# (difficulty, stage) rows of the table: Gate-G (prince) k4 / k8 / assembly, Gate-H (king) k8 / assembly / contact,
# Gate-I (emperor) k8 / hp150.
V05_GATE_STAGES: tuple[tuple[str, str], ...] = (
    ("prince", "k4"), ("prince", "k8"), ("prince", "assembly"),
    ("king", "k8"), ("king", "assembly"), ("king", "contact"),
    ("emperor", "k8"), ("emperor", "hp150"),
)
V05_SIZES = {"prince": (64, 32), "king": (64, 32), "emperor": (32, 16)}


def stage_pool(label: str) -> str:
    return "cd" if label.startswith("k") else label


def headroom(win: float | None, theta: float) -> float | None:
    """$h_s = \\mathrm{win}_s / \\theta_s$ (``None`` without a win rate)."""
    return None if win is None else round(win / theta, 3)


def recommend_threshold(theta: float, teacher_none: float | None, teacher_v05: float | None) -> float:
    """The pass line that keeps the teacher's v0.4 headroom under v0.5: ``theta * v05 / none``, rounded down to a
    multiple of 0.01 (``theta`` itself when the teacher did not get worse)."""
    if not teacher_none or teacher_v05 is None or teacher_v05 >= teacher_none:
        return float(theta)
    return float(np.floor(round(theta * teacher_v05 / teacher_none * 100, 6)) / 100)


def run_v05_gate_table(*, stages: Sequence[tuple[str, str]] = V05_GATE_STAGES,
                       sizes: Mapping[str, tuple[int, int]] | None = None, policies: Sequence[str] = ("conquest",
                                                                                                     "eps25"),
                       random_repeats: int = 4, max_seeds: Mapping[str, int] | None = None, jobs: int = 1,
                       keep_runs: bool = False, max_turn: int | str | Mapping[str, int] = 79,
                       pool_cache: str | PoolCache | None = None) -> dict[str, Any]:
    """S37: every start of each Gate pool in ``stages`` (both seed bands, legacy env, Gate deadline) per policy under
    :data:`V05_ARMS` (S36 :func:`l2_relay_rollout`), summarised per band and pooled (tr + va) with the Gate pass line
    ``theta`` and the headroom $h = \\mathrm{win} / \\theta$. Deterministic; independent of ``jobs``.
    ``max_seeds`` overrides the Gate budget per difficulty (e.g. ``{"emperor": 4200}``; S36: the old emperor
    countdown budget 2240 filled only 23 / 32, S38: the default is now the A36 ``max(130 n, 4200)``).

    S41 (opt-in; the defaults give the S37 result byte for byte): ``max_turn`` is the :func:`collect_gate_pool`
    search cap -- one int for every pool, ``{pool: turn}`` (missing pools keep 79) or ``"horizon"`` (the CONTRACT
    v0.5 what-if :func:`horizon_max_turn` of each non-countdown stage: king ``assembly`` 59, ``contact`` 51). Any cap
    other than 79 is recorded as ``res["max_turn"]`` and ``row["max_turn"]``. ``pool_cache`` stores / reuses the
    collected pools (a path or :class:`PoolCache`; same result)."""
    sz = {**V05_SIZES, **(sizes or {})}
    ms = dict(max_seeds or {})
    caps = v05_max_turns(stages, max_turn)
    ex = None
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        ex = ProcessPoolExecutor(max_workers=jobs)
    try:
        cunits = sorted({(d, band, stage_pool(lab), n) for d, lab in stages
                         for band, n in zip(("tr", "va"), sz[d]) if n > 0})
        cargs = [(d, band, pool, n, ms.get(d), caps.get((d, pool), 79)) for d, band, pool, n in cunits]
        collected = collect_gate_pools(cargs, ex, pool_cache)
        pools = {(d, band, pool): part for (d, band, pool, _n), part in zip(cunits, collected)}
        units = [(d, lab, band, pol, arm) for d, lab in stages for band, n in zip(("tr", "va"), sz[d]) if n > 0
                 for pol in policies for arm in V05_ARMS]
        rargs = [(pools[(d, band, stage_pool(lab))][lab], lab, d, pol, arm, random_repeats)
                 for d, lab, band, pol, arm in units]
        played = list(ex.map(_l2_relay_unit, *zip(*rargs)) if ex and rargs else (_l2_relay_unit(*a) for a in rargs))
    finally:
        if ex is not None:
            ex.shutdown()
    runs = {u: rs for u, rs in zip(units, played)}
    rows: list[dict[str, Any]] = []
    for d, lab in stages:
        theta = gate_thresholds(d)[lab]
        bands = [b for b, n in zip(("tr", "va"), sz[d]) if n > 0]
        for pol in policies:
            row: dict[str, Any] = {"difficulty": d, "gate": GATE_LADDERS[d]["gate"], "stage": lab, "theta": theta,
                                   "limit": gate_stage_limit(d, lab), "probe": is_probe_stage(d, lab), "policy": pol,
                                   "bands": {}}
            if caps.get((d, stage_pool(lab)), 79) != 79:
                row["max_turn"] = int(caps[(d, stage_pool(lab))])
            for band in [*bands, "all"]:
                sel = bands if band == "all" else [band]
                base = [r for b in sel for r in runs[(d, lab, b, pol, "none")]]
                cand = [r for b in sel for r in runs[(d, lab, b, pol, "l2_v05_bundle")]]
                s0, s1 = summarize_l2_arm(base), summarize_l2_arm(cand, base)
                row["bands"][band] = {
                    "runs": s1["runs"], "win_none": s0["win_rate"], "win_v05": s1["win_rate"], "delta": s1["delta"],
                    "fisher_p": s1["fisher_p"], "gained": s1["gained"], "lost": s1["lost"],
                    "h_none": headroom(s0["win_rate"], theta), "h_v05": headroom(s1["win_rate"], theta),
                    "below_line_v05": None if s1["win_rate"] is None else bool(s1["win_rate"] < theta),
                    "crosses_line": None if s0["win_rate"] is None or s1["win_rate"] is None else
                    bool(s0["win_rate"] >= theta > s1["win_rate"]),
                }
            rows.append(row)
    res: dict[str, Any] = {"schema": V05_SCHEMA, "arms": list(V05_ARMS), "policies": list(policies),
                           "sizes": {d: list(v) for d, v in sz.items()}, "random_repeats": random_repeats,
                           "max_seeds": ms, "rows": rows,
                           "yield": {f"{d}/{b}/{p}": {k: v["stats"] for k, v in part.items()}
                                     for (d, b, p), part in pools.items()}}
    res["recommend"] = v05_recommendations(rows)
    if any(v != 79 for v in caps.values()):
        res["max_turn"] = {f"{d}/{p}": int(v) for (d, p), v in sorted(caps.items()) if v != 79}
    if keep_runs:
        res["runs"] = {"/".join(u): rs for u, rs in runs.items()}
    return res


def v05_recommendations(rows: Sequence[Mapping[str, Any]], band: str = "all") -> dict[str, Any]:
    """Per Gate stage: teacher (``conquest``) headroom before / after, whether the line is crossed (teacher or eps25,
    ``band``), the bottleneck stage of each Gate under v0.5 (lowest teacher ``h_v05`` among real Gate stages) and the
    headroom-keeping pass line (:func:`recommend_threshold`)."""
    out: dict[str, Any] = {"stages": {}, "bottleneck": {}}
    for r in rows:
        key = f"{r['difficulty']}/{r['stage']}"
        b = r["bands"].get(band) or {}
        e = out["stages"].setdefault(key, {"theta": r["theta"], "gate": r["gate"], "probe": r["probe"]})
        e[r["policy"]] = {k: b.get(k) for k in ("win_none", "win_v05", "h_none", "h_v05", "crosses_line",
                                                 "below_line_v05")}
        if r["policy"] == "conquest":
            e["theta_v05"] = recommend_threshold(r["theta"], b.get("win_none"), b.get("win_v05"))
    for gate in sorted({e["gate"] for e in out["stages"].values()}):
        cand = [(e["conquest"]["h_v05"], k) for k, e in out["stages"].items()
                if e["gate"] == gate and not e["probe"] and "conquest" in e and e["conquest"]["h_v05"] is not None]
        out["bottleneck"][gate] = min(cand)[1] if cand else None
    return out


def format_v05_table(res: Mapping[str, Any]) -> str:
    """Markdown: one row per Gate stage x policy, ``tr | va | 합산`` win rates none -> v0.5 and headroom."""
    lines = [("| Gate · 단계 (θ) | 정책 | 정복률 v0.4 → v0.5 (tr \\| va \\| 합산) | Δ 합산 (Fisher p) | 뒤집힘 +/− | "
              "$h$ v0.4 → v0.5 (tr \\| va \\| 합산) | 선 아래 (v0.5) |"),
             "|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        bs = r["bands"]
        order = [b for b in ("tr", "va", "all") if b in bs]
        win = " \\| ".join(f"{_pct(bs[b]['win_none'])} → {_pct(bs[b]['win_v05'])}" for b in order)
        h = " \\| ".join(f"{_num(bs[b]['h_none'])} → {_num(bs[b]['h_v05'])}" for b in order)
        a = bs["all"]
        below = ", ".join(b for b in order if bs[b]["below_line_v05"]) or "—"
        lines.append(f"| {r['gate']} {r['stage']} ({r['theta']:.2f}) | {r['policy']} | {win} | "
                     f"{100 * (a['delta'] or 0):+.1f}%p ({_num(a['fisher_p'])}) | +{a['gained']} / −{a['lost']} | "
                     f"{h} | {below} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- S37 (3): Gate-I budget sync (read only)
# rl/run_gate.gate_i (A36, merged in #116): countdown ``max(130 n, 4200)``, other pools ``max(30 n, 1000)``.
# S38: gate_pool_budget carries these values; proposed_emperor_budget stays as the (now equal) S37 reference.
A36_EMPEROR_BUDGET = {"cd": (130, 4200), "other": (30, 1000)}
POOL_STRIDE = 10_000  # pre-A36 rl/run_gate.countdown_gate: pool i searched from band + i * 10000
BAND_GAP = 100_000  # va band = tr band + 100000


def proposed_emperor_budget(pool: str, n: int) -> int:
    k, floor = A36_EMPEROR_BUDGET["cd" if pool == "cd" else "other"]
    return max(k * n, floor)


def pool_seed_ranges(difficulty: str, band: str, n: int,
                     budget_fn: Callable[[str, int], int] | None = None, *,
                     dynamic: bool = True) -> list[dict[str, Any]]:
    """The seed range ``[start, start + budget)`` each pool of ``band`` would search (``budget_fn(pool, n)``, default
    :func:`gate_pool_budget`), and which ranges overlap the next pool or the va band. S38: ``dynamic`` spaces the
    pools as A36 does, ``max(10000, cd, contact)`` of the same budgets; ``dynamic=False`` keeps the
    pre-A36 fixed ``i * 10000`` offsets (the S37 overlap evidence)."""
    lad = GATE_LADDERS[difficulty]
    pools = lad.get("band_pools", {}).get(band, lad["pools"])
    fn = budget_fn or (lambda p, k: gate_pool_budget(difficulty, band, p, k))
    stride = POOL_STRIDE
    if dynamic:
        other = next((p for p in pools if p != "cd"), None)
        stride = max(POOL_STRIDE, int(fn("cd", n)), int(fn(other, n)) if other else 0)
    out = []
    for i, p in enumerate(pools):
        start = int(lad["seeds"][band] + stride * i)
        b = int(fn(p, n))
        out.append({"pool": p, "start": start, "budget": b, "end": start + b})
    for i, x in enumerate(out):
        nxt = out[i + 1]["start"] if i + 1 < len(out) else None
        x["overlaps_next"] = bool(nxt is not None and x["end"] > nxt)
        x["overlaps_va"] = bool(band == "tr" and x["end"] > lad["seeds"]["tr"] + BAND_GAP)
    return out


def _split_main(args: argparse.Namespace) -> int:
    diff = args.difficulty or "prince"
    if diff not in GATE_LADDERS:
        raise SystemExit(f"--failure-split supports {tuple(GATE_LADDERS)}, got {diff!r}")
    label = args.tactics_stage
    stages = [lab for lab, _, _ in gate_stages(diff)]
    if label not in stages:
        raise SystemExit(f"unknown --tactics-stage {label!r} for {diff}; expected one of {stages}")
    pols = [x.strip() for x in args.gate_policies.split(",") if x.strip()]
    res: dict[str, Any] = {}
    for band, n in (("tr", args.gate_n_tr), ("va", args.gate_n_va)):
        if n <= 0:
            continue
        data = collect_gate_pools([(diff, band, stage_pool(label), n, args.gate_max_seeds)],
                                  pool_cache=args.pool_cache)[0][label]
        res[band] = run_failure_split(data, label, difficulty=diff, policies=pols, random_repeats=args.gate_repeats,
                                      layout=args.tactics_layout)
    sys.stdout.write(format_tactics_table(res))
    sys.stdout.write("\n" + format_split_table(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


def _v05_main(args: argparse.Namespace) -> int:
    want = [x.strip() for x in args.v05_stages.split(",") if x.strip()]
    stages = []
    for x in want:
        d, _, lab = x.partition("/")
        if d not in GATE_LADDERS or lab not in [s for s, _, _ in gate_stages(d)]:
            raise SystemExit(f"unknown --v05-stages entry {x!r} (difficulty/stage, e.g. prince/k8)")
        stages.append((d, lab))
    sizes = {d: (args.gate_n_tr, args.gate_n_va) for d, _ in stages} if args.v05_gate_sizes is False else None
    ms = {}
    for x in (args.v05_max_seeds or "").split(","):
        if x.strip():
            d, _, v = x.partition(":")
            ms[d.strip()] = int(v)
    try:
        cap = parse_max_turn(args.v05_max_turn)
        v05_max_turns(stages, cap)
    except ValueError as e:
        raise SystemExit(f"--v05-max-turn: {e}") from None
    res = run_v05_gate_table(stages=stages, sizes=sizes, policies=[x.strip() for x in args.v05_policies.split(",")
                                                                   if x.strip()],
                             random_repeats=args.gate_repeats, max_seeds=ms, jobs=args.jobs,
                             keep_runs=args.gate_keep_runs, max_turn=cap, pool_cache=args.pool_cache)
    sys.stdout.write(format_v05_table(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


# ============================================================================================ S39
# Read-only prince ``contact`` (Gate-G last stage, 30 turns, pass line 0.1875) anatomy next to ``k8`` and
# ``assembly``: start physics (walls, distance, siege train, melee / ranged vs defenders, horizon room), the baseline
# conquest rates with the headroom $h_s = \mathrm{win}_s / \theta_s$, the S37 failure split, the S35 primary causes and
# tactical geometry of the very same episodes, win rates by start stratum and the "minimum condition" a learned policy
# needs on the va 32 starts. One rollout carries all three recorders: :class:`AssemblyLedger` (outermost, world hooks
# that call the originals) -> :class:`FailureSplit` -> :class:`TacticalGeometry` -> policy. All three read the world
# only and draw no random numbers, so the trajectory (``state_hash`` per step) and the observation objects are those
# of the plain relay episode (tests/sim/test_s39_prince_contact_anatomy.py). DIAGNOSTIC ONLY: true wall / city HP,
# AI units and the player's whole army are read for the developer report, never an observation, reward, mask or
# policy input.

CONTACT_SCHEMA = "vic666reg.contact_anatomy/1"
CONTACT_STAGES = ("k8", "assembly", "contact")
WALL_CLASSES = ("none", "ancient", "medieval")
MELEE_DIST_BINS: tuple[tuple[str, int, int | None], ...] = (("<=1", 0, 1), ("2", 2, 2), ("3", 3, 3),
                                                           ("4..8", 4, 8), (">=9", 9, None))
EPISODE_TURNS = 80  # relay_env max_turns: a start at turn t has 80 - t + 1 turns before the horizon
# Strata of a start (key -> function of the start physics) for the win-rate-by-stratum table.
CONTACT_STRATA = ("wall", "walls_standing", "breach_r3", "ram_owned", "bombard_r3", "melee_min", "force",
                  "horizon", "full_hp")
# Episode outcome bins (S37 split metrics) for the win-rate-by-outcome table: (name, lo, hi) on the integer value.
OUTCOME_BINS: dict[str, tuple[tuple[str, int, int | None], ...]] = {
    "front_peak": (("0..1", 0, 1), ("2..3", 2, 3), ("4..5", 4, 5), (">=6", 6, None)),
    "capital_attacks": (("0..2", 0, 2), ("3..5", 3, 5), ("6..8", 6, 8), (">=9", 9, None)),
    "front_losses": (("0..1", 0, 1), ("2..3", 2, 3), ("4..6", 4, 6), (">=7", 7, None)),
}


def wall_class(level: int) -> str:
    return WALL_CLASSES[max(0, min(2, int(level)))]


def _dist_bin(d: int | None) -> str:
    if d is None:
        return "none"
    for name, lo, hi in MELEE_DIST_BINS:
        if d >= lo and (hi is None or d <= hi):
            return name
    return "none"  # pragma: no cover - the bins cover every distance


def contact_start_physics(w: World, city_id: int, limit: int | None = None) -> dict[str, Any] | None:
    """S39 (DIAGNOSTIC ONLY): :func:`gate_start_state` of a start plus the wall class, the player's melee / ranged
    counts and distances to the target (min / mean, S37 front / follow / rear bands), the force ratio within 3 tiles
    (own melee + ranged vs AI combat units) and the turns left before the 80-turn horizon."""
    st = gate_start_state(w, city_id)
    if st is None:
        return None
    city = w.cities[city_id]
    r0, c0 = city["r"], city["c"]
    ds: dict[str, list[int]] = {"melee": [], "ranged": [], "siege": []}
    for u in w.units_of(PLAYER).values():
        g = _unit_group(w, u)
        if g is not None:
            ds[g].append(dist(u["r"], u["c"], r0, c0))
    md, rd = ds["melee"], ds["ranged"]
    own_r3 = sum(1 for d in md + rd if d <= 3)
    ai_r3 = int(st["ai_combat_r3"])
    left = EPISODE_TURNS - int(st["turn"]) + 1
    return {**st,
            "wall_class": wall_class(st["wall_level"]),
            "melee_total": len(md), "ranged_total": len(rd), "siege_total": len(ds["siege"]),
            "melee_dist_min": min(md, default=None),
            "melee_dist_mean": None if not md else round(sum(md) / len(md), 3),
            "ranged_dist_min": min(rd, default=None),
            **{f"melee_{b}": sum(1 for d in md if _split_band(d) == b) for b in ("front", "follow", "rear")},
            "breach_r3": int(st["ram_r3"] + st["tower_r3"]),
            "force_r3": own_r3,
            "force_ratio_r3": round(own_r3 / max(1, ai_r3), 3),
            "turns_left": left,
            "horizon_short": bool(limit is not None and left < int(limit)),
            "full_hp": bool(st["total_hp"] >= st["max_total_hp"])}


def contact_stratum(st: Mapping[str, Any], key: str) -> str:
    """The stratum of start physics ``st`` under ``key`` (:data:`CONTACT_STRATA`)."""
    if key == "wall":
        return str(st["wall_class"])
    if key == "walls_standing":
        return "up" if st["walls_standing"] else "down"
    if key == "breach_r3":
        return "yes" if st["breach_r3"] > 0 else "no"
    if key == "ram_owned":
        return "yes" if st["ram_owned"] > 0 else "no"
    if key == "bombard_r3":
        return "yes" if st["bombard_r3"] > 0 else "no"
    if key == "melee_min":
        return _dist_bin(st["melee_dist_min"])
    if key == "force":
        m, a = int(st["melee_r3"]), int(st["ai_combat_r3"])
        return "melee>ai" if m > a else "melee=ai" if m == a else "melee<ai"
    if key == "horizon":
        return "short" if st["horizon_short"] else "full"
    if key == "full_hp":
        return "full" if st["full_hp"] else "damaged"
    raise ValueError(f"unknown stratum {key!r} (expected one of {CONTACT_STRATA})")


def _bin(x: int | None, bins: Sequence[tuple[str, int, int | None]]) -> str:
    if x is None:
        return "none"
    for name, lo, hi in bins:
        if x >= lo and (hi is None or x <= hi):
            return name
    return "none"  # pragma: no cover - the bins cover every non-negative value


def outcome_table(runs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Win rate of ``runs`` by :data:`OUTCOME_BINS` of their S37 split metrics (front peak, capital attacks, front
    losses): what a won episode did, as a reference line for a learned policy (read only, after the fact)."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key, bins in OUTCOME_BINS.items():
        cell: dict[str, list[int]] = {}
        for r in runs:
            c = cell.setdefault(_bin(r["split"][key], bins), [0, 0])
            c[0] += 1
            c[1] += int(r["won"])
        out[key] = {b[0]: {"runs": cell[b[0]][0], "won": cell[b[0]][1], "win_rate": _rate(cell[b[0]][1],
                                                                                         cell[b[0]][0])}
                    for b in bins if b[0] in cell}
    return out


def start_table(starts: Sequence[Mapping[str, Any]], runs: Mapping[str, Sequence[Mapping[str, Any]]],
                seeds: Sequence[int | None] | None = None) -> list[dict[str, Any]]:
    """One row per start: its seed (when known), key physics and the wins / runs of every policy on it."""
    rows = []
    for i, st in enumerate(starts):
        row: dict[str, Any] = {"start": i, "seed": None if seeds is None else seeds[i], "turn": st["turn"],
                               "turns_left": st["turns_left"], "horizon_short": st["horizon_short"],
                               "melee_r3": st["melee_r3"], "melee_r2": st["melee_r2"],
                               "melee_dist_min": st["melee_dist_min"], "ranged_r3": st["ranged_r3"],
                               "ai_r3": st["ai_combat_r3"], "ram_r3": st["ram_r3"], "full_hp": st["full_hp"],
                               "wins": {}}
        for pol, rs in runs.items():
            mine = [r for r in rs if r["start"] == i]
            row["wins"][pol] = [sum(int(r["won"]) for r in mine), len(mine)]
        rows.append(row)
    return rows


def contact_physics(starts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Start physics of one stage / band: wall class shares, siege train, composition, distance, horizon room."""
    n = len(starts)

    def m(k: str) -> float | None:
        return _mean([s[k] for s in starts if s[k] is not None])

    def f(fn: Callable[[Mapping[str, Any]], bool]) -> float | None:
        return _frac([bool(fn(s)) for s in starts])

    return {
        "starts": n,
        "wall_class": {c: _rate(sum(1 for s in starts if s["wall_class"] == c), n) for c in WALL_CLASSES},
        "walls_standing_rate": f(lambda s: s["walls_standing"]),
        "wall_hp_mean": m("wall_hp"), "city_hp_mean": m("city_hp"),
        "full_hp_rate": f(lambda s: s["full_hp"]),
        "total_hp_ratio_mean": _mean([s["total_hp"] / s["max_total_hp"] for s in starts if s["max_total_hp"]]),
        "ram_owned_rate": f(lambda s: s["ram_owned"] > 0), "ram_r3_rate": f(lambda s: s["ram_r3"] > 0),
        "tower_owned_rate": f(lambda s: s["tower_owned"] > 0), "tower_r3_rate": f(lambda s: s["tower_r3"] > 0),
        "bombard_owned_rate": f(lambda s: s["bombard_owned"] > 0),
        "bombard_r3_rate": f(lambda s: s["bombard_r3"] > 0),
        "breach_r3_rate": f(lambda s: s["breach_r3"] > 0),
        "ram_nearest_median": _median([s["ram_nearest"] for s in starts if s["ram_nearest"] is not None]),
        "melee_total_mean": m("melee_total"), "melee_r3_mean": m("melee_r3"), "melee_r2_mean": m("melee_r2"),
        "ranged_total_mean": m("ranged_total"), "ranged_r3_mean": m("ranged_r3"),
        "melee_front_mean": m("melee_front"), "melee_follow_mean": m("melee_follow"),
        "melee_rear_mean": m("melee_rear"),
        "melee_dist_min_mean": m("melee_dist_min"), "melee_dist_mean_mean": m("melee_dist_mean"),
        "melee_dist_min_bins": {b: _rate(sum(1 for s in starts if _dist_bin(s["melee_dist_min"]) == b), n)
                                for b in [x[0] for x in MELEE_DIST_BINS] + ["none"]},
        "nearest_combat_mean": m("nearest_own_combat"),
        "ai_r2_mean": m("ai_combat_r2"), "ai_r3_mean": m("ai_combat_r3"), "ai_total_mean": m("ai_combat_total"),
        "force_r3_mean": m("force_r3"), "force_ratio_r3_mean": m("force_ratio_r3"),
        "melee_lt_ai_rate": f(lambda s: s["melee_r3"] < s["ai_combat_r3"]),
        "start_turn_mean": m("turn"), "turns_left_mean": m("turns_left"),
        "horizon_short_rate": f(lambda s: s["horizon_short"]),
    }


def contact_rollout(env: Civ6EraEnv, snap: Mapping[str, Any], policy_fn: Callable[[Mapping[str, np.ndarray]], int],
                    city_id: int, limit: int) -> dict[str, Any] | None:
    """S39: one relay episode with :class:`AssemblyLedger` -> :class:`FailureSplit` -> :class:`TacticalGeometry`:
    the :func:`split_rollout` keys (``"tactics"``, ``"split"``) plus the :func:`assembly_failure_rollout` keys
    (``"cause"``, ``"ledger"``, ...), each equal to what those rollouts give alone."""
    tg = TacticalGeometry(env, policy_fn)
    fs = FailureSplit(env, tg, city_id)
    led = AssemblyLedger(env, fs, city_id)
    try:
        r = relay_rollout(env, snap, led, city_id, limit)
    finally:
        led.uninstall()
    if r is None:
        return None
    r["tactics"] = dict(tg.c)
    r["split"] = fs.summary(r["won"], r["deadline_reached"], r["horizon_cut"])
    return ledger_result(env, led, r)


def _contact_starts(env: Civ6EraEnv, pool: Mapping[str, Any], limit: int) -> list[tuple[int, Any, int, dict[str, Any]]]:
    """``(pool index, snap, city id, physics)`` of the usable starts of ``pool``."""
    out = []
    for i, (snap, cid) in enumerate(zip(pool["snaps"], pool["cids"])):
        if cid is None:
            continue
        env.load_snapshot(dict(snap))
        st = contact_start_physics(env.world, int(cid), limit)
        if st is not None:
            out.append((i, snap, int(cid), st))
    return out


_SLIM_DROP = ("cut", "l2")  # per-run keys no summary reads (the S36 rule-hook counts)


def _slim(r: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k not in _SLIM_DROP}


def contact_stage_runs(pool: Mapping[str, Any], label: str, *, difficulty: str = "prince",
                       policies: Sequence[str] = TACTICS_POLICIES, random_repeats: int = 4,
                       limit: int | None = None, extra: Mapping[str, PolicyFactory] | None = None
                       ) -> dict[str, Any]:
    """S39: every usable start of one Gate stage (legacy env, Gate deadline or ``limit``) under each policy
    (:func:`countdown_policy` names, stochastic ones ``random_repeats`` seeds per start; ``extra`` factories as in
    :func:`run_failure_split`) with :func:`contact_rollout`. Returns ``{"limit", "starts": [physics],
    "runs": {policy: [run + "start" index + "rep"]}}``."""
    lim = int(limit if limit is not None else gate_stage_limit(difficulty, label))
    env = relay_env("legacy", difficulty=difficulty)
    facs: dict[str, tuple[PolicyFactory, int]] = {
        name: ((lambda e, k, _n=name: countdown_policy(_n, e, k)),
               random_repeats if name in STOCHASTIC_POLICIES else 1) for name in policies}
    facs.update({name: (f, 1) for name, f in (extra or {}).items()})
    starts = _contact_starts(env, pool, lim)
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in facs}
    for si, (_i, snap, cid, _st) in enumerate(starts):
        for name, (fac, reps) in facs.items():
            for rep in range(reps):
                r = contact_rollout(env, snap, fac(env, rep), cid, lim)
                if r is not None:
                    runs[name].append({**r, "start": si, "rep": rep})
    hit = list((pool.get("stats") or {}).get("hit_seeds") or [])
    seeds = [int(hit[i]) if len(hit) == len(pool["snaps"]) else None for i, *_ in starts]
    return {"limit": lim, "starts": [st for _i, _s, _c, st in starts], "pool_index": [i for i, *_ in starts],
            "seeds": seeds, "runs": runs}


def summarize_contact(starts: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any]], theta: float
                      ) -> dict[str, Any]:
    """One policy on one stage / band: win rate and headroom, the S37 split, the S35 causes, the S35 tactics, the
    S35 x S37 cause cross table of the failures, the win rate per start stratum and the starts it ever won."""
    rs = [r for r in runs if r is not None]
    n = len(rs)
    won = sum(int(r["won"]) for r in rs)
    win = _rate(won, n)
    fails = [r for r in rs if not r["won"]]
    cross: Counter[str] = Counter(f"{r['cause']}|{r['split']['cause']}" for r in fails)
    strata: dict[str, dict[str, dict[str, Any]]] = {}
    for key in CONTACT_STRATA:
        cell: dict[str, list[int]] = {}
        for r in rs:
            v = contact_stratum(starts[r["start"]], key)
            c = cell.setdefault(v, [0, 0])
            c[0] += 1
            c[1] += int(r["won"])
        strata[key] = {v: {"runs": c[0], "won": c[1], "win_rate": _rate(c[1], c[0]),
                           "starts": sum(1 for s in starts if contact_stratum(s, key) == v)}
                       for v, c in sorted(cell.items())}
    won_starts = sorted({int(r["start"]) for r in rs if r["won"]})
    reps = Counter(int(r["start"]) for r in rs)
    return {"runs": n, "won": won, "win_rate": win, "theta": theta, "h": headroom(win, theta), "fails": len(fails),
            "won_starts": won_starts, "starts_won": len(won_starts),
            "expected_start_wins": None if not reps else round(
                sum(sum(int(r["won"]) for r in rs if r["start"] == s) / k for s, k in reps.items()), 3),
            "split": summarize_split(rs), "s35": summarize_failures(rs),
            "tactics": summarize_tactics([r["tactics"] for r in rs]),
            "cross": dict(sorted(cross.items())), "strata": strata,
            "fail_turns_left_mean": _mean([starts[r["start"]]["turns_left"] for r in fails]),
            "fail_horizon_cut_rate": _frac([r["horizon_cut"] for r in fails]),
            "fail_first_adjacent_none_rate": _frac([r["first_adjacent_turn"] is None for r in fails]),
            "outcome": outcome_table(rs)}


def _contact_unit(pool: Mapping[str, Any], label: str, difficulty: str, policy: str, random_repeats: int
                  ) -> dict[str, Any]:
    out = contact_stage_runs(pool, label, difficulty=difficulty, policies=(policy,), random_repeats=random_repeats)
    out["runs"] = {k: [_slim(r) for r in v] for k, v in out["runs"].items()}
    return out


def min_condition(theta: float, n_starts: int, teacher_won: Sequence[int], union_won: Sequence[int]
                  ) -> dict[str, Any]:
    """The smallest number of starts a deterministic policy must take to reach ``theta`` on ``n_starts`` starts
    (``ceil(theta n)``), against the starts the teacher won and the starts any baseline repeat won."""
    from math import ceil

    need = ceil(round(theta * n_starts, 9))
    return {"starts": n_starts, "theta": theta, "need_wins": need, "teacher_won": len(teacher_won),
            "union_won": len(union_won), "teacher_margin": len(teacher_won) - need,
            "need_share_of_teacher": _rate(need, len(teacher_won))}


def run_contact_anatomy(*, stages: Sequence[str] = CONTACT_STAGES, n_tr: int = 128, n_va: int = 32,
                        difficulty: str = "prince", policies: Sequence[str] = TACTICS_POLICIES,
                        random_repeats: int = 4, max_seeds: int | None = None, jobs: int = 1,
                        keep_runs: bool = False, max_turn: int = 79, with_yield: bool = False,
                        pool_cache: str | PoolCache | None = None) -> dict[str, Any]:
    """S39: ``stages`` of the ``difficulty`` Gate ladder (default prince ``k8`` / ``assembly`` / ``contact``; tr
    ``n_tr`` = the ``g20_s128_v32`` training pool, va ``n_va`` = the 32 evaluation starts) for both seed bands and
    pooled (``"all"``): ``{"schema", "difficulty", "stages", "sizes", "bands": {band: {stage: {"limit", "theta",
    "spec", "physics", "policies": {name: summarize_contact}}}}, "compare", "min_condition"}``. Collection and play
    run in a process pool when ``jobs > 1``; every unit is deterministic, so the result does not depend on
    ``jobs``.

    S40 (opt-in, defaults give the S39 result unchanged): ``max_turn`` is the pool search cap of
    :func:`collect_gate_pool` (the ``horizon`` what-if pools), ``with_yield`` adds ``"yield"`` (:func:`pool_yield`)
    to every tr / va stage entry. S41: ``pool_cache`` (a path or :class:`PoolCache`) stores / reuses the collected
    pools; the result is the same."""
    lad = GATE_LADDERS[difficulty]
    th = gate_thresholds(difficulty)
    for lab in stages:
        if lab not in th:
            raise ValueError(f"unknown {difficulty} stage {lab!r} (expected one of {tuple(th)})")
    sizes = {"tr": int(n_tr), "va": int(n_va)}
    pools = sorted({stage_pool(lab) for lab in stages}, key=lad["pools"].index)
    cunits = [(band, pool, n) for band, n in sizes.items() if n > 0 for pool in pools]
    ex = None
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        ex = ProcessPoolExecutor(max_workers=jobs)
    try:
        cargs = [(difficulty, band, pool, n, max_seeds, max_turn) for band, pool, n in cunits]
        collected = collect_gate_pools(cargs, ex, pool_cache)
        data = {(band, lab): part[lab] for (band, _p, _n), part in zip(cunits, collected) for lab in part
                if lab in stages}
        keys = [(band, lab) for band, n in sizes.items() if n > 0 for lab in stages]
        pkeys = [(k, pol) for k in keys for pol in policies]
        pargs = [(data[k], k[1], difficulty, pol, random_repeats) for k, pol in pkeys]
        played = list(ex.map(_contact_unit, *zip(*pargs)) if ex else (_contact_unit(*a) for a in pargs))
    finally:
        if ex is not None:
            ex.shutdown()
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for ((band, lab), pol), part in zip(pkeys, played):
        m = merged.setdefault((band, lab), {"limit": part["limit"], "starts": part["starts"], "seeds": part["seeds"],
                                             "runs": {}})
        m["runs"][pol] = part["runs"][pol]
    bands: dict[str, dict[str, Any]] = {}
    for (band, lab), m in merged.items():
        bands.setdefault(band, {})[lab] = m
    if len(bands) > 1:  # pooled tr + va: start indices offset by the earlier bands' start counts
        for lab in stages:
            starts: list[dict[str, Any]] = []
            seeds: list[int | None] = []
            runs: dict[str, list[dict[str, Any]]] = {}
            for band in [b for b in ("tr", "va") if b in bands]:
                m = bands[band][lab]
                off = len(starts)
                starts += m["starts"]
                seeds += m["seeds"]
                for pol, rs in m["runs"].items():
                    runs.setdefault(pol, []).extend({**r, "start": r["start"] + off} for r in rs)
            bands.setdefault("all", {})[lab] = {"limit": bands["tr" if "tr" in bands else "va"][lab]["limit"],
                                                "starts": starts, "seeds": seeds, "runs": runs}
    out: dict[str, Any] = {"schema": CONTACT_SCHEMA, "split_schema": SPLIT_SCHEMA, "difficulty": difficulty,
                           "gate": lad["gate"], "stages": list(stages), "sizes": sizes,
                           "policies": list(policies), "random_repeats": random_repeats, "bands": {}}
    for band, per in bands.items():
        ob = out["bands"][band] = {}
        for lab in stages:
            m = per[lab]
            ob[lab] = {"limit": m["limit"], "theta": th[lab], "physics": contact_physics(m["starts"]),
                       "spec": None if band == "all" else data[(band, lab)]["spec"],
                       "policies": {pol: summarize_contact(m["starts"], rs, th[lab]) for pol, rs in m["runs"].items()},
                       "start_table": start_table(m["starts"], m["runs"], m["seeds"])}
            if with_yield and band != "all":
                ob[lab]["yield"] = pool_yield(data[(band, lab)])
            if keep_runs:
                ob[lab]["starts"] = m["starts"]
                ob[lab]["runs"] = m["runs"]
    out["compare"] = contact_compare(out)
    out["min_condition"] = {band: {lab: min_condition(
        th[lab], out["bands"][band][lab]["physics"]["starts"],
        out["bands"][band][lab]["policies"].get("conquest", {}).get("won_starts", []),
        sorted({s for p in out["bands"][band][lab]["policies"].values() for s in p["won_starts"]}))
        for lab in stages} for band in out["bands"]}
    return out


def contact_compare(res: Mapping[str, Any]) -> dict[str, Any]:
    """Stage-to-stage drop per band and policy: win rate, headroom and the Fisher $p$ of each stage against the
    previous one (``k8 -> assembly -> contact``), plus the physics deltas of the same pair."""
    out: dict[str, Any] = {}
    stages = list(res["stages"])
    for band, per in res["bands"].items():
        ob = out[band] = {}
        for a, b in pairwise(stages):
            pa, pb = per[a], per[b]
            row: dict[str, Any] = {"policies": {}}
            for pol in pb["policies"]:
                if pol not in pa["policies"]:
                    continue
                x, y = pa["policies"][pol], pb["policies"][pol]
                row["policies"][pol] = {
                    "win": [x["win_rate"], y["win_rate"]], "h": [x["h"], y["h"]],
                    "delta": None if x["win_rate"] is None or y["win_rate"] is None
                    else round(y["win_rate"] - x["win_rate"], 4),
                    "fisher_p": None if not x["runs"] or not y["runs"]
                    else float(f"{fisher_exact_two_sided(y['won'], y['runs'], x['won'], x['runs']):.3g}")}
            row["physics"] = {k: [pa["physics"][k], pb["physics"][k]] for k in (
                "walls_standing_rate", "full_hp_rate", "breach_r3_rate", "ram_owned_rate", "bombard_r3_rate",
                "melee_r3_mean", "melee_r2_mean", "ranged_r3_mean", "melee_dist_min_mean", "melee_dist_mean_mean",
                "ai_r3_mean", "force_ratio_r3_mean", "turns_left_mean", "horizon_short_rate")}
            ob[f"{a}->{b}"] = row
    return out


def format_contact_tables(res: Mapping[str, Any]) -> str:
    """Markdown: start physics per stage / band, baselines (win, $h$, S37 split, S35 causes, tactics), win rate by
    stratum for the last stage and the minimum condition."""
    bands = list(res["bands"])
    stages = list(res["stages"])
    lines = [("| 단계·대역 | 시작 | 성벽 없음/고대/중세 | 성벽 서 있음 | 만피 | 공성추 보유·3칸 | 공성탑 3칸 | 투석기 3칸 | "
              "근접 3칸 / 2칸 / 전체 | 원거리 3칸 / 전체 | 근접 최소·평균 거리 | AI 수비 2칸 / 3칸 | 3칸 병력비 | "
              "근접 < 수비 | 시작 턴 · 남은 턴 | 지평 부족 |"),
             "|---|---:|---|---:|---:|---|---:|---:|---|---|---|---|---:|---:|---|---:|"]
    for lab in stages:
        for band in bands:
            p = res["bands"][band][lab]["physics"]
            wc = p["wall_class"]
            lines.append(
                f"| {lab} {band} | {p['starts']} | {_pct(wc['none'])} / {_pct(wc['ancient'])} / {_pct(wc['medieval'])} | "
                f"{_pct(p['walls_standing_rate'])} | {_pct(p['full_hp_rate'])} | {_pct(p['ram_owned_rate'])} · "
                f"{_pct(p['ram_r3_rate'])} | {_pct(p['tower_r3_rate'])} | {_pct(p['bombard_r3_rate'])} | "
                f"{_num(p['melee_r3_mean'])} / {_num(p['melee_r2_mean'])} / {_num(p['melee_total_mean'])} | "
                f"{_num(p['ranged_r3_mean'])} / {_num(p['ranged_total_mean'])} | "
                f"{_num(p['melee_dist_min_mean'])} · {_num(p['melee_dist_mean_mean'])} | "
                f"{_num(p['ai_r2_mean'])} / {_num(p['ai_r3_mean'])} | {_num(p['force_ratio_r3_mean'])} | "
                f"{_pct(p['melee_lt_ai_rate'])} | {_num(p['start_turn_mean'])} · {_num(p['turns_left_mean'])} | "
                f"{_pct(p['horizon_short_rate'])} |")
    lines += ["", "| 단계·대역·정책 | 정복률 | $h_s$ | S37 `1`/`2`/`12`/`3`/`0` | ①계 · ②계 | S35 " +
              " / ".join(f"`{k.split('_')[0]}`" for k in FAIL_CAUSES) + " | 80턴 지평 | MOVE_AWAY | 4..8 이동 중 C | "
              "pingpong | 원거리 ATK |",
              "|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|"]
    for lab in stages:
        for band in bands:
            for pol, s in res["bands"][band][lab]["policies"].items():
                sp, s35, tc = s["split"], s["s35"], s["tactics"]
                lines.append(
                    f"| {lab} {band} {pol} | {_pct(s['win_rate'])} ({s['won']}/{s['runs']}) | {_num(s['h'])} | "
                    + " / ".join(str(sp["causes"][k]) for k in ("1_vanguard_burnt", "2_followup_stall", "12_both",
                                                                "3_contact_no_capture", "0_no_melee"))
                    + f" | {_pct(sp['flags']['vanguard_burn'])} · {_pct(sp['flags']['followup_fail'])} | "
                    + " / ".join(str(s35["causes"][k]) for k in FAIL_CAUSES)
                    + f" | {_pct(s35['horizon_share_of_fails'])} | {_pct(tc['melee_adj']['MOVE_AWAY'])} | "
                    f"{_pct(tc['march_by_dist']['4..8']['closer_of_moves'])} | {_pct(tc['pingpong_rate'])} | "
                    f"{_pct(tc['ranged_atk_rate'])} |")
    last = stages[-1]
    lines += ["", f"| `{last}` 층 (대역·정책) | " + " | ".join(CONTACT_STRATA) + " |",
              "|---|" + "---|" * len(CONTACT_STRATA)]
    for band in bands:
        for pol, s in res["bands"][band][last]["policies"].items():
            cells = []
            for key in CONTACT_STRATA:
                cells.append("; ".join(f"{v} {_pct(c['win_rate'])} ({c['won']}/{c['runs']})"
                                       for v, c in s["strata"][key].items()))
            lines.append(f"| {band} {pol} | " + " | ".join(cells) + " |")
    lines += ["", f"| `{last}` 결과 구간 (대역·정책) | " + " | ".join(OUTCOME_BINS) + " |",
              "|---|" + "---|" * len(OUTCOME_BINS)]
    for band in bands:
        for pol, s in res["bands"][band][last]["policies"].items():
            lines.append(f"| {band} {pol} | " + " | ".join(
                "; ".join(f"{v} {_pct(c['win_rate'])} ({c['won']}/{c['runs']})" for v, c in s["outcome"][k].items())
                for k in OUTCOME_BINS) + " |")
    pols = list(res["policies"])
    lines += ["", "| 대역·구간 | " + " | ".join(f"{p} 정복률 (Fisher $p$)" for p in pols) + " |",
              "|---|" + "---|" * len(pols)]
    for band, per in res["compare"].items():
        for pair, row in per.items():
            cells = []
            for pol in pols:
                c = row["policies"].get(pol)
                cells.append("—" if c is None else f"{_pct(c['win'][0])} → {_pct(c['win'][1])} ({_num(c['fisher_p'])})")
            lines.append(f"| {band} {pair} | " + " | ".join(cells) + " |")
    if "va" in res["bands"]:
        lines += ["", f"| va `{last}` 시작 | 시드 | 턴 · 남은 턴 | 근접 3칸 / 2칸 · 최소 거리 | 원거리 3칸 | AI 수비 3칸 | "
                  "공성추 3칸 | " + " | ".join(pols) + " |",
                  "|---:|---:|---|---|---:|---:|---:|" + "---:|" * len(pols)]
        for row in res["bands"]["va"][last]["start_table"]:
            lines.append(f"| {row['start']} | {_num(row['seed'])} | {row['turn']} · {row['turns_left']}"
                         f"{' ⏳' if row['horizon_short'] else ''} | {row['melee_r3']} / {row['melee_r2']} · "
                         f"{_num(row['melee_dist_min'])} | {row['ranged_r3']} | {row['ai_r3']} | {row['ram_r3']} | "
                         + " | ".join("{}/{}".format(*row["wins"][p]) if p in row["wins"] else "—" for p in pols)
                         + " |")
    lines += ["", "| 대역·단계 | 시작 | 통과선 | 필요 승리 시작점 | 교사 승리 시작점 | 기준선 합집합 | 교사 여유 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for band, per in res["min_condition"].items():
        for lab, mc in per.items():
            lines.append(f"| {band} {lab} | {mc['starts']} | {mc['theta']} | {mc['need_wins']} | {mc['teacher_won']} | "
                         f"{mc['union_won']} | {mc['teacher_margin']:+d} |")
    return "\n".join(lines) + "\n"


def _contact_main(args: argparse.Namespace) -> int:
    diff = args.difficulty or "prince"
    if diff not in GATE_LADDERS:
        raise SystemExit(f"--contact-anatomy supports {tuple(GATE_LADDERS)}, got {diff!r}")
    stages = [x.strip() for x in args.contact_stages.split(",") if x.strip()]
    known = [lab for lab, _, _ in gate_stages(diff)]
    bad = [x for x in stages if x not in known]
    if bad or not stages:
        raise SystemExit(f"unknown --contact-stages {bad or stages!r} for {diff}; expected some of {known}")
    res = run_contact_anatomy(stages=stages, n_tr=args.gate_n_tr, n_va=args.gate_n_va, difficulty=diff,
                              policies=[x.strip() for x in args.gate_policies.split(",") if x.strip()],
                              random_repeats=args.gate_repeats, max_seeds=args.gate_max_seeds, jobs=args.jobs,
                              keep_runs=args.gate_keep_runs, pool_cache=args.pool_cache)
    sys.stdout.write(format_contact_tables(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


# ============================================================================================ S40
# Read-only Gate-H (king) ``contact`` baseline table next to Gate-G (prince), and the CONTRACT v0.5 ``horizon`` filter
# what-if: keep only the starts with ``turn <= 80 - limit + 1`` (``turns_left >= limit``) in the ``assembly`` /
# ``contact`` pools of both difficulties.
#   (a) re-filter: the Gate pool's starts and baseline runs split into ``full`` (passes the filter) and ``short``;
#   (b) yield: full-horizon hits per seed over the seeds the Gate pool tried, and the seeds a filtered pool of the same
#       size needs (mean and 95 %) against the Gate budget;
#   (c) measured: the filtered pool itself, searched as ``rl.relay`` would with ``max_turn = 80 - limit + 1`` and the
#       Gate budget, under the same baselines.
# The pool search takes each seed's FIRST contact, and the conquest line is deterministic, so the filtered search is
# prefix-consistent: its pool starts with exactly the full-horizon starts of the Gate pool (same seeds, same
# snapshots, same runs), and (a) is the head of (c) (checked per band in ``prefix``). Nothing here changes a pool, a
# rule, ``rl.relay`` or the contract; the pass line in ``recommend`` is a proposal for the H* review. DIAGNOSTIC ONLY,
# as S39 (true wall / city HP, AI units and the player's whole army are read for the developer report only).

HORIZON_SCHEMA = "vic666reg.horizon_whatif/1"
HORIZON_DIFFICULTIES = ("prince", "king")
HORIZON_SUBSETS = ("gate", "full", "short")
# Physics keys of the prince -> king comparison (contact_physics; wall classes are added separately).
DIFF_PHYSICS_KEYS = ("walls_standing_rate", "wall_hp_mean", "full_hp_rate", "ram_owned_rate", "ram_r3_rate",
                     "breach_r3_rate", "tower_r3_rate", "bombard_r3_rate", "melee_r3_mean", "melee_r2_mean",
                     "melee_total_mean", "ranged_r3_mean", "melee_dist_min_mean", "melee_dist_mean_mean",
                     "ai_r3_mean", "force_ratio_r3_mean", "melee_lt_ai_rate", "start_turn_mean", "turns_left_mean",
                     "horizon_short_rate")


def horizon_max_turn(limit: int) -> int:
    """Last start turn that leaves ``turns_left = 80 - t + 1 >= limit``: ``80 - limit + 1``."""
    return EPISODE_TURNS - int(limit) + 1


def pool_yield(pool: Mapping[str, Any]) -> dict[str, Any]:
    """Search yield of one collected pool: seeds tried until ``n`` starts (or the budget), hits, the turn of every hit
    (pool order = seed order) and the last seed that gave a start."""
    st = pool.get("stats") or {}
    spec = pool.get("spec") or {}
    hit = list(st.get("hit_seeds") or [])
    return {"seed_start": spec.get("seed_start"), "budget": spec.get("budget"), "max_turn": spec.get("max_turn", 79),
            "seeds_tried": st.get("seeds_tried"), "hits": len(pool["snaps"]), "yield": st.get("yield"),
            "hit_turns": [int(s["turn"]) for s in pool["snaps"]], "last_seed": hit[-1] if hit else None}


def _subset(starts: Sequence[Mapping[str, Any]], runs: Mapping[str, Sequence[Mapping[str, Any]]],
            keep: Sequence[int]) -> tuple[list[Mapping[str, Any]], dict[str, list[dict[str, Any]]]]:
    """``starts[keep]`` and the runs on them, start indices renumbered to the subset."""
    idx = {int(old): new for new, old in enumerate(keep)}
    return ([starts[i] for i in keep],
            {pol: [{**r, "start": idx[int(r["start"])]} for r in rs if int(r["start"]) in idx]
             for pol, rs in runs.items()})


def horizon_split(starts: Sequence[Mapping[str, Any]], runs: Mapping[str, Sequence[Mapping[str, Any]]],
                  theta: float, limit: int) -> dict[str, Any]:
    """One Gate stage / band split by the horizon filter: ``"gate"`` (every start), ``"full"`` (``turns_left >=
    limit``, kept by the filter) and ``"short"`` (dropped), each with its start physics and
    :func:`summarize_contact` per policy."""
    keep = {"gate": list(range(len(starts))),
            "full": [i for i, s in enumerate(starts) if int(s["turns_left"]) >= int(limit)],
            "short": [i for i, s in enumerate(starts) if int(s["turns_left"]) < int(limit)]}
    out: dict[str, Any] = {}
    for name in HORIZON_SUBSETS:
        ss, rr = _subset(starts, runs, keep[name])
        out[name] = {"starts": len(ss), "start_index": keep[name], "physics": contact_physics(ss) if ss else None,
                     "policies": {pol: summarize_contact(ss, rs, theta) for pol, rs in rr.items()}}
    return out


def horizon_yield(y: Mapping[str, Any], limit: int, n: int) -> dict[str, Any]:
    """Yield of the horizon filter on the seeds a Gate pool tried (:func:`pool_yield`): full-horizon hits per seed,
    the seeds a filtered pool of ``n`` starts needs (mean ``ceil(n / yield)`` and the 95 % :func:`seeds_needed`) and
    whether that fits the Gate budget."""
    from math import ceil

    cap = horizon_max_turn(limit)
    tried = y["seeds_tried"]
    full = sum(1 for t in y["hit_turns"] if t <= cap)
    rate = _rate(full, tried)
    mean_need = None if not full else ceil(round(n * tried / full, 9))
    need95 = seeds_needed(None if not tried else full / tried, n)
    return {"limit": int(limit), "max_turn": cap, "n": int(n), "seeds_tried": tried, "hits": y["hits"],
            "yield_gate": _rate(y["hits"], tried), "full_hits": full, "pass_rate": _rate(full, y["hits"]),
            "yield_full": rate, "seeds_mean": mean_need, "seeds_95": need95, "budget": y["budget"],
            "fits_budget": None if need95 is None else bool(need95 <= int(y["budget"]))}


def horizon_recommend(theta: float, teacher_gate: float | None, teacher_full: float | None) -> dict[str, Any]:
    """Pass line that keeps the teacher's Gate headroom on the filtered pool: ``theta * full / gate`` floored to
    0.01 (either direction; S37 :func:`recommend_threshold` only lowers), with the va 32 wins each line asks for."""
    from math import ceil, floor

    keep = float(theta) if not teacher_gate or teacher_full is None else \
        floor(round(theta * teacher_full / teacher_gate * 100, 6)) / 100
    return {"theta": float(theta), "teacher_gate": teacher_gate, "teacher_full": teacher_full,
            "h_gate": headroom(teacher_gate, theta), "h_full": headroom(teacher_full, theta),
            "theta_keep_h": keep, "h_full_keep": headroom(teacher_full, keep) if keep else None,
            "need_va32": ceil(round(theta * 32, 9)), "need_va32_keep_h": ceil(round(keep * 32, 9))}


def _strip_runs(res: Mapping[str, Any]) -> dict[str, Any]:
    """A :func:`run_contact_anatomy` result without the per-run records (``starts`` / ``runs``)."""
    out = dict(res)
    out["bands"] = {b: {lab: {k: v for k, v in e.items() if k not in ("starts", "runs")} for lab, e in per.items()}
                    for b, per in res["bands"].items()}
    return out


def _seeds_of(entry: Mapping[str, Any]) -> list[int | None]:
    return [row["seed"] for row in entry["start_table"]]


def horizon_prefix(base: Mapping[str, Any], meas: Mapping[str, Any], full: Sequence[int]) -> dict[str, Any]:
    """Prefix consistency of one tr / va band: the filtered pool's first starts are the Gate pool's full-horizon
    starts (same seeds) and every policy's runs on them are the same (won, turns played, decisions)."""
    bseeds = [_seeds_of(base)[i] for i in full]
    mseeds = _seeds_of(meas)
    seeds_ok = mseeds[:len(bseeds)] == bseeds
    runs_ok = True
    for pol, rs in base["runs"].items():
        mine = {(int(r["start"]), int(r["rep"])): (bool(r["won"]), r["turns_played"], r["decisions"]) for r in rs
                if int(r["start"]) in full}
        pos = {i: k for k, i in enumerate(full)}
        theirs = {(int(r["start"]), int(r["rep"])): (bool(r["won"]), r["turns_played"], r["decisions"])
                  for r in meas["runs"].get(pol, []) if int(r["start"]) < len(full)}
        runs_ok &= {(pos[s], rep): v for (s, rep), v in mine.items()} == theirs
    return {"shared": len(bseeds), "measured": len(mseeds), "seeds_match": bool(seeds_ok),
            "runs_match": bool(runs_ok)}


def contact_difficulty_compare(base: Mapping[str, Any], cand: Mapping[str, Any]) -> dict[str, Any]:
    """Two :func:`run_contact_anatomy` results (e.g. prince Gate-G vs king Gate-H) stage by stage and band by band:
    wall classes and :data:`DIFF_PHYSICS_KEYS` as ``[base, cand]``, and every shared policy's win rate / headroom
    with the two-sided Fisher $p$ (``base`` vs ``cand``)."""
    out: dict[str, Any] = {}
    for band, per in cand["bands"].items():
        if band not in base["bands"]:
            continue
        ob = out[band] = {}
        for lab, pc in per.items():
            pb = base["bands"][band].get(lab)
            if pb is None:
                continue
            phys = {f"wall_{c}": [pb["physics"]["wall_class"][c], pc["physics"]["wall_class"][c]]
                    for c in WALL_CLASSES}
            phys.update({k: [pb["physics"][k], pc["physics"][k]] for k in DIFF_PHYSICS_KEYS})
            pols = {}
            for pol, y in pc["policies"].items():
                x = pb["policies"].get(pol)
                if x is None:
                    continue
                pols[pol] = {"win": [x["win_rate"], y["win_rate"]], "h": [x["h"], y["h"]],
                             "fisher_p": None if not x["runs"] or not y["runs"] else float(
                                 f"{fisher_exact_two_sided(x['won'], x['runs'], y['won'], y['runs']):.3g}")}
            ob[lab] = {"limit": [pb["limit"], pc["limit"]], "theta": [pb["theta"], pc["theta"]],
                       "physics": phys, "policies": pols}
    return out


def run_horizon_whatif(*, difficulties: Sequence[str] = HORIZON_DIFFICULTIES, stages: Sequence[str] = CONTACT_STAGES,
                       n_tr: int = 128, n_va: int = 32, policies: Sequence[str] = TACTICS_POLICIES,
                       random_repeats: int = 4, max_seeds: int | None = None, jobs: int = 1, measure: bool = True,
                       keep_runs: bool = False, pool_cache: str | PoolCache | None = None) -> dict[str, Any]:
    """S40: for every difficulty, the S39 :func:`run_contact_anatomy` table of ``stages`` (``"base"``, the Gate pools;
    king = the Gate-H ``contact`` baseline table) and, for its non-countdown stages, the ``horizon`` what-if
    (``"whatif"``: per band the ``gate`` / ``full`` / ``short`` split, the yield and, with ``measure``, the filtered
    pool's own table and the prefix check) plus ``"recommend"`` (pooled tr + va teacher) and the first difficulty vs
    each other one (``"compare"``). ``"filtered"`` holds the filtered pools' :func:`run_contact_anatomy` tables.
    Deterministic for any ``jobs``; read only. S41: ``pool_cache`` stores / reuses every pool (same result)."""
    for d in difficulties:
        if d not in GATE_LADDERS:
            raise ValueError(f"unknown difficulty {d!r} (expected some of {tuple(GATE_LADDERS)})")
    cache = open_pool_cache(pool_cache)
    sizes = {"tr": int(n_tr), "va": int(n_va)}
    wstages = [lab for lab in stages if stage_pool(lab) != "cd"]
    kw: dict[str, Any] = {"n_tr": n_tr, "n_va": n_va, "policies": policies, "random_repeats": random_repeats,
                          "max_seeds": max_seeds, "jobs": jobs, "keep_runs": True, "with_yield": True,
                          "pool_cache": cache}
    out: dict[str, Any] = {"schema": HORIZON_SCHEMA, "contact_schema": CONTACT_SCHEMA,
                           "difficulties": list(difficulties), "stages": list(stages), "whatif_stages": wstages,
                           "sizes": sizes, "policies": list(policies), "random_repeats": random_repeats,
                           "measure": bool(measure), "base": {}, "filtered": {}, "whatif": {}, "recommend": {}}
    for d in difficulties:
        base = run_contact_anatomy(stages=stages, difficulty=d, **kw)
        th = gate_thresholds(d)
        wd: dict[str, Any] = out["whatif"].setdefault(d, {})
        for lab in wstages:
            limit = gate_stage_limit(d, lab)
            cap = horizon_max_turn(limit)
            meas = None
            if measure:
                meas = run_contact_anatomy(stages=(lab,), difficulty=d, max_turn=cap, **kw)
                out["filtered"].setdefault(d, {})[lab] = meas if keep_runs else _strip_runs(meas)
            rows: dict[str, Any] = {}
            for band, per in base["bands"].items():
                e = per[lab]
                row: dict[str, Any] = {"limit": limit, "max_turn": cap, "theta": th[lab],
                                       "split": horizon_split(e["starts"], e["runs"], th[lab], limit)}
                if band != "all":
                    row["yield"] = horizon_yield(e["yield"], limit, sizes[band])
                if meas is not None:
                    me = meas["bands"][band][lab]
                    row["measured"] = {"starts": me["physics"]["starts"], "physics": me["physics"],
                                       "policies": me["policies"], "yield": me.get("yield"),
                                       "short_starts": sum(1 for s in me["starts"] if int(s["turns_left"]) < limit)}
                    if band != "all":
                        row["prefix"] = horizon_prefix(e, me, row["split"]["full"]["start_index"])
                rows[band] = row
            wd[lab] = rows
            al = rows.get("all") or rows[next(iter(rows))]
            t_gate = al["split"]["gate"]["policies"].get("conquest", {}).get("win_rate")
            t_full = (al["measured"] if meas is not None else al["split"]["full"])["policies"].get(
                "conquest", {}).get("win_rate")
            out["recommend"].setdefault(d, {})[lab] = {
                **horizon_recommend(th[lab], t_gate, t_full),
                "teacher_full_subset": al["split"]["full"]["policies"].get("conquest", {}).get("win_rate"),
                "source": "measured" if meas is not None else "full_subset"}
        out["base"][d] = base if keep_runs else _strip_runs(base)
    first = difficulties[0] if difficulties else None
    out["compare"] = {f"{first}->{d}": contact_difficulty_compare(out["base"][first], out["base"][d])
                      for d in difficulties[1:]}
    return out


def format_horizon_tables(res: Mapping[str, Any]) -> str:
    """Markdown: per difficulty the S39 contact tables (``base``), the prince -> king comparison, the horizon
    what-if yield / rate tables and the pass-line proposal."""
    lines: list[str] = []
    for d in res["difficulties"]:
        lines += [f"### {d} (Gate {GATE_LADDERS[d]['gate']})", "", format_contact_tables(res["base"][d])]
    pols = list(res["policies"])
    for pair, per in res["compare"].items():
        lines += [f"### {pair}", "",
                  "| 단계·대역 | 성벽 없음/고대/중세 (후) | 성벽 서 있음 | 성벽 HP | 만피 | 공성추 보유·3칸 | 근접 3칸 / 2칸 | "
                  "AI 수비 3칸 | 3칸 병력비 | 근접 < 수비 | 지평 부족 | " + " | ".join(pols) + " |",
                  "|---|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(pols)]
        for band, stages in per.items():
            for lab, row in stages.items():
                p = row["physics"]

                def two(k: str, fmt: Callable[[Any], str] = _pct, _p: Mapping[str, Any] = p) -> str:
                    return f"{fmt(_p[k][0])} → {fmt(_p[k][1])}"

                walls = " / ".join(f"{_pct(p[f'wall_{c}'][1])}" for c in WALL_CLASSES)
                cells = []
                for pol in pols:
                    c = row["policies"].get(pol)
                    cells.append("—" if c is None else
                                 f"{_pct(c['win'][0])} → {_pct(c['win'][1])} ({_num(c['fisher_p'])})")
                lines.append(f"| {lab} {band} | {walls} | {two('walls_standing_rate')} | "
                             f"{two('wall_hp_mean', _num)} | {two('full_hp_rate')} | {two('ram_owned_rate')} · "
                             f"{_pct(p['ram_r3_rate'][1])} | {two('melee_r3_mean', _num)} / "
                             f"{_num(p['melee_r2_mean'][1])} | {two('ai_r3_mean', _num)} | "
                             f"{two('force_ratio_r3_mean', _num)} | {two('melee_lt_ai_rate')} | "
                             f"{two('horizon_short_rate')} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["### horizon what-if (수율)", "",
              ("| 난이도·단계·대역 | 마감 · max_turn | 시도 시드 | 시작 gate → full (통과율) | 수율 gate / full | "
               "n 확보 시드 평균 / 95% | 예산 | 예산 안 | 실측 필터 풀 시작 (시도 시드) | 접두 일치 |"),
              "|---|---|---:|---|---|---|---:|---|---|---|"]
    for d, per in res["whatif"].items():
        for lab, rows in per.items():
            for band, row in rows.items():
                if "yield" not in row:
                    continue
                y = row["yield"]
                m = row.get("measured")
                pre = row.get("prefix")
                lines.append(
                    f"| {d} {lab} {band} | {row['limit']} · {row['max_turn']} | {y['seeds_tried']} | "
                    f"{y['hits']} → {y['full_hits']} ({_pct(y['pass_rate'])}) | {_pct(y['yield_gate'])} / "
                    f"{_pct(y['yield_full'])} | {_num(y['seeds_mean'])} / {_num(y['seeds_95'])} | {y['budget']} | "
                    f"{'✅' if y['fits_budget'] else '❌'} | "
                    + ("—" if m is None else f"{m['starts']} ({_num((m['yield'] or {}).get('seeds_tried'))})")
                    + " | " + ("—" if pre is None else
                               f"{pre['shared']} 시드 {'✅' if pre['seeds_match'] and pre['runs_match'] else '❌'}")
                    + " |")
    lines += ["", "### horizon what-if (정복률 · $h_s$: gate / full 부분 / short 부분 / 실측 필터 풀)", "",
              "| 난이도·단계·대역 | 시작 gate / full / short / 실측 | " + " | ".join(pols) + " |",
              "|---|---|" + "---|" * len(pols)]
    for d, per in res["whatif"].items():
        for lab, rows in per.items():
            for band, row in rows.items():
                sp, m = row["split"], row.get("measured")
                cells = []
                for pol in pols:
                    parts = []
                    for s in [sp[k]["policies"].get(pol) for k in HORIZON_SUBSETS] + [
                            None if m is None else m["policies"].get(pol)]:
                        parts.append("—" if s is None else f"{_pct(s['win_rate'])} ({_num(s['h'])})")
                    cells.append(" / ".join(parts))
                lines.append(f"| {d} {lab} {band} | {sp['gate']['starts']} / {sp['full']['starts']} / "
                             f"{sp['short']['starts']} / {'—' if m is None else m['starts']} | "
                             + " | ".join(cells) + " |")
    lines += ["", "### 통과선 (교사 tr+va 기준)", "",
              ("| 난이도·단계 | θ | 교사 gate · full 부분 · 필터 풀 | $h$ gate → 필터 | θ ($h$ 유지) | "
               "va 32 필요 승리 θ / θ′ |"), "|---|---:|---|---|---:|---|"]
    for d, per in res["recommend"].items():
        for lab, r in per.items():
            lines.append(f"| {d} {lab} | {r['theta']} | {_pct(r['teacher_gate'])} · {_pct(r['teacher_full_subset'])} · "
                         f"{_pct(r['teacher_full'])} | {_num(r['h_gate'])} → {_num(r['h_full'])} | "
                         f"{r['theta_keep_h']} | {r['need_va32']} / {r['need_va32_keep_h']} |")
    return "\n".join(lines) + "\n"


def _horizon_main(args: argparse.Namespace) -> int:
    diffs = [x.strip().lower() for x in args.horizon_difficulties.split(",") if x.strip()]
    bad = [d for d in diffs if d not in GATE_LADDERS]
    if bad or not diffs:
        raise SystemExit(f"--horizon-whatif supports {tuple(GATE_LADDERS)}, got {bad or diffs!r}")
    stages = [x.strip() for x in args.contact_stages.split(",") if x.strip()]
    for d in diffs:
        known = [lab for lab, _, _ in gate_stages(d)]
        miss = [x for x in stages if x not in known]
        if miss or not stages:
            raise SystemExit(f"unknown --contact-stages {miss or stages!r} for {d}; expected some of {known}")
    res = run_horizon_whatif(difficulties=diffs, stages=stages, n_tr=args.gate_n_tr, n_va=args.gate_n_va,
                             policies=[x.strip() for x in args.gate_policies.split(",") if x.strip()],
                             random_repeats=args.gate_repeats, max_seeds=args.gate_max_seeds, jobs=args.jobs,
                             measure=not args.horizon_no_measure, keep_runs=args.gate_keep_runs,
                             pool_cache=args.pool_cache)
    sys.stdout.write(format_horizon_tables(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


# ============================================================================================ S41
# (P2) ``--pool-cache``: the Gate start pools are deterministic functions of (difficulty, band, pool, n, budget,
#      max_turn) and the simulator code, so the collected ``{label: {"snaps", "cids", "stats", "spec"}}`` parts can be
#      stored once and reused when only the tables change. The cache never changes a result: the reports are byte
#      for byte the same without a cache, while it is written and when it is reused
#      (tests/sim/test_s41_pool_cache_and_v05_horizon.py). It is keyed by the simulator code (CRLF-normalised hash of
#      the rule / world / env sources and data tables) and the snapshot / contract versions; a file written by other
#      code is ignored and rewritten.
# (P0) ``run_v05_horizon_table``: CONTRACT v0.5 rule bundle (R16 + R18, ``l2_v05_bundle``) x the ``horizon`` pool
#      filter (``max_turn = 80 - limit + 1``) on Gate-H (king) ``assembly`` / ``contact``: the four cells
#      gate/none (= v0.4), gate/v0.5, horizon/none, horizon/v0.5 per policy and band, with h = win / theta, the S35
#      ``2b`` / ``1b`` causes, the share of wall-less starts whose failure ends behind newly built walls and the
#      pass-line recommendation. READ ONLY, like S37 / S40.

POOL_CACHE_SCHEMA = "vic666reg.gate_pool_cache/1"
# The files a pool depends on (the conquest line, the game, the tables). This module is left out on purpose so that
# editing a report keeps the cache; after changing a collector here (collect_*_snapshots / collect_gate_pool), delete
# the cache file.
POOL_CACHE_SOURCES = ("sim/env.py", "sim/world.py", "sim/rules.py", "sim/mapgen.py", "sim/hexgrid.py",
                      "sim/snapshot_pool.py", "sim/replay_inspector.py", "sim/random_agent.py",
                      "bridge/classic_policy.py")
V05_HORIZON_SCHEMA = "vic666reg.v05_horizon_table/1"
V05_HORIZON_FILTERS = ("gate", "horizon")  # gate = the v0.4 Gate pools (max_turn 79); horizon = 80 - limit + 1
V05_HORIZON_STAGES = ("assembly", "contact")
V05_HORIZON_POLICIES = ("conquest", "eps25", "eps50")
V05_HORIZON_CAUSES = ("2b_ram_never_adjacent", "1b_breach_insufficient")


def _lf_sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def pool_cache_code_digest() -> str:
    """CRLF-safe digest of the code and tables a Gate pool depends on (:data:`POOL_CACHE_SOURCES` + ``data/*.json``)
    and the snapshot / contract versions: a cache file is reused only under the same digest."""
    from pathlib import Path

    from sim import env as _env

    root = Path(__file__).resolve().parents[1]
    files = [root / f for f in POOL_CACHE_SOURCES] + sorted((root / "data").glob("*.json"))
    parts = {str(f.relative_to(root)).replace("\\", "/"): _lf_sha256(f.read_bytes()) for f in files if f.exists()}
    parts["snapshot_version"] = str(getattr(_env, "_SNAPSHOT_VERSION", ""))
    parts["contract_version"] = str(getattr(_env, "CONTRACT_VERSION", ""))
    return _lf_sha256(json.dumps(sorted(parts.items())).encode())[:24]


def pool_cache_key(difficulty: str, band: str, pool: str, n: int, max_seeds: int | None = None,
                   max_turn: int = 79) -> str:
    """The cache key of one :func:`collect_gate_pool` call: everything that decides its starts (the first seed and
    the budget are resolved, so a default and an explicit equal budget share one entry)."""
    seed = gate_pool_seed(difficulty, band, pool, n)
    budget = max_seeds or gate_pool_budget(difficulty, band, pool, n)
    return f"{difficulty}/{band}/{pool}/n={int(n)}/seed={int(seed)}/budget={int(budget)}/max_turn={int(max_turn)}"


class PoolCache:
    """S41: a JSON (``.gz`` suffix: gzip) file of collected Gate pools. :meth:`get` / :meth:`put` by
    :func:`pool_cache_key`; :meth:`save` writes atomically (temp file + rename). Snapshots keep their key order
    (no ``sort_keys``), so a reused snapshot loads into exactly the same state. ``hits`` / ``misses`` count lookups."""

    def __init__(self, path: str | None = None) -> None:
        self.path = None if path is None else str(path)
        self.code = pool_cache_code_digest()
        self.pools: dict[str, Any] = {}
        self.hits = 0
        self.misses = 0
        self.stale = False
        if self.path is not None:
            import os

            if os.path.exists(self.path):
                doc = self._read(self.path)
                if doc.get("schema") == POOL_CACHE_SCHEMA and doc.get("code") == self.code:
                    self.pools = dict(doc.get("pools") or {})
                else:
                    self.stale = True
                    sys.stderr.write(f"[pool-cache] {self.path}: written by other simulator code or schema; "
                                     "ignored and rebuilt\n")

    @staticmethod
    def _read(path: str) -> dict[str, Any]:
        import gzip

        opener: Any = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)

    def get(self, key: str) -> dict[str, Any] | None:
        part = self.pools.get(key)
        if part is None:
            self.misses += 1
        else:
            self.hits += 1
        return part

    def put(self, key: str, part: Mapping[str, Any]) -> None:
        self.pools[key] = part

    def save(self) -> None:
        if self.path is None:
            return
        import gzip
        import os

        doc = {"schema": POOL_CACHE_SCHEMA, "code": self.code, "pools": self.pools}
        tmp = f"{self.path}.tmp{os.getpid()}"
        opener: Any = gzip.open if self.path.endswith(".gz") else open
        with opener(tmp, "wt", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, self.path)


def open_pool_cache(pool_cache: str | PoolCache | None) -> PoolCache | None:
    """``None`` -> no cache; a path -> :class:`PoolCache` on it; a :class:`PoolCache` -> itself."""
    if pool_cache is None or isinstance(pool_cache, PoolCache):
        return pool_cache
    return PoolCache(str(pool_cache))


def collect_gate_pools(cargs: Sequence[Sequence[Any]], ex: Any = None,
                       pool_cache: str | PoolCache | None = None) -> list[dict[str, Any]]:
    """:func:`collect_gate_pool` for each ``(difficulty, band, pool, n, max_seeds[, max_turn])`` of ``cargs``, in a
    process pool ``ex`` when given. With ``pool_cache`` only the pools the cache does not hold are collected (each
    distinct key once); they are then stored and the file saved. Same parts, same order, either way."""
    cargs = [tuple(a) for a in cargs]
    cache = open_pool_cache(pool_cache)
    if cache is None:
        return list(ex.map(_collect_unit, *zip(*cargs)) if ex and cargs else (_collect_unit(*a) for a in cargs))
    keys = [pool_cache_key(*a) for a in cargs]
    found = {k: cache.get(k) for k in dict.fromkeys(keys)}
    todo = [(k, a) for k, a in dict(zip(keys, cargs)).items() if found[k] is None]
    if todo:
        miss = [a for _k, a in todo]
        got = list(ex.map(_collect_unit, *zip(*miss)) if ex else (_collect_unit(*a) for a in miss))
        for (k, _a), part in zip(todo, got):
            cache.put(k, part)
            found[k] = part
        cache.save()
    return [found[k] for k in keys]


def v05_max_turns(stages: Sequence[tuple[str, str]], max_turn: int | str | Mapping[str, int] = 79
                  ) -> dict[tuple[str, str], int]:
    """``{(difficulty, pool): search cap}`` of :func:`run_v05_gate_table`'s pools: an int for every pool,
    ``{pool: turn}`` (others 79) or ``"horizon"`` (:func:`horizon_max_turn` of each non-countdown stage's Gate
    deadline; countdown pools keep 79)."""
    out: dict[tuple[str, str], int] = {}
    for d, lab in stages:
        pool = stage_pool(lab)
        if isinstance(max_turn, str):
            if max_turn != "horizon":
                raise ValueError(f"unknown max_turn {max_turn!r} (an int, {{pool: turn}} or 'horizon')")
            cap = 79 if pool == "cd" else horizon_max_turn(gate_stage_limit(d, lab))
        elif isinstance(max_turn, Mapping):
            cap = int(max_turn.get(pool, 79))
        else:
            cap = int(max_turn)
        if out.get((d, pool), cap) != cap:
            raise ValueError(f"conflicting max_turn for {d}/{pool}")
        out[(d, pool)] = cap
    return out


def parse_max_turn(spec: str) -> int | str | dict[str, int]:
    """CLI ``--v05-max-turn``: ``"79"`` -> 79, ``"horizon"`` -> ``"horizon"``, ``"assembly:59,contact:51"`` ->
    ``{"assembly": 59, "contact": 51}``."""
    spec = str(spec).strip()
    if spec == "horizon":
        return spec
    if ":" not in spec:
        try:
            return int(spec)
        except ValueError:
            raise ValueError(f"expected an int, 'pool:turn,...' or 'horizon', got {spec!r}") from None
    out: dict[str, int] = {}
    for part in spec.split(","):
        if part.strip():
            pool, _, v = part.partition(":")
            try:
                out[pool.strip()] = int(v)
            except ValueError:
                raise ValueError(f"bad 'pool:turn' entry {part!r}") from None
    return out


def _turns_left(r: Mapping[str, Any]) -> int:
    return EPISODE_TURNS - int(r["turn"]) + 1


def summarize_v05_cell(runs: Sequence[Mapping[str, Any] | None], theta: float, limit: int,
                       base: Sequence[Mapping[str, Any] | None] | None = None, *,
                       wall_strata: bool = False) -> dict[str, Any]:
    """One cell (filter x arm x policy x band) of the v0.5 x horizon table: win rate, ``h = win / theta``,
    the S35 causes of the failures (``2b`` / ``1b`` share), start walls (standing share), the wall-less starts
    whose failure ends behind walls the AI built after the start (``new_walls``), the starts with fewer than
    ``limit`` turns before the 80-turn horizon (``short``) and, against ``base`` (the v0.4 Gate cell), the
    difference and two-sided Fisher p (different pools: unpaired). S42 (opt-in): ``wall_strata`` adds
    ``"wall_strata"`` (:func:`wall_strata_cell`); every other key and value is the same as without it."""
    rs = [r for r in runs if r is not None]
    n = len(rs)
    won = sum(1 for r in rs if r["won"])
    fails = [r for r in rs if not r["won"]]
    causes = Counter(r["cause"] for r in fails)
    open_fails = [r for r in fails if int(r["wall_hp"]) <= 0]
    out: dict[str, Any] = {
        "runs": n, "won": won, "win_rate": _rate(won, n), "h": headroom(_rate(won, n), theta),
        "fails": len(fails),
        "causes": {k: int(causes.get(k, 0)) for k in FAIL_CAUSES},
        **{f"share_{k.split('_')[0]}": _rate(causes.get(k, 0), len(fails)) for k in V05_HORIZON_CAUSES},
        "walls_standing_start": _rate(sum(1 for r in rs if int(r["wall_hp"]) > 0), n),
        "walls_up_end_share_of_fails": _rate(sum(1 for r in fails if r["walls_up_end"]), len(fails)),
        "open_start_fails": len(open_fails),
        "new_walls": sum(1 for r in open_fails if r["walls_up_end"]),
        "new_walls_rate": _rate(sum(1 for r in open_fails if r["walls_up_end"]), len(open_fails)),
        "short": sum(1 for r in rs if _turns_left(r) < limit),
        "start_turn_mean": _mean([int(r["turn"]) for r in rs]),
    }
    if base is not None:
        bs = [r for r in base if r is not None]
        bw = sum(1 for r in bs if r["won"])
        out["delta_vs_v04"] = None if not n or not bs else round(won / n - bw / len(bs), 4)
        out["fisher_p_vs_v04"] = fisher_exact_two_sided(bw, len(bs), won, n) if n and bs else None
    if wall_strata:
        out["wall_strata"] = wall_strata_cell(rs, theta)
    return out


def _won_starts(runs: Sequence[Mapping[str, Any] | None]) -> list[int]:
    """Start indices (one run per start: the deterministic teacher) that the runs won."""
    return [i for i, r in enumerate(runs) if r is not None and r["won"]]


def run_v05_horizon_table(*, difficulty: str = "king", stages: Sequence[str] = V05_HORIZON_STAGES,
                          n_tr: int = 64, n_va: int = 32, policies: Sequence[str] = V05_HORIZON_POLICIES,
                          random_repeats: int = 4, max_seeds: int | None = None, jobs: int = 1,
                          pool_cache: str | PoolCache | None = None, wall_strata: bool = False) -> dict[str, Any]:
    """S41 P0 (read only): :func:`run_v05_gate_table` of ``stages`` on the Gate pools (``"gate"``, max_turn 79)
    and on the ``horizon``-filtered pools (``"horizon"``, :func:`horizon_max_turn`), both arms (``none`` = v0.4,
    ``l2_v05_bundle`` = R16 + R18). ``cells[stage][filter][arm][policy][band]`` = :func:`summarize_v05_cell` (each
    against the gate / none cell); ``recommend[stage]`` = teacher (``conquest``, tr + va) $h$ per cell, the
    headroom-keeping pass line of each cell (:func:`horizon_recommend` against gate / none), the rule and filter
    ratios and their product next to the measured combined rate, and the va 32 need / teacher margin at the v0.4
    line. Deterministic; independent of ``jobs`` and of ``pool_cache``.

    S42 (opt-in; the default gives the S41 result byte for byte): ``wall_strata`` adds ``"wall_strata": true`` and
    every cell's start-wall strata (:func:`wall_strata_cell`); no other key or value changes."""
    if difficulty not in GATE_LADDERS:
        raise ValueError(f"unknown difficulty {difficulty!r} (expected some of {tuple(GATE_LADDERS)})")
    known = [lab for lab, _, _ in gate_stages(difficulty)]
    for lab in stages:
        if lab not in known or stage_pool(lab) == "cd":
            raise ValueError(f"unknown / countdown stage {lab!r} (expected some of "
                             f"{[x for x in known if stage_pool(x) != 'cd']})")
    cache = open_pool_cache(pool_cache)
    st = [(difficulty, lab) for lab in stages]
    kw: dict[str, Any] = {"stages": st, "sizes": {difficulty: (int(n_tr), int(n_va))}, "policies": tuple(policies),
                          "random_repeats": random_repeats, "jobs": jobs, "keep_runs": True, "pool_cache": cache,
                          "max_seeds": None if max_seeds is None else {difficulty: int(max_seeds)}}
    tabs = {"gate": run_v05_gate_table(max_turn=79, **kw), "horizon": run_v05_gate_table(max_turn="horizon", **kw)}
    th = gate_thresholds(difficulty)
    bands = [b for b, n in (("tr", n_tr), ("va", n_va)) if n > 0]
    out: dict[str, Any] = {
        "schema": V05_HORIZON_SCHEMA, "v05_schema": V05_SCHEMA, "difficulty": difficulty,
        "gate": GATE_LADDERS[difficulty]["gate"], "stages": list(stages), "filters": list(V05_HORIZON_FILTERS),
        "arms": list(V05_ARMS), "policies": list(policies), "sizes": {"tr": int(n_tr), "va": int(n_va)},
        "random_repeats": random_repeats,
        "max_turn": {lab: {"gate": 79, "horizon": horizon_max_turn(gate_stage_limit(difficulty, lab))}
                     for lab in stages},
        "cells": {}, "recommend": {}, "yield": {f: tabs[f]["yield"] for f in V05_HORIZON_FILTERS}}
    if wall_strata:
        out["wall_strata"] = True
    for lab in stages:
        limit, theta = gate_stage_limit(difficulty, lab), th[lab]

        def runs_of(f: str, arm: str, pol: str, band: str, lab: str = lab) -> list[Any]:
            sel = bands if band == "all" else [band]
            return [r for b in sel for r in tabs[f]["runs"][f"{difficulty}/{lab}/{b}/{pol}/{arm}"]]

        cs: dict[str, Any] = out["cells"].setdefault(lab, {})
        for f in V05_HORIZON_FILTERS:
            for arm in V05_ARMS:
                for pol in policies:
                    cs.setdefault(f, {}).setdefault(arm, {})[pol] = {
                        band: summarize_v05_cell(runs_of(f, arm, pol, band), theta, limit,
                                                 None if (f, arm) == ("gate", "none") else
                                                 runs_of("gate", "none", pol, band), wall_strata=wall_strata)
                        for band in [*bands, "all"]}
        rec: dict[str, Any] = {"theta": theta, "limit": limit, "cells": {}}
        if "conquest" in policies:
            t = {(f, arm): cs[f][arm]["conquest"]["all"]["win_rate"] for f in V05_HORIZON_FILTERS for arm in V05_ARMS}
            t0 = t[("gate", "none")]
            for (f, arm), w in t.items():
                rec["cells"][f"{f}/{arm}"] = {"teacher": w, "h": headroom(w, theta),
                                              **horizon_recommend(theta, t0, w)}
            r_rules = None if not t0 or t[("gate", "l2_v05_bundle")] is None else t[("gate", "l2_v05_bundle")] / t0
            r_filter = None if not t0 or t[("horizon", "none")] is None else t[("horizon", "none")] / t0
            rec["ratio"] = {
                "rules_gate": None if r_rules is None else round(r_rules, 4),
                "filter_none": None if r_filter is None else round(r_filter, 4),
                "rules_horizon": None if not t[("horizon", "none")] or t[("horizon", "l2_v05_bundle")] is None
                else round(t[("horizon", "l2_v05_bundle")] / t[("horizon", "none")], 4),
                "product": None if r_rules is None or r_filter is None else round(r_rules * r_filter, 4),
                "measured": None if not t0 or t[("horizon", "l2_v05_bundle")] is None
                else round(t[("horizon", "l2_v05_bundle")] / t0, 4)}
            if "va" in bands:
                va: dict[str, Any] = {}
                for f in V05_HORIZON_FILTERS:
                    for arm in V05_ARMS:
                        rs = runs_of(f, arm, "conquest", "va")
                        starts = sum(1 for r in rs if r is not None)
                        cond = min_condition(theta, starts, _won_starts(rs), _won_starts(rs))
                        va[f"{f}/{arm}"] = {k: cond[k] for k in ("starts", "need_wins", "teacher_won",
                                                                 "teacher_margin")}
                rec["va"] = va
        out["recommend"][lab] = rec
    return out


def _cell_txt(c: Mapping[str, Any]) -> str:
    return f"{_pct(c['win_rate'])} ({_num(c['h'])})"


def format_v05_horizon_tables(res: Mapping[str, Any]) -> str:
    """Markdown: per stage, the four cells (gate / horizon x v0.4 / v0.5) per policy (``tr | va | 합산`` win rate and
    h), the S35 ``2b`` / ``1b`` shares, walls, and the teacher pass-line recommendation."""
    pols = res["policies"]
    bands = [b for b in ("tr", "va") if res["sizes"][b] > 0] + ["all"]
    cells = [(f, arm) for f in V05_HORIZON_FILTERS for arm in V05_ARMS]
    name = {("gate", "none"): "gate · v0.4", ("gate", "l2_v05_bundle"): "gate · v0.5",
            ("horizon", "none"): "horizon · v0.4", ("horizon", "l2_v05_bundle"): "horizon · v0.5"}
    sep = " \\| "
    head = " | ".join(f"`{p}` ({sep.join(bands)})" for p in pols)
    lines: list[str] = []
    for lab in res["stages"]:
        rec = res["recommend"][lab]
        mt = res["max_turn"][lab]
        lines += [(f"### {res['difficulty']} `{lab}` (θ {rec['theta']}, 마감 {rec['limit']}턴, max_turn "
                   f"{mt['gate']} → {mt['horizon']})"), "",
                  f"| 셀 | {head} |",
                  "|---|" + "---|" * len(pols)]
        for f, arm in cells:
            row = [sep.join(_cell_txt(res["cells"][lab][f][arm][p][b]) for b in bands) for p in pols]
            lines.append(f"| {name[(f, arm)]} | " + " | ".join(row) + " |")
        lines += ["", "| 셀 (합산) | " + " | ".join(f"`{p}` 2b / 1b · Δ (p)" for p in pols)
                  + " | 시작 성벽 · 성벽 신축 (교사 실패) | 지평 부족 |",
                  "|---|" + "---|" * (len(pols) + 2)]
        for f, arm in cells:
            parts = []
            for p in pols:
                c = res["cells"][lab][f][arm][p]["all"]
                dp = "—" if "delta_vs_v04" not in c else \
                    f"{100 * (c['delta_vs_v04'] or 0):+.1f}%p ({_num(c['fisher_p_vs_v04'])})"
                parts.append(f"{_pct(c['share_2b'])} / {_pct(c['share_1b'])} · {dp}")
            t = res["cells"][lab][f][arm][pols[0]]["all"]
            lines.append(f"| {name[(f, arm)]} | " + " | ".join(parts)
                         + f" | {_pct(t['walls_standing_start'])} · {t['new_walls']}/{t['open_start_fails']} "
                         f"({_pct(t['new_walls_rate'])}) | {t['short']}/{t['runs']} |")
        if rec["cells"]:
            lines += ["", "| 셀 | 교사 (합산) | h | θ′ (교사 h 유지) | va 필요 승리 / 교사 승리 (여유) |",
                      "|---|---|---|---|---|"]
            for f, arm in cells:
                k = f"{f}/{arm}"
                c = rec["cells"][k]
                v = (rec.get("va") or {}).get(k)
                vt = "—" if v is None else f"{v['need_wins']} / {v['teacher_won']} ({v['teacher_margin']:+d})"
                lines.append(f"| {name[(f, arm)]} | {_pct(c['teacher'])} | {_num(c['h'])} | "
                             f"{_num(c['theta_keep_h'])} | {vt} |")
            ra = rec["ratio"]
            lines += ["", (f"규칙 배율 (gate) {_num(ra['rules_gate'])} · 필터 배율 (v0.4) {_num(ra['filter_none'])} · "
                           f"곱 {_num(ra['product'])} vs 실측 결합 {_num(ra['measured'])} "
                           f"(필터 풀 위 규칙 배율 {_num(ra['rules_horizon'])})")]
        if res.get("wall_strata"):
            lines += ["", *format_v05_wall_strata(res, lab)]
        lines.append("")
    return "\n".join(lines) + "\n"


def _v05_horizon_main(args: argparse.Namespace) -> int:
    diff = args.difficulty or "king"
    stages = [x.strip() for x in args.v05_horizon_stages.split(",") if x.strip()]
    pols = [x.strip() for x in args.v05_horizon_policies.split(",") if x.strip()]
    try:
        res = run_v05_horizon_table(difficulty=diff, stages=stages, n_tr=args.gate_n_tr, n_va=args.gate_n_va,
                                    policies=pols, random_repeats=args.gate_repeats, max_seeds=args.gate_max_seeds,
                                    jobs=args.jobs, pool_cache=args.pool_cache, wall_strata=args.v05_wall_strata)
    except ValueError as e:
        raise SystemExit(f"--v05-horizon-table: {e}") from None
    sys.stdout.write(format_v05_horizon_tables(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


# ============================================================================================ S42
# (P1a) ``--render-from <json>``: re-print the Markdown tables of a saved ``--json`` report without collecting a pool
#       or playing a run (read only, well under a second). The reports are written with ``sort_keys=True``, which
#       loses the insertion order the table loops follow, so each supported schema has a canonicaliser that rebuilds
#       that order from the report's own lists (stages, policies, layouts, difficulties) and the fixed ladders /
#       bins of this module; the rendered text is then byte for byte the CLI's own stdout
#       (tests/sim/test_s42_render_from_and_wall_strata.py). Anything else (no / unknown schema, a list, broken JSON,
#       a report missing a key the table needs) is refused with a ``SystemExit`` naming the problem.
# (P1b) ``wall_strata`` (opt-in, ``--v05-wall-strata``): the S41 v0.5 x horizon cells split by the start wall state
#       (``wall_standing`` = wall HP > 0 at the start, ``wall_open`` = no wall or a breached one), games / wins / win
#       rate / h per stratum and the two-sided Fisher p between them. Off, the S41 report is unchanged byte for byte.
#       DIAGNOSTIC ONLY, as S41 (true wall HP is read for the developer report, never an obs / reward / mask input).

WALL_STRATA = ("wall_standing", "wall_open")
RENDER_SCHEMAS = (V05_HORIZON_SCHEMA, V05_SCHEMA, GATE_ANATOMY_SCHEMA, HORIZON_SCHEMA, CONTACT_SCHEMA)


def wall_stratum(r: Mapping[str, Any]) -> str:
    """``wall_standing`` when the run started with the target's walls up (wall HP > 0), else ``wall_open``."""
    return "wall_standing" if int(r["wall_hp"]) > 0 else "wall_open"


def wall_strata_cell(runs: Sequence[Mapping[str, Any] | None], theta: float) -> dict[str, Any]:
    """Games, wins, win rate and ``h = win / theta`` of ``runs`` per :data:`WALL_STRATA` (the two add up to the
    cell), plus the standing share and the two-sided Fisher p of standing vs open (unpaired)."""
    rs = [r for r in runs if r is not None]
    out: dict[str, Any] = {}
    for key in WALL_STRATA:
        mine = [r for r in rs if wall_stratum(r) == key]
        won = sum(1 for r in mine if r["won"])
        out[key] = {"runs": len(mine), "won": won, "win_rate": _rate(won, len(mine)),
                    "h": headroom(_rate(won, len(mine)), theta)}
    a, b = out["wall_standing"], out["wall_open"]
    out["standing_share"] = _rate(a["runs"], len(rs))
    out["fisher_p"] = fisher_exact_two_sided(a["won"], a["runs"], b["won"], b["runs"]) if a["runs"] and b["runs"] \
        else None
    return out


def _strat_txt(c: Mapping[str, Any]) -> str:
    return f"{_pct(c['win_rate'])} ({c['won']}/{c['runs']})"


def format_v05_wall_strata(res: Mapping[str, Any], lab: str) -> list[str]:
    """Markdown lines (S42): per cell and policy the pooled (tr + va) win rate with the start walls standing / open,
    their difference and Fisher p, the standing share and the per-band split."""
    pols = res["policies"]
    bands = [b for b in ("tr", "va") if res["sizes"][b] > 0]
    name = {("gate", "none"): "gate · v0.4", ("gate", "l2_v05_bundle"): "gate · v0.5",
            ("horizon", "none"): "horizon · v0.4", ("horizon", "l2_v05_bundle"): "horizon · v0.5"}
    lines = ["| 셀 · 정책 (합산) | 성벽 서 있음 | 성벽 열림 | 서 있음 − 열림 (Fisher p) | 서 있음 비중 | "
             + " | ".join(f"{b} 서 있음 / 열림" for b in bands) + " |",
             "|---|---|---|---|---:|" + "---|" * len(bands)]
    for f in V05_HORIZON_FILTERS:
        for arm in V05_ARMS:
            for p in pols:
                per = res["cells"][lab][f][arm][p]
                ws = per["all"]["wall_strata"]
                a, b = ws["wall_standing"], ws["wall_open"]
                diff = "—" if a["win_rate"] is None or b["win_rate"] is None else \
                    f"{100 * (a['win_rate'] - b['win_rate']):+.1f}%p ({_num(ws['fisher_p'])})"
                lines.append(f"| {name[(f, arm)]} `{p}` | {_strat_txt(a)} | {_strat_txt(b)} | {diff} | "
                             f"{_pct(ws['standing_share'])} | "
                             + " | ".join(f"{_strat_txt(per[bd]['wall_strata']['wall_standing'])} / "
                                          f"{_strat_txt(per[bd]['wall_strata']['wall_open'])}" for bd in bands)
                             + " |")
    return lines


def _ordered(d: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """``d`` with ``keys`` (those present) first in that order, then its other keys in their current order."""
    out = {k: d[k] for k in keys if k in d}
    out.update((k, v) for k, v in d.items() if k not in out)
    return out


def _canon_gate(res: dict[str, Any]) -> dict[str, Any]:
    """Insertion order of :func:`run_gate_anatomy`: stages in ladder order, policy keys ``name@limit/layout`` by
    (Gate limit, then the extra limits ascending) x layouts x policies, cliff keys band x layout x policy."""
    pols, lays = list(res["policies"]), list(res["layouts"])
    order = [lab for lab, _, _ in gate_stages(res["difficulty"])]

    def rank(key: str, limit: int) -> tuple[int, int, int, int]:
        head, _, lay = key.rpartition("/")
        name, _, lim = head.rpartition("@")
        return (int(lim) != int(limit), int(lim), lays.index(lay), pols.index(name))

    for band in ("tr", "va"):
        if band in res:
            res[band] = _ordered(res[band], order)
            for d in res[band].values():
                d["policies"] = dict(sorted(d["policies"].items(), key=lambda kv, _l=d["limit"]: rank(kv[0], _l)))
    res["cliff"] = _ordered(res["cliff"], [f"{b}/{lay}/{n}" for b in ("tr", "va") for lay in lays for n in pols])
    return res


def _canon_contact(res: dict[str, Any]) -> dict[str, Any]:
    """Insertion order of :func:`run_contact_anatomy`: bands tr / va / all, stages and policies as listed, outcome
    bins in :data:`OUTCOME_BINS` order, stage pairs in ladder order (the strata are already sorted)."""
    stages, pols = list(res["stages"]), list(res["policies"])
    border = ["tr", "va", "all"]
    res["bands"] = _ordered(res["bands"], border)
    for band, per in res["bands"].items():
        res["bands"][band] = per = _ordered(per, stages)
        for e in per.values():
            e["policies"] = _ordered(e["policies"], pols)
            for s in e["policies"].values():
                s["outcome"] = {k: _ordered(s["outcome"][k], [b[0] for b in OUTCOME_BINS[k]]) for k in OUTCOME_BINS}
    res["compare"] = {band: _ordered(per, [f"{a}->{b}" for a, b in pairwise(stages)])
                      for band, per in _ordered(res["compare"], border).items()}
    res["min_condition"] = {band: _ordered(per, stages)
                            for band, per in _ordered(res["min_condition"], border).items()}
    return res


def _canon_horizon(res: dict[str, Any]) -> dict[str, Any]:
    """Insertion order of :func:`run_horizon_whatif`: difficulties / what-if stages as listed, bands tr / va / all,
    the S39 contact reports in :func:`_canon_contact` order and the first -> other difficulty comparisons."""
    diffs, stages, wst = list(res["difficulties"]), list(res["stages"]), list(res["whatif_stages"])
    border = ["tr", "va", "all"]
    res["base"] = {d: _canon_contact(b) for d, b in _ordered(res["base"], diffs).items()}
    res["filtered"] = {d: {lab: _canon_contact(m) for lab, m in _ordered(per, wst).items()}
                       for d, per in _ordered(res["filtered"], diffs).items()}
    res["whatif"] = {d: {lab: _ordered(rows, border) for lab, rows in _ordered(per, wst).items()}
                     for d, per in _ordered(res["whatif"], diffs).items()}
    res["recommend"] = {d: _ordered(per, wst) for d, per in _ordered(res["recommend"], diffs).items()}
    first = diffs[0] if diffs else None
    res["compare"] = {pair: {band: _ordered(per, stages) for band, per in _ordered(c, border).items()}
                      for pair, c in _ordered(res["compare"], [f"{first}->{d}" for d in diffs[1:]]).items()}
    return res


RENDERERS: dict[str, tuple[Callable[[dict[str, Any]], dict[str, Any]], Callable[[Mapping[str, Any]], str]]] = {
    V05_HORIZON_SCHEMA: (lambda r: r, format_v05_horizon_tables),  # every table loop follows a list of the report
    V05_SCHEMA: (lambda r: r, format_v05_table),  # rows are a list
    GATE_ANATOMY_SCHEMA: (_canon_gate, format_gate_tables),
    HORIZON_SCHEMA: (_canon_horizon, format_horizon_tables),
    CONTACT_SCHEMA: (_canon_contact, format_contact_tables),
}


def load_report(path: str) -> dict[str, Any]:
    """Read a ``--json`` report (``.gz`` suffix: gzip). ``SystemExit`` when the file cannot be read, is not JSON or
    is not a report of :data:`RENDER_SCHEMAS`."""
    import gzip

    try:
        if str(path).endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                res = json.load(fh)
        else:
            with open(path, encoding="utf-8") as fh:
                res = json.load(fh)
    except (ValueError, EOFError, gzip.BadGzipFile) as e:  # JSONDecodeError / UnicodeDecodeError are ValueErrors
        raise SystemExit(f"--render-from: {path} is not a JSON report ({type(e).__name__}: {e})") from None
    except OSError as e:
        raise SystemExit(f"--render-from: cannot read {path}: {e}") from None
    schema = res.get("schema") if isinstance(res, dict) else None
    if schema not in RENDERERS:
        got = repr(schema) if isinstance(res, dict) else f"a JSON {type(res).__name__}"
        raise SystemExit(f"--render-from: unsupported report {got} in {path}; supported schemas: "
                         + ", ".join(RENDER_SCHEMAS))
    return res


def render_report(res: Mapping[str, Any]) -> str:
    """The Markdown the CLI printed for report ``res`` (a :func:`load_report` result or the in-memory one).
    ``SystemExit`` for an unsupported schema or a damaged report (a key / value the tables need is missing)."""
    schema = res.get("schema") if isinstance(res, Mapping) else None
    if schema not in RENDERERS:
        raise SystemExit(f"--render-from: unsupported report schema {schema!r}; supported schemas: "
                         + ", ".join(RENDER_SCHEMAS))
    canon, fmt = RENDERERS[schema]
    try:
        return fmt(canon(json.loads(json.dumps(res))))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
        raise SystemExit(f"--render-from: damaged {schema} report ({type(e).__name__}: {e})") from None


def _render_main(args: argparse.Namespace) -> int:
    sys.stdout.write(render_report(load_report(args.render_from)))
    return 0

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
