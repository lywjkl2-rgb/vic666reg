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
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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
    args = ap.parse_args(argv)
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


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
