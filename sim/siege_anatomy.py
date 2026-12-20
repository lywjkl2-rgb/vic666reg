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
    args = ap.parse_args(argv)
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

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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


# S31: retrospective diagnostics only. Target IDs never enter the policy callback.
def countdown_front(w: World, cid: int) -> dict[str, Any]:
    """Read deployment around the eventual target, including unobserved capitals."""
    from sim.world import UNIT_CLASS_CAVALRY, UNIT_CLASS_MELEE, UNIT_CLASS_RANGED

    city = w.cities[cid]
    own = w.units_of(PLAYER)
    distances = []
    counts: Counter[str] = Counter()
    for u in own.values():
        if not w.is_combat(u["type"]):
            continue
        d = dist(u["r"], u["c"], city["r"], city["c"])
        distances.append(d)
        cls = w.it_class[u["type"]]
        if _unit_key(w, u) in BOMBARD_UNITS:
            kind = "siege"
        elif cls in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY):
            kind = "melee"
        elif cls == UNIT_CLASS_RANGED:
            kind = "ranged"
        else:
            continue
        for radius in (2, 3):
            if d <= radius:
                counts[f"{kind}_r{radius}"] += 1
    return {
        "own": len(own), "distance": min(distances, default=None),
        "at_war": bool(w.players[city["owner"]]["at_war"]),
        **{f"{kind}_r{r}": counts[f"{kind}_r{r}"] for kind in ("melee", "ranged", "siege") for r in (2, 3)},
    }


def countdown_trial(env: Civ6EraEnv, snap: Mapping[str, Any], cid: int,
                    policy: Callable[[Mapping[str, np.ndarray]], int], horizon: int) -> dict[str, Any]:
    """Reuse the damage ledger and count decisions without changing actions or RNG."""
    decisions = 0
    front: dict[str, Any] = {}

    def counted(obs: Mapping[str, np.ndarray]) -> int:
        nonlocal decisions
        if not decisions:
            front.update(countdown_front(env.world, cid))
        decisions += 1
        return policy(obs)

    row = cliff_rollout(env, snap, counted, None, horizon=horizon, city_id=cid)
    if row is None or not decisions:
        raise ValueError("Expected a playable countdown with a target capital")
    # The target ledger stops on a third-party capture or razing. The episode
    # can still continue, so count its remaining decisions and censor target HP.
    end = row["end_total_hp"]
    if not env.done and row["turns_played"] < horizon:
        end = None
        obs = env.get_observation()
        while not env.done and env.world.turn - row["turn"] < horizon:
            obs, *_ = env.step(int(counted(obs)))
    return {**row, **front, "decisions": decisions, "won": bool(env.won),
            "episode_turns": int(env.world.turn) - row["turn"],
            "hp_drop": None if end is None else row["total_hp"] - end}


def countdown_panel(n: int = 32, seed_start: int = 4_100_000, max_seeds: int = 800) -> list[dict[str, Any]]:
    """First n complete triples. Fresh policies, matched random seeds and a longer k8 control."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.random_agent import VICRandomPolicy
    from sim.snapshot_pool import play_to_capture_countdown

    cfg = {"stage": "medieval", "difficulty": "prince"}
    source, replay = Civ6EraEnv(cfg), Civ6EraEnv(cfg)
    rows = []
    horizons = {4: 10, 6: 13, 8: 16}
    if n < 1:
        raise ValueError("Expected a positive panel size")

    def wait(obs: Mapping[str, np.ndarray]) -> int:
        # PASS (0) when possible, otherwise the first legal mandatory choice.
        return int(np.flatnonzero(obs["action_mask"])[0])

    for seed in range(seed_start, seed_start + max_seeds):
        info: dict[str, Any] = {}
        snaps = play_to_capture_countdown(source, VICClassicConquestPolicy().select_action, seed,
                                          turns_before_capture=tuple(horizons), max_turn=79, info=info)
        # A newly founded capital may not yet exist at the earliest start.
        cid = info.get("city_id")
        if cid is None or any(s is None or not any(c["id"] == cid for c in s["cities"])
                              for s in snaps.values()):
            continue
        for k, limit in horizons.items():
            snap = snaps[k]
            assert snap is not None
            for horizon in ((limit, 24) if k == 8 else (limit,)):
                policies = {"random": VICRandomPolicy(seed).select_action,
                            "conquest": VICClassicConquestPolicy().select_action, "wait": wait}
                for name, policy in policies.items():
                    result = countdown_trial(replay, snap, cid, policy, horizon)
                    rows.append({"seed": seed, "k": k, "horizon": horizon, "policy": name, **result})
        if len(rows) == n * 12:
            return rows
    raise ValueError(f"Insufficient matched starts: {len(rows) // 12}/{n}")


def summarize_countdown(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group matched trials. Signed losses preserve regeneration; no progress includes net gains."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        label = f"k{row['k']}/{row['horizon']}/{row['policy']}"
        groups.setdefault(label, []).append(row)
    result = {}
    for label, group in groups.items():
        steps = [r["decisions"] for r in group]
        failed = [r for r in group if not r["won"]]
        measurable = [r for r in failed if r["hp_drop"] is not None]
        drops = [r["hp_drop"] for r in measurable]
        stalled = [r for r in measurable if r["hp_drop"] <= 0]
        result[label] = {
            "n": len(group), "wins": len(group) - len(failed), "captures": sum(r["fell"] for r in group),
            "start_mean": {key: _mean([r[key] for r in group if r[key] is not None])
                           for key in ("total_hp", "own", "distance", "melee_r2", "ranged_r2", "siege_r2",
                                       "melee_r3", "ranged_r3", "siege_r3", "own_combat_r3")},
            "start_hp_median": _median([r["total_hp"] for r in group]),
            "walled": sum(r["wall_level"] > 0 for r in group),
            "war": sum(r["at_war"] for r in group),
            "steps_median": _median(steps), "steps_p90": round(float(np.percentile(steps, 90)), 1),
            "over155": sum(s > 155 for s in steps), "over512": sum(s > 512 for s in steps),
            "measurable_failures": len(drops), "drop_mean": _mean(drops), "drop_median": _median(drops),
            "zero": drops.count(0), "no_progress": len(stalled),
            "no_progress_without_hit": sum(r["player_hits"] == 0 for r in stalled),
        }
    return result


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

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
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
    env = Civ6EraEnv({"stage": "medieval", "difficulty": diff})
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


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
