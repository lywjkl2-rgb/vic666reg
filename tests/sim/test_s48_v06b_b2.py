"""S48: opt-in ``b2`` rule of S45 §5.1 -- ``peace_treaty`` (action 92 in ``PH_CITY``).

Off by default and then without a trace: the deity 90/90 fingerprints, the v0.6a games and the ``b1`` games (digests
pinned from ``main`` d72132f, before S48) are unchanged.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import (
    A_DECLARE_WAR,
    A_FARM_HILLS,
    A_PEACE,
    CONTRACT_VERSION_V06,
    OBS_SPEC,
    PH_CITY,
    V06_DEFAULTS,
    Civ6EraEnv,
)
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import _action_kind
from sim.rules import load_rules
from sim.snapshot_pool import SnapshotPool
from sim.world import PLAYER, World
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s44_v06a_optin import _add_city, _start
from tests.sim.test_s47_v06b_b1 import (
    EDGE,
    ROME,
    V06A,
    V06A_DIGESTS,
    _digest,
    _raze_all,
    _same,
    _view,
)

PEACE: dict[str, Any] = {"peace_treaty": True}
OFF: dict[str, Any] = {"peace_treaty": False}
ALL_ON: dict[str, Any] = {**V06A, **EDGE, **ROME, **PEACE, "difficulty": "prince"}
B1_DIGESTS = {
    "prince": "eb9a2f97f2f35b182b972a4a2e5e303e9cdf42789bcdda62d0db4ee9b6640485",
    "deity": "f3dd58d7cf91842454ab2787320cb3ea956b4fc94db54ccbd71082c6fc1346be",
}
P_KEYS = {"peace_count", "peace_refusals", "war_turns"}
PL_KEYS = {"war_since", "truce_until", "peace_retry"}
MIN_WAR, TRUCE, COOLDOWN = 10, 10, 5


def _war(turn: int = 20, pids: tuple[int, ...] = (1,), **cfg: Any) -> Civ6EraEnv:
    """The player has a capital, knows civ 1..2 and declared war on ``pids`` in ``turn``."""
    env = _start(**{**PEACE, **cfg})
    w = env.world
    w.turn = turn
    for pid in (1, 2):
        w.players[pid]["met"] = True
        w._update_known_cities(w.owner_alive_cities(pid))
    for pid in pids:
        w._start_war(pid)
    return env


def _strength(w: World, *, superior: bool) -> None:
    """Make civ 1 clearly stronger / weaker than the player with real units."""
    for uid in w.owner_units(PLAYER if superior else 1):
        w.remove_unit(uid)
    owner = 1 if superior else PLAYER
    for _ in range(4):
        w.spawn_unit(owner, w.WARRIOR, *w.players[owner]["start"], near=True, radius=4)
    assert w._ai_superior(1) is superior


def _legal(env: Civ6EraEnv, action: int) -> bool:
    return bool(_view(env)["action_mask"][action])


def _play(env: Civ6EraEnv, obs: dict[str, np.ndarray], pol: Any) -> list[int]:
    """Play to the end, proposing peace whenever it is legal; returns the turns of the proposals."""
    turns = []
    while not env.done:
        ask = env.phase == PH_CITY and obs["action_mask"][A_PEACE]
        if ask:
            turns.append(env.world.turn)
        obs, *_ = env.step(A_PEACE if ask else pol.select_action(obs))
    return turns


# ---------------------------------------------------------------- ① off = main
@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    assert deity_fp.legacy(stage)[0] == DEITY_FINGERPRINTS[stage][1]
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]


@pytest.mark.slow
@pytest.mark.parametrize("difficulty", ["prince", "deity"])
@pytest.mark.parametrize("b1", [False, True])
def test_v06a_and_b1_games_unchanged(b1: bool, difficulty: str) -> None:
    cfg = {**V06A, "difficulty": difficulty, **OFF, **({**EDGE, **ROME} if b1 else {})}
    assert _digest(cfg) == (B1_DIGESTS if b1 else V06A_DIGESTS)[difficulty]


@pytest.mark.parametrize("base", [{"stage": "medieval"}, V06A, {**V06A, **EDGE}])
def test_off_leaves_no_trace(base: dict[str, Any]) -> None:
    snaps = []
    for cfg in (base, {**base, **OFF}):
        env = Civ6EraEnv(cfg)
        env.reset(seed=1)
        assert "peace_treaty" not in env.config and "peace_treaty" not in env.v06
        assert not P_KEYS & set(env.episode_metrics())
        snaps.append(env.export_snapshot())
    assert json.dumps(snaps[0]) == json.dumps(snaps[1])
    assert not P_KEYS & set(snaps[0]["p"])
    assert not any(PL_KEYS & set(pl) for pl in snaps[0]["players"])


def test_off_never_offers_peace() -> None:
    env = _start(conquest_edge_fixes=True)
    env.world.players[1].update(met=True, at_war=True)
    env.world.turn = 60
    assert env.world.peace_candidates() == [] and not _legal(env, A_PEACE)


def test_on_enters_config_tag_and_v06_only() -> None:
    env = Civ6EraEnv({"stage": "medieval", **PEACE})
    obs, _ = env.reset(seed=0)
    snap = env.export_snapshot()
    assert {k: v for k, v in snap["config"].items() if k in V06_DEFAULTS} == PEACE
    assert env.v06["peace_treaty"] is True
    assert snap["contract_version"] == CONTRACT_VERSION_V06 == "0.6"
    assert {k: v.shape for k, v in obs.items()} == {
        k: s for k, (s, _) in OBS_SPEC.items()
    }


def test_invalid_values_are_refused() -> None:
    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="must be a bool"):
            Civ6EraEnv({"stage": "medieval", "peace_treaty": bad})
    with pytest.raises(ValueError, match="needs stage"):
        Civ6EraEnv({"stage": "ancient", **PEACE})


def test_numbers_live_in_the_data_table() -> None:
    const = load_rules(stage="medieval").const
    rule = {k: v for k, v in const["peace_treaty"].items() if not k.startswith("_")}
    assert rule == {
        "min_war_turns": MIN_WAR,
        "truce_turns": TRUCE,
        "refusal_cooldown_turns": COOLDOWN,
    }
    assert "peace_treaty" in const["calibration_targets"]


# ---------------------------------------------------------------- ② turn limits and answers
@pytest.mark.parametrize("by_player", [True, False])
def test_minimum_war_length(by_player: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _war(pids=())
    w = env.world
    if by_player:
        assert w.declare_war_nearest(*w.players[PLAYER]["start"]) in (1, 2)
    else:
        w.C = copy.deepcopy(w.C)
        w.C["ai_behaviour"].update(
            war_capital_distance=99,
            war_declare_chance=1.0,
            war_declare_chance_superior=1.0,
        )
        w._ai_war_check(1, tuple(w.players[1]["start"]))
    (pid,) = [p for p in range(1, w.n_major) if w.players[p]["at_war"]]
    assert w.players[pid]["war_since"] == 20
    for turn, legal in ((20, False), (20 + MIN_WAR - 1, False), (20 + MIN_WAR, True)):
        w.turn = turn
        assert _legal(env, A_PEACE) is legal


def test_accepted_peace_and_truce_block_both_sides() -> None:
    env = _war()
    w = env.world
    w.C = copy.deepcopy(w.C)
    w.C["ai_behaviour"].update(
        war_capital_distance=99, war_declare_chance=1.0, war_declare_chance_superior=1.0
    )
    w.turn = t0 = 40
    _strength(w, superior=False)
    w.spawn_unit(1, w.WARRIOR, *w.players[1]["start"], near=True, radius=4, role="war")
    for pid in range(2, w.n_major):
        w.players[pid]["met"] = False  # civ 1 is the only possible opponent
    before = _view(env)
    obs, reward, *_ = env.step(A_PEACE)
    pl = w.players[1]
    assert before["global"][24] == pytest.approx(1 / 7) and obs["global"][24] == 0.0
    assert reward == 0.0 and w.p["peace_count"] == 1 and w.p["peace_refusals"] == 0
    assert not pl["at_war"] and not w.hostile(1, PLAYER) and not w.hostile(PLAYER, 1)
    assert not any(u["role"] == "war" for u in w.units_of(1).values())
    cap_pos = tuple(pl["start"])
    for turn in (t0, t0 + 1, t0 + TRUCE - 1):
        w.turn = turn
        rng = copy.deepcopy(w.rng.bit_generator.state)
        w._ai_war_check(1, cap_pos)
        assert (
            not pl["at_war"] and w.rng.bit_generator.state == rng
        )  # blocked before the draw
        assert not _legal(env, A_DECLARE_WAR) and not _legal(env, A_PEACE)
    w.turn = t0 + TRUCE
    assert _legal(env, A_DECLARE_WAR)
    w._ai_war_check(1, cap_pos)
    assert (
        pl["at_war"] and pl["war_since"] == t0 + TRUCE
    )  # a new war, a new minimum length
    assert not _legal(env, A_PEACE)


def test_refusal_cooldown() -> None:
    env = _war()
    w = env.world
    w.turn = t0 = 30
    _strength(w, superior=True)
    _view(env)
    _, reward, *_ = env.step(A_PEACE)
    assert reward == 0.0 and w.players[1]["at_war"]
    assert (w.p["peace_count"], w.p["peace_refusals"]) == (0, 1)
    for turn, legal in ((t0, False), (t0 + COOLDOWN - 1, False), (t0 + COOLDOWN, True)):
        w.turn = turn
        assert _legal(env, A_PEACE) is legal
    _strength(w, superior=False)
    assert w.propose_peace_nearest(*w.players[PLAYER]["start"])


def test_mask_does_not_show_the_answer() -> None:
    """The AI's strength is hidden: the same mask whether the proposal would be accepted or not."""
    masks = []
    for superior in (True, False):
        env = _war()
        env.world.turn = 40
        for uid in env.world.owner_units(1):
            env.world.remove_unit(uid)
        if superior:
            for _ in range(8):
                env.world.spawn_unit(
                    1,
                    env.world.WARRIOR,
                    *env.world.players[1]["start"],
                    near=True,
                    radius=5,
                )
        assert env.world._ai_superior(1) is superior
        masks.append(_view(env))
    assert _same(*masks) and masks[0]["action_mask"][A_PEACE]


def test_nearest_remembered_civ_is_asked_first() -> None:
    env = _war(pids=(1, 2))
    w = env.world
    w.turn = 40
    r, c = w.players[PLAYER]["start"]
    near = w._nearest_remembered([1, 2], r, c)
    for pid in (1, 2):  # both accept
        for uid in w.owner_units(pid):
            w.remove_unit(uid)
    w.spawn_unit(PLAYER, w.WARRIOR, r, c, near=True, radius=4)
    assert w.propose_peace_nearest(r, c)
    assert not w.players[near]["at_war"] and w.players[3 - near]["at_war"]
    assert w.peace_candidates() == [3 - near]
    # without any remembered city the lowest id comes first; no hidden position is read
    w.known_cities.clear()
    assert w._nearest_remembered([2, 1], r, c) == 1


def test_only_the_first_city_offers_peace_and_units_keep_farm_hills() -> None:
    env = _war()
    w = env.world
    w.turn = 40
    assert _legal(env, A_PEACE)
    env.active_city = _add_city(w, PLAYER)["id"]
    assert not env._compute_mask()[A_PEACE]
    assert A_PEACE == A_FARM_HILLS == 92
    assert _action_kind(92, PH_CITY) == "propose_peace"
    assert _action_kind(92, PH_CITY + 1) == "farm_hills"


# ---------------------------------------------------------------- ③ fog of war
@pytest.mark.parametrize("cont", [True, False])
def test_elimination_in_the_fog_is_not_revealed(cont: bool) -> None:
    """A dead civ is asked and refuses exactly like a living, superior one."""
    views = []
    for dead in (False, True):
        env = _war(**EDGE, continue_after_capital=cont)
        w = env.world
        w.turn = t0 = (
            60  # long after the first war turns: a late refusal tells nothing either
        )
        _strength(w, superior=True)
        assert not any(w.visible[u["r"], u["c"]] for u in w.units_of(1).values())
        seen = [_view(env)]
        if dead:
            _raze_all(w, 1)
            assert not w.players[1]["alive"] and w.players[1]["defeat_known"] is False
        seen.append(_view(env))
        assert _same(*seen) and seen[0]["action_mask"][A_PEACE]
        obs, reward, *_ = env.step(A_PEACE)
        assert reward == 0.0 and w.players[1]["at_war"] and w.p["peace_refusals"] == 1
        seen.append(obs)
        for turn in (t0, t0 + COOLDOWN - 1, t0 + COOLDOWN):
            w.turn = turn
            seen.append(_view(env))
        assert seen[-1]["action_mask"][A_PEACE] and not seen[-2]["action_mask"][A_PEACE]
        views.append(seen)
    assert all(_same(a, b) for a, b in zip(*views, strict=True))


def test_elimination_during_a_truce_is_not_revealed() -> None:
    views = []
    for dead in (False, True):
        env = _war(**EDGE)
        w = env.world
        w.turn = 40
        _strength(w, superior=False)
        assert w.propose_peace_nearest(*w.players[PLAYER]["start"])
        if dead:
            _raze_all(w, 1)
        seen = []
        w.players[2]["met"] = False
        for turn in (40, 40 + TRUCE - 1, 40 + TRUCE):
            w.turn = turn
            seen.append(_view(env))
        assert [bool(v["action_mask"][A_DECLARE_WAR]) for v in seen] == [
            False,
            False,
            True,
        ]
        views.append(seen)
    assert all(_same(a, b) for a, b in zip(*views, strict=True))


def test_public_elimination_ends_the_offer() -> None:
    env = _war(**EDGE)
    w = env.world
    w.turn = 40
    assert _legal(env, A_PEACE)
    _raze_all(w, 1, visible=True)
    assert not _legal(env, A_PEACE) and w.peace_candidates() == []


def test_city_razed_in_the_fog_stays_in_the_ranking() -> None:
    env = _war(continue_after_capital=False)
    w = env.world
    known = set(w.known_cities)
    before = _view(env)
    _raze_all(w, 1)
    assert set(w.known_cities) == known and _same(before, _view(env))


# ---------------------------------------------------------------- ④ determinism, snapshots, pools
def test_deterministic_and_restores_exactly() -> None:
    env = Civ6EraEnv(ALL_ON)
    obs, _ = env.reset(seed=2)
    pol = VICClassicConquestPolicy()
    while not (env.world.p["peace_count"] and env.world.p["peace_refusals"]):
        ask = env.phase == PH_CITY and obs["action_mask"][A_PEACE]
        obs, *_ = env.step(A_PEACE if ask else pol.select_action(obs))
    snap = json.loads(json.dumps(env.export_snapshot()))
    h0, ends = env.state_hash(), []
    for e in (env, Civ6EraEnv(ALL_ON), Civ6EraEnv(ALL_ON)):
        obs, _ = e.load_snapshot(copy.deepcopy(snap), require_version=True)
        assert e.state_hash() == h0
        ends.append((_play(e, obs, VICClassicConquestPolicy()), e.state_hash()))
    assert ends[0] == ends[1] == ends[2] and ends[0][1] != h0


def test_pools_with_other_options_are_refused() -> None:
    opts: tuple[dict[str, Any], ...] = (
        {},
        {**EDGE, **ROME},
        PEACE,
        {**EDGE, **ROME, **PEACE},
    )
    envs = [Civ6EraEnv({**V06A, **o}) for o in opts]
    snaps = []
    for e in envs:
        e.reset(seed=0)
        snaps.append(e.export_snapshot())
    for i, snap in enumerate(snaps):
        for j, e in enumerate(envs):
            if i == j:
                SnapshotPool([snap]).check_env(e)
                e.load_snapshot(snap, require_version=True)
                continue
            with pytest.raises(ValueError, match="snapshot pool"):
                SnapshotPool([snap]).check_env(e)
            with pytest.raises(ValueError, match="mismatch"):
                e.load_snapshot(snap)


# ---------------------------------------------------------------- ⑤ metrics, no reward
@pytest.mark.parametrize(("seed", "policy"), [(2, "conquest"), (5, "random")])
def test_metrics_and_invariants_in_real_games(seed: int, policy: str) -> None:
    env = Civ6EraEnv(ALL_ON)
    obs, _ = env.reset(seed=seed)
    pol: Any = (
        VICClassicConquestPolicy()
        if policy == "conquest"
        else VICRandomPolicy(seed=seed)
    )
    w = env.world
    count = refused = war_turns = 0
    answers: list[tuple[int, int, bool]] = []  # (civ, turn, accepted)
    while not env.done:
        turn = w.turn
        war = [pl["at_war"] for pl in w.players[: w.n_major]]
        ask = env.phase == PH_CITY and obs["action_mask"][A_PEACE]
        action = A_PEACE if ask else pol.select_action(obs)
        pid = (
            w._nearest_remembered(
                w.peace_candidates(), *(w.cities[env.active_city][k] for k in "rc")
            )
            if ask
            else -1
        )
        score, gold = w.p["era_score"], w.p["gold"]
        obs, reward, *_ = env.step(action)
        if not env.done:
            assert reward == 0.0
        if ask:
            accepted = w.p["peace_count"] > count
            assert (w.p["peace_count"] - count) + (w.p["peace_refusals"] - refused) == 1
            count, refused = w.p["peace_count"], w.p["peace_refusals"]
            answers.append((pid, turn, accepted))
            if w.turn == turn:
                assert (w.p["era_score"], w.p["gold"]) == (score, gold)
        for q in range(1, w.n_major):  # no war starts during a truce
            if w.players[q]["at_war"] and not war[q]:
                assert w.players[q]["war_since"] >= w.players[q]["truce_until"]
        assert w.p["war_turns"] - war_turns in range(w.turn - turn + 1)
        war_turns = w.p["war_turns"]
    m = env.episode_metrics()
    assert (m["peace_count"], m["peace_refusals"], m["war_turns"]) == (
        count,
        refused,
        war_turns,
    )
    assert answers and 0 < war_turns <= env.ended_turn
    last: dict[int, tuple[int, bool]] = {}
    for pid, turn, accepted in answers:
        if pid in last:
            gap = TRUCE + MIN_WAR if last[pid][1] else COOLDOWN
            assert turn - last[pid][0] >= gap
        last[pid] = (turn, accepted)
