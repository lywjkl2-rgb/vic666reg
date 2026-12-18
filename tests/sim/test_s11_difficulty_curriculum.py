"""L1: S11 -- difficulty curriculum (CONTRACT v0.3.2 §5.3): prince / emperor / deity.

Whole-episode deity bit-identity against the pre-S11 ``main`` is checked outside pytest (fingerprints,
see S11.md). Here:
- config normalisation ('prince' / 'Emperor' / 'deity' -> upper-case key), unknown names rejected,
  obs spec and ``Discrete(96)`` unchanged at every difficulty
- data table values, AI start units, yield multipliers, combat bonus, city-state walls
- PRINCE switches off the abstracted Deity-economy AI rules (capital walls, medieval free upgrades)
- snapshots / snapshot pools refuse another difficulty
- default == 'deity' == 'DEITY' (same state_hash sequence), every difficulty deterministic
- CLIs pass ``--difficulty`` through
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sim import benchmark, l2_runner, replay_inspector
from sim.env import OBS_SPEC, Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.rules import DIFFICULTIES, load_rules, normalize_difficulty
from sim.snapshot_pool import SnapshotPool, snapshot_difficulty
from sim.world import PLAYER

DATA = Path(__file__).resolve().parents[2] / "data"

# CONTRACT v0.3.2 §5.3: (settlers, warriors, builders, prod/gold mult, sci/cul/faith mult, combat, CS walls)
CONTRACT_TABLE = {
    "PRINCE": (1, 1, 0, 1.0, 1.0, 0, False),
    "EMPEROR": (2, 3, 1, 1.4, 1.16, 2, False),
    "DEITY": (3, 5, 2, 2.0, 1.4, 4, True),
}


def _hashes(env: Civ6EraEnv, seed: int, steps: int) -> list[str]:
    pol = VICRandomPolicy(seed)
    obs, _ = env.reset(seed=seed)
    out = [env.state_hash()]
    for _ in range(steps):
        obs, _r, term, trunc, _ = env.step(pol.select_action(obs))
        out.append(env.state_hash())
        if term or trunc:
            break
    return out


def _play_to_turn(env: Civ6EraEnv, seed: int, turn: int) -> None:
    pol = VICRandomPolicy(seed)
    obs, _ = env.reset(seed=seed)
    while env.world.turn < turn and not env.done:
        obs, *_ = env.step(pol.select_action(obs))


# ---------------------------------------------------------------- config & data
@pytest.mark.parametrize(("name", "key"), [("prince", "PRINCE"), ("Emperor", "EMPEROR"), ("deity", "DEITY"),
                                           ("DEITY", "DEITY"), (" prince ", "PRINCE")])
def test_difficulty_names_normalise(name: str, key: str) -> None:
    assert normalize_difficulty(name) == key
    env = Civ6EraEnv({"difficulty": name})
    assert env.config["difficulty"] == key
    assert env.rules.difficulty == key


def test_default_is_deity_and_unknown_rejected() -> None:
    assert Civ6EraEnv().config["difficulty"] == "DEITY"
    assert DIFFICULTIES == ("PRINCE", "KING", "EMPEROR", "DEITY")  # S12 adds KING
    for bad in ("chieftain", "_note", "", "settler"):
        with pytest.raises(ValueError):
            Civ6EraEnv({"difficulty": bad})
        with pytest.raises(ValueError):
            load_rules(difficulty=bad)


@pytest.mark.parametrize("difficulty", ["prince", "emperor", "deity"])
@pytest.mark.parametrize("stage", ["ancient", "medieval"])
def test_obs_and_action_space_unchanged(difficulty: str, stage: str) -> None:
    env = Civ6EraEnv({"stage": stage, "difficulty": difficulty})
    assert env.ACTION_SPACE_SIZE == 96
    obs, _ = env.reset(seed=2)
    pol = VICRandomPolicy(2)
    for _ in range(40):
        assert set(obs) == set(OBS_SPEC)
        for k, (shape, dtype) in OBS_SPEC.items():
            assert obs[k].shape == shape and obs[k].dtype == np.dtype(dtype), k
        obs, *_ = env.step(pol.select_action(obs))


def test_data_table_matches_contract() -> None:
    gc = json.loads((DATA / "game_constants.json").read_text(encoding="utf-8"))
    assert {k for k in gc["difficulty"] if not k.startswith("_")} == set(DIFFICULTIES)
    for key, (settlers, warriors, builders, pg, scf, combat, cs_walls) in CONTRACT_TABLE.items():
        d = gc["difficulty"][key]
        assert d["ai_start_settlers_initial"] + len(d["ai_bonus_settler_on_city_founded"]) == settlers, key
        assert (d["ai_start_warriors"], d["ai_start_builders"]) == (warriors, builders), key
        assert 1.0 + d["ai_production_bonus"] == pytest.approx(pg) and 1.0 + d["ai_gold_bonus"] == pytest.approx(pg)
        for y in ("ai_science_bonus", "ai_culture_bonus", "ai_faith_bonus"):
            assert 1.0 + d[y] == pytest.approx(scf), (key, y)
        assert d["ai_combat_bonus"] == combat and d["city_state_ancient_walls"] is cs_walls, key
    prince = gc["difficulty"]["PRINCE"]
    assert not (prince["ai_classical_capital_walls"] or prince["ai_medieval_capital_walls"]
                or prince["ai_medieval_free_upgrades"])
    for key in ("EMPEROR", "DEITY"):
        d = gc["difficulty"][key]
        assert d["ai_classical_capital_walls"] and d["ai_medieval_capital_walls"] and d["ai_medieval_free_upgrades"]
    targets = set(gc["calibration_targets"])
    assert {"difficulty.PRINCE.ai_classical_capital_walls", "difficulty.PRINCE.ai_medieval_free_upgrades"} <= targets
    assert any("Difficulty_level" in s for s in gc["_meta"]["sources"])


# ---------------------------------------------------------------- world effects
@pytest.mark.parametrize("difficulty", ["prince", "emperor", "deity"])
def test_ai_start_units_and_city_state_walls(difficulty: str) -> None:
    settlers, warriors, builders, _pg, _scf, _combat, cs_walls = CONTRACT_TABLE[normalize_difficulty(difficulty)]
    env = Civ6EraEnv({"stage": "classical", "difficulty": difficulty})
    for seed in (0, 5):
        env.reset(seed=seed)
        w = env.world
        n_ai = 0
        for pid in range(1, w.n_major):
            if not w.players[pid]["alive"]:
                continue
            n_ai += 1
            types = [u["type"] for u in w.units_of(pid).values()]
            assert types.count(w.WARRIOR) == warriors
            assert types.count(w.BUILDER) == builders
            # capital founded on T1 (1 settler) + the T1 bonus settler (if any); the T2 bonus comes later
            assert len(w.owner_alive_cities(pid)) + types.count(w.SETTLER) == min(settlers, 2)
        assert n_ai >= 1
        for pid in range(w.n_major, w.BARB):
            for cid in w.owner_alive_cities(pid):
                assert bool(w.cities[cid]["walls"]) is cs_walls


def test_ai_yield_multipliers_and_combat_bonus() -> None:
    env = Civ6EraEnv({"stage": "classical", "difficulty": "prince"})
    env.reset(seed=1)
    w = env.world
    ai_city = next(c for c in w.cities.values() if 1 <= c["owner"] < w.n_major)
    ai_unit = next(u for u in w.units.values() if 1 <= u["owner"] < w.n_major and u["type"] == w.WARRIOR)
    base_y = w._city_yields_calc(ai_city)
    base_s = w.unit_strength(ai_unit, False, PLAYER)
    for key, (_st, _wa, _bu, pg, scf, combat, _cs) in CONTRACT_TABLE.items():
        w.diff = load_rules(stage="classical", difficulty=key).diff
        y = w._city_yields_calc(ai_city)
        for k in ("prod", "gold"):
            assert y[k] == pytest.approx(base_y[k] * pg), (key, k)
        for k in ("sci", "cul", "faith"):
            assert y[k] == pytest.approx(base_y[k] * scf), (key, k)
        assert y["food"] == base_y["food"]
        assert w.unit_strength(ai_unit, False, PLAYER) == pytest.approx(base_s + combat), key
    # the player's (Rome) own yields never get an AI bonus
    rome = next(c for c in w.cities.values() if c["owner"] == PLAYER) if any(
        c["owner"] == PLAYER for c in w.cities.values()) else None
    if rome is not None:
        w.diff = load_rules(stage="classical", difficulty="PRINCE").diff
        a = w._city_yields_calc(rome)
        w.diff = load_rules(stage="classical", difficulty="DEITY").diff
        assert w._city_yields_calc(rome) == a


def test_prince_switches_off_ai_walls_and_free_upgrades() -> None:
    flags = {}
    for d in ("prince", "emperor", "deity"):
        env = Civ6EraEnv({"stage": "medieval", "difficulty": d})
        env.reset(seed=0)
        w = env.world
        flags[d] = (w._ai_cls_walls, w._ai_med_walls, w._ai_med_upgrades)
    assert flags == {"prince": (False, False, False), "emperor": (True, True, True), "deity": (True, True, True)}

    walled = {}
    for d in ("prince", "deity"):
        env = Civ6EraEnv({"stage": "classical", "difficulty": d})
        n = 0
        for seed in (0, 1):
            _play_to_turn(env, seed, 45)
            w = env.world
            n += sum(1 for c in w.cities.values()
                     if 1 <= c["owner"] < w.n_major and c["capital"] and c["walls"])
        walled[d] = n
    assert walled["prince"] == 0
    assert walled["deity"] > 0


def test_prince_has_no_medieval_free_upgrades(monkeypatch: pytest.MonkeyPatch) -> None:
    from sim.world import World

    calls = {"n": 0}
    orig = World._ai_medieval_upgrades

    def spy(self: World, pid: int) -> None:
        calls["n"] += 1
        orig(self, pid)

    monkeypatch.setattr(World, "_ai_medieval_upgrades", spy)
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    _play_to_turn(env, 0, 60)
    assert env.world.turn >= 58 or env.done
    assert calls["n"] == 0
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "deity"})
    _play_to_turn(env, 0, 60)
    assert calls["n"] > 0 or env.done


# ---------------------------------------------------------------- snapshots
def test_snapshot_difficulty_mismatch_rejected() -> None:
    prince = Civ6EraEnv({"stage": "classical", "difficulty": "prince"})
    deity = Civ6EraEnv({"stage": "classical"})
    _play_to_turn(prince, 3, 4)
    snap = prince.export_snapshot()
    assert snap["config"]["difficulty"] == "PRINCE" and snapshot_difficulty(snap) == "PRINCE"
    with pytest.raises(ValueError, match="difficulty"):
        deity.load_snapshot(snap)
    lower = json.loads(json.dumps(snap))
    lower["config"]["difficulty"] = "prince"  # a hand-written lower-case key restores into the same difficulty
    other = Civ6EraEnv({"stage": "classical", "difficulty": "PRINCE"})
    other.load_snapshot(lower)
    assert other.state_hash() == prince.state_hash()
    bogus = json.loads(json.dumps(snap))
    bogus["config"]["difficulty"] = "king"
    with pytest.raises(ValueError):
        other.load_snapshot(bogus)


def test_snapshot_pool_refuses_mixed_difficulties(tmp_path: Path) -> None:
    prince = Civ6EraEnv({"stage": "classical", "difficulty": "prince"})
    deity = Civ6EraEnv({"stage": "classical"})
    _play_to_turn(prince, 1, 3)
    sp = prince.export_snapshot()
    _play_to_turn(deity, 1, 3)
    sd = deity.export_snapshot()
    pool = SnapshotPool([sp])
    assert pool.difficulty == "PRINCE"
    with pytest.raises(ValueError, match="difficulty"):
        pool.add(sd)
    with pytest.raises(ValueError, match="difficulty"):
        SnapshotPool([sp, sd])
    pool.check_env(prince)
    with pytest.raises(ValueError, match="difficulty"):
        pool.check_env(deity)
    path = tmp_path / "pool.jsonl"
    pool.save(path)
    assert len(SnapshotPool.load(path, difficulty="prince")) == 1
    with pytest.raises(ValueError, match="difficulty"):
        SnapshotPool.load(path, difficulty="deity")
    legacy = json.loads(json.dumps(sd))
    del legacy["config"]["difficulty"]
    assert snapshot_difficulty(legacy) == "DEITY"


# ---------------------------------------------------------------- determinism
@pytest.mark.parametrize("stage", ["ancient", "classical"])
def test_deity_default_is_bit_identical_to_explicit_deity(stage: str) -> None:
    ref = _hashes(Civ6EraEnv({"stage": stage}), 4, 250)
    assert _hashes(Civ6EraEnv({"stage": stage, "difficulty": "deity"}), 4, 250) == ref
    assert _hashes(Civ6EraEnv({"stage": stage, "difficulty": "DEITY"}), 4, 250) == ref
    assert _hashes(Civ6EraEnv({"stage": stage}), 4, 250) == ref


@pytest.mark.parametrize("difficulty", ["prince", "emperor"])
def test_curriculum_difficulties_are_deterministic_and_differ(difficulty: str) -> None:
    a = _hashes(Civ6EraEnv({"stage": "classical", "difficulty": difficulty}), 7, 200)
    b = _hashes(Civ6EraEnv({"stage": "classical", "difficulty": difficulty}), 7, 200)
    assert a == b
    assert a != _hashes(Civ6EraEnv({"stage": "classical"}), 7, 200)


# ---------------------------------------------------------------- CLIs
def test_clis_pass_difficulty_through(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "l2.json"
    assert l2_runner.main(["--stage", "ancient", "--policy", "random", "--seed", "0", "--max-turns", "3",
                           "--difficulty", "prince", "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["difficulty"] == "prince"
    l2_runner.check_public(payload)

    capsys.readouterr()
    assert replay_inspector.main(["--stage", "ancient", "--policy", "random", "--seed", "0", "--max-steps", "40",
                                  "--difficulty", "Emperor"]) == 0
    assert "· emperor ·" in capsys.readouterr().out
    assert replay_inspector.main(["--stage", "ancient", "--policy", "random", "--seed", "0",
                                  "--max-steps", "40"]) == 0
    assert "emperor" not in capsys.readouterr().out  # deity cards keep their pre-S11 title

    res = benchmark.run_benchmark(1, 0, {"stage": "ancient", "difficulty": "prince"})
    assert res["difficulty"] == "prince" and res["errors"] == 0
    with pytest.raises(SystemExit):
        benchmark.main(["--difficulty", "chieftain"])
