"""L1: S12 -- official King difficulty (CONTRACT v0.3.2 §5.3 ladder prince -> king -> emperor -> deity)
and the read-only siege anatomy diagnostic.

The full deity fingerprints (40/40 . 30/30 . 20/20) are checked outside pytest (see S12.md). Here:
- KING table values, switches (Ancient capital walls ON, Medieval walls / free upgrades OFF), sources
- KING start units, yield multipliers, combat bonus, city-state walls
- KING snapshots refuse other difficulties (env and SnapshotPool)
- PRINCE / EMPEROR / DEITY unchanged: 300-step state_hash chains equal the pre-S12 ``main`` values
- ``sim.siege_anatomy`` hooks leave the episode bit-identical and report what they should
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from sim import l2_runner, siege_anatomy
from sim.env import Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import builtin_policy
from sim.rules import DIFFICULTIES, DIFFICULTY_CHOICES, load_rules, normalize_difficulty
from sim.snapshot_pool import SnapshotPool
from sim.world import PLAYER, World

DATA = Path(__file__).resolve().parents[2] / "data"

# sha256 over the state_hash() chain of 300 VIC-Random steps, computed on main 5f61ade (before S12)
PRE_S12_CHAINS = {
    "classical/prince/0": "e1aecd25d84b703d", "classical/prince/1": "3787c8e92a6309b1",
    "classical/emperor/0": "38c1d271d1706d60", "classical/emperor/1": "1c7f07e0279bc472",
    "classical/deity/0": "550bc8fde264886c", "classical/deity/1": "c4b1ad9a7964e846",
    "medieval/prince/0": "62da8c4e1d679fef", "medieval/prince/1": "4fda3e5f884efced",
    "medieval/emperor/0": "7dc6999f7e3cac16", "medieval/emperor/1": "be83d3a1289877da",
    "medieval/deity/0": "727fe4b36c634e01", "medieval/deity/1": "7a574dcffd00ab7b",
}


def _chain(stage: str, difficulty: str | None, seed: int, steps: int = 300) -> str:
    cfg = {"stage": stage} if difficulty is None else {"stage": stage, "difficulty": difficulty}
    env = Civ6EraEnv(cfg)
    pol = VICRandomPolicy(seed)
    obs, _ = env.reset(seed=seed)
    h = hashlib.sha256(env.state_hash().encode())
    for _ in range(steps):
        obs, _r, term, trunc, _ = env.step(pol.select_action(obs))
        h.update(env.state_hash().encode())
        if term or trunc:
            break
    return h.hexdigest()[:16]


def _play_to_turn(env: Civ6EraEnv, seed: int, turn: int) -> None:
    pol = VICRandomPolicy(seed)
    obs, _ = env.reset(seed=seed)
    while env.world.turn < turn and not env.done:
        obs, *_ = env.step(pol.select_action(obs))


# ---------------------------------------------------------------- ladder & data
def test_ladder_order_and_names() -> None:
    assert DIFFICULTIES == ("PRINCE", "KING", "EMPEROR", "DEITY")
    assert DIFFICULTY_CHOICES == ("prince", "king", "emperor", "deity")
    for name in ("king", "King", "KING", " king "):
        assert normalize_difficulty(name) == "KING"
    assert Civ6EraEnv({"difficulty": "king"}).config["difficulty"] == "KING"
    assert Civ6EraEnv().config["difficulty"] == "DEITY"


def test_king_table_values_and_sources() -> None:
    gc = json.loads((DATA / "game_constants.json").read_text(encoding="utf-8"))
    k = gc["difficulty"]["KING"]
    assert k["ai_start_settlers_initial"] + len(k["ai_bonus_settler_on_city_founded"]) == 1
    assert (k["ai_start_warriors"], k["ai_start_builders"]) == (2, 0)
    assert 1.0 + k["ai_production_bonus"] == pytest.approx(1.2) and 1.0 + k["ai_gold_bonus"] == pytest.approx(1.2)
    for y in ("ai_science_bonus", "ai_culture_bonus", "ai_faith_bonus"):
        assert 1.0 + k[y] == pytest.approx(1.08)
    assert k["ai_combat_bonus"] == 1 and k["city_state_ancient_walls"] is False
    assert k["ai_classical_capital_walls"] is True
    assert k["ai_medieval_capital_walls"] is False and k["ai_medieval_free_upgrades"] is False
    targets = set(gc["calibration_targets"])
    for key in ("ai_classical_capital_walls", "ai_medieval_capital_walls", "ai_medieval_free_upgrades"):
        assert f"difficulty.KING.{key}" in targets
    assert "s12_king" in gc["_meta"] and "Difficulty_level" in gc["_meta"]["s12_king"]
    # the ladder is ordered: every AI bonus grows (or stays) from prince to deity
    rows = [gc["difficulty"][d] for d in DIFFICULTIES]
    for key in ("ai_start_warriors", "ai_start_builders", "ai_production_bonus", "ai_gold_bonus",
                "ai_science_bonus", "ai_combat_bonus"):
        vals = [r[key] for r in rows]
        assert vals == sorted(vals), key


def test_king_start_units_and_city_states() -> None:
    env = Civ6EraEnv({"stage": "classical", "difficulty": "king"})
    for seed in (0, 3):
        env.reset(seed=seed)
        w = env.world
        n = 0
        for pid in range(1, w.n_major):
            if not w.players[pid]["alive"]:
                continue
            n += 1
            types = [u["type"] for u in w.units_of(pid).values()]
            assert types.count(w.WARRIOR) == 2 and types.count(w.BUILDER) == 0 and types.count(w.SETTLER) == 0
            assert len(w.owner_alive_cities(pid)) == 1
        assert n >= 1
        for pid in range(w.n_major, w.BARB):
            for cid in w.owner_alive_cities(pid):
                assert not w.cities[cid]["walls"]


def test_king_yields_and_combat_bonus() -> None:
    env = Civ6EraEnv({"stage": "classical", "difficulty": "king"})
    env.reset(seed=1)
    w = env.world
    ai_city = next(c for c in w.cities.values() if 1 <= c["owner"] < w.n_major)
    ai_unit = next(u for u in w.units.values() if 1 <= u["owner"] < w.n_major and u["type"] == w.WARRIOR)
    king_y = w._city_yields_calc(ai_city)
    king_s = w.unit_strength(ai_unit, False, PLAYER)
    king_c = w.city_strength(ai_city)
    w.diff = load_rules(stage="classical", difficulty="PRINCE").diff
    base_y = w._city_yields_calc(ai_city)
    assert w.unit_strength(ai_unit, False, PLAYER) == pytest.approx(king_s - 1)
    assert w.city_strength(ai_city) == pytest.approx(king_c - 1)
    for k in ("prod", "gold"):
        assert king_y[k] == pytest.approx(base_y[k] * 1.2)
    for k in ("sci", "cul", "faith"):
        assert king_y[k] == pytest.approx(base_y[k] * 1.08)
    assert king_y["food"] == base_y["food"]


def test_king_switches_classical_walls_on_medieval_off(monkeypatch: pytest.MonkeyPatch) -> None:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "king"})
    env.reset(seed=0)
    w = env.world
    assert (w._ai_cls_walls, w._ai_med_walls, w._ai_med_upgrades) == (True, False, False)

    calls = {"n": 0}
    orig = World._ai_medieval_upgrades

    def spy(self: World, pid: int) -> None:
        calls["n"] += 1
        orig(self, pid)

    monkeypatch.setattr(World, "_ai_medieval_upgrades", spy)
    walled = medieval = 0
    for seed in (0, 1):
        _play_to_turn(env, seed, 66)
        w = env.world
        for c in w.cities.values():
            if 1 <= c["owner"] < w.n_major and c["capital"]:
                walled += bool(c["walls"])
                medieval += "MEDIEVAL_WALLS" in c["bld"]
    assert walled > 0  # T35 Ancient Walls are still built on KING
    assert medieval == 0  # ... but never Medieval Walls (T62)
    assert calls["n"] == 0  # ... and no free medieval upgrades


# ---------------------------------------------------------------- snapshots
def test_king_snapshot_refuses_other_difficulties(tmp_path: Path) -> None:
    king = Civ6EraEnv({"stage": "classical", "difficulty": "king"})
    _play_to_turn(king, 2, 4)
    snap = king.export_snapshot()
    assert snap["config"]["difficulty"] == "KING"
    for other in ("prince", "emperor", "deity"):
        with pytest.raises(ValueError, match="difficulty"):
            Civ6EraEnv({"stage": "classical", "difficulty": other}).load_snapshot(snap)
    same = Civ6EraEnv({"stage": "classical", "difficulty": "King"})
    same.load_snapshot(snap)
    assert same.state_hash() == king.state_hash()

    pool = SnapshotPool([snap])
    assert pool.difficulty == "KING"
    pool.check_env(same)
    with pytest.raises(ValueError, match="difficulty"):
        pool.check_env(Civ6EraEnv({"stage": "classical", "difficulty": "emperor"}))
    prince = Civ6EraEnv({"stage": "classical", "difficulty": "prince"})
    _play_to_turn(prince, 2, 4)
    with pytest.raises(ValueError, match="difficulty"):
        pool.add(prince.export_snapshot())
    path = tmp_path / "king.jsonl"
    pool.save(path)
    assert len(SnapshotPool.load(path, difficulty="king")) == 1
    with pytest.raises(ValueError, match="difficulty"):
        SnapshotPool.load(path, difficulty="deity")


# ---------------------------------------------------------------- unchanged difficulties
@pytest.mark.parametrize("key", sorted(PRE_S12_CHAINS))
def test_prince_emperor_deity_unchanged_since_s11(key: str) -> None:
    stage, difficulty, seed = key.split("/")
    assert _chain(stage, difficulty, int(seed)) == PRE_S12_CHAINS[key]


@pytest.mark.parametrize("stage", ["classical", "medieval"])
def test_deity_default_equals_explicit_deity(stage: str) -> None:
    assert _chain(stage, None, 0) == PRE_S12_CHAINS[f"{stage}/deity/0"]


def test_king_is_deterministic_and_distinct() -> None:
    a = _chain("classical", "king", 0, 200)
    assert a == _chain("classical", "KING", 0, 200)
    assert a not in {_chain("classical", d, 0, 200) for d in ("prince", "emperor", "deity")}


# ---------------------------------------------------------------- siege anatomy (diagnostic)
def test_siege_anatomy_hooks_do_not_change_the_episode() -> None:
    plain = Civ6EraEnv({"stage": "medieval", "difficulty": "king"})
    pol = builtin_policy("conquest", 8)
    obs, _ = plain.reset(seed=8)
    hashes = [plain.state_hash()]
    done = False
    while not done:
        obs, _r, term, trunc, info = plain.step(int(pol(obs)))
        hashes.append(plain.state_hash())
        done = term or trunc
    m = info["episode_metrics"]

    env = Civ6EraEnv({"stage": "medieval", "difficulty": "king"})
    rec = siege_anatomy.record_siege_anatomy(env, builtin_policy("conquest", 8), 8, policy_name="conquest")
    assert env.state_hash() == hashes[-1]
    assert rec["steps"] == len(hashes) - 1
    o = rec["outcome"]
    assert (o["won"], o["survived"], o["units_lost"], o["enemies_killed"]) == (
        m["won"], m["survived"], m["units_lost"], m["enemies_killed"])
    assert rec["diagnostic_only"] is True and rec["difficulty"] == "king"
    assert sum(rec["losses_by_cause"].values()) == o["units_lost"] == sum(rec["losses_by_killer"].values())
    assert sum(rec["units_trained"].values()) > 0 and rec["techs"]
    assert [t["turn"] for t in rec["techs"]] == sorted(t["turn"] for t in rec["techs"])
    assert rec["hits_on_ai_cities"]["melee"] + rec["hits_on_ai_cities"]["ranged"] > 0
    assert sum(1 for c in rec["captures"] if c["ai_capital"]) == o["captured_ai_capitals"]


def test_siege_anatomy_prince_capture_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "anat.json"
    assert siege_anatomy.main(["--stage", "medieval", "--seeds", "16", "--difficulties", "prince,king",
                               "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| 16 | prince | 승리" in text and "| 16 | king |" in text
    recs = json.loads(out.read_text(encoding="utf-8"))
    prince = next(r for r in recs if r["difficulty"] == "prince")
    assert prince["outcome"]["won"] and prince["outcome"]["captured_ai_capitals"] == 1
    assert any(c["ai_capital"] for c in prince["captures"])
    cap = prince["ai_capitals_attacked"][0]
    assert cap["wall_level_at_first_hit"] == 0 and cap["min_hp"] == 0
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--difficulties", "chieftain"])


def test_l2_runner_accepts_king(tmp_path: Path) -> None:
    out = tmp_path / "l2.json"
    assert l2_runner.main(["--stage", "classical", "--policy", "random", "--max-turns", "2",
                           "--difficulty", "KING", "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["difficulty"] == "king"
    l2_runner.check_public(payload)
