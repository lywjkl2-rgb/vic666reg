"""L1: S13 -- reverse-curriculum ``siege_contact`` snapshots (CONTRACT v0.3.2 §5.4), the siege anatomy CLI,
and the deity fingerprints.

- ``play_to_siege_contact``: at war, a *known* (public memory) AI capital, >= min_units own combat units
  within max_dist; the first such decision point; ``None`` when the episode ends / passes ``max_turn``
- the contact test reads public information only (hidden AI units / true city owners do not matter)
- ``relay_mode`` is serialised, kept by ``SnapshotPool`` and checked; ``load_snapshot`` ignores it
- a restored ``siege_contact`` snapshot replays 100 steps bit for bit
- ``sim.siege_anatomy`` hooks leave every step's observation bytes unchanged; CLI ``--difficulty``/``--summary``
- the 90 deity fingerprints (ancient 40, classical 30, medieval 20) equal the stored pre-S13 digests
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicPolicy
from sim import siege_anatomy
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.hexgrid import dist
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import builtin_policy
from sim.snapshot_pool import (
    RELAY_MODE_SIEGE_CONTACT,
    SnapshotPool,
    play_to_era_relay,
    play_to_siege_contact,
    siege_contact,
    snapshot_relay_mode,
)
from sim.world import PLAYER

TRAIN_SEED = 1_000_007  # prince / medieval: contact on T23 with VICClassicConquestPolicy
CONTACT_SEEDS = (1_000_002, 1_000_005, 1_000_007)

# sha256(json.dumps(sorted({"random-<s>"|"classic-<s>": per-episode fingerprint}.items())))[:24], pre-S13 main
DEITY_FINGERPRINTS = {
    "ancient": (20, "522adbe59994506f4e863abd"),
    "classical": (15, "4c70e4350cc987b356eb48ee"),
    "medieval": (10, "8df6b35e20d7fa73cd062995"),  # S16 🔄 v0.3.5 MEDIEVAL_WALLS 200 / 220 (was a6db0673082f9a3b1df9a870)
}


def _contact(seed: int = TRAIN_SEED, difficulty: str = "prince", **kw: Any) -> tuple[Civ6EraEnv, dict[str, Any]]:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})
    snap = play_to_siege_contact(env, builtin_policy("conquest", seed), seed, **kw)
    assert snap is not None
    return env, snap


def _hash_run(env: Civ6EraEnv, obs: dict[str, np.ndarray], steps: int, pol_seed: int = 0) -> list[str]:
    pol = VICRandomPolicy(pol_seed)
    out = [env.state_hash()]
    for _ in range(steps):
        if env.done:
            break
        obs, *_ = env.step(pol.select_action(obs))
        out.append(env.state_hash())
    return out


# ---------------------------------------------------------------- contact conditions
@pytest.mark.parametrize("seed", CONTACT_SEEDS)
def test_contact_snapshot_meets_the_contract(seed: int) -> None:
    env, snap = _contact(seed)
    assert snap["relay_mode"] == RELAY_MODE_SIEGE_CONTACT and snapshot_relay_mode(snap) == "siege_contact"
    assert snap["seed"] == seed and snap["config"]["stage"] == "medieval" and snap["config"]["difficulty"] == "PRINCE"
    assert 1 <= snap["turn"] < snap["config"]["max_turns"] and not snap["decision"]["done"]
    w = env.world
    hit = siege_contact(w)
    assert hit is not None
    pid = hit["target"]
    assert 1 <= pid < w.n_major and w.players[pid]["at_war"] and w.players[pid]["met"]
    kc = w.known_cities[hit["city_id"]]  # the player's own memory of the capital (public)
    assert kc["capital"] and kc["owner"] == pid and (kc["r"], kc["c"]) == (hit["r"], hit["c"])
    near = [u for u in w.units_of(PLAYER).values()
            if w.is_combat(u["type"]) and dist(u["r"], u["c"], kc["r"], kc["c"]) <= 3]
    assert len(near) == hit["units"] >= 2
    # the snapshot is that same state
    other = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    other.load_snapshot(snap)
    assert other.state_hash() == env.state_hash()


def test_contact_is_the_first_decision_point() -> None:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    pol = builtin_policy("conquest", TRAIN_SEED)
    obs, _ = env.reset(seed=TRAIN_SEED)
    while siege_contact(env.world) is None:
        assert not env.done
        obs, *_ = env.step(int(pol(obs)))
    first = env.state_hash()
    _, snap = _contact()
    restored = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    restored.load_snapshot(snap)
    assert restored.state_hash() == first


def test_contact_thresholds_and_none() -> None:
    _, snap2 = _contact()
    _, snap4 = _contact(min_units=4, max_dist=4)
    assert snap4["turn"] >= snap2["turn"]
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    assert play_to_siege_contact(env, builtin_policy("conquest", TRAIN_SEED), TRAIN_SEED, max_turn=5) is None
    assert env.world.turn <= 6
    # a policy that never declares war never makes contact; the episode ends -> None
    calm = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", "max_turns": 25})
    assert play_to_siege_contact(calm, VICClassicPolicy().select_action, TRAIN_SEED) is None
    assert calm.done


def test_contact_reads_public_information_only() -> None:
    env, _snap = _contact()
    w = env.world
    hit = siege_contact(w)
    assert hit is not None
    # hidden state the player cannot see: remove every AI unit, hand the real capital to someone else
    w2 = copy.deepcopy(w)
    for uid in [u for u, x in w2.units.items() if x["owner"] != PLAYER]:
        del w2.units[uid]
    w2.uidx = {PLAYER: w2.uidx[PLAYER]}
    w2.cities[hit["city_id"]]["owner"] = w2.BARB
    w2.cities[hit["city_id"]]["capital"] = False
    assert siege_contact(w2) == hit
    # public memory removed -> no contact (the true capital is not consulted)
    w3 = copy.deepcopy(w)
    w3.known_cities = {}
    assert siege_contact(w3) is None
    # not at war (public diplomatic state) -> no contact
    w4 = copy.deepcopy(w)
    for pid in range(1, w4.n_major):
        w4.players[pid]["at_war"] = False
    assert siege_contact(w4) is None


def test_max_known_hp_tightens_on_public_memory() -> None:
    _, loose = _contact(1_000_005)
    env, tight = _contact(1_000_005, max_known_hp=50)
    assert tight["turn"] >= loose["turn"] and tight["relay_mode"] == "siege_contact"
    hit = siege_contact(env.world, max_known_hp=50)
    assert hit is not None and env.world.known_cities[hit["city_id"]]["hp"] <= 50
    w2 = copy.deepcopy(env.world)
    w2.known_cities[hit["city_id"]]["hp"] = 51  # only the remembered (public) HP is consulted
    assert siege_contact(w2, max_known_hp=50) is None or siege_contact(w2, max_known_hp=50)["city_id"] != hit["city_id"]


def test_random_play_reaches_plus_one_from_a_near_capture_snapshot() -> None:
    """The reverse-curriculum sanity check of S13 §4 on one fixed snapshot: uniform-random play wins."""
    env, snap = _contact(1_000_005, max_known_hp=50)
    rewards = []
    for j in (3, 8, 0):
        obs, _ = env.load_snapshot(snap)
        pol = VICRandomPolicy(j)
        done = False
        steps = 0
        while not done:
            obs, r, te, tr, info = env.step(pol.select_action(obs))
            steps += 1
            done = te or tr
        rewards.append((r, steps, info["episode_metrics"]["captured_ai_capitals"]))
    assert rewards[0][0] == 1.0 and rewards[1][0] == 1.0
    assert rewards[0][2] == 1 and rewards[0][1] < 50


# ---------------------------------------------------------------- serialisation & pools
def test_relay_mode_round_trip_and_pool_checks(tmp_path: Path) -> None:
    env, snap = _contact()
    era_env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    era = play_to_era_relay(era_env, builtin_policy("classic", 1_000_001), 1_000_001, target_era=2)
    assert era is not None and "relay_mode" not in era and snapshot_relay_mode(era) == "era"

    pool = SnapshotPool([snap])
    assert (pool.difficulty, pool.relay_mode) == ("PRINCE", "siege_contact")
    with pytest.raises(ValueError, match="relay_mode"):
        pool.add(era)
    with pytest.raises(ValueError, match="relay_mode"):
        SnapshotPool([era, snap])
    path = tmp_path / "contact.jsonl"
    pool.save(path)
    back = SnapshotPool.load(path, difficulty="prince", relay_mode="siege_contact")
    assert back.relay_mode == "siege_contact" and back.snaps[0] == json.loads(json.dumps(snap))
    with pytest.raises(ValueError, match="relay_mode"):
        SnapshotPool.load(path, relay_mode="era")
    back.check_env(env)
    with pytest.raises(ValueError, match="difficulty"):
        back.check_env(Civ6EraEnv({"stage": "medieval", "difficulty": "king"}))
    bad = dict(snap, relay_mode="teleport")
    with pytest.raises(ValueError, match="relay_mode"):
        snapshot_relay_mode(bad)
    with pytest.raises(ValueError, match="difficulty"):
        Civ6EraEnv({"stage": "medieval", "difficulty": "deity"}).load_snapshot(snap)


def test_restored_contact_snapshot_replays_100_steps() -> None:
    env, snap = _contact()
    a = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    b = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    obs_a, _ = a.load_snapshot(json.loads(json.dumps(snap)))
    obs_b, _ = b.load_snapshot(snap)
    for k in obs_a:
        assert obs_a[k].tobytes() == obs_b[k].tobytes()
    ha = _hash_run(a, obs_a, 100)
    hb = _hash_run(b, obs_b, 100)
    assert ha == hb and len(ha) > 50
    # ... and the uninterrupted original game, continued from the contact point, gives the same chain
    live = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    pol = builtin_policy("conquest", TRAIN_SEED)
    obs, _ = live.reset(seed=TRAIN_SEED)
    while siege_contact(live.world) is None:
        obs, *_ = live.step(int(pol(obs)))
    assert live.state_hash() == env.state_hash()
    for k in obs:
        assert obs[k].tobytes() == obs_a[k].tobytes()
    assert _hash_run(live, obs, 100) == ha


# ---------------------------------------------------------------- siege anatomy
def _fingerprint_steps(env: Civ6EraEnv, seed: int, with_hooks: bool) -> list[str]:
    pol = builtin_policy("conquest", seed)
    obs, _ = env.reset(seed=seed)
    if with_hooks:
        siege_anatomy._Recorder(env.world)
    out = []
    done = False
    while not done:
        h = hashlib.sha256()
        for key in sorted(obs):
            h.update(np.ascontiguousarray(obs[key]).tobytes())
        a = int(pol(obs))
        obs, r, te, tr, info = env.step(a)
        h.update(json.dumps([a, r, te, tr, info["turn"]]).encode())
        h.update(env.state_hash().encode())
        out.append(h.hexdigest())
        done = te or tr
    return out


def test_siege_anatomy_hooks_keep_every_step_identical() -> None:
    plain = _fingerprint_steps(Civ6EraEnv({"stage": "medieval", "difficulty": "prince"}), 16, False)
    hooked = _fingerprint_steps(Civ6EraEnv({"stage": "medieval", "difficulty": "prince"}), 16, True)
    assert plain == hooked and len(plain) > 100


def test_siege_anatomy_cli_single_difficulty_and_summary(tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "anat.json"
    assert siege_anatomy.main(["--stage", "medieval", "--difficulty", "prince", "--policy", "conquest",
                               "--seeds", "16:18", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| 16 | prince | 승리" in text and "| prince | 2 | 1 (50.0%)" in text
    recs = json.loads(out.read_text(encoding="utf-8"))
    assert [r["seed"] for r in recs] == [16, 17] and all(r["diagnostic_only"] for r in recs)
    assert recs[0]["outcome"]["reward"] == 1.0

    assert siege_anatomy.main(["--stage", "medieval", "--difficulties", "prince,king", "--seeds", "16",
                               "--summary"]) == 0
    text = capsys.readouterr().out
    assert "| 16 |" not in text and "| king | 1 | 0 (0.0%)" in text
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--difficulty", "prince", "--difficulties", "king"])


def test_fisher_exact_two_sided() -> None:
    f = siege_anatomy.fisher_exact_two_sided
    assert f(9, 30, 0, 30) == pytest.approx(0.0019, abs=1e-4)
    assert f(9, 30, 4, 30) == pytest.approx(0.2092, abs=1e-4)
    assert f(3, 30, 0, 30) == pytest.approx(0.2373, abs=1e-4)
    assert f(5, 10, 5, 10) == pytest.approx(1.0)
    rows = siege_anatomy.summarize_anatomy([
        {"difficulty": d, "seed": s, "outcome": {"captured_ai_capitals": int(d == "prince" and s < 3),
                                                  "reward": 1.0 if (d == "prince" and s < 3) else 0.0,
                                                  "survived": True, "units_lost": 1},
         "hits_on_ai_cities": {"melee_ram_breach": 0}, "wall_damage_dealt": 0}
        for d in ("king", "prince") for s in range(10)])
    assert [r["difficulty"] for r in rows] == ["prince", "king"]
    assert rows[0]["capital_conquests"] == 3 and rows[0]["mean_reward"] == 0.3
    assert rows[1]["fisher_p_vs_easier"] == pytest.approx(f(3, 10, 0, 10), abs=1e-4)


# ---------------------------------------------------------------- deity 90/90
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    env = Civ6EraEnv({"stage": stage, **LEGACY_OBS_LAYOUTS})  # S33: pinned pre-v0.4 fingerprints
    out = {}
    for name in ("random", "classic"):
        for s in range(n):
            pol = VICRandomPolicy(s) if name == "random" else VICClassicPolicy()
            obs, info = env.reset(seed=s)
            h = hashlib.sha256()
            done = False
            k = 0
            while not done:
                for key in sorted(obs):
                    h.update(np.ascontiguousarray(obs[key]).tobytes())
                a = pol.select_action(obs)
                obs, r, t, tr, info = env.step(a)
                h.update(json.dumps([a, r, t, tr, info["turn"], info["l2_turn_summaries"]], sort_keys=True).encode())
                k += 1
                if k % 50 == 0:
                    h.update(env.state_hash().encode())
                done = t or tr
            h.update(env.state_hash().encode())
            h.update(json.dumps(info["episode_metrics"], sort_keys=True).encode())
            h.update(json.dumps(info["behavior_descriptor"]).encode())
            out[f"{name}-{s}"] = h.hexdigest()
    assert len(out) == 2 * n
    assert hashlib.sha256(json.dumps(sorted(out.items())).encode()).hexdigest()[:24] == want
