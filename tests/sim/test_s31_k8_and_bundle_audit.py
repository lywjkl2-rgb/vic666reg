"""Read-only countdown diagnostics, projection limits and pinned default trajectories."""

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import PH_CITY, Civ6EraEnv
from sim.obs_audit import baseline_scores, stage_fingerprint
from sim.random_agent import VICRandomPolicy
from sim.siege_anatomy import countdown_panel, countdown_trial, summarize_countdown
from sim.snapshot_pool import dumps, play_to_capture_countdown
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS


@pytest.mark.parametrize("stage", DEITY_FINGERPRINTS)
def test_default_fingerprint(stage):
    env = Civ6EraEnv({"stage": stage})
    assert env.obs_units_layout == env.obs_cities_layout == "legacy"
    assert {"obs_units_layout", "obs_cities_layout"}.isdisjoint(env.config)
    n, expected = DEITY_FINGERPRINTS[stage]
    assert stage_fingerprint(stage, n) == expected


def test_countdown_does_not_change_public_trajectory():
    cfg = {"stage": "medieval", "difficulty": "prince"}
    ref, audit = Civ6EraEnv(cfg), Civ6EraEnv(cfg)
    meta = {}
    snap = play_to_capture_countdown(ref, VICClassicConquestPolicy().select_action, 1_400_003,
                                     turns_before_capture=(8,), info=meta)[8]
    before = dumps(snap)

    def trial():
        obs, _info = ref.load_snapshot(snap)
        policy = VICRandomPolicy(42)
        actions = []

        def choose(public):
            nonlocal obs
            assert public.keys() == obs.keys()
            for key in public:
                np.testing.assert_array_equal(public[key], obs[key])
            a = policy.select_action(public)
            actions.append(a)
            obs, *_ = ref.step(a)
            return a

        row = countdown_trial(audit, snap, meta["city_id"], choose, 2)
        assert row["decisions"] == len(actions) > 0
        assert audit.state_hash() == ref.state_hash()
        assert dumps(snap) == before
        return row

    assert trial() == trial()


def test_lost_target_is_not_a_zero_or_an_episode_cutoff():
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    meta = {}
    seed = 4_100_051
    snap = play_to_capture_countdown(env, VICClassicConquestPolicy().select_action, seed,
                                     turns_before_capture=(8,), info=meta)[8]
    row = countdown_trial(env, snap, meta["city_id"], VICRandomPolicy(seed).select_action, 16)
    assert row["hp_drop"] is None and not row["fell"]
    assert row["episode_turns"] > row["turns_played"]
    assert env.done or row["episode_turns"] >= 16


def test_paired_starts():
    rows = countdown_panel(1, 1_400_003, 1)
    assert len(rows) == 12
    assert {r["city_id"] for r in rows} == {rows[0]["city_id"]}
    assert {r["turn"] + r["k"] for r in rows} == {47}
    assert {(r["k"], r["horizon"]) for r in rows} == {(4, 10), (6, 13), (8, 16), (8, 24)}
    assert all(r["player_hits"] == 0 for r in rows if r["policy"] == "wait")
    panel = summarize_countdown(rows)
    assert len(panel) == len(rows)
    for r in rows:
        group = panel[f"k{r['k']}/{r['horizon']}/{r['policy']}"]
        assert group["steps_p90"] == group["steps_median"] == r["decisions"]
        assert group["wins"] == int(r["won"])
        assert group["drop_median"] == (None if r["won"] else r["hp_drop"])
        assert group["zero"] == int(not r["won"] and r["hp_drop"] == 0)


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("own", range(5, 10))
def test_many_city_cut(own, known):
    # Synthetic observation fixtures only. Vary the active city and the camera.
    envs = []
    for layout in ("legacy", "cap_reserve_1"):
        env = Civ6EraEnv({"stage": "medieval", "obs_cities_layout": layout})
        env.reset(seed=0)
        w = env.world
        for i in range(own):
            w.found_city(0, 8, 8 + 5 * i)
        w.known_cities.clear()
        for cid, city in w.cities.items():
            if city["owner"] >= w.n_major or (known and city["owner"] == 1):
                w.known_cities[cid] = {**city, "def": 20}
        env.phase = PH_CITY
        envs.append(env)
    for i in range(own):
        counts = []
        for env in envs:
            env.active_city = env.world.owner_alive_cities(0)[i]
            cities, mask = env._obs_cities(8, 8 + 5 * i)
            assert mask.all() and cities[0, 0] == 1
            counts.append(int(cities[:, 1].sum()))
        assert counts == [min(own, 8), min(own, 7 if known else 8)]


def test_baseline_legacy_default():
    args = {"seeds": [0], "stage": "ancient"}
    result = baseline_scores(**args)
    assert result == baseline_scores(**args, obs_cities_layout="legacy")
    for score in result.values():
        assert score["survived"] == int(score["rows"][0]["survived"])
