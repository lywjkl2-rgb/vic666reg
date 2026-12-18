"""L1: Fog of War / zero information leakage."""

from __future__ import annotations

import numpy as np

from sim.env import Civ6EraEnv
from sim.world import PLAYER
from tests.sim.conftest import random_rollout


def _assert_fow(obs: dict[str, np.ndarray]) -> None:
    lm = obs["local_map"]
    unexplored = lm[:, :, 0] < 0.5
    assert np.all(lm[unexplored][:, 1:] == 0.0)
    # visible implies explored
    assert np.all(lm[:, :, 0][lm[:, :, 1] > 0.5] == 1.0)


def test_unexplored_tiles_are_zero_every_step(env: Civ6EraEnv) -> None:
    obs, _ = env.reset(seed=21)
    _assert_fow(obs)
    random_rollout(env, seed=21, on_step=lambda o, *a: _assert_fow(o))


def test_foreign_units_only_when_currently_visible(env: Civ6EraEnv) -> None:
    def on_step(obs, r, term, trunc, info):  # type: ignore[no-untyped-def]
        w = env.world
        n_vis_foreign = sum(1 for u in w.units.values() if u["owner"] != PLAYER and w.visible[u["r"], u["c"]])
        n_own = sum(1 for u in w.units.values() if u["owner"] == PLAYER)
        rows = obs["units"][obs["units_mask"]]
        foreign_rows = rows[rows[:, 1] < 0]
        assert len(foreign_rows) == min(n_vis_foreign, max(0, 24 - min(n_own, 24)))
        # foreign rows never reveal moves/charges/promotion state
        assert np.all(foreign_rows[:, [0, 12, 14, 15]] == 0.0)

    random_rollout(env, seed=8, on_step=on_step)


def test_foreign_city_private_fields_zero_and_only_known(env: Civ6EraEnv) -> None:
    def on_step(obs, r, term, trunc, info):  # type: ignore[no-untyped-def]
        rows = obs["cities"][obs["cities_mask"]]
        foreign = rows[rows[:, 1] < 0.5]
        assert np.all(foreign[:, 10:16] == 0.0)  # yields / production progress / buildings hidden
        n_known = sum(1 for cid in env.world.known_cities if cid in env.world.cities
                      and env.world.cities[cid]["owner"] != PLAYER)
        assert len(foreign) <= n_known

    random_rollout(env, seed=13, on_step=on_step)


def test_hidden_state_changes_do_not_change_observation(env: Civ6EraEnv) -> None:
    """Mutating anything outside the player's knowledge must leave obs byte-identical."""
    random_rollout(env, seed=17, n_steps=60)
    w = env.world
    before = env._build_obs()
    hidden = np.argwhere((w.explored == 0) & w.grid.onmap & w.passable[w.terrain]
                         & (w.mil < 0) & (w.civ < 0) & (w.city_at < 0) & (w.camp < 0))
    assert len(hidden) > 50
    # 1) move a barbarian camp + unit into the fog, flip terrain/feature/resources/villages there
    for r, c in hidden[:25].tolist():
        w.feature[r, c] = 1 - w.feature[r, c] if w.feature[r, c] in (0, 1) else 0
        w.hills[r, c] = 1 - w.hills[r, c]
        w.village[r, c] = 1 - w.village[r, c]
        w.resource[r, c] = 0
    r0, c0 = hidden[30].tolist()
    w.spawn_unit(w.BARB, w.WARRIOR, r0, c0, near=False, role="raider")
    w._recompute_tile_yields()
    # 2) change private AI data
    for ct in w.cities.values():
        if ct["owner"] != PLAYER:
            ct["prod"] = 3
            ct["prog"] = [99.0] * 16
            ct["food"] += 50.0
    w.rng.random(10)  # advance future RNG
    after = env._build_obs()
    for k in before:
        np.testing.assert_array_equal(before[k], after[k], err_msg=k)


def test_unrevealed_strategic_resources_hidden(env: Civ6EraEnv) -> None:
    env.reset(seed=2)
    w = env.world
    horses = next(res["id"] for res in env.rules.resources if res["key"] == "HORSES")
    w.resource[w.grid.onmap & w.passable[w.terrain]] = horses
    w._recompute_tile_yields()
    obs = env._build_obs()
    assert np.all(obs["local_map"][:, :, 10] == 0.0)
    w.p["tech_done"][env.rules.tech_by_key["ANIMAL_HUSBANDRY"]] = True
    w._recompute_tile_yields()
    obs = env._build_obs()
    explored = obs["local_map"][:, :, 0] > 0.5
    assert obs["local_map"][:, :, 10][explored].sum() > 0


def test_info_has_no_forbidden_private_keys(env: Civ6EraEnv) -> None:
    forbidden = {"map_seed", "rng_state", "ai_production_queue", "hidden_wonder_turns_left",
                 "hidden_wonder_progress", "unrevealed_tiles", "fog_unit_positions",
                 "unmet_civ_identities", "tribal_village_hidden_reward"}

    def walk(x):  # type: ignore[no-untyped-def]
        if isinstance(x, dict):
            for k, v in x.items():
                assert k not in forbidden, k
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    _, info = env.reset(seed=1)
    walk(info)
    random_rollout(env, seed=1, on_step=lambda o, r, t, tr, i: walk(i))
