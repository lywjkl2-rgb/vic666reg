"""A16 multi-pool mixture, S15 disjoint HP bands, and --max-seeds tests."""

import json

import numpy as np
import pytest

from rl.ppo import train
from rl.relay import (
    generate,
    load_pool,
    parse_pool_weights,
    parse_relay_pools,
    pool_digest,
)
from rl.vec_env import RelayEnv, SyncVecEnv
from sim.env import Civ6EraEnv
from sim.snapshot_pool import siege_contact

CFG = {"stage": "medieval", "difficulty": "prince"}


class _TurnDummy:
    def __init__(self, tag=None):
        self.tag = tag
        self.turn = 1

    def load_snapshot(self, snap):
        self.turn = snap["turn"]
        self.tag = snap["tag"]
        return self.obs(), {"tag": self.tag}

    def reset(self, *, seed):
        self.turn = 1
        self.tag = "fresh"
        return self.obs(), {"tag": self.tag}

    def obs(self):
        return {
            "global": np.array([self.turn], np.float32),
            "action_mask": np.ones(1, bool),
        }

    def step(self, action):
        self.turn += 1
        return self.obs(), 0.0, False, False, {"turn": self.turn}


class _TagPool:
    def __init__(self, tag):
        self.tag = tag

    def sample(self, rng):
        return {"turn": 31, "tag": self.tag}


@pytest.fixture(scope="module")
def bands(tmp_path_factory):
    prefix = tmp_path_factory.mktemp("bands") / "prince"
    generate(
        output_prefix=prefix,
        ladder_bands="0:25,25:50,50:100,none",
        size=1,
        seed_start=1400005,
        **CFG,
    )
    return prefix


def test_parse_pools_and_weights(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("a\n")
    b.write_text("b\n")
    assert parse_relay_pools(None) == []
    assert parse_relay_pools(a) == [a]
    assert parse_relay_pools(f"{a},{b}") == [a, b]
    assert parse_pool_weights(None, 0) is None
    assert parse_pool_weights(None, 2) == [0.5, 0.5]
    assert parse_pool_weights("3,1", 2) == [0.75, 0.25]
    assert pool_digest(a) == pool_digest([a])
    assert pool_digest([a, b]) != pool_digest([b, a])
    with pytest.raises(ValueError):
        parse_pool_weights("1", 0)
    with pytest.raises(ValueError):
        parse_pool_weights("0.5", 2)
    with pytest.raises(ValueError):
        parse_pool_weights("-1,2", 2)
    with pytest.raises(ValueError):
        parse_pool_weights("0,0", 2)
    with pytest.raises(ValueError):
        parse_relay_pools(f"{a},")


def test_relay_env_mixture_weights_and_determinism():
    env1 = RelayEnv(_TurnDummy(), [_TagPool("A"), _TagPool("B")], weights="0.75,0.25")
    env2 = RelayEnv(_TurnDummy(), [_TagPool("A"), _TagPool("B")], weights=[3.0, 1.0])
    seq1 = [env1.reset(seed=1000 + i)[1]["tag"] for i in range(200)]
    seq2 = [env2.reset(seed=1000 + i)[1]["tag"] for i in range(200)]
    assert seq1 == seq2
    frac_a = seq1.count("A") / len(seq1)
    assert 0.65 <= frac_a <= 0.85


def test_ladder_bands_and_min_known_hp(bands, tmp_path):
    b0_25 = load_pool(f"{bands}_b0_25.jsonl", "medieval", "prince", "siege_contact")
    b25_50 = load_pool(f"{bands}_b25_50.jsonl", "medieval", "prince", "siege_contact")
    b50_100 = load_pool(
        f"{bands}_b50_100.jsonl", "medieval", "prince", "siege_contact"
    )
    contact = load_pool(
        f"{bands}_contact.jsonl", "medieval", "prince", "siege_contact"
    )
    assert len(b0_25) == len(b25_50) == len(b50_100) == len(contact) == 1
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", "max_turns": 80})
    for pool, lo, hi in [(b0_25, 0, 25), (b25_50, 25, 50), (b50_100, 50, 100)]:
        env.load_snapshot(pool.snaps[0])
        assert siege_contact(env.world, min_known_hp=lo, max_known_hp=hi) is not None
    single = tmp_path / "single_25_50.jsonl"
    generate(
        output=single,
        target="siege_contact",
        min_known_hp=25,
        max_known_hp=50,
        size=1,
        seed_start=1400005,
        **CFG,
    )
    assert single.read_bytes() == bands.with_name("prince_b25_50.jsonl").read_bytes()
    with pytest.raises(ValueError):
        generate(
            output=tmp_path / "bad.jsonl",
            target="siege_contact",
            min_known_hp=50,
            max_known_hp=25,
            size=1,
            seed_start=1400005,
            **CFG,
        )
    with pytest.raises(ValueError):
        generate(
            output_prefix=tmp_path / "bad2",
            ladder_hp="25",
            ladder_bands="0:25",
            **CFG,
        )
    with pytest.raises(ValueError):
        generate(
            output_prefix=tmp_path / "bad3",
            ladder_bands="50:25",
            **CFG,
        )


def test_max_seeds_guard(tmp_path):
    with pytest.raises(ValueError, match="max_seeds"):
        generate(
            output=tmp_path / "too_small.jsonl",
            target="siege_contact",
            size=2,
            max_seeds=1,
            seed_start=1400000,
            **CFG,
        )
    with pytest.raises(RuntimeError, match="Not enough games"):
        generate(
            output=tmp_path / "tight.jsonl",
            target="siege_contact",
            policies="classic",
            max_known_hp=25,
            size=1,
            max_seeds=1,
            seed_start=1400003,
            **CFG,
        )


def test_mixed_pool_train_resume_and_difficulty_guard(bands, tmp_path):
    p1 = bands.with_name("prince_b50_100.jsonl")
    p2 = bands.with_name("prince_b0_25.jsonl")
    mixed = f"{p1},{p2}"
    out = tmp_path / "run"
    params = dict(
        factory=Civ6EraEnv,
        workers=1,
        steps=64,
        updates=1,
        eval_seeds=1,
        relay_pool=mixed,
        relay_pool_weights="0.75,0.25",
        eval_relay_pool=p1,
        relay_max_turns=1,
        out=out,
        **CFG,
    )
    train(**params)
    train(**params, resume=True)
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["relay_pools"] == [str(p1), str(p2)]
        assert row["relay_pool_weights"] == [0.75, 0.25]
        assert row["relay_sha256"] == pool_digest([p1, p2])
        assert row["eval_relay_seed_overlap"] == 1
        assert row["worker_torch"] == [False]
    with pytest.raises(ValueError, match="Resume"):
        train(**(params | {"relay_pool_weights": "0.5,0.5"}), resume=True)
    with pytest.raises(ValueError, match="Resume"):
        train(**(params | {"relay_pool": f"{p2},{p1}"}), resume=True)
    with pytest.raises(ValueError, match="difficulty"):
        SyncVecEnv(
            Civ6EraEnv,
            {"stage": "medieval", "difficulty": "king", "max_turns": 80},
            n=1,
            relay_pool=mixed,
            relay_pool_weights="0.75,0.25",
        )
