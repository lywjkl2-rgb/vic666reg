"""A31 legacy projection, long contact episodes and resource limits."""

import hashlib
import sys

import numpy as np
import pytest
import torch

from rl import eval_compare, ppo, run_gate, sil
from rl.log_summary import read_log
from rl.obs_layout import with_layout, with_layouts
from sim.env import Civ6EraEnv

DROP = "sil_pending_dropped_steps"


def test_old_checkpoint_under_bundle_default(tmp_path):
    base = {"stage": "ancient", "max_turns": 1}
    legacy = dict(base, obs_units_layout="legacy", obs_cities_layout="legacy")
    assert with_layout(base, "legacy") == dict(base, obs_units_layout="legacy")
    assert with_layouts(base) == legacy
    defaults = with_layouts({}, "nearest_14_10", "cap_reserve_1")
    seen = []

    def promoted(config):
        env = Civ6EraEnv(defaults | config)
        seen.append((env.obs_units_layout, env.obs_cities_layout))
        return env

    promoted(base)
    path = tmp_path / "old.pt"
    torch.save({"model": ppo.PPO().model.state_dict()}, path)
    eval_compare.evaluate_group(
        ("old", path, "greedy"),
        factory=promoted,
        config=base,
        seeds=[200000],
        temperature=1,
    )
    assert seen == [("nearest_14_10", "cap_reserve_1"), ("legacy", "legacy")]
    assert base == {"stage": "ancient", "max_turns": 1}


def test_contact_pending():
    assert sil.PENDING_BYTES == 32_000_000
    obs = {
        "action_mask": np.ones((12, 1), bool),
        "payload": np.random.default_rng(31).integers(
            256, size=(12, 1800), dtype=np.uint8
        ),
    }
    buf = sil.SILBuffer(obs)
    for _ in range(899):
        buf.observe(obs, [0] * 12, [0] * 12, [False] * 12, 0.999)
    assert 16_000_000 < buf.nbytes <= sil.PENDING_BYTES
    assert all(len(q) == 899 for q in buf.pending)
    buf.observe(obs, [0] * 12, [1] * 12, [True] * 12, 0.999)
    assert buf.pending_dropped_steps == 0
    # All positive returns reached replay, which separately evicts at 13 MB.
    assert buf.sequence == 12 * 900
    assert not any(buf.pending_bytes)
    assert 0 < buf.used <= sil.REPLAY_BYTES


# Full stdout at df110c2, normalizing only the Python executable.
@pytest.mark.parametrize(
    ("preset", "digest"),
    [
        ("gate_f", "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7"),
        ("gate_g", "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1"),
        ("gate_h", "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b"),
        # A36 raises emperor search budgets.
        ("gate_i", "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8"),
    ],
)
def test_default_dry_run(tmp_path, monkeypatch, capsys, preset, digest):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    args = ["--preset", preset, "--dry-run"]
    run_gate.main(args)
    old = capsys.readouterr().out
    assert hashlib.sha256(old.encode()).hexdigest() == digest


@pytest.mark.parametrize(
    "layouts", [("legacy", "legacy"), ("nearest_14_10", "cap_reserve_1")]
)
@pytest.mark.slow
def test_mock_memory(tmp_path, layouts):
    ppo.train(
        out=tmp_path,
        workers=6,
        envs_per_worker=2,
        steps=1024,
        updates=1,
        arch="v2",
        stage="medieval",
        eval_seeds=1,
        sil_coef=0.05,
        shaping_coef=0.05,
        obs_units_layout=layouts[0],
        obs_cities_layout=layouts[1],
        compact_log=True,
    )
    row = next(read_log(tmp_path / "train.jsonl"))
    print(
        {
            k: row[k]
            for k in (
                "worker_torch",
                "rss_bytes",
                "cuda_peak_reserved",
                "buffer_bytes",
                DROP,
            )
        }
    )
    assert (row["obs_units_layout"], row["obs_cities_layout"]) == layouts
    assert row["worker_torch"] == [False] * 6
    assert row["rollout_transitions"] == 12 * 1024 and row[DROP] == 0
    assert row["rss_bytes"] <= 4e9 and (row["cuda_peak_reserved"] or 0) <= 2.5e9
