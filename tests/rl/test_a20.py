"""S20 countdown provenance, public assembly filters and Gate-G."""

import json
from pathlib import Path

import pytest

from rl import log_summary, ppo, relay, run_gate
from sim import snapshot_pool
from sim.env import Civ6EraEnv

CFG = {"stage": "medieval", "difficulty": "prince"}
GEN = dict(**CFG, seed_start=1_400_003, size=1, max_seeds=1)


def test_countdown_single_pass_and_training(tmp_path, monkeypatch):
    calls = []
    play = snapshot_pool.play_to_capture_countdown

    def spy(env, policy, seed, **kwargs):
        calls.append((seed, kwargs))
        return play(env, policy, seed, **kwargs)

    monkeypatch.setattr(snapshot_pool, "play_to_capture_countdown", spy)
    relay.generate(target="capture_countdown", output_prefix=tmp_path / "cd", **GEN)
    assert calls == [(1400003, {"turns_before_capture": [1, 2, 4, 8], "max_turn": 79})]
    for k in (1, 2, 4, 8):
        (snap,) = relay.load_pool(
            tmp_path / f"cd_k{k}.jsonl", "medieval", "prince", "siege_contact"
        )
        assert snap["turn"] + snap["turns_before_capture"] == 47
        assert snap["turns_before_capture"] == k
    for invalid in (True, None, 0, -1, "4", 1.5):
        with pytest.raises(ValueError, match="turns_before_capture"):
            relay.validate([snap | {"turns_before_capture": invalid}], **CFG)

    mixed = tmp_path / "mix.jsonl"
    mixed.write_bytes(
        b"".join((tmp_path / f"cd_k{k}.jsonl").read_bytes() for k in [4, 1, 4])
    )
    out = tmp_path / "train"
    ppo.train(
        factory=Civ6EraEnv,
        workers=1,
        updates=1,
        steps=64,
        eval_seeds=1,
        relay_pool=mixed,
        relay_max_turns=1,
        out=out,
        mode="sparse",
        **CFG,
    )
    rows = list(log_summary.read_log(out / "train.jsonl"))
    assert rows[0]["relay_pool_countdowns"] == [[1, 4]]
    assert rows[0]["relay_pool_modes"] == ["siege_contact"]
    assert "mix (k=1,4)" in log_summary.summarize(rows)


@pytest.mark.parametrize("spec", ["", "1,", "-1", "1,0", "1,1", "2.5", "one"])
def test_countdown_rejects_invalid_list(tmp_path, spec):
    with pytest.raises(ValueError, match="positive integers"):
        relay.generate(
            target="capture_countdown",
            turns_before_capture=spec,
            output_prefix=tmp_path / "cd",
            **GEN,
        )


def test_countdown_seed_limit(tmp_path, monkeypatch):
    seen = []

    def miss(env, policy, seed, **kwargs):
        seen.append(seed)
        return {}

    monkeypatch.setattr(snapshot_pool, "play_to_capture_countdown", miss)
    for limit, expected in [(None, 200), (3, 3)]:
        seen.clear()
        with pytest.raises(RuntimeError, match="Not enough"):
            relay.generate(
                target="capture_countdown",
                output_prefix=tmp_path / "cd",
                size=1,
                max_seeds=limit,
                **CFG,
            )
        assert len(seen) == expected


def test_assembly_and_legacy_bytes(tmp_path):
    for name, kwargs in [
        ("default", {}),
        ("explicit", {"min_units": 2, "max_dist": 3}),
        ("assembly", {"min_units": 4, "max_dist": 2}),
    ]:
        path = tmp_path / f"{name}.jsonl"
        relay.generate(path, target="siege_contact", **kwargs, **GEN)
        relay.generate(
            output_prefix=tmp_path / name, ladder_bands="none", **kwargs, **GEN
        )
        assert path.read_bytes() == (tmp_path / f"{name}_contact.jsonl").read_bytes()
    default = (tmp_path / "default.jsonl").read_bytes()
    assert default == (tmp_path / "explicit.jsonl").read_bytes()
    assert default != (tmp_path / "assembly.jsonl").read_bytes()


def test_gate_g_dry_run_partial_outputs(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    Path("runs").mkdir()
    Path("runs/g20_tr_cd_k2.jsonl").write_text("{}")
    Path("runs/c15_tr_contact.jsonl").write_text("{}")
    run_gate.main(
        [
            "--preset",
            "gate_g",
            "--dry-run",
            "--shaping-coef",
            "0.05",
            "--sil-balance-pools",
        ]
    )
    text = capsys.readouterr().out
    assert "--turns-before-capture 1,4,8 --output-prefix runs/g20_tr_cd" in text
    assert "--turns-before-capture 1,2,4,8 --output-prefix runs/g20_va_cd" in text
    assert any(
        line.startswith("SKIP") and "c15_tr_contact.jsonl" in line
        for line in text.splitlines()
    )
    assert text.count("--min-units 4 --max-dist 2") == 2
    assert text.count("--sil-balance-pools --shaping-coef 0.05") == 6
    assert text.count("--relay-pool-weights 0.80,0.20") == 5
    assert not Path("runs/gate_logs").exists()


@pytest.mark.parametrize(
    "wins,drop,stop", [(24, None, "k1"), (25, "k4", "k4"), (25, None, None)]
)
def test_gate_g_thresholds(monkeypatch, tmp_path, capsys, wins, drop, stop):
    monkeypatch.chdir(tmp_path)
    steps = run_gate.gate_g()
    for step in steps[:6]:
        for p in run_gate.relay_outputs(step["args"], False):
            p.parent.mkdir(exist_ok=True)
            p.write_text("{}")
    prior = None
    prior_weights = None
    for step, (label, limit, score) in zip(
        steps[6:],
        [
            ("k1", 4, 0.50),
            ("k2", 6, 0.50),
            ("k4", 10, 0.45),
            ("k8", 16, 0.40),
            ("assembly", 22, 0.25),
            ("contact", 30, 0.1875),
        ],
        strict=True,
    ):
        args = step["args"]
        assert step["min_best_fitness"] == score
        assert run_gate.option(args, "--relay-max-turns") == str(limit)
        pools = run_gate.option(args, "--relay-pool").split(",")
        if prior:
            assert pools[1:] == [prior]
            assert run_gate.option(args, "--init-weights") == prior_weights
        prior = pools[0]
        out = Path(run_gate.option(args, "--out"))
        prior_weights = (out / "best_ppo.pt").as_posix()
        out.mkdir()
        row = {
            "iteration": 35,
            "rollout_pool_conquests": {"0": wins if label == "k1" else 0, "1": 100},
            "rollout_pool_sustained_conquests": {"1": 7},
            "rollout_pool_hp_delta_count": {"0": 17},
            "best_ppo_fitness": score - (0.001 if label == drop else 0),
        }
        (out / "train.jsonl").write_text(json.dumps(row))
    monkeypatch.setattr(
        run_gate, "run_child", lambda *a: pytest.fail("completed steps should skip")
    )
    run_gate.main(["--preset", "gate_g", "--no-keep-awake"])
    text = capsys.readouterr().out
    assert "sustained | hp_delta_count" in text and '{"1": 7} | {"0": 17}' in text
    if stop:
        assert f"STOP g20_{stop}" in text and run_gate.UNSEEN in text
    else:
        assert "STOP" not in text and text.count(run_gate.PASS) == 12
