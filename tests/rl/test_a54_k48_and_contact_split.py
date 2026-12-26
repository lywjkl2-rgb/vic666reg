"""Gate T120 extension and public start-state diagnostics."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rl import relay, run_gate, tactical_eval
from rl.ppo import PPO
from rl.run_gate import option
from sim.replay_inspector import forbidden_keys_in

T120 = ["--preset", "gate_t120", "--arch", "v8"]
B1 = [
    "--continue-after-capital",
    "--victory-capitals",
    "1",
    "--timeout-reward-mode",
    "yield_gap",
    "--conquest-edge-fixes",
    "--rome-capture-effects",
]
B5 = [
    "--obs-cities-columns",
    "20",
    "--peace-treaty",
    "--loyalty",
    "--amenities",
    "--war-weariness",
    "--ai-noncapital-walls",
]


@pytest.fixture
def dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")

    def run(*args):
        run_gate.main([*args, "--dry-run"])
        return capsys.readouterr().out

    return run


def test_a53_stdout(dry_run):
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        assert (
            hashlib.sha256(dry_run("--preset", preset).encode()).hexdigest() == digest
        )
    for flags, digest in [
        ([], "0037199bae9591aee18eb248cb84343966627f940c2233ac337b0e03ddcc353a"),
        (B5, "046d226ce35b6820918c9375b29ccf0fb98e0e27577f713fe02299efe1b8c9db"),
    ]:
        out = dry_run(
            *T120,
            *B1,
            *flags,
            "--relay-jobs",
            "4",
            "--post-eval",
            "--stop-on-gate-pass",
        )
        # A53 hashes use Windows paths only in the post-eval preview.
        plan, marker, preview = out.partition("POST-EVAL preview")
        out = plan + marker + preview.replace("/", "\\")
        assert hashlib.sha256(out.encode()).hexdigest() == digest


def commands(out):
    return [line.split() for line in out.splitlines() if line.startswith("RUN ")]


def test_k48_plan(dry_run):
    args = [*T120, *B1, *B5, "--include-k48", "--stop-on-gate-pass"]
    tr, va, *stages = commands(dry_run(*args))
    for cmd in (tr, va):
        assert option(cmd, "--target") == "capture_countdown"
        assert option(cmd, "--turns-before-capture") == "8,16,24,36,48"
        assert option(cmd, "--max-seeds") == "1500"
    assert [option(c, "--out") for c in stages] == [
        f"runs/t120_k{k}" for k in (8, 16, 24, 36, 48)
    ]
    last = stages[-1]
    assert option(last, "--init-weights") == "runs/t120_k36/best_ppo.pt"
    assert (
        option(last, "--relay-pool")
        == "runs/t120_tr_cd_k48.jsonl,runs/t120_tr_cd_k36.jsonl"
    )
    assert option(last, "--relay-pool-weights") == "0.80,0.20"
    assert option(last, "--eval-relay-pool") == "runs/t120_va_cd_k48.jsonl"
    assert option(last, "--relay-ratio") == "1.0"
    assert option(last, "--relay-max-turns") == "96"
    assert option(last, "--stop-best-fitness") == "0.15"
    for cmd in (tr, va, last):
        assert option(cmd, "--max-turns") == "120"
        assert option(cmd, "--obs-cities-columns") == "20"
        assert "--war-weariness" in cmd and "--include-k48" not in cmd


def test_k48_start_and_partial_pools(dry_run):
    args = [
        *T120,
        "--include-k48",
        "--train-size",
        "128",
        "--val-size",
        "64",
        "--start-from-step",
        "t120_k48",
        "--init-weights",
        "b5_k36.pt",
    ]
    with pytest.raises(ValueError, match="previous checkpoint"):
        dry_run(*args)
    Path("b5_k36.pt").touch()
    tr, va, ppo = commands(dry_run(*args))
    assert [option(c, "--max-seeds") for c in (tr, va)] == ["3840", "1920"]
    assert option(ppo, "--out") == "runs/t120_s128_v64_k48"
    assert option(ppo, "--init-weights") == "b5_k36.pt"
    Path("runs").mkdir()
    for split in ("tr", "va"):
        for k in (8, 16, 24, 36):
            Path(f"runs/t120_s128_v64_{split}_cd_k{k}.jsonl").touch()
    tr, va, last = commands(dry_run(*args))
    assert last == ppo
    assert all(option(c, "--turns-before-capture") == "48" for c in (tr, va))


def test_reject_k48(dry_run, capsys):
    for source in [["--preset", "gate_" + x] for x in "fghi"] + [
        ["--config", "missing.json"]
    ]:
        with pytest.raises(SystemExit) as exc:
            dry_run(*source, "--include-k48")
        assert (
            exc.value.code == 2 and "--include-k48 requires" in capsys.readouterr().err
        )
    with pytest.raises(ValueError, match="Unknown"):
        dry_run(*T120, "--start-from-step", "t120_k48")
    with pytest.raises(ValueError, match="overlaps"):
        dry_run(*T120, "--include-k48", "--train-size", "3334")


def assert_partitions(row):
    groups = row["subgroups"]
    for a, b in (("pre_contact", "post_contact"), ("pre_war", "at_war")):
        assert groups[a]["n"] + groups[b]["n"] == row["runs"]
        assert groups[a]["won"] + groups[b]["won"] == row["won"]


def test_first_public_observation_only():
    class Guard:
        @property
        def world(self):
            raise AssertionError("Private state read")

    def episode(met, war, won, actions):
        def rollout(env, snap, act, cid, limit):
            g = np.zeros(32, dtype=np.float32)
            g[19], g[24] = met / 7, war / 7
            obs = {"global": g}
            for action in actions:
                assert act(obs) == action
                # Reuse and mutate the actual tensor after the first decision.
                g[19], g[24] = 1 - met, 1 - war
            return {"won": won}

        stream = iter(actions)
        return tactical_eval._tracked_rollout(
            rollout, Guard(), {}, lambda obs: next(stream), 1, 72
        )

    rows = [
        episode(0, 0, True, [1, 93, 93, 28]),
        episode(0, 0, False, [0]),
        episode(1, 0, False, [6, 93]),
        episode(1, 1, True, [7, 28]),
    ]
    groups = tactical_eval.summarize_subgroups(rows)
    assert_partitions({"runs": 4, "won": 2, "subgroups": groups})
    assert groups["pre_contact"] == {
        "n": 2,
        "won": 1,
        "win_rate": 0.5,
        "declared_war": 1,
        "declare_war_rate": 0.5,
        "decisions": 5,
        "move_rate": 0.2,
        "fortify_rate": 0.2,
        "pass_rate": 0.2,
    }
    assert groups["post_contact"]["move_rate"] == 0.25
    assert groups["pre_war"]["declare_war_rate"] == 0.6667
    assert groups["at_war"]["win_rate"] == 1
    empty = tactical_eval.summarize_subgroups(rows[:1])["at_war"]
    assert empty["n"] == empty["won"] == 0
    assert all(v is None for k, v in empty.items() if k.endswith("_rate"))


def test_k36_saved_pool(tmp_path, capsys):
    torch.set_num_threads(1)
    checkpoint = tmp_path / "model.pt"
    PPO(arch="v8", device="cpu", obs_cities_columns=20).save(checkpoint)
    relay.generate(
        stage="medieval",
        difficulty="prince",
        max_turns=120,
        target="capture_countdown",
        policies="conquest",
        size=1,
        seed_start=4800002,
        max_seeds=1,
        output_prefix=tmp_path / "va",
        turns_before_capture="36",
        obs_cities_columns=20,
        v06={
            "continue_after_capital": True,
            "victory_capitals": "1",
            "timeout_reward_mode": "yield_gap",
            "conquest_edge_fixes": True,
            "rome_capture_effects": True,
            "peace_treaty": True,
            "loyalty": True,
            "amenities": True,
            "war_weariness": True,
            "ai_noncapital_walls": True,
        },
    )
    output = tmp_path / "diagnostics.json"
    tactical_eval.main(
        [
            "--stage",
            "k36",
            "--pool-file",
            str(tmp_path / "va_k36.jsonl"),
            "--checkpoints",
            f"model={checkpoint}",
            "--device",
            "cpu",
            "--obs-cities-columns",
            "20",
            "--json",
            str(output),
        ]
    )
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["limit"] == 72 and not forbidden_keys_in(data)
    assert set(data["policies"]) == {"model", "conquest"}
    for row in data["policies"].values():
        assert_partitions(row)
        assert (
            row["subgroups"]["pre_contact"]["n"]
            == row["subgroups"]["pre_war"]["n"]
            == 1
        )
    assert data["policies"]["conquest"]["subgroups"]["pre_war"]["declared_war"] == 1
    md = capsys.readouterr().out
    assert all(
        s in md
        for s in ("subgroups", "move%", "fortify%", "pass%", "pre_contact", "at_war")
    )
