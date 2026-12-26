"""A52 shared flags, deterministic spawn pools and high-difficulty diagnostics."""

import json
from unittest.mock import patch

import pytest

from rl import eval_compare, ppo, relay, run_gate, tactical_eval

FLAGS = ["--amenities", "--war-weariness", "--obs-cities-columns", "20"]


def test_forward(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = ["--stage", "medieval", "--max-turns", "120", *FLAGS]
    with (
        patch.object(relay, "generate") as generate,
        patch.object(ppo, "train") as train,
        patch.object(eval_compare, "compare", return_value={}) as compare,
    ):
        relay.main(args)
        ppo.main(args)
        eval_compare.main(["run", *args])
    assert generate.call_args.kwargs["jobs"] == 1
    for call in (generate, train, compare):
        opts = call.call_args.kwargs
        assert opts["max_turns"] == 120
        assert opts["obs_cities_columns"] == 20
        assert relay.v06_overrides(opts["v06"]) == {
            "amenities": True,
            "war_weariness": True,
        }
    run_gate.main(
        ["--preset", "gate_g", "--dry-run", "--post-eval", "--relay-jobs", "4", *FLAGS]
    )
    lines = capsys.readouterr().out.splitlines()
    for module in ("relay", "ppo", "eval_compare"):
        commands = [line.split() for line in lines if f"-m rl.{module} " in line]
        assert commands
        for cmd in commands:
            assert cmd.count("--war-weariness") == cmd.count("--amenities") == 1
            assert "--relay-jobs" not in cmd
            if module == "relay":
                assert cmd[cmd.index("--jobs") + 1] == "4"
            else:
                assert "--jobs" not in cmd


def test_reject(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for entry, prefix in [
        (relay.main, []),
        (ppo.main, []),
        (eval_compare.main, ["run"]),
    ]:
        with pytest.raises(ValueError, match="amenities"):
            entry([*prefix, "--stage", "medieval", "--war-weariness"])
        with pytest.raises(ValueError, match="classical"):
            entry([*prefix, "--stage", "ancient", *FLAGS])
    with pytest.raises(ValueError, match="amenities"):
        run_gate.main(["--preset", "gate_i", "--dry-run", "--war-weariness"])
    with pytest.raises(ValueError, match="medieval"):
        eval_compare.main(["run", "--stage", "classical", "--max-turns", "120"])
    for jobs in ("0", "65"):
        with pytest.raises(SystemExit):
            relay.main(["--jobs", jobs])
        with pytest.raises(SystemExit):
            run_gate.main(["--relay-jobs", jobs])


@pytest.mark.parametrize("target", ["era", "capture_countdown", "siege_contact"])
def test_spawn_equal(tmp_path, target):
    for jobs in (1, 2):
        out = tmp_path / str(jobs)
        if target == "era":
            relay.generate(output=out, size=3, jobs=jobs)
        elif target == "capture_countdown":
            relay.generate(
                output_prefix=out,
                target=target,
                turns_before_capture="8,24",
                stage="medieval",
                difficulty="prince",
                max_turns=120,
                size=2,
                seed_start=5300000,
                max_seeds=20,
                jobs=jobs,
                obs_cities_columns=20,
                v06={"amenities": True, "war_weariness": True},
            )
        else:
            relay.generate(
                output_prefix=out,
                ladder_hp="150,none",
                stage="medieval",
                difficulty="prince",
                size=2,
                jobs=jobs,
            )
    files = list(tmp_path.glob("1*"))
    assert len(files) == (1 if target == "era" else 2)
    for first in files:
        assert first.read_bytes() == first.with_name("2" + first.name[1:]).read_bytes()


@pytest.mark.parametrize("difficulty", ["emperor", "deity"])
def test_tactical(tmp_path, difficulty):
    report = tmp_path / "report.json"
    checkpoint = tmp_path / "test.pt"
    ppo.PPO(device="cpu", arch="v8").save(checkpoint)
    tactical_eval.main(
        [
            "--device",
            "cpu",
            "--difficulty",
            difficulty,
            "--stage",
            "contact",
            "--n",
            "1",
            "--checkpoints",
            f"test={checkpoint}",
            "--json",
            str(report),
        ]
    )
    row = json.loads(report.read_text(encoding="utf-8"))
    assert row["difficulty"] == difficulty and row["limit"] == 30
    assert row["official"] is False and row["policies"]["conquest"]["runs"] == 1
    assert row["policies"]["test"]["runs"] == 1
    if difficulty == "deity":
        assert row["gate_reference"] == "emperor"
