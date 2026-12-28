"""A63 opt-in AI capital walls, from real starts to held-out evaluation."""

import hashlib
import json
import sys

import pytest
import torch

from rl import eval_compare, ppo, relay, run_gate, tactical_eval

WALLS = "--ai-capital-walls"
B1 = [
    "--stage",
    "medieval",
    "--difficulty",
    "prince",
    "--max-turns",
    "120",
    "--continue-after-capital",
    "--victory-capitals",
    "1",
    "--conquest-edge-fixes",
    "--rome-capture-effects",
]


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    # Published A61 and A62 commands on main 25f4b32, before adding the option.
    for flags, digest in [
        (
            (
                "--difficulty king --train-size 128 --include-k48 --include-t1 --t1-pre-war-k 0 "
                "--continue-after-capital --victory-capitals 1 --conquest-edge-fixes "
                "--rome-capture-effects --relay-jobs 4"
            ),
            "f5eaf1e0dcd6f5a199a9d548cf38f598bea9c5eb279c3d9fc7a8dbf485a32d95",
        ),
        (
            (
                "--difficulty king --include-close-siege --include-k48 --include-t1 --t1-pre-war-k 0 "
                "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
                "--save-best-conquest --rollout-temperature 0.9 --rollout-temperature-end 0.7 "
                "--t1-relay-ratio 0.2 --t1-relay-ratio-end 0.0"
            ),
            "9294c8d9879ede50980ac885778a3e80c378f67198a95e1ae796ca80d17f3943",
        ),
    ]:
        run_gate.main(["--preset", "gate_t120", *flags.split(), "--dry-run"])
        assert hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest

    for extra in ([], ["--include-k48", "--include-t1", "--t1-pre-war-k", "0"]):
        run_gate.main(
            [
                "--preset",
                "gate_t120",
                "--difficulty",
                "prince",
                WALLS,
                "--include-close-siege",
                *extra,
                "--post-eval",
                "--dry-run",
            ]
        )
        cmds = [
            line.split()
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("RUN ")
        ]
        assert {cmd[3] for cmd in cmds} == {"rl.relay", "rl.ppo", "rl.eval_compare"}
        for cmd in cmds:
            assert cmd.count(WALLS) == 1
            assert "t120_capital_walls_siege" in " ".join(cmd)
            assert "t120_siege" not in " ".join(cmd)


def test_real_pipeline(tmp_path):
    for target, flag, offset in [
        ("capture_countdown", "--turns-before-capture", "8"),
        ("pre_war_countdown", "--turns-before-war", "0"),
    ]:
        relay.main(
            [
                *B1,
                WALLS,
                "--target",
                target,
                flag,
                offset,
                "--policies",
                "conquest",
                "--size",
                "1",
                "--seed-start",
                "1100106",
                "--max-seeds",
                "1",
                "--output-prefix",
                str(tmp_path / "start"),
            ]
        )
    cd, pw = (tmp_path / f"start_{suffix}.jsonl" for suffix in ("k8", "pw0"))
    for path in (cd, pw):
        assert json.loads(path.read_text())["config"]["ai_capital_walls"] is True
    out = tmp_path / "ppo"
    train = [
        *B1,
        "--out",
        str(out),
        "--workers",
        "1",
        "--steps",
        "16",
        "--updates",
        "1",
        "--eval-seeds",
        "1",
        "--relay-max-turns",
        "1",
        "--relay-pool",
        f"{pw},{cd}",
    ]
    with pytest.raises(ValueError, match="ai_capital_walls"):
        ppo.main(train)
    with pytest.raises(ValueError, match="ai_capital_walls"):
        ppo.main([*B1, "--eval-relay-pool", str(cd)])
    ppo.main([*train, WALLS])
    ppo.main([*train, WALLS, "--resume"])
    rows = list(map(json.loads, (out / "train.jsonl").read_text().splitlines()))
    assert [r["iteration"] for r in rows] == [1, 2]
    for r in rows:
        assert r["worker_torch"] == [False]
        assert r["rss_bytes"] < 4e9 and (r["cuda_peak_reserved"] or 0) < 2.5e9
        assert r["v06"]["ai_capital_walls"] is True
        assert r["relay_pool_countdowns"] == [[0], [8]]
    latest = out / "latest.pt"
    checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
    assert checkpoint.pop("ai_capital_walls") is True
    report = tmp_path / "eval.json"
    alias = f"a63={latest}"
    eval_compare.main(
        [
            *B1,
            WALLS,
            "--episodes",
            "1",
            "--extra-checkpoints",
            alias,
            "--output",
            str(report),
        ]
    )
    result = json.loads(report.read_text())
    assert result["environment"] == "Civ6EraEnv"
    assert result["v06"] == rows[-1]["v06"]
    assert len(result["outcomes"]["a63"]) == 1
    tactical_eval.main(
        [WALLS, "--pool-file", str(cd), "--max-turns", "120", "--checkpoints", alias]
    )
    with pytest.raises(ValueError, match="ai_capital_walls"):
        tactical_eval.saved_pool(cd, "prince", "k8", max_turns=120)
    # A swapped legacy checkpoint must fail even with a matching log and pools.
    torch.save(checkpoint, latest)
    with pytest.raises(ValueError, match="ai_capital_walls in checkpoint"):
        ppo.main([*train, WALLS, "--resume"])


def test_legacy_pool_and_resume(tmp_path):
    prefix = tmp_path / "plain"
    relay.main(
        [
            *B1,
            "--target",
            "pre_war_countdown",
            "--turns-before-war",
            "0",
            "--policies",
            "conquest",
            "--size",
            "1",
            "--seed-start",
            "1100106",
            "--max-seeds",
            "1",
            "--output-prefix",
            str(prefix),
        ]
    )
    path = tmp_path / "plain_pw0.jsonl"
    assert "ai_capital_walls" not in json.loads(path.read_text())["config"]
    with pytest.raises(ValueError, match="ai_capital_walls"):
        ppo.main([*B1, WALLS, "--relay-pool", str(path)])
    train = [
        *B1,
        "--workers",
        "1",
        "--steps",
        "8",
        "--updates",
        "1",
        "--eval-seeds",
        "1",
        "--out",
        str(tmp_path),
    ]
    ppo.main(train)
    assert (
        "ai_capital_walls"
        not in json.loads((tmp_path / "train.jsonl").read_text())["v06"]
    )
    assert "ai_capital_walls" not in torch.load(
        tmp_path / "latest.pt", map_location="cpu", weights_only=True
    )
    with pytest.raises(ValueError, match="v06"):
        ppo.main([*train, WALLS, "--resume"])


def test_tactical_collection():
    pool = tactical_eval._capital_walls_pool("prince", "k8", 1)
    assert pool["snaps"][0]["config"]["ai_capital_walls"] is True
    result = tactical_eval.evaluate(
        pool, "prince", "k8", {}, ["conquest"], "greedy", "cpu", True
    )
    assert result["failures"]["starts"] == 1
