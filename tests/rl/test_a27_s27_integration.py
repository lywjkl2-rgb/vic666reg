"""S27 observations across real workers, training, diagnostics and T1 replay."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from bridge.classic_policy import VICClassicConquestPolicy
from eval import discovery_report
from rl import contact_eval, export_summary, run_gate
from rl.log_summary import read_log
from rl.vec_env import SubprocVecEnv
from sim.env import Civ6EraEnv
from sim.replay_inspector import forbidden_keys_in
from sim.snapshot_pool import SnapshotPool, play_to_capture_countdown

CFG = {
    "stage": "medieval",
    "difficulty": "prince",
    "obs_units_layout": "legacy",
    "obs_cities_layout": "legacy",
}
NEAREST = "nearest_14_10"


@pytest.fixture(scope="module")
def pools(tmp_path_factory):
    directory = tmp_path_factory.mktemp("s27")
    paths = []
    for seed in (1400006, 1400003):
        snap = play_to_capture_countdown(
            Civ6EraEnv(CFG),
            VICClassicConquestPolicy().select_action,
            seed,
            turns_before_capture=[1],
            max_turn=79,
        )[1]
        path = directory / f"{seed}.jsonl"
        SnapshotPool([snap]).save(path)
        paths.append(path)
    return paths


@pytest.mark.slow
def test_real_worker_external_units(pools):
    snap = SnapshotPool.load(pools[0]).snaps[0]
    legacy, _ = Civ6EraEnv(CFG).load_snapshot(snap)
    assert legacy["units_mask"].all() and (legacy["units"][:, 1] == 1).all()
    config = dict(CFG, obs_units_layout=NEAREST)
    expected, _ = Civ6EraEnv(config).load_snapshot(snap)
    with SubprocVecEnv(Civ6EraEnv, config, n=1, relay_pool=pools[0]) as vec:
        assert vec.worker_torch == [False]
        obs = vec.reset(2000000)
    for key in expected:
        np.testing.assert_array_equal(obs[key][0], expected[key])
    assert (obs["units"][0, obs["units_mask"][0], 1] < 0).any()


@pytest.fixture(scope="module")
def checkpoints(pools):
    directory = pools[0].parent
    out = directory / "g20_s64_v32_k1_v2_s64_n14"
    cmd = [
        sys.executable,
        "-m",
        "rl.ppo",
        "--env",
        "sim",
        "--stage",
        "medieval",
        "--difficulty",
        "prince",
        "--mode",
        "sparse",
        "--workers",
        "1",
        "--steps",
        "8",
        "--updates",
        "1",
        "--relay-pool",
        str(pools[0]),
        "--relay-max-turns",
        "4",
        "--eval-relay-pool",
        str(pools[1]),
        "--eval-seeds",
        "1",
        "--out",
        str(out),
    ]
    subprocess.run([*cmd, "--arch", "v2", "--obs-units-layout", NEAREST], check=True)
    subprocess.run([*cmd, "--resume"], check=True)
    bad = subprocess.run(
        [*cmd, "--resume", "--obs-units-layout", "legacy"],
        check=False,
        capture_output=True,
    )
    assert bad.returncode and b"Resume requires matching obs_units_layout" in bad.stderr
    rows = list(read_log(out / "train.jsonl"))
    assert [r["iteration"] for r in rows] == [1, 2]
    for row in rows:
        assert row["worker_torch"] == [False]
        assert row["arch"] == "v2" and row["obs_units_layout"] == NEAREST
    for name in ("latest.pt", "best_ppo.pt"):
        state = torch.load(out / name, map_location="cpu", weights_only=True)
        assert state["arch"] == "v2" and state["obs_units_layout"] == NEAREST
    # Isolate the layout switch using identical weights in a pre-A26 file.
    modern = out / "best_ppo.pt"
    old = directory / "g20_s64_v32_k1_v2_s64" / "best_ppo.pt"
    old.parent.mkdir()
    del state["obs_units_layout"]
    torch.save(state, old)
    return modern, old


@pytest.mark.slow
def test_real_contact_modes(pools, checkpoints, capsys):
    contact_eval.main(
        [
            str(pools[1]),
            *map(str, checkpoints),
            "--stage",
            "medieval",
            "--difficulty",
            "prince",
            "--eval-policy",
            "both",
            "--repeats",
            "2",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert not data["official"] and data["snapshot_seeds"] == [1400003]
    assert len(data["results"]) == 6
    for i, (path, layout) in enumerate(
        zip(checkpoints, [NEAREST, "legacy"], strict=True), 1
    ):
        stoch, greedy = data["results"][2 * i : 2 * i + 2]
        assert [stoch["eval_policy"], greedy["eval_policy"]] == ["stochastic", "greedy"]
        assert stoch["obs_units_layout"] == greedy["obs_units_layout"] == layout
        assert greedy["repeat_rate_std"] == 0 and greedy["episodes"] == 2
        gap = data["policy_gaps"][i]
        assert gap["checkpoint"] == str(path)
        assert (
            gap["stochastic_minus_greedy"]
            == stoch["conquest_rate"] - greedy["conquest_rate"]
        )
        assert gap["ci95"] == [gap["stochastic_minus_greedy"]] * 2


@pytest.mark.slow
def test_real_t1_discovery(tmp_path, checkpoints):
    modern, old = checkpoints
    output = tmp_path / "comparison.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.eval_compare",
            "--env",
            "sim",
            "--stage",
            "medieval",
            "--difficulty",
            "deity",
            "--extra-checkpoints",
            f"nearest={modern},legacy={old}",
            "--seed-start",
            "277000",
            "--output",
            str(output),
        ],
        check=True,
    )
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["official"]
    summaries = []
    for label, path, layout in [
        ("legacy", old, "legacy"),
        ("nearest", modern, NEAREST),
    ]:
        assert data["summary"][label]["obs_units_layout"] == layout
        assert [r["seed"] for r in data["outcomes"][label]] == list(
            range(277000, 277030)
        )
        summary = tmp_path / f"{label}.json"
        export_summary.main(
            [
                str(path),
                "--seeds",
                "277000:277001",
                "--policy-name",
                label,
                "--out",
                str(summary),
            ]
        )
        payload = json.loads(summary.read_text(encoding="utf-8"))
        assert payload["forbidden_keys"] == 0 and not forbidden_keys_in(payload)
        summaries.append(str(summary))
    md = tmp_path / "report.md"
    discovery_report.main(
        [
            str(output),
            "--require-official",
            "--strategy-diff",
            *summaries,
            "--out",
            str(md),
        ]
    )
    report = md.read_text(encoding="utf-8")
    assert "nearest" in report and "legacy" in report


@pytest.mark.parametrize("mode", [None, "greedy", "stochastic"])
def test_gate_validation_policy(tmp_path, monkeypatch, capsys, mode):
    monkeypatch.chdir(tmp_path)
    args = ["--preset", "gate_g", "--dry-run"]
    if mode:
        args += ["--eval-policy", mode]
    run_gate.main(args)
    lines = capsys.readouterr().out.splitlines()
    ppo = [line for line in lines if " -m rl.ppo " in line]
    assert len(ppo) == 6
    for line in ppo:
        if mode:
            assert f"--eval-policy {mode}" in line
        else:
            assert "--eval-policy" not in line
    assert all("--eval-policy" not in line for line in lines if " -m rl.relay " in line)


def test_paired_rates_across_batches(monkeypatch, tmp_path, capsys):
    # A repeat crosses the 64-game batch boundary. Only the second stochastic
    # repeat wins, while greedy always wins on each even-numbered snapshot.
    from rl.ppo import PPO

    pool = [{"seed": 1400000 + i} for i in range(34)]
    monkeypatch.setattr(contact_eval, "load_pool", lambda *a, **kw: pool)

    def episodes(self, factory, config, seeds, *, greedy):
        return [
            {
                "episode_metrics": {
                    "captured_ai_capitals": int(
                        seed % 2 == 0 if greedy else seed >= len(pool)
                    )
                }
            }
            for seed in seeds
        ]

    monkeypatch.setattr(PPO, "episodes", episodes)
    checkpoint = tmp_path / "agent.pt"
    PPO().save(checkpoint)

    def run(*args):
        contact_eval.main(["unused", str(checkpoint), "--repeats", "2", *args])
        return json.loads(capsys.readouterr().out)

    paired = run("--eval-policy", "both")
    stoch, greedy = paired["results"][2:]
    assert run()["results"][-1] == stoch
    assert run("--greedy")["results"][-1] == greedy
    assert stoch["rates_by_repeat"] == [0, 1] and stoch["repeat_rate_std"] == 0.5
    assert greedy["rates_by_repeat"] == [0.5, 0.5]
    assert greedy["delta_vs_initial_ci95"] == [0, 0]
    lo, hi = paired["policy_gaps"][-1]["ci95"]
    assert lo < 0 < hi


def test_gate_refuses_different_validation_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs" / "g20_k1"
    out.mkdir(parents=True)
    (out / "train.jsonl").write_text(
        json.dumps({"iteration": 35, "eval_policy": "stochastic"})
    )
    with pytest.raises(ValueError, match="eval_policy"):
        run_gate.main(["--preset", "gate_g", "--dry-run", "--eval-policy", "greedy"])
