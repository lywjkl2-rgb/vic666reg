"""A61 declaration-day starts and difficulty-specific T120 searches."""

import pytest
from test_a60_prewar_countdown import PW, PublicGame, check_train_resume, generate

from rl import relay, run_gate
from rl.run_gate import option
from sim.env import A_DECLARE_WAR, Civ6EraEnv


def test_turn_start_only():
    for known in (False, True):
        frames = [(3, 0, known), (3, 0, True), (3, 1, True), (10, 0, False)]
        actions = iter([0, A_DECLARE_WAR, 0])
        hits = relay.play_to_pre_war_countdown(
            PublicGame(frames, True),
            lambda obs, moves=actions: next(moves),
            1100000,
            (0,),
        )
        assert (0 in hits) == known


def test_pw0_restore_and_resume(tmp_path, capsys):
    for jobs in (1, 2):
        generate(tmp_path / f"j{jobs}", PW, jobs, "0,1")
    assert "worker_torch=[False" in capsys.readouterr().out
    for k in (0, 1):
        path = tmp_path / f"j2_pw{k}.jsonl"
        assert path.read_bytes() == (tmp_path / f"j1_pw{k}.jsonl").read_bytes()
        pool = relay.load_pool(path, "medieval", "prince", max_turns=120)
        assert [(s["seed"], s["turn"] + k) for s in pool] == [
            (1100103, 20),
            (1100106, 17),
        ]
        for snap in pool:
            env = Civ6EraEnv(snap["config"])
            obs, _ = env.load_snapshot(snap, require_version=True)
            assert obs["global"][24] == 0.0
            assert any(r[1] == r[2] == 0 for r in obs["cities"][obs["cities_mask"]])
            assert snap["turns_before_war"] == k
            assert set(snap) == set(env.export_snapshot()) | {
                "relay_mode",
                "turns_before_war",
            }
    generate(tmp_path / "cd", "capture_countdown", 1)
    cd = tmp_path / "cd_k36.jsonl"
    capture = relay.load_pool(cd, "medieval", "prince", max_turns=120).snaps[0]
    with pytest.raises(ValueError, match="turns_before_capture"):
        relay.validate(
            [capture | {"turns_before_capture": 0}], "medieval", max_turns=120
        )
    check_train_resume((tmp_path / "j2_pw0.jsonl", cd), tmp_path, 0)


def test_pw0_standalone(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "init.pt").touch()
    run_gate.main(
        [
            "--preset",
            "gate_t120",
            "--include-k48",
            "--include-t1",
            "--t1-pre-war-k",
            "0",
            "--start-from-step",
            "t120_t1",
            "--init-weights",
            "init.pt",
            "--dry-run",
        ]
    )
    cd, pw, train = [
        line.split()
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("RUN ")
    ]
    assert option(cd, "--turns-before-capture") == "36"
    assert option(pw, "--turns-before-war") == "0"
    assert (
        option(train, "--relay-pool")
        == "runs/t120_tr_war_pw0.jsonl,runs/t120_tr_cd_k36.jsonl"
    )
    assert "--eval-relay-pool" not in train


def test_bounds():
    with pytest.raises(ValueError, match="turns-before-capture"):
        relay.countdown_paths("cd", "capture_countdown", "0")
    for k in (-1, 120, False, 0.5):
        with pytest.raises(ValueError, match="t1-pre-war-k"):
            run_gate.gate_t120(include_k48=True, include_t1=True, t1_pre_war_k=k)


@pytest.mark.parametrize("difficulty", ["king", "emperor", "deity"])
def test_budget_and_pw0(difficulty, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    flags = f"--preset gate_t120 --difficulty {difficulty} --train-size 128 --dry-run"
    for suffix in ("", " --include-k48 --include-t1 --t1-pre-war-k 0"):
        run_gate.main((flags + suffix).split())
        cmds = [
            line.split()
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("RUN ")
        ]
        assert all(option(c, "--difficulty") == difficulty for c in cmds)
        pools = [c for c in cmds if "--target" in c]
        assert len(pools) == (3 if suffix else 2)
        for c in pools[:2]:
            assert option(c, "--target") == "capture_countdown"
            assert int(option(c, "--max-seeds")) == 3840
            assert f"t120_{difficulty}_" in option(c, "--output-prefix")
        if suffix:
            assert option(pools[-1], "--turns-before-war") == "0"
            assert (
                option(cmds[-1], "--relay-pool").split(",")[0]
                == option(pools[-1], "--output-prefix") + "_pw0.jsonl"
            )
            assert option(cmds[-1], "--out").endswith("_t1_pw0")
