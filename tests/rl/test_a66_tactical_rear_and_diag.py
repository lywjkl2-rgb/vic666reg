"""A66 public start strata, evaluation action shares and T1 rehearsal."""

import hashlib
import json

import pytest
import test_a56_t1_eval_funnel_and_ratio as a56
from test_a62_rungate_siege_and_card import RECIPE
from test_a64_walled_target_relay import B1, RULES

from rl import ppo, relay, tactical_eval
from sim.env import A_DECLARE_WAR, A_FORTIFY, A_PASS

dry = a56.dry


def test_legacy_plans(dry):
    a56.test_defaults(dry)
    for flags, digest in [
        (
            (
                "--preset gate_t120 --difficulty king --train-size 128 --include-k48 --include-t1 --t1-pre-war-k 0 "
                "--continue-after-capital --victory-capitals 1 --conquest-edge-fixes --rome-capture-effects --relay-jobs 4"
            ),
            "f5eaf1e0dcd6f5a199a9d548cf38f598bea9c5eb279c3d9fc7a8dbf485a32d95",
        ),
        (RECIPE, "9294c8d9879ede50980ac885778a3e80c378f67198a95e1ae796ca80d17f3943"),
        (
            "--preset gate_t120 " + " ".join(RULES) + " --post-eval",
            "f8bb3ab8781fb83e550b366ee171ea4abac5bbade6a424924676c81164d49e74",
        ),
        (
            "--preset gate_t120 --difficulty king --require-walled-target --include-k48 --post-eval",
            "68b774ea3045a7c5bafc28aae3ae97ca6cfdd7f3ce18f843a45ebea85f6dbbb5",
        ),
        (
            a56.T1 + " --t1-pre-war-k 0 --min-rear-unit-dist 9 --require-walled-target",
            "ed7f7c9b18cb8beb077094d244feecf58ca8fa66a84a59ee3a1c549d0b63f763",
        ),
    ]:
        plan, marker, preview = dry(flags).partition("POST-EVAL preview")
        assert (
            hashlib.sha256(
                (plan + marker + preview.replace("/", chr(92))).encode()
            ).hexdigest()
            == digest
        )


def test_pw0(dry, tmp_path):
    flags = a56.T1 + " --require-walled-target --min-rear-unit-dist 9"
    legacy = dry(flags + " --t1-pre-war-k 0")
    assert "_tr_cd_k36.jsonl --relay-pool-weights 0.60,0.40" in legacy
    mixed = flags + " --t1-pw0-weight 0.25"
    plan = dry(mixed)
    assert plan == dry(mixed + " --t1-pre-war-k 0")
    assert (
        plan.split("_tr_war gate")[0].split("pre_war_countdown")[0]
        == legacy.split("_tr_war gate")[0].split("pre_war_countdown")[0]
    )
    (tmp_path / "init.pt").touch()
    lines = [
        x
        for x in dry(
            mixed + " --start-from-step t120_t1 --init-weights init.pt"
        ).splitlines()
        if x.startswith("RUN ")
    ]
    capture, war, train = lines
    assert "--turns-before-capture 48 " in capture and "--turns-before-war 0 " in war
    assert "_tr_war_pw0.jsonl,runs/t120_walled_rear9_f0.5_tr_cd_k48.jsonl" in train
    assert "--relay-pool-weights 0.25,0.75" in train and "_t1_pw0_k48_w0.25 " in train
    assert "--eval-relay-pool" not in train
    for value in ("0", "1", "nan", "0.5 --t1-pre-war-k 1", "0.5 --t1-relay-ratio 0"):
        with pytest.raises(SystemExit):
            dry(flags + " --t1-pw0-weight " + value)


def test_repeat_denominators():
    rows = [
        {"start": i, "won": won, "walled": i != 1}
        for i, won in [(0, True), (0, False), (1, True), (2, True)]
    ]
    assert "rear_starts" not in tactical_eval._walled_summary(rows)
    result = tactical_eval._walled_summary(rows, [True, True, False])
    assert (
        result["rear_starts"],
        result["rear_conquests"],
        result["rear_win_rate"],
    ) == (3, 2, 0.6667)
    assert (
        result["walled_rear_starts"],
        result["walled_rear_conquests"],
        result["walled_rear_win_rate"],
    ) == (2, 1, 0.5)
    assert tactical_eval._walled_summary(rows, [False] * 3)["rear_win_rate"] is None


def test_real_eval(tmp_path, capsys, monkeypatch):
    out = tmp_path / "train"
    traces = [[], []]
    original = ppo.PPO.episodes

    def record(*args, **kwargs):
        return original(*args, action_traces=traces, **kwargs)

    monkeypatch.setattr(ppo.PPO, "episodes", record)
    ppo.main(
        [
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
            "2",
            "--eval-policy",
            "greedy",
            "--compact-log",
        ]
    )
    r = json.loads((out / "train.jsonl").read_text())
    assert (
        r["worker_torch"] == [False]
        and r["rss_bytes"] < 4e9
        and (r["cuda_peak_reserved"] or 0) < 2.5e9
    )
    actions = traces[0] + traces[1]
    assert r["eval_pass_rate"] == actions.count(A_PASS) / len(actions)
    assert r["eval_fortify_rate"] == actions.count(A_FORTIFY) / len(actions)
    assert r["eval_declare_war_rate"] == sum(A_DECLARE_WAR in t for t in traces) / 2
    line = capsys.readouterr().out
    keys = ["fit=", "best=", "surv=", "conq=", "VRAM=", "pass=", "fort=", "decl="]
    assert [line.index(k) for k in keys] == sorted(line.index(k) for k in keys)

    relay.main(
        [
            *B1,
            "--target",
            "capture_countdown",
            "--turns-before-capture",
            "24",
            "--seed-start",
            "4700110",
            "--size",
            "1",
            "--max-seeds",
            "1",
            "--output-prefix",
            str(tmp_path / "start"),
        ]
    )
    path = tmp_path / "start_k24.jsonl"
    result = tmp_path / "report.json"
    args = [
        "--pool-file",
        str(path),
        "--stage",
        "k24",
        "--ai-capital-walls",
        "--checkpoints",
        f"model={out / 'latest.pt'}",
        "--json",
        str(result),
    ]
    tactical_eval.main([*args, "--min-rear-unit-dist", "9", "--jobs", "2"])
    assert "walled_rear_win_rate" in capsys.readouterr().out
    for row in json.loads(result.read_text(encoding="utf8"))["policies"].values():
        assert row["rear_starts"] == row["walled_rear_starts"] == 1
        assert row["rear_conquests"] == row["walled_rear_conquests"] == row["won"]
    pool = tactical_eval.saved_pool(path, "prince", "k24", ai_capital_walls=True)
    snap = pool["snaps"][0]
    snap["known_cities"] = {}
    env = tactical_eval._pool_env(pool, "prince")
    env.load_snapshot(snap)
    assert not relay.rear_start(snap, pool["cids"][0], env.world, 9, 0.5)
