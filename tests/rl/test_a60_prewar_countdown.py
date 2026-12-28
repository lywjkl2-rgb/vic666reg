"""A60 public pre-war starts, pool provenance and T1 integration."""

import json
from pathlib import Path

import numpy as np
import pytest

from rl import ppo, relay, run_gate
from rl.run_gate import option
from rl.vec_env import RelayEnv
from sim.env import A_DECLARE_WAR, Civ6EraEnv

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
PW = "pre_war_countdown"


class PublicGame:
    """Frames contain only the decision turn, public war count and city visibility."""

    max_turns = 120

    def __init__(self, frames, won):
        self.frames = iter(frames)
        self.won = won

    def reset(self, *, seed):
        return self.frame()

    def frame(self):
        self.turn, wars, sighted = next(self.frames)
        g = np.zeros(25)
        g[24] = wars / 7
        # Own, city-state, masked major and potentially known major.
        cities = np.zeros((4, 16))
        cities[0, 1] = cities[1, 2] = 1
        return {
            "global": g,
            "cities": cities,
            "cities_mask": np.array([True, True, False, sighted]),
        }, {"turn": self.turn}

    def step(self, action):
        obs, info = self.frame()
        done = self.turn == 10
        if done:
            info.update(won=self.won, episode_metrics={"captured_ai_capitals": 1})
        return obs, 0, done and self.won, done and not self.won, info

    def export_snapshot(self):
        return {"turn": self.turn}


def test_public_turn_starts_and_last_declaration():
    # At T4 a major city first appears mid-turn. T5 is at war. Neither is eligible.
    frames = [
        (2, 0, True),
        (3, 0, True),
        (4, 0, False),
        (4, 0, True),
        (5, 1, True),
        (6, 0, True),
        (7, 0, True),
        (7, 1, True),
    ]
    actions = [0] * 6 + [A_DECLARE_WAR]

    def play(tail, extra, won=True, prefix=actions):
        moves = iter([*prefix, *extra])
        return relay.play_to_pre_war_countdown(
            PublicGame([*frames, *tail], won),
            lambda obs: next(moves),
            1100000,
            (1, 2, 3, 4, 8),
        )

    end = [(10, 0, False)]
    hits = play(end, [0])
    assert hits == {
        k: {"turn": 7 - k, "relay_mode": "siege_contact", "turns_before_war": k}
        for k in (1, 4)
    }
    assert not play(end, [0], won=False)
    assert not play(end, [0], prefix=[0] * 7)  # AI started the war.
    assert not play([(8, 2, True), *end], [0, 0])  # Later AI declaration.
    assert not play([(8, 0, True), *end], [0, 0])  # Earlier war ended.
    again = play(
        [(8, 0, True), (9, 0, True), (9, 1, True), *end], [0, 0, A_DECLARE_WAR, 0]
    )
    assert again[1]["turn"] == 8


@pytest.mark.parametrize("spec", ["", "1,", "0,0", "-1", "1,1", "1.5", "120"])
def test_bad_offsets(tmp_path, spec):
    with pytest.raises(ValueError, match="turns-before-war"):
        relay.generate(target=PW, output_prefix=tmp_path / "bad", turns_before_war=spec)


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = ["--target", PW, "--output-prefix", "foo"]
    Path("foo_pw4.jsonl").touch()
    assert run_gate.relay_outputs(args, False) == [
        Path(f"foo_pw{k}.jsonl") for k in (1, 4, 8)
    ]
    assert option(args, "--turns-before-war") == "1,8"
    Path("start.pt").touch()
    flags = [
        "--preset",
        "gate_t120",
        "--include-k48",
        "--include-t1",
        "--t1-pre-war-k",
        "4",
        "--start-from-step",
        "t120_t1",
        "--init-weights",
        "start.pt",
        "--relay-jobs",
        "2",
        "--relay-ratio-end",
        "0.15",
        "--dry-run",
    ]
    run_gate.main(flags)
    cd, pw, train = [
        s.split() for s in capsys.readouterr().out.splitlines() if s.startswith("RUN ")
    ]
    assert option(cd, "--turns-before-capture") == "36"
    assert option(pw, "--target") == PW and option(pw, "--turns-before-war") == "4"
    assert option(pw, "--jobs") == "2" and option(pw, "--max-turns") == "120"
    assert (
        option(train, "--relay-pool")
        == "runs/t120_tr_war_pw4.jsonl,runs/t120_tr_cd_k36.jsonl"
    )
    assert option(train, "--relay-pool-weights") == "0.60,0.40"
    assert option(train, "--relay-ratio-end") == "0.15"
    assert "--eval-relay-pool" not in train and option(train, "--out").endswith(
        "_t1_pw4"
    )
    flags[flags.index("t120_t1")] = "t120_k48"
    run_gate.main(flags)
    plan = capsys.readouterr().out
    assert plan.count("--target pre_war_countdown") == 1
    assert plan.index("--out runs/t120_k48") < plan.index("--target pre_war_countdown")
    with pytest.raises(ValueError, match="t1-pre-war-k"):
        run_gate.main([*flags, "--t1-relay-ratio", "0"])


def generate(prefix, target, jobs, war_offsets="1,4"):
    offsets = (
        ["--turns-before-war", war_offsets]
        if target == PW
        else ["--turns-before-capture", "36"]
    )
    relay.main(
        [
            *B1,
            "--policies",
            "conquest",
            "--size",
            "2",
            "--seed-start",
            "1100103",
            "--max-seeds",
            "4",
            "--target",
            target,
            *offsets,
            "--output-prefix",
            str(prefix),
            "--jobs",
            str(jobs),
        ]
    )


@pytest.fixture(scope="module")
def starts(tmp_path_factory):
    root = tmp_path_factory.mktemp("a60")
    generate(root / "train", PW, 1)
    generate(root / "cd", "capture_countdown", 1)
    return root / "train_pw4.jsonl", root / "cd_k36.jsonl"


def test_parallel_and_restore(starts, tmp_path, capsys):
    path, _ = starts
    generate(tmp_path / "parallel", PW, 2)
    workers = capsys.readouterr().out
    assert "worker_torch=[False" in workers and "True" not in workers
    for k in (1, 4):
        parallel = tmp_path / f"parallel_pw{k}.jsonl"
        assert (
            parallel.read_bytes() == path.with_name(f"train_pw{k}.jsonl").read_bytes()
        )
        pool = relay.load_pool(parallel, "medieval", "prince", max_turns=120)
        # Independently observed public action 93 turns for these two victories.
        assert [(s["seed"], s["turn"] + k) for s in pool] == [
            (1100103, 20),
            (1100106, 17),
        ]
        for snap in pool:
            env = Civ6EraEnv(snap["config"])
            obs, _ = env.load_snapshot(snap, require_version=True)
            assert obs["global"][24] == 0
            assert any(
                row[1] == row[2] == 0 for row in obs["cities"][obs["cities_mask"]]
            )
            assert snap["turns_before_war"] == k
            assert set(snap) == set(env.export_snapshot()) | {
                "relay_mode",
                "turns_before_war",
            }


def test_pool_metadata_and_fresh_starts(starts, tmp_path):
    path, cd = starts
    pools = relay.load_pools(starts, "medieval", "prince", max_turns=120)
    snap = pools[0].snaps[0]
    env = RelayEnv(Civ6EraEnv(snap["config"]), pools, ratio=0.5, weights=[0.6, 0.4])
    for seed, expected in [(1000000, 0), (1000001, 1), (1000003, None)]:
        _, info = env.reset(seed=seed)
        assert env.active_pool_idx == expected
        assert (info["turn"] == 1) == (expected is None)
    for invalid in (False, -1, 1.5, "4", 120):
        with pytest.raises(ValueError, match="turns_before_war"):
            relay.validate(
                [snap | {"turns_before_war": invalid}], "medieval", max_turns=120
            )
    with pytest.raises(ValueError, match=PW):
        relay.validate([snap | {"turns_before_capture": 4}], "medieval", max_turns=120)
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_bytes(path.read_bytes() + cd.read_bytes())
    for metadata_only in (False, True):
        with pytest.raises(ValueError, match=PW):
            relay.load_pools(
                mixed, "medieval", max_turns=120, metadata_only=metadata_only
            )


def test_train_resume(starts, tmp_path):
    check_train_resume(starts, tmp_path, 4)


def check_train_resume(starts, tmp_path, k):
    path, cd = starts
    out = tmp_path / "ppo"
    flags = [
        "--mode",
        "conquest_draw_penalty",
        "--draw-penalty",
        "-0.4",
        "--eval-score-mode",
        "draw_penalty",
        "--save-best-conquest",
        "--workers",
        "1",
        "--envs-per-worker",
        "4",
        "--eval-seeds",
        "1",
        "--steps",
        "24",
        "--updates",
        "1",
        "--relay-ratio",
        "0.50",
        "--relay-ratio-end",
        "0.15",
        "--relay-pool-weights",
        "0.60,0.40",
        "--relay-max-turns",
        "1",
    ]
    args = [*B1, *flags, "--out", str(out), "--relay-pool", f"{path},{cd}"]
    ppo.main(args)
    ppo.main([*args, "--resume"])
    rows = list(
        map(json.loads, (out / "train.jsonl").read_text(encoding="utf-8").splitlines())
    )
    assert [r["iteration"] for r in rows] == [1, 2]
    assert [r["current_relay_ratio"] for r in rows] == [0.5, 0.15]
    assert (out / "best_conquest.pt").is_file()
    assert rows[0]["relay_sha256"] == rows[1]["relay_sha256"]
    assert {"0", "1"} <= rows[0]["rollout_pool_episodes"].keys()
    assert isinstance(rows[0]["rollout_pool_conquests"], dict)
    for row in rows:
        assert row["relay_pool_modes"] == [PW, "siege_contact"]
        assert row["relay_pool_countdowns"] == [[k], [36]]
        assert row["relay_pool_weights"] == [0.6, 0.4]
        assert (
            row["eval_score_mode"] == "draw_penalty" and row["eval_relay_pool"] is None
        )
        assert (
            sum((row["rollout_pool_conquests"] or {}).values())
            == row["rollout_conquests"]
        )
        assert row["worker_torch"] == [False]
        assert row["rss_bytes"] < 4e9 and (row["cuda_peak_reserved"] or 0) < 2.5e9
        print(
            "A60",
            row["rss_bytes"],
            row["cuda_peak_reserved"],
            row["rollout_pool_episodes"],
            row["rollout_pool_conquests"],
        )
