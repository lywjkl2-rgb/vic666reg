"""A35 paired diagnostics, mixed architectures and Gate-H handoff."""

import json

import pytest
import torch

from eval.discovery_report import analyze_eval_compare, render_discovery_markdown
from rl import contact_eval, run_gate, tactical_eval
from rl.eval_compare import compare
from rl.mock_env import MockEnv
from rl.ppo import PPO
from sim import siege_anatomy as siege
from sim.replay_inspector import forbidden_keys_in
from sim.snapshot_pool import dumps, play_to_capture_countdown


@pytest.fixture
def checkpoints(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(35)
    paths = {}
    for arch in ("v3", "v2", "v1"):
        paths[arch] = tmp_path / f"{arch}.pt"
        units, cities = siege.BUNDLE_LAYOUTS if arch == "v3" else ("legacy", "legacy")
        PPO(arch=arch, obs_units_layout=units, obs_cities_layout=cities).save(
            paths[arch]
        )
    return paths


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    env = siege.relay_env()
    path = tmp_path_factory.mktemp("starts") / "pool.jsonl"
    snaps = []
    for seed in (4200003, 4200007):
        snap = play_to_capture_countdown(
            env,
            siege.countdown_policy("conquest", env),
            seed,
            turns_before_capture=[1],
            max_turn=79,
        )[1]
        snaps.append(dumps(snap))
    path.write_text("\n".join(snaps) + "\n", encoding="ascii")
    return path


def test_tactics(pool, checkpoints, tmp_path, capsys, monkeypatch):
    out = tmp_path / "report.json"
    original = pool.read_bytes()
    seen = []
    rollout = siege.split_rollout

    def checked(env, snap, policy_fn, city_id, limit):
        env.load_snapshot(snap)
        seen.append((env.state_hash(), env.obs_units_layout, env.obs_cities_layout))
        actions = []

        def record(obs):
            action = policy_fn(obs)
            assert obs["action_mask"][action]
            actions.append(action)
            return action

        result = rollout(env, snap, record, city_id, limit)
        expected = env.state_hash()
        env.load_snapshot(snap)
        for action in actions:
            env.step(action)
        assert env.state_hash() == expected
        return result

    monkeypatch.setattr(siege, "split_rollout", checked)
    tactical_eval.main(
        [
            "--stage",
            "k1",
            "--pool-file",
            str(pool),
            "--checkpoints",
            f"new={checkpoints['v3']},old={checkpoints['v2']}",
            "--device",
            "cpu",
            "--json",
            str(out),
        ]
    )
    md = capsys.readouterr().out
    data = json.loads(out.read_text())
    assert not forbidden_keys_in(data)
    assert data["starts"] == 2 and not data["official"]
    assert "melee_adj.MOVE_AWAY" in md and "dist 4..8 closer_of_moves" in md
    for name in ("conquest", "new", "old"):
        assert name in md and data["policies"][name]["runs"] == 2
    assert seen[:2] == seen[4:]
    for base, modern in zip(seen[:2], seen[2:4], strict=True):
        assert base[0] == modern[0]
        assert base[1:] == ("legacy", "legacy") and modern[1:] == siege.BUNDLE_LAYOUTS
    assert pool.read_bytes() == original
    with pytest.raises(ValueError, match="match"):
        tactical_eval.saved_pool(pool, "prince", "k8")


def test_king_failures(tmp_path, checkpoints, monkeypatch, capsys):
    pool = siege.collect_gate_pool("king", "tr", "assembly", 1)["assembly"]
    path = tmp_path / "assembly.jsonl"
    path.write_text(dumps(pool["snaps"][0]) + "\n", encoding="ascii")
    assert tactical_eval.saved_pool(path, "king", "assembly")["cids"] == pool["cids"]
    monkeypatch.setattr(siege, "collect_gate_pool", lambda *a: {"assembly": pool})
    tactical_eval.main(
        [
            "--difficulty",
            "king",
            "--stage",
            "assembly",
            "--n",
            "1",
            "--checkpoints",
            f"new={checkpoints['v3']}",
            "--assembly-failures",
            "--device",
            "cpu",
            "--eval-policy",
            "stochastic",
        ]
    )
    md = capsys.readouterr().out
    assert all(token in md for token in ("new/none", "conquest/none", "2b", "1b"))


def test_mixed_contact(pool, checkpoints):
    report = contact_eval.diagnose(pool, checkpoints.values(), eval_policy="greedy")
    assert [r["arch"] for r in report["results"]] == ["v3", "v3", "v2", "v1"]
    assert [r["obs_cities_layout"] for r in report["results"]] == [
        "cap_reserve_1"
    ] * 2 + ["legacy"] * 2


def test_mixed_discovery(checkpoints):
    spec = ",".join(f"{name}={path}" for name, path in checkpoints.items())
    data = compare([], stage="medieval", factory=MockEnv, extra_checkpoints=spec)
    verdicts = analyze_eval_compare(data)
    md = render_discovery_markdown(data, verdicts)
    for arch in checkpoints:
        row = data["summary"][arch]
        assert row["arch"] == arch and f"`{arch}`" in md
        expected = siege.BUNDLE_LAYOUTS if arch == "v3" else ("legacy", "legacy")
        assert (row["obs_units_layout"], row["obs_cities_layout"]) == expected
        assert [r["seed"] for r in data["outcomes"][arch]] == list(
            range(200000, 200030)
        )


def test_gate_h_v3(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run_gate.main(
        [
            "--preset",
            "gate_h",
            "--arch",
            "v3",
            "--init-weights",
            "v3.pt",
            "--obs-units-layout",
            "nearest_14_10",
            "--obs-cities-layout",
            "cap_reserve_1",
            "--dry-run",
        ]
    )
    cmds = [
        line for line in capsys.readouterr().out.splitlines() if " -m rl.ppo " in line
    ]
    assert len(cmds) == 7 and "--init-weights v3.pt" in cmds[0]
    for cmd in cmds:
        assert "--arch v3" in cmd and "--difficulty king" in cmd
        assert "--obs-units-layout nearest_14_10" in cmd
        assert "--obs-cities-layout cap_reserve_1" in cmd


def test_batched_geometry_matches_serial(pool, checkpoints):
    starts = tactical_eval.saved_pool(pool, "prince", "k1")
    agent = PPO(arch="v2")
    agent.restore(checkpoints["v2"], weights_only=True)
    agent.model.eval()
    pairs = list(zip(starts["snaps"], starts["cids"], strict=True))
    seeds = [snap["seed"] for snap, _ in pairs]
    expected = siege.run_tactical_geometry(
        starts,
        "k1",
        policies=(),
        extra={"v2": tactical_eval.policy_factory(agent, "greedy", seeds)},
    )
    actual = tactical_eval.batched_tactics(agent, pairs, "prince", expected["limit"], 2)
    assert actual.pop("split")["runs"] == len(pairs)
    groups = actual.pop("subgroups")
    assert groups["pre_contact"]["n"] + groups["post_contact"]["n"] == len(pairs)
    assert actual.pop("walled_starts") == 0
    assert actual.pop("walled_conquests") == 0
    assert actual.pop("walled_win_rate") is None
    assert actual == expected["policies"]["v2"]
