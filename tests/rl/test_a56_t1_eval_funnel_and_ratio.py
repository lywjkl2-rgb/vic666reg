"""A56 fresh-start comparison and T1-only relay override."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from eval import discovery_report
from rl import eval_compare, run_gate
from rl.mock_env import MockEnv
from rl.ppo import PPO
from rl.run_gate import option
from rl.vec_env import SubprocVecEnv
from sim.env import Civ6EraEnv

T1 = "--preset gate_t120 --include-k48 --include-t1"


@pytest.fixture
def dry(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")

    def run(flags):
        run_gate.main([*flags.split(), "--dry-run"])
        return capsys.readouterr().out

    return run


def test_defaults(dry):
    b1 = "--preset gate_t120 --arch v8 --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap --conquest-edge-fixes --rome-capture-effects"
    b5 = "--obs-cities-columns 20 --peace-treaty --loyalty --amenities --war-weariness --ai-noncapital-walls"
    tail = "--relay-jobs 4 --post-eval --stop-on-gate-pass"
    for flags, digest in {
        "--preset gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "--preset gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "--preset gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "--preset gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
        f"{b1} {tail}": "0037199bae9591aee18eb248cb84343966627f940c2233ac337b0e03ddcc353a",
        f"{b1} {b5} {tail}": "046d226ce35b6820918c9375b29ccf0fb98e0e27577f713fe02299efe1b8c9db",
        T1: "c00a44130a330be33a120d851b3419273677f6d6fc3f47c2ba70ac3dd18f568c",
    }.items():
        plan, marker, preview = dry(flags).partition("POST-EVAL preview")
        canonical = plan + marker + preview.replace("/", "\\")
        assert hashlib.sha256(canonical.encode()).hexdigest() == digest


def commands(output):
    return [line.split() for line in output.splitlines() if line.startswith("RUN ")]


@pytest.mark.parametrize("ratio", ["0.20", "0.9", "0.0"])
def test_ratio(dry, ratio):
    flags = f"{T1} --t1-relay-ratio {ratio}"
    *earlier, t1 = commands(dry(flags))
    assert earlier == commands(dry(T1))[:-1]
    assert float(option(t1, "--relay-ratio")) == float(ratio)
    assert "--eval-relay-pool" not in t1
    Path("k48.pt").touch()
    standalone = commands(
        dry(flags + " --start-from-step t120_t1 --init-weights k48.pt")
    )
    assert option(standalone[-1], "--init-weights") == "k48.pt"
    assert option(standalone[-1], "--max-turns") == "120"
    if float(ratio):
        assert len(standalone) == 2
        assert option(standalone[0], "--turns-before-capture") == "36,48"
        assert option(standalone[1], "--relay-pool-weights") == "0.80,0.20"
    else:
        assert len(standalone) == 1
        assert not {
            "--relay-pool",
            "--relay-pool-weights",
            "--relay-max-turns",
        }.intersection(standalone[0])


@pytest.mark.parametrize("ratio", ["-0.01", "0.91", "nan", "inf", None])
def test_invalid(dry, ratio, capsys):
    with pytest.raises(SystemExit) as error:
        dry(
            f"{T1} --t1-relay-ratio {ratio}"
            if ratio
            else "--preset gate_t120 --include-k48 --t1-relay-ratio 0"
        )
    assert error.value.code == 2
    assert "--t1-relay-ratio requires" in capsys.readouterr().err


class Scripted(MockEnv):
    @property
    def world(self):
        raise AssertionError("private state")

    def reset(self, *, seed):
        super().reset(seed=seed)
        self.i = seed - 200000
        self.actions = iter([[1, 6, 93, 93], [28], [0, 7], [0]][self.i])
        return self.public(), {}

    def public(self):
        obs = self.obs()
        obs["global"][19] = self.i < 3 and self.s["t"] == 0
        cities = obs["cities"]
        cities[:] = 0
        cities[0, [1, 3]] = 1
        cities[1, [2, 3]] = 1
        cities[3, 3] = 1  # masked capital
        obs["cities_mask"][:] = False
        obs["cities_mask"][:2] = True
        if (self.i, self.s["t"]) in ((0, 3), (1, 0)):
            obs["cities_mask"][2] = True
            cities[2, 3] = self.i == 0
        self.next_action = next(self.actions, None)
        obs["action_mask"][:] = False
        obs["action_mask"][self.next_action or 0] = True
        return obs

    def step(self, action):
        assert action == self.next_action
        self.s["t"] += 1
        obs = self.public()
        done = self.next_action is None
        info = self.info(done, self.i != 1)
        if done:
            info["won"] = self.i == 0
            info["episode_metrics"]["captured_ai_capitals"] = 1
        return obs, 0.3, done and self.i < 2, done and self.i >= 2, info


def test_funnel(tmp_path, monkeypatch, capsys):
    path = tmp_path / "model.pt"
    PPO(arch="v6", obs_cities_columns=20).save(path)
    monkeypatch.setattr(eval_compare, "MockEnv", Scripted)
    for policy in (
        eval_compare.VICClassicPolicy,
        eval_compare.VICClassicConquestPolicy,
    ):
        monkeypatch.setattr(
            policy, "select_action", lambda self, obs: int(obs["action_mask"].argmax())
        )
    out = tmp_path / "compare.json"
    eval_compare.main(
        [
            "--env",
            "mock",
            "--stage",
            "medieval",
            "--max-turns",
            "120",
            "--obs-cities-columns",
            "20",
            "--episodes",
            "4",
            "--extra-checkpoints",
            f"B7={path}",
            "--output",
            str(out),
        ]
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "T1 policy | win_rate" in capsys.readouterr().out
    assert set(payload["summary"]) == {
        "B7",
        "VIC-Random",
        "VIC-Classic",
        "VIC-Classic-Conquest",
    }
    for name, summary in payload["summary"].items():
        assert summary["t1_diagnostics"] == {
            "win_rate": 0.25,
            "loss_rate": 0.25,
            "timeout_rate": 0.5,
            "fitness": 0,
            "met_rate": 0.75,
            "enemy_city_sighted_rate": 0.5,
            "enemy_capital_sighted_rate": 0.25,
            "declare_war_rate": 0.25,
            "player_declared_war_win_count": 1,
            "player_declared_war_win_rate": 0.25,
            "ai_declared_war_win_count": 0,
            "ai_declared_war_win_rate": 0,
            "peaceful_win_count": 0,
            "peaceful_win_rate": 0,
            "move_rate": 0.25,
            "fortify_rate": 0.125,
            "pass_rate": 0.25,
        }
        assert [r["t1_diagnostics"]["decisions"] for r in payload["metrics"][name]] == [
            4,
            1,
            2,
            1,
        ]
        assert [r["score"] for r in payload["outcomes"][name]] == [1, -1, 0, 0]
    report = tmp_path / "discovery.md"
    assert discovery_report.main([str(out), "--out", str(report)]) == 0
    assert "B7" in report.read_text(encoding="utf-8")


def test_worker():
    cfg = eval_compare.env_config(Civ6EraEnv, "medieval", "prince", max_turns=120)
    with SubprocVecEnv(Civ6EraEnv, cfg, n=1) as workers:
        workers.reset(seed=1100000)
        assert workers.worker_torch == [False]
