"""A37 diagnostic parity and Gate stage transitions."""

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

from rl import run_gate, tactical_eval
from rl.ppo import PPO, train
from sim import siege_anatomy as siege
from sim.replay_inspector import forbidden_keys_in


def test_split_cli(tmp_path, monkeypatch, capsys):
    torch.set_num_threads(1)
    torch.manual_seed(37)
    pool = siege.collect_gate_pool("prince", "va", "cd", 2)["k8"]
    assert len(pool["snaps"]) == 2
    monkeypatch.setattr(siege, "collect_gate_pool", lambda *args: {"k8": pool})
    paths = []
    for arch in ("v3", "v4"):
        path = tmp_path / f"{arch}.pt"
        units, cities = siege.BUNDLE_LAYOUTS
        PPO(arch=arch, obs_units_layout=units, obs_cities_layout=cities).save(path)
        paths.append(f"{arch}={path}")

    def run(jobs):
        out = tmp_path / f"{jobs}.json"
        tactical_eval.main(
            [
                "--device",
                "cpu",
                "--jobs",
                str(jobs),
                "--checkpoints",
                ",".join(paths),
                "--json",
                str(out),
            ]
        )
        return json.loads(out.read_text()), capsys.readouterr().out

    data, md = run(1)
    assert run(2) == (data, md)
    assert not forbidden_keys_in(data) and data["official"] is False
    assert all(
        t in md
        for t in ("① 선봉 소모", "② 후속 미합류", "③ 접촉 유지·함락 실패", "①∧②")
    )
    legacy = siege.run_tactical_geometry(pool, "k8", policies=["conquest"])
    legacy["baseline_layout"] = legacy.pop("layout")
    legacy.update(eval_policy="greedy", official=False)
    assert set(data["policies"]) == {"conquest", "v3", "v4"}
    for row in data["policies"].values():
        assert row.pop("walled_starts") == 0
        assert row.pop("walled_conquests") == 0
        assert row.pop("walled_win_rate") is None
        groups = row.pop("subgroups")
        assert groups["pre_war"]["won"] + groups["at_war"]["won"] == row["won"]
        split = row.pop("split")
        assert split["runs"] == row["runs"] == 2
        assert split["won"] == row["won"]
        assert sum(split["causes"].values()) == split["fails"] == 2 - row["won"]
    for arch in ("v3", "v4"):
        assert data["policies"].pop(arch)["arch"] == arch
    assert data == legacy


def test_transition_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base = [
        "--dry-run",
        "--preset",
        "gate_g",
        "--train-size",
        "128",
        "--val-size",
        "32",
        "--critic-warmup-updates",
        "3",
    ]

    def commands(*args):
        run_gate.main([*base, *args])
        lines = capsys.readouterr().out.splitlines()
        cmds = [
            line.split(" -m rl.ppo ")[1].split()
            for line in lines
            if " -m rl.ppo " in line
        ]
        for cmd in cmds:
            assert cmd.count("--critic-warmup-updates") == 1
            assert run_gate.option(cmd, "--critic-warmup-updates") == "3"
        return cmds

    cmds = commands("--arch", "v4", "--run-tag", "v4test")
    stages = ["k1", "k2", "k4", "k8", "assembly", "contact"]
    assert "--init-weights" not in cmds[0]
    for i, (cmd, stage) in enumerate(zip(cmds, stages, strict=True)):
        assert (
            Path(run_gate.option(cmd, "--out")).name == f"g20_s128_v32_{stage}_v4test"
        )
        if i:
            assert (
                Path(run_gate.option(cmd, "--init-weights"))
                == Path(run_gate.option(cmds[i - 1], "--out")) / "best_ppo.pt"
            )
    init = Path("assembly.pt")
    init.touch()
    (contact,) = commands(
        "--arch",
        "v3",
        "--run-tag",
        "a34_r29_v3_cnt",
        "--start-from-step",
        "g20_s128_v32_contact",
        "--init-weights",
        str(init),
    )
    assert run_gate.option(contact, "--init-weights") == str(init)
    assert (
        Path(run_gate.option(contact, "--out")).name
        == "g20_s128_v32_contact_a34_r29_v3_cnt"
    )


@pytest.mark.parametrize("arch", ["v3", "v4"])
def test_transition_freeze(tmp_path, monkeypatch, arch):
    torch.set_num_threads(1)
    init = tmp_path / "assembly.pt"
    source = PPO(arch=arch)
    source.save(init)
    original = PPO.update

    def track(self, *args, **kwargs):
        params = dict(self.model.named_parameters())
        if self.iteration == 0:
            assert isinstance(self.opt, torch.optim.AdamW)
            assert not self.opt.state
            for name, p in params.items():
                assert torch.equal(p.cpu(), source.model.get_parameter(name))
                # Stress the freeze with existing AdamW moments on every parameter.
                p.grad = torch.ones_like(p)
            self.opt.step()
        before = {k: p.detach().clone() for k, p in params.items()}
        state = {
            k: {n: t.clone() for n, t in self.opt.state[p].items()}
            for k, p in params.items()
        }
        result = original(self, *args, **kwargs)
        changed = {k for k, p in params.items() if not torch.equal(before[k], p)}
        if kwargs["critic_warmup"]:
            assert changed == {"critic.weight", "critic.bias"}
            for k, p in params.items():
                if k not in changed:
                    assert p.grad is None
                    for n, t in state[k].items():
                        assert torch.equal(self.opt.state[p][n], t)
        else:
            assert "actor.weight" in changed
        return result

    monkeypatch.setattr(PPO, "update", track)
    train(
        out=tmp_path,
        init_weights=init,
        arch=arch,
        workers=1,
        steps=32,
        updates=4,
        eval_seeds=1,
        critic_warmup_updates=3,
        weight_decay=1e-4,
        sil_coef=0.02,
        sil_max_adv=0.3,
    )
    rows = [
        json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()
    ]
    assert [r["critic_warmup"] for r in rows] == [True, True, True, False]
    assert all(r["worker_torch"] == [False] for r in rows)
    assert all(r["sil_loss"] == 0 and not r["kl_stopped"] for r in rows[:3])


def test_default_gate_hashes(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        run_gate.main(["--preset", preset, "--dry-run"])
        assert hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest
