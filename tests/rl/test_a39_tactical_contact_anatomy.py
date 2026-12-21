"""S39 batch parity, public policy inputs and legacy CLI guarantees."""

import hashlib
import json
import sys
from collections import Counter

import pytest
import torch

from rl import run_gate, tactical_eval
from rl.ppo import PPO
from sim import siege_anatomy as siege
from sim.replay_inspector import forbidden_keys_in


def test_contact_cli(tmp_path, monkeypatch, capsys):
    torch.set_num_threads(1)
    torch.manual_seed(39)
    pool = siege.collect_gate_pool("prince", "va", "contact", 3)["contact"]
    assert len(pool["snaps"]) == 3
    monkeypatch.setattr(siege, "collect_gate_pool", lambda *args: {"contact": pool})
    path = tmp_path / "v5.pt"
    units, cities = siege.BUNDLE_LAYOUTS
    agent = PPO(
        device="cpu", arch="v5", obs_units_layout=units, obs_cities_layout=cities
    )
    agent.save(path)
    agent.model.eval()
    seeds = [s["seed"] for s in pool["snaps"]]
    # Compare every public tensor (including the legal mask) independent of
    # worker order, and verify that inference actually combines observations.
    seen = Counter()
    sizes = set()
    forward = PPO.forward

    def observe(self, batch):
        sizes.add(len(batch["action_mask"]))
        for i in range(len(batch["action_mask"])):
            digest = hashlib.sha256()
            for key, tensor in sorted(batch.items()):
                value = tensor[i].cpu().numpy()
                digest.update(str((key, value.shape, value.dtype)).encode())
                digest.update(value.tobytes())
            seen[digest.digest()] += 1
        return forward(self, batch)

    monkeypatch.setattr(PPO, "forward", observe)
    # policy_factory pins the checkpoint layouts on the env. S39 shares an
    # env across policies, so run the legacy teacher in a separate call.
    ref = siege.contact_stage_runs(pool, "contact", policies=["conquest"])
    learned = siege.contact_stage_runs(
        pool,
        "contact",
        policies=(),
        extra={"v5": tactical_eval.policy_factory(agent, "greedy", seeds)},
    )
    ref["runs"].update(learned["runs"])
    expected = seen.copy()
    assert expected and sizes == {1}
    out = tmp_path / "report.json"

    def run(*args):
        seen.clear()
        sizes.clear()
        tactical_eval.main(
            [
                "--stage",
                "contact",
                "--device",
                "cpu",
                "--checkpoints",
                f"v5={path}",
                "--json",
                str(out),
                *args,
            ]
        )
        return json.loads(out.read_text(encoding="utf-8")), capsys.readouterr().out

    # greedy_shard raises if torch is loaded at entry or after any rollout.
    data, md = run("--contact-anatomy", "--jobs", "2")
    assert 2 in sizes and seen == expected
    assert data["official"] is False and not forbidden_keys_in(data)
    assert data["start_table"] == siege.start_table(ref["starts"], ref["runs"], seeds)
    for name, records in ref["runs"].items():
        summary = siege.summarize_contact(ref["starts"], records, 0.1875)
        assert {k: data["policies"][name][k] for k in summary} == summary
        assert set(summary["strata"]) == set(siege.CONTACT_STRATA)
        assert data["policies"][name]["front_peak"] == pytest.approx(
            sum(r["split"]["front_peak"] for r in records) / len(records)
        )
    assert all(
        k in md
        for k in (
            "full",
            "short",
            "won_starts",
            "start_table",
            "split",
            "s35",
            "tactics",
            "outcome",
            str(seeds[0]),
        )
    )
    assert run("--contact-anatomy") == (data, md)
    legacy, text = run()
    baseline = tactical_eval.serial_tactics(pool, "contact", policies=["conquest"])
    learned = tactical_eval.serial_tactics(
        pool,
        "contact",
        difficulty="prince",
        policies=(),
        extra={"v5": tactical_eval.policy_factory(agent, "greedy", seeds)},
    )
    baseline["policies"].update(learned["policies"])
    baseline["baseline_layout"] = baseline.pop("layout")
    baseline.update(eval_policy="greedy", official=False)
    baseline["policies"]["v5"].update(
        arch="v5", obs_units_layout=units, obs_cities_layout=cities
    )
    assert legacy == baseline
    assert "start_table" not in text and "① 선봉 소모" in text


def test_worker_torch_guard():
    # This process already has torch loaded. The worker must refuse it.
    pipe, peer = tactical_eval.mp.Pipe()
    with peer, pytest.raises(RuntimeError, match="Torch imported"):
        tactical_eval.greedy_shard(pipe, {}, 1, contact=True)


def test_reject_private_diagnostics(monkeypatch):
    monkeypatch.setattr(
        tactical_eval,
        "contact_report",
        lambda *args: {"layout": "legacy", "start_table": [{"ai_units": []}]},
    )
    with pytest.raises(ValueError, match="Forbidden keys"):
        tactical_eval.evaluate(
            {"snaps": [{}], "cids": [1]},
            "prince",
            "contact",
            {},
            [],
            "greedy",
            "cpu",
            False,
            contact_anatomy=True,
        )


def test_gate_defaults(tmp_path, monkeypatch, capsys):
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
