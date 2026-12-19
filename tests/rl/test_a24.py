"""Architecture selection, public tensor paths, and shared-pool experiments."""

import json

import pytest
import torch
from torch.distributions import Categorical

from rl import run_gate
from rl.eval_compare import evaluate_group
from rl.evolve import perturb
from rl.mock_env import MockEnv
from rl.models import EntityAttentionPolicy, Policy, build_policy
from rl.ppo import PPO, tensors, train
from rl.vec_env import SyncVecEnv


def observations():
    torch.set_num_threads(1)
    return tensors(SyncVecEnv(MockEnv).reset(), "cpu")


@pytest.mark.parametrize("amp", [False, True])
def test_attention_masks_and_gradients(amp):
    x = observations()
    model = build_policy("v2")
    assert isinstance(model, EntityAttentionPolicy)
    assert 1_500_000 < sum(p.numel() for p in model.parameters()) < 3_000_000
    for key in ("units", "cities"):
        mask = x[key + "_mask"]
        mask[:] = True
        mask[0] = False
        mask[1, 0] = False
        x[key].normal_()
        x[key][~mask] = torch.nan
        branch = getattr(model, key)
        embedded = branch.embed(x[key], mask)
        assert not embedded[~mask].any()
        pooled = branch(torch.randn(4, 128), embedded, mask)
        assert not pooled[0].any()
        torch.testing.assert_close(pooled[1, 128:256], embedded[1, 1:].amax(0))
        torch.testing.assert_close(pooled[1, 256:], embedded[1, 1:].mean(0))
    x["action_mask"][:, :2] = True
    x["action_mask"][:, 2:] = False
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        logits, value = model(x)
    assert logits.shape == (4, 96) and value.shape == (4, 1)
    dist = Categorical(logits=logits)
    assert not dist.probs[:, 2:].any()
    assert all(torch.isfinite(y).all() for y in (logits, value, dist.entropy()))
    (dist.logits[:, 0] + value[:, 0]).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    for branch in (model.cities, model.units):
        assert branch.attention.in_proj_weight.grad.abs().sum() > 0
    assert model.center[0].weight.grad.abs().sum() > 0
    x["action_mask"].zero_()
    with pytest.raises(ValueError, match="no legal"):
        model(x)


def test_active_slot_and_center_skip():
    x = observations()
    model = build_policy("v2")
    x["local_map"].normal_()
    for key in ("units", "cities"):
        x[key].normal_()
        x[key + "_mask"].fill_(True)
    seen = []
    model.center.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    reference = model(x)[0]
    torch.testing.assert_close(seen[0], x["local_map"][:, 7:10, 7:10].flatten(1))
    for key in ("units", "cities"):
        x[key][:, [1, 2]] = x[key][:, [2, 1]]
        torch.testing.assert_close(model(x)[0], reference)
        x[key][:, [0, 1]] = x[key][:, [1, 0]]
        assert not torch.allclose(model(x)[0], reference)
        x[key][:, [0, 1]] = x[key][:, [1, 0]]


def test_architecture_restore_and_evolve(tmp_path):
    x = observations()
    old = build_policy()
    assert type(old) is Policy
    legacy = tmp_path / "legacy.pt"
    torch.save({"model": old.state_dict()}, legacy)
    agent = PPO(arch="v2")
    perturb(agent.model, 0.1, "all")
    expected = agent.forward(x)
    path = tmp_path / "v2.pt"
    agent.save(path)
    assert torch.load(path, weights_only=True)["arch"] == "v2"
    agent.restore(legacy, weights_only=True)
    assert agent.arch == "v1"
    torch.testing.assert_close(old(x), agent.forward(x))
    agent.restore(path)
    assert agent.arch == "v2"
    torch.testing.assert_close(expected, agent.forward(x))
    assert agent.opt.param_groups[0]["params"][0] is next(agent.model.parameters())
    games = evaluate_group(
        ("VIC-Zero", path, "greedy"),
        factory=MockEnv,
        config={},
        seeds=[42],
        temperature=1.0,
    )
    assert "episode_metrics" in games[0]
    with pytest.raises(ValueError, match="architecture"):
        build_policy("unknown")


def test_auto_train_and_resume(tmp_path):
    chk = tmp_path / "parent.pt"
    PPO(arch="v2").save(chk)
    opts = {"out": tmp_path, "updates": 1, "workers": 1, "steps": 16, "eval_seeds": 1}
    train(**opts, init_weights=chk)
    train(**opts, resume=True)
    rows = [
        json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()
    ]
    assert [r["arch"] for r in rows] == ["v2", "v2"]
    assert all(r["worker_torch"] == [False] for r in rows)
    with pytest.raises(ValueError, match="arch"):
        train(**opts, arch="v1", resume=True)


def test_tag_shared_pools_and_handoff(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    opts = ["--preset", "gate_g", "--train-size", "64", "--val-size", "32", "--dry-run"]
    run_gate.main(opts)
    default = capsys.readouterr().out
    assert "--arch" not in default
    run_gate.main([*opts, "--arch", "v2", "--run-tag", "v2_s64", "--post-eval"])
    tagged = capsys.readouterr().out

    def pools(text):
        return [line for line in text.splitlines() if " -m rl.relay " in line]

    assert pools(tagged) == pools(default) and pools(tagged)
    assert tagged.count("--arch v2") == 6
    assert "--out runs/g20_s64_v32_k1_v2_s64 " in tagged
    assert "--init-weights runs/g20_s64_v32_k1_v2_s64/best_ppo.pt" in tagged
    assert "--relay-pool runs/g20_s64_v32_tr_cd_k1.jsonl" in tagged
    assert "g20_s64_v32_contact_v2_s64_discovery_report.md" in tagged
    assert not (tmp_path / "runs").exists()
    with pytest.raises(ValueError, match="run-tag"):
        run_gate.main([*opts, "--run-tag", "../bad"])


def test_contact_initial_network_matches_first_checkpoint(tmp_path, monkeypatch):
    from rl import contact_eval

    path = tmp_path / "v2.pt"
    PPO(arch="v2").save(path)
    monkeypatch.setattr(contact_eval, "load_pool", lambda *a, **k: [{"seed": 1234567}])
    architectures = []

    def episodes(self, *args, **kwargs):
        architectures.append(self.model.arch)
        return [{"episode_metrics": {"captured_ai_capitals": 0}}]

    monkeypatch.setattr(PPO, "episodes", episodes)
    result = contact_eval.diagnose("demo.jsonl", [path])
    assert architectures == ["v2", "v2"]
    assert [item["arch"] for item in result["results"]] == architectures
