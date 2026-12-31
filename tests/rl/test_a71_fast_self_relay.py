"""Parent-only checkpoint inference and deterministic relay collection."""

import pytest
import test_a67_siege_nmf_and_eval_meta as a67
import torch

from rl import eval_compare, ppo, relay
from rl.vec_env import stack
from sim.env import Civ6EraEnv
from sim.snapshot_pool import SnapshotPool, play_to_era_relay

dry = a67.dry


def test_legacy_plans(dry):
    a67.test_gate(dry)  # All 13 pinned dry-run plans.


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(71)
    path = tmp_path / "v8.pt"
    ppo.PPO(
        arch="v8", obs_units_layout="nearest_14_10", obs_cities_layout="cap_reserve_1"
    ).save(path)
    return path


def test_legacy_bytes_and_ordered_workers(tmp_path, capsys, checkpoint, monkeypatch):
    start = 6350000
    args = [
        "--stage",
        "classical",
        "--difficulty",
        "prince",
        "--seed-start",
        str(start),
        "--size",
        "3",
        "--max-seeds",
        "12",
        "--checkpoint",
        str(checkpoint),
        "--checkpoint-eval-policy",
        "greedy",
    ]
    agent = ppo.PPO()
    agent.restore(checkpoint, weights_only=True)
    agent.model.eval()
    config = relay.env_config(Civ6EraEnv, "classical", "prince")
    env = Civ6EraEnv(relay.with_layouts(config, *a67.LAYOUTS))

    @torch.inference_mode()
    def serial(obs):
        logits, _ = agent.forward(ppo.tensors(stack([obs]), agent.device))
        return logits.argmax(-1).item()

    torch.set_num_threads(1)
    reference = tmp_path / "reference.jsonl"
    snaps = []
    for seed in range(start, start + 12):
        snap = play_to_era_relay(env, serial, seed, target_era=1)
        if snap is not None:
            snaps.append(snap)
        if len(snaps) == 3:
            break
    assert len(snaps) == 3
    SnapshotPool(snaps).save(reference)
    batches = []
    original = type(agent.model).relay_logits

    def observe(model, x):
        batches.append(len(x["action_mask"]))
        return original(model, x)

    monkeypatch.setattr(type(agent.model), "relay_logits", observe)
    for run, jobs in enumerate((1, 2, 2)):
        batches.clear()
        path = tmp_path / f"{run}.jsonl"
        relay.main([*args, "--jobs", str(jobs), "--output", str(path)])
        out = capsys.readouterr().out
        assert ("worker_torch=[False] workers=2" in out) == (jobs == 2)
        assert (2 in batches) == (jobs == 2)
        assert path.read_bytes() == reference.read_bytes()
        assert [s["seed"] for s in relay.load_pool(path, "classical")] == [
            s["seed"] for s in snaps
        ]


def test_mixed_era_rotation(tmp_path, checkpoint):
    outputs = []
    for jobs in (1, 2):
        path = tmp_path / f"mixed{jobs}.jsonl"
        relay.generate(
            output=path,
            stage="classical",
            difficulty="prince",
            seed_start=6350000,
            policies="conquest",
            checkpoint=checkpoint,
            checkpoint_eval_policy="greedy",
            size=4,
            max_seeds=12,
            jobs=jobs,
        )
        outputs.append(path.read_bytes())
    assert outputs[0] == outputs[1]


def test_sampling_streams(checkpoint):
    policy = relay.checkpoint_policy(checkpoint, temperature=0.8)
    seeds = [6350000, 6350001]
    singles = [policy(seed) for seed in seeds]
    rngs = [torch.Generator().manual_seed(seed) for seed in seeds]
    observations = [Civ6EraEnv({}).reset(seed=seed)[0] for seed in seeds]
    for order in ([0, 1], [1], [1, 0], [0, 1]):
        assert policy.batch(
            [observations[i] for i in order], [rngs[i] for i in order]
        ) == [singles[i](observations[i]) for i in order]


def test_masked_scores_and_tie_recheck(checkpoint, monkeypatch):
    agent = ppo.PPO(arch="v8")
    obs = Civ6EraEnv({}).reset(seed=6350000)[0]
    x = ppo.tensors(stack([obs, obs]), agent.device)
    with torch.inference_mode():
        for legal in (False, True):
            x["action_mask"][:, 0] = True
            x["action_mask"][:, 7:25] = legal
            assert torch.equal(agent.model.relay_logits(x), agent.forward(x)[0])

    # Simulate the S70 near-tie reversal without relying on a particular CPU kernel.
    def near_tie(self, batch):
        logits = torch.zeros(2, 96)
        logits[:, 1] = 1.2e-7
        logits[1, 1] = 1.0
        return logits

    monkeypatch.setattr(type(agent.model), "relay_logits", near_tie)
    monkeypatch.setattr(ppo.PPO, "forward", lambda self, x: (torch.zeros(1, 96), None))
    policy = relay.checkpoint_policy(checkpoint, eval_policy="greedy")
    assert policy.batch([obs, obs], [None, None]) == [0, 1]
    assert (policy.batch.rechecked, policy.batch.changed) == (1, 1)


def test_eval_jobs_metadata():
    from rl.mock_env import MockEnv

    results = [
        eval_compare.compare([], factory=MockEnv, jobs=jobs, episodes=2)
        for jobs in (1, 2)
    ]
    assert [r.pop("eval_jobs") for r in results] == [1, 2]
    assert results[0] == results[1]
