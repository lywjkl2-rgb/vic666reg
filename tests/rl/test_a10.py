"""S09 trace aggregation, discovery handoff and long-run summaries."""

import json

import numpy as np
import pytest

from eval import discovery_report
from rl import eval_compare, log_summary
from rl.map_elites import Archive
from rl.ppo import PPO
from sim import replay_inspector


def test_strategy_cards_and_discovery(tmp_path, monkeypatch):
    checkpoint = tmp_path / "latest.pt"
    PPO().save(checkpoint)
    archive = Archive()
    archive.insert([0] * 4, 0, checkpoint)
    archive.save(tmp_path / "archive.json")
    batches = {}
    evaluate = eval_compare.evaluate_group

    def cached(task, **kwargs):
        name = task[0]
        if name not in batches:
            batches[name] = evaluate(task, **kwargs)
        return batches[name]

    monkeypatch.setattr(eval_compare, "evaluate_group", cached)
    original = replay_inspector.record_episode_trace
    seen = []

    def trace(env, policy, seed, *, policy_name):
        actions = []

        def record(obs):
            actions.append(policy(obs))
            return actions[-1]

        result = original(env, record, seed, policy_name=policy_name)
        expected = batches[policy_name][seed - 200000]
        assert actions == expected["actions"]
        np.testing.assert_array_equal(
            result["outcome"]["behavior_descriptor"], expected["behavior_descriptor"]
        )
        seen.append(result)
        return result

    monkeypatch.setattr(replay_inspector, "record_episode_trace", trace)
    card = tmp_path / "card.md"
    options = {"eval_policy": "stochastic", "strategy_card_out": card}
    data = eval_compare.compare([tmp_path], **options)
    meta = data["strategy_card"]
    assert meta["episodes"] == 8
    assert meta["seeds"] == [t["seed"] for t in seen] == list(range(200000, 200008))
    markdown = card.read_text(encoding="utf-8")
    assert len(markdown.splitlines()) <= 20
    assert markdown == replay_inspector.format_multi_seed_card(
        replay_inspector.summarize_traces(seen)
    )
    result = tmp_path / "compare.json"
    result.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    report = tmp_path / "report.md"
    assert (
        discovery_report.main(
            [str(result), "--strategy-card", str(card), "--out", str(report)]
        )
        == 0
    )
    assert markdown.strip() in report.read_text(encoding="utf-8")
    seen.clear()
    single = eval_compare.compare([tmp_path], card_seeds=1, **options)
    assert single["outcomes"] == data["outcomes"]
    name = meta["policy"]
    expected = min(
        data["outcomes"][name],
        key=lambda row: abs(row["score"] - data["summary"][name]["score"]),
    )
    assert single["strategy_card"]["seed"] == expected["seed"]
    assert len(seen) == 1 and card.read_text(
        encoding="utf-8"
    ) == replay_inspector.format_strategy_card(seen[0])


@pytest.mark.parametrize("n", [0, 31])
def test_card_bounds(n):
    with pytest.raises(ValueError, match="card_seeds"):
        eval_compare.compare([], card_seeds=n)


def test_summary_cli(tmp_path, capsys):
    log = tmp_path / "train.jsonl"
    rows = [
        {
            "iteration": 1,
            "fitness": -0.1,
            "kl_batch_fraction": 0.5,
            "worker_torch": [False, False],
            "rss_bytes": 123,
            "legions_trained": 2,
            "cuda_peak_reserved": 456,
        },
        {
            "iteration": 2,
            "evaluated": True,
            "fitness": -0.2,
            "kl_batch_fraction": 1,
            "survival_rate": 0.8,
            "zero_city_rate": 0.1,
            "captured_ai_capitals": 0,
            "legions_trained": 0,
            "worker_torch": False,
            "cuda_peak_reserved": None,
        },
        {
            "iteration": 3,
            "evaluated": False,
            "fitness": 1,
            "kl_batch_fraction": 0,
            "worker_torch": [True],
            "rss_bytes": 999,
            "cuda_peak_reserved": 999,
        },
    ]
    log.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8-sig")
    log_summary.main([str(log)])
    md = capsys.readouterr().out
    for expected in [
        "최고 fitness (회차) | -0.1 (1)",
        "최종 fitness (회차) | -0.2 (2)",
        "1 / 0.75",
        "0 / 1",
        "0.8 / 0.8",
        "0.1 / 0.1",
        "0 / 0",
        "false",
        "123 B",
        "456 B",
    ]:
        assert expected in md
    assert "999" not in md
    assert "없습니다" in log_summary.summarize(rows[2:])
    assert "—" in log_summary.summarize([{"fitness": 0}])


def test_grid():
    archive = Archive()
    archive.insert([1, 0, 0, 0], 0, "edge")
    archive.insert([0, 1, 0, 0], -1, "lower")
    md = log_summary.grid(archive)
    assert "2/64" in md and "QD -1" in md
    assert "| 0 | " + "— | " * 7 + "0 |" in md
    assert "| 0.875 | -1 |" in md
