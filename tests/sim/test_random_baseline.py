"""L1: VIC-Random 100-episode completion + throughput report; Gemini contract auditor cross-check."""

from __future__ import annotations

import pytest

from sim.benchmark import run_benchmark, to_markdown
from sim.env import Civ6EraEnv


@pytest.mark.slow
def test_vic_random_100_episodes_complete(capsys: pytest.CaptureFixture[str]) -> None:
    res = run_benchmark(episodes=100, seed=0)
    with capsys.disabled():
        print("\n" + to_markdown(res))
    assert res["errors"] == 0
    assert res["empty_mask_violations"] == 0
    assert res["ended_at_max_turn_rate"] + (1.0 - res["survival_rate"]) == pytest.approx(1.0)
    assert res["env_steps_per_sec"] > 0
    assert all(0.0 <= x <= 1.0 for x in res["behavior_descriptor_mean"])


def test_gemini_contract_checker_crosscheck() -> None:
    cc = pytest.importorskip("eval.contract_checker")
    for seed in (42, 2026):
        report = cc.verify_env_contract(lambda: Civ6EraEnv(), seed=seed, max_steps=2000)
        assert report.overall_status == "✅ 통과", report.to_markdown()
