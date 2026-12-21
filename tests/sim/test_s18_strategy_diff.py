"""S18: multi-policy strategy comparison card + v0.3.5 medieval L2 end-to-end smoke.

``compare_summary_cards`` / ``format_comparison_card`` only read two ``summarize_traces`` summaries, so they
cannot touch observations, rules or RNG; the deity 90/90 fingerprints are re-checked to prove it.
"""

from __future__ import annotations

import copy
import json
import math
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.l2_runner import calibrate, run_l2_trajectory
from sim.l2_runner import main as l2_main
from sim.replay_inspector import (
    DIFF_SCHEMA,
    FORBIDDEN_KEYS,
    builtin_policy,
    compare_summary_cards,
    forbidden_keys_in,
    format_comparison_card,
    format_multi_seed_card,
    main,
    record_episode_trace,
    summarize_traces,
)
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS


@cache
def _summary(policy: str, difficulty: str = "prince", seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, Any]:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    return summarize_traces([record_episode_trace(env, builtin_policy(policy, s), s, policy_name=policy)
                             for s in seeds])


def _s(policy: str, **kw: Any) -> dict[str, Any]:
    return copy.deepcopy(_summary(policy, **kw))


# ---------------------------------------------------------------- numbers
def test_compare_exact_numbers_and_l2() -> None:
    base, cand = _s("classic"), _s("classic")
    base["rates"].update(won=0.1, survived=1.0, ai_capital_captured=0.0)
    cand["rates"].update(won=0.4, survived=0.7, ai_capital_captured=0.3)
    base["per_episode_mean"].update(cities_count=1.3, chops=0.7, trained_legion=0.0, trained_trebuchet=0.0)
    cand["per_episode_mean"].update(cities_count=1.9, chops=1.2, trained_legion=0.3, trained_trebuchet=0.5)
    base["second_city_turn"].update(n=3, mean=15.7)
    cand["second_city_turn"].update(n=4, mean=26.2)
    base["first_war_declared_turn"].update(n=0, mean=None)
    cand["first_war_declared_turn"].update(n=7, mean=29.4)
    base["behavior_descriptor_mean"] = [0.0, 0.0, 0.0, 0.0]
    cand["behavior_descriptor_mean"] = [0.3, 0.4, 0.0, 0.0]
    d = compare_summary_cards(base, cand, baseline_name="classic", candidate_name="rl")
    m = d["metrics"]
    assert d["schema"] == DIFF_SCHEMA
    assert m["win_rate"] == {"kind": "rate", "baseline": 0.1, "candidate": 0.4, "delta": 0.3}
    assert m["survival_rate"]["delta"] == -0.3
    assert m["capital_capture_rate"]["delta"] == 0.3
    assert m["mean_cities"]["delta"] == 0.6
    assert m["chops_per_game"]["delta"] == 0.5
    assert m["legions_per_game"]["delta"] == 0.3
    assert m["trebuchets_per_game"]["delta"] == 0.5
    assert m["city2_turn_mean"] == {"kind": "turn", "baseline_n": 3, "candidate_n": 4,
                                    "baseline": 15.7, "candidate": 26.2, "delta": 10.5}
    assert m["first_war_turn_mean"]["baseline"] is None and m["first_war_turn_mean"]["delta"] is None
    assert m["first_war_turn_mean"]["candidate_n"] == 7
    assert d["bd"]["delta"] == [0.3, 0.4, 0.0, 0.0]
    assert math.isclose(d["bd"]["l2"], 0.5)
    card = format_comparison_card(d)
    assert "| 승리율 | 10% | 40% | +30%p |" in card
    assert "| 2번째 도시 턴 | T15.7 (3판) | T26.2 (4판) | +10.5턴 |" in card
    assert "| 첫 선전포고 턴 | 없음 | T29.4 (7판) | — |" in card
    assert "L2 0.500" in card


def test_self_comparison_is_zero_and_openings_match() -> None:
    s = _s("conquest")
    d = compare_summary_cards(s, copy.deepcopy(s))
    assert d["same_seeds"] and d["same_setting"]
    assert all(r["delta"] in (0, 0.0, None) for r in d["metrics"].values())
    assert d["bd"]["l2"] == 0.0 and set(d["bd"]["delta"]) == {0.0}
    for od in d["openings"].values():
        assert od["top1_match"] and od["baseline_top"] == od["candidate_top"]


def test_classic_vs_conquest_openings_differ() -> None:
    d = compare_summary_cards(_s("classic"), _s("conquest"), baseline_name="classic", candidate_name="conquest")
    assert d["openings"]["tech"]["baseline_top"] == ["ANIMAL_HUSBANDRY", "MINING", "POTTERY"]
    assert d["openings"]["tech"]["candidate_top"] == ["MINING", "BRONZE_WORKING", "IRON_WORKING"]
    assert not d["openings"]["tech"]["top1_match"]
    assert d["metrics"]["declared_war_rate"]["delta"] > 0
    assert d["bd"]["l2"] > 0
    assert (d["baseline"]["name"], d["candidate"]["name"]) == ("classic", "conquest")
    assert d["baseline"]["difficulties"] == ["prince"]


def test_mismatched_settings_are_flagged() -> None:
    d = compare_summary_cards(_s("classic"), _s("classic", seeds=(3, 4)))
    assert not d["same_seeds"] and d["same_setting"]
    assert "⚠️ 조건 다름" in format_comparison_card(d)
    d2 = compare_summary_cards(_s("classic"), _s("classic", difficulty="deity"))
    assert not d2["same_setting"]


# ---------------------------------------------------------------- public info / purity / determinism
def test_forbidden_keys_and_schema_guard() -> None:
    base, cand = _s("classic"), _s("conquest")
    d = compare_summary_cards(base, cand)
    assert d["forbidden_keys"] == 0 and forbidden_keys_in(d) == []
    assert "금지 키 0건" in format_comparison_card(d)
    leaky = copy.deepcopy(cand)
    leaky["per_episode_mean"][min(FORBIDDEN_KEYS)] = 1
    with pytest.raises(ValueError, match="forbidden"):
        compare_summary_cards(base, leaky)
    with pytest.raises(ValueError, match="strategy summary"):
        compare_summary_cards(base, {**cand, "schema": "x"})
    with pytest.raises(ValueError, match="strategy diff"):
        format_comparison_card({"schema": "x"})


def test_compare_is_pure_and_deterministic() -> None:
    base, cand = _s("classic"), _s("conquest")
    b0, c0 = copy.deepcopy(base), copy.deepcopy(cand)
    d1 = compare_summary_cards(base, cand)
    d2 = compare_summary_cards(base, cand)
    assert (base, cand) == (b0, c0)  # inputs untouched
    assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)
    assert format_comparison_card(d1) == format_comparison_card(d2)
    # recomputing the summaries from scratch gives the same card (simulation determinism)
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})
    again = summarize_traces([record_episode_trace(env, builtin_policy("conquest", s), s, policy_name="conquest")
                              for s in (0, 1, 2)])
    assert compare_summary_cards(base, again) == d1


# ---------------------------------------------------------------- CLI
def test_compare_cli_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "diff.json"
    assert main(["--stage", "medieval", "--difficulty", "prince", "--compare", "classic,conquest",
                 "--seeds", "0:3", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    want = compare_summary_cards(_s("classic"), _s("conquest"), baseline_name="classic", candidate_name="conquest")
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(want))
    assert text == format_comparison_card(want)
    assert text.startswith("### 전략 비교 — conquest vs classic · medieval")
    for bad in ("classic", "classic,nope", "classic,conquest,random"):
        with pytest.raises(SystemExit):
            main(["--stage", "medieval", "--compare", bad])


def test_single_policy_cli_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--stage", "medieval", "--difficulty", "prince", "--policy", "classic", "--seeds", "0:3"]) == 0
    assert capsys.readouterr().out == format_multi_seed_card(_s("classic"))


# ---------------------------------------------------------------- medieval L2 end-to-end (synthetic)
def _synthetic_real(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A synthetic vic666idle-shaped T1..T80 trajectory (no real log): the sim's own summaries, deterministically
    perturbed, with every 7th turn missing."""
    out = []
    for s in summaries:
        if s["turn"] % 7 == 0:
            continue
        r = dict(s)
        r["gold"] = float(r["gold"]) + 5.0
        r["science_pt"] = round(float(r["science_pt"]) * 1.1, 2)
        out.append(r)
    return out


@pytest.mark.parametrize("difficulty", ["prince", "deity"])
def test_medieval_l2_end_to_end(difficulty: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = run_l2_trajectory(Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS}),
                                builtin_policy("classic", 0), 0, policy_name="classic")
    sims = payload["l2_turn_summaries"]
    assert payload["complete"] and [s["turn"] for s in sims] == list(range(1, 81))
    real = _synthetic_real(sims)
    report = calibrate(payload, real)
    d = report.to_dict()
    assert d["aligned_turns"] == [t for t in range(1, 81) if t % 7]
    assert len(d["metrics"]) == len(payload["fields"]) - 1  # every field but "turn"
    gold = next(m for m in d["metrics"] if m["metric"] == "gold")
    assert math.isclose(gold["mean_signed_bias"], -5.0) and math.isclose(gold["mae"], 5.0)
    assert all(inv["status"] != "❌ 실패" for inv in d["invariants"])
    assert forbidden_keys_in(d) == [] and forbidden_keys_in(payload) == []
    # the CLI path (--real) produces the same Markdown report
    path = tmp_path / "real.json"
    path.write_text(json.dumps({"l2_turn_summaries": real}), encoding="utf-8")
    assert l2_main(["--stage", "medieval", "--difficulty", difficulty, "--real", str(path)]) == 0
    md = capsys.readouterr().out
    assert md == report.to_markdown()
    assert "69 (`T1..T80`)" in md


# ---------------------------------------------------------------- deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
