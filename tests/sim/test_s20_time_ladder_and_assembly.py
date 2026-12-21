"""S20: reverse k-turn time ladder, public assembly filter and ``replay_inspector --compare-json``.

Pins that ``play_to_capture_countdown`` is deterministic, tags its snapshots (``contract_version`` 0.3.5,
``relay_mode`` siege_contact, ``turns_before_capture``), and that replaying the recorded actions from the ``k``
snapshot re-creates the capture exactly ``k`` turns later; that the ``min_units`` / ``max_dist`` contact filter
keeps its byte-identical defaults and reads public memory only; that ``--compare-json`` needs no simulation;
and that the deity 90/90 fingerprints are unchanged.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import replay_inspector
from sim.env import Civ6EraEnv
from sim.siege_anatomy import cliff_state, collect_countdown_snapshots, run_cliff
from sim.snapshot_pool import (
    CAPTURE_COUNTDOWN_KS,
    SnapshotPool,
    dumps,
    play_to_capture_countdown,
    play_to_siege_contact,
    play_to_siege_ladder,
    siege_contact,
)
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_CAP = 1_400_003  # conquest line takes an AI capital on T47 (prince, medieval)
SEED_NONE = 1_400_000  # no capture by T80


def _env() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})


def _pol() -> Any:
    return VICClassicConquestPolicy().select_action


@cache
def _countdown(seed: int) -> tuple[dict[int, dict[str, Any] | None], dict[str, Any]]:
    info: dict[str, Any] = {}
    return play_to_capture_countdown(_env(), _pol(), seed, max_turn=79, info=info), info


@cache
def _trace(seed: int) -> tuple[list[tuple[int, str, int]], int]:
    """(turn, state_hash, action) before every decision of a plain conquest playthrough, and the capture turn."""
    env = _env()
    pol = _pol()
    obs, _ = env.reset(seed=seed)
    w = env.world
    rows: list[tuple[int, str, int]] = []
    while not env.done:
        a = int(pol(obs))
        rows.append((int(w.turn), env.state_hash(), a))
        before = int(w.p["captured_ai_capitals"])
        obs, *_ = env.step(a)
        if int(w.p["captured_ai_capitals"]) > before:
            return rows, rows[-1][0]
    raise AssertionError("expected a capture")


# ---------------------------------------------------------------- ① capture countdown
def test_countdown_snapshots_and_metadata() -> None:
    out, info = _countdown(SEED_CAP)
    assert CAPTURE_COUNTDOWN_KS == (1, 2, 4, 8) and sorted(out) == [1, 2, 4, 8]
    t_cap = info["capture_turn"]
    assert t_cap == _trace(SEED_CAP)[1] == 47
    for k, snap in out.items():
        assert snap is not None
        assert snap["turn"] == t_cap - k and snap["seed"] == SEED_CAP
        assert snap["contract_version"] == "0.3.5"
        assert snap["relay_mode"] == "siege_contact" and snap["turns_before_capture"] == k
        assert {"config", "rng", "players", "cities"} <= set(snap) and not snap["decision"]["done"]
    # the target is a major AI's original capital that the player owns after the capture
    assert isinstance(info["city_id"], int)


def test_countdown_is_deterministic() -> None:
    a, ia = _countdown(SEED_CAP)
    info: dict[str, Any] = {}
    b = play_to_capture_countdown(_env(), _pol(), SEED_CAP, max_turn=79, info=info)
    assert ia == info
    assert {k: dumps(v) for k, v in a.items()} == {k: dumps(v) for k, v in b.items()}


def test_replaying_actions_captures_exactly_k_turns_later() -> None:
    rows, t_cap = _trace(SEED_CAP)
    out, info = _countdown(SEED_CAP)
    for k, snap in out.items():
        i = next(j for j, (t, _h, _a) in enumerate(rows) if t == t_cap - k)  # first decision of turn T_cap - k
        env = _env()
        env.load_snapshot(snap)
        assert env.state_hash() == rows[i][1]  # the tags do not touch the state
        w = env.world
        for t, h, a in rows[i:]:
            assert (int(w.turn), env.state_hash()) == (t, h)
            env.step(a)
        assert int(w.p["captured_ai_capitals"]) == 1 and env.done and env.won
        assert int(w.turn) - snap["turn"] == k
        assert int(w.cities[info["city_id"]]["owner"]) == 0


def test_countdown_none_cases() -> None:
    none, info = _countdown(SEED_NONE)
    assert none == {1: None, 2: None, 4: None, 8: None} and info == {}
    early = play_to_capture_countdown(_env(), _pol(), SEED_CAP, max_turn=40)
    assert set(early.values()) == {None}
    far = play_to_capture_countdown(_env(), _pol(), SEED_CAP, turns_before_capture=(3, 60))
    assert far[3] is not None and far[3]["turn"] == 44 and far[60] is None
    for bad in ((), (0, 1), (-2,)):
        with pytest.raises(ValueError, match="positive"):
            play_to_capture_countdown(_env(), _pol(), SEED_CAP, turns_before_capture=bad)


def test_countdown_pool_passes_rl_relay_validation(tmp_path: Path) -> None:
    from rl.relay import load_pool, validate

    snaps, targets = collect_countdown_snapshots(n=2, max_seeds=12)
    assert [len(v) for v in snaps.values()] == [2, 2, 2, 2]
    for label, pool in snaps.items():
        p = SnapshotPool(pool)
        assert (p.relay_mode, p.difficulty, p.contract_version) == ("siege_contact", "PRINCE", "0.3.5")
        validate(p, "medieval", "prince")
        path = tmp_path / f"{label}.jsonl"
        p.save(path)
        assert [s["turns_before_capture"] for s in load_pool(path, "medieval", "prince")] == [int(label[1:])] * 2
    # countdown physics: the target is the captured capital, every start is before the capture
    env = _env()
    for label, pool in snaps.items():
        for snap, cid in zip(pool, targets[label]):
            env.load_snapshot(snap)
            st = cliff_state(env.world, None, city_id=cid)
            assert st is not None and st["city_id"] == cid and st["target"] != 0
    a = run_cliff({"k1": snaps["k1"][:1]}, random_repeats=1, horizon=3, targets={"k1": targets["k1"][:1]})
    b = run_cliff({"k1": snaps["k1"][:1]}, random_repeats=1, horizon=3, targets={"k1": targets["k1"][:1]})
    assert a == b and a["k1"]["policies"]["conquest"]["fell"] in (0, 1)


# ---------------------------------------------------------------- ② assembly filter
@pytest.mark.parametrize("seed", [1_400_001, SEED_CAP])
def test_min_units_max_dist_defaults_are_byte_identical(seed: int) -> None:
    env = _env()
    plain = play_to_siege_contact(env, _pol(), seed, max_turn=79)
    explicit = play_to_siege_contact(env, _pol(), seed, max_turn=79, min_units=2, max_dist=3)
    ladder = play_to_siege_ladder(env, _pol(), seed, thresholds=[None], max_turn=79)
    ladder_explicit = play_to_siege_ladder(env, _pol(), seed, thresholds=[None], max_turn=79, min_units=2,
                                           max_dist=3)
    assert plain is not None
    assert dumps(plain) == dumps(explicit) == dumps(ladder[None]) == dumps(ladder_explicit[None])


def test_assembly_start_is_the_first_public_assembly() -> None:
    seed = SEED_CAP
    env = _env()
    snap = play_to_siege_contact(env, _pol(), seed, max_turn=79, min_units=4, max_dist=2)
    contact = play_to_siege_contact(env, _pol(), seed, max_turn=79)
    assert snap is not None and contact is not None and contact["turn"] <= snap["turn"]
    # no earlier decision point satisfied the assembly condition
    obs, _ = env.reset(seed=seed)
    pol = _pol()
    while env.export_snapshot()["turn"] < snap["turn"] or dumps(env.export_snapshot()) != dumps(
            {k: v for k, v in snap.items() if k != "relay_mode"}):
        assert siege_contact(env.world, 4, 2) is None
        obs, *_ = env.step(int(pol(obs)))
    hit = siege_contact(env.world, 4, 2)
    assert hit is not None and hit["units"] >= 4
    # public only: perturbing hidden state (true city HP, AI units) does not change the decision
    w = copy.deepcopy(env.world)
    city = w.cities[hit["city_id"]]
    city["hp"], city["wall_hp"] = 1, 0
    for u in list(w.units.values()):
        if int(u["owner"]) == hit["target"]:
            u["hp"] = 1
    assert siege_contact(w, 4, 2) == hit


# ---------------------------------------------------------------- ③ --compare-json
def test_compare_json_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                          monkeypatch: pytest.MonkeyPatch) -> None:
    env = _env()
    sums = {}
    for name in ("classic", "conquest"):
        sums[name] = replay_inspector.summarize_traces(
            [replay_inspector.record_episode_trace(env, replay_inspector.builtin_policy(name, s), s, policy_name=name)
             for s in (0, 1)])
        (tmp_path / f"{name}.json").write_text(json.dumps(sums[name]), encoding="utf-8")

    def no_sim(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("--compare-json must not build a simulator")

    monkeypatch.setattr(replay_inspector, "Civ6EraEnv", no_sim)
    out = tmp_path / "diff.json"
    assert replay_inspector.main(["--compare-json", str(tmp_path / "classic.json"), str(tmp_path / "conquest.json"),
                                  "--json", str(out)]) == 0
    want = replay_inspector.compare_summary_cards(sums["classic"], sums["conquest"], baseline_name="classic",
                                                  candidate_name="conquest")
    assert capsys.readouterr().out == replay_inspector.format_comparison_card(want)
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(want))
    # same policy on both sides -> distinguishable names
    assert replay_inspector.main(["--compare-json", str(tmp_path / "classic.json"),
                                  str(tmp_path / "classic.json")]) == 0
    assert "classic (cand) vs classic (base)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        replay_inspector.main(["--compare-json", "a.json", "b.json", "--compare", "classic,conquest"])
    with pytest.raises(ValueError, match="strategy summary"):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"schema": "x"}), encoding="utf-8")
        replay_inspector.main(["--compare-json", str(bad), str(tmp_path / "classic.json")])


# ---------------------------------------------------------------- ④ deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
