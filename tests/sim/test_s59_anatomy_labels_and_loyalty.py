"""S59: ``sim.t1_anatomy`` -- column headers of several checkpoints, cities lost to loyalty by cause."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import Civ6EraEnv
from sim.l2_runner import check_public
from sim.world import PLAYER

ROOT = Path(__file__).resolve().parents[2]
SEED = 200030  # the conquest policy loses captured cities to loyalty in this game
CONFIG: dict[str, Any] = {"stage": "medieval", "max_turns": 120, "difficulty": "prince"}


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return t1.run_anatomy(preset="b5", seed_start=SEED, episodes=1)


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """A checkpoint agent without torch; it plays the last legal action."""
    agent = SimpleNamespace(
        obs_units_columns=16,
        obs_cities_columns=16,
        obs_units_layout="legacy",
        obs_cities_layout="legacy",
    )
    monkeypatch.setattr(t1, "_checkpoint_agent", lambda path: agent)
    monkeypatch.setattr(
        t1, "_greedy", lambda a: lambda obs: int(np.flatnonzero(obs["action_mask"])[-1])
    )


def _header(text: str) -> list[str]:
    line = next(x for x in text.splitlines() if x.startswith("| 항목 |"))
    return [x.strip() for x in line.strip("|").split("|")][1:]


# ---------------------------------------------------------------- ① labels
@pytest.mark.parametrize(
    ("path", "want"),
    [
        ("runs/b9/best_ppo.pt", "b9/best_ppo.pt"),
        ("/home/someone/runs/b9b/latest.pt", "b9b/latest.pt"),
        ("runs/b10/best_conquest.pt", "b10/best_conquest.pt"),
        ("runs/synced_ckpts/b9_t1.pt", "b9_t1.pt"),  # the name says it already
        ("best_ppo.pt", "best_ppo.pt"),
        ("../best_ppo.pt", "best_ppo.pt"),
    ],
)
def test_checkpoint_label(path: str, want: str) -> None:
    assert t1._checkpoint_label(path) == want


def test_equal_file_names_get_their_own_columns(
    stand_in: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outs = []
    for run in ("b6", "b9", "b9b"):
        ckpt = tmp_path / run / "best_ppo.pt"
        ckpt.parent.mkdir()
        ckpt.write_bytes(b"")
        outs.append(str(tmp_path / f"{run}.json"))
        args = ["--policy", "checkpoint", "--checkpoint", str(ckpt), "--episodes", "1"]
        assert t1.main([*args, "--json-out", outs[-1]]) == 0
        saved = Path(outs[-1]).read_text(encoding="utf-8")
        assert json.loads(saved)["checkpoint"] == "best_ppo.pt"  # as in S58
        assert str(tmp_path) not in saved
    capsys.readouterr()
    assert t1.main(["--render-from", *outs]) == 0
    assert _header(capsys.readouterr().out) == [
        f"{run}/best_ppo.pt · b1 · 16u+16c" for run in ("b6", "b9", "b9b")
    ]


def test_label_option(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = str(tmp_path / "a.json")
    assert (
        t1.main(["--episodes", "1", "--label", " 교사 정책 ", "--json-out", out]) == 0
    )
    played = capsys.readouterr().out
    assert _header(played) == ["교사 정책 · b1 · 16u+16c"]
    assert t1.main(["--render-from", out]) == 0
    assert capsys.readouterr().out == played
    args = ["--render-from", out, out, "--label", "x", "--label", "y"]
    assert t1.main(args) == 0
    assert _header(capsys.readouterr().out) == ["x · b1 · 16u+16c", "y · b1 · 16u+16c"]


@pytest.mark.parametrize("text", ["", "  ", "a|b", "a\nb", "a`b"])
def test_bad_label(text: str) -> None:
    with pytest.raises(ValueError, match="--label"):
        t1.run_anatomy(label=text, episodes=1)


def test_label_count_must_fit(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        t1.main(["--label", "a", "--label", "b"])
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"schema": t1.SCHEMA}), encoding="utf-8")
    with pytest.raises(SystemExit):
        t1.main(["--render-from", str(path), "--label", "a", "--label", "b"])


def test_reports_written_before_s59_still_render(
    report: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = copy.deepcopy(report)
    del old["label"]
    old["checkpoint"] = "best_ppo.pt"
    for g in old["games"]:
        del g["loyalty_losses"]
    fr = old["summary"]["friction"]
    for k in [k for k in fr if k.startswith("loyalty_lost_")]:
        del fr[k]
    paths = []
    for name in ("b9/anatomy", "b9b/anatomy", "b10_anatomy"):
        path = tmp_path / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(old), encoding="utf-8")
        paths.append(str(path))
    assert t1.main(["--render-from", *paths]) == 0
    text = capsys.readouterr().out
    assert _header(text) == [
        f"best_ppo.pt [{x}] · b5 · 16u+16c"
        for x in ("b9/anatomy", "b9b/anatomy", "b10_anatomy")
    ]
    assert "| — 주둔 / 무주둔 | — / — | — / — | — / — |" in text
    pair = t1.paired(old, report)
    assert pair is not None and pair["identical_games"] == 1


# ---------------------------------------------------------------- ② cities lost to loyalty
def test_losses_add_up(report: dict[str, Any]) -> None:
    fr = report["summary"]["friction"]
    n = fr["loyalty_cities_lost"]
    assert n > 0
    assert sum(fr[f"loyalty_lost_{o}"] for o in t1.LOSS_ORIGINS) == n
    assert fr["loyalty_lost_garrisoned"] + fr["loyalty_lost_ungarrisoned"] == n
    assert fr["loyalty_lost_turns_held"]["n"] == n
    losses = report["games"][0]["loyalty_losses"]
    assert len(losses) == n
    assert all(x["loyalty_change"] < 0 for x in losses)
    check_public(report)


def test_no_breakdown_without_the_rule() -> None:
    rep = t1.run_anatomy(preset="b1", seed_start=SEED, episodes=1)
    fr = rep["summary"]["friction"]
    keys = [k for k in fr if k.startswith("loyalty_lost_")]
    assert len(keys) == len(t1.LOSS_ORIGINS) + 6
    assert all(fr[k] is None for k in keys)
    assert rep["games"][0]["loyalty_losses"] is None


def test_watching_the_loyalty_step_changes_nothing(report: dict[str, Any]) -> None:
    assert report["games"][0]["loyalty_losses"]  # the watched branch was taken
    env = Civ6EraEnv({**CONFIG, **t1.PRESETS["b5"]})
    t1.play_episode(env, VICClassicConquestPolicy().select_action, SEED)
    plain = Civ6EraEnv({**CONFIG, **t1.PRESETS["b5"]})
    policy, done = VICClassicConquestPolicy(), False
    obs, _ = plain.reset(seed=SEED)
    while not done:
        obs, _, term, trunc, _ = plain.step(policy.select_action(obs))
        done = term or trunc
    assert env.state_hash() == plain.state_hash()


def _two_cities() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """The player's own first city and a rival's first city, with the collector watching."""
    env = Civ6EraEnv({**CONFIG, **t1.PRESETS["b5"]})
    env.reset(seed=200000)
    w = env.world
    assert w is not None
    ids = []
    for pid in (PLAYER, 1, 2):  # major 2 receives the lost ones
        own = w.owner_alive_cities(pid)
        if not own:
            u = next(u for u in w.units_of(pid).values() if u["type"] == w.SETTLER)
            w.found_city(pid, u["r"], u["c"])
            own = w.owner_alive_cities(pid)
        ids.append(own[0])
    return t1.T1Collector(env), w.cities[ids[0]], w.cities[ids[1]]


def _press(col: Any, city: dict[str, Any], change: float) -> None:
    """One loyalty step in which only ``city`` moves, to 0, toward major 2."""
    w = col.w
    city["loyalty"] = 1.0
    w._loyalty_pressure = lambda: {city["id"]: (0.0, 1.0, 2)}
    w.loyalty_change = lambda ct, pressure=None: change
    w._loyalty_turn()


@pytest.mark.parametrize("garrison", [False, True])
@pytest.mark.parametrize(
    ("founder", "orig_capital", "origin"),
    [
        (1, False, "captured_noncapital"),
        (1, True, "captured_capital"),
        (9, True, "captured_city_state"),
    ],
)
def test_origin_and_garrison(
    founder: int, orig_capital: bool, origin: str, garrison: bool
) -> None:
    col, home, city = _two_cities()
    w = col.w
    w._capture_city(PLAYER, city)
    city.update(orig_owner=founder, orig_capital=orig_capital)
    w.players[founder]["at_war"] = True
    for occ in (w.mil, w.civ, w.sup):
        if occ[city["r"], city["c"]] >= 0:
            w.remove_unit(int(occ[city["r"], city["c"]]))
    if garrison:
        w.spawn_unit(PLAYER, w.WARRIOR, city["r"], city["c"])
    _press(col, city, -3.0)
    (loss,) = col.losses
    assert city["owner"] == 2
    assert (loss["origin"], loss["garrisoned"]) == (origin, garrison)
    assert loss["garrison_would_hold"] is (not garrison)  # -3 + 5 >= 0
    assert loss["turns_held"] == 0
    d = t1.dist(home["r"], home["c"], city["r"], city["c"])
    assert loss["support_cities"] == int(d <= 9)


def test_own_and_joined_city() -> None:
    col, home, city = _two_cities()
    _press(col, home, -20.0)
    assert [(x["origin"], x["palace"]) for x in col.losses] == [("own_settled", True)]
    assert not col.losses[0]["garrison_would_hold"]
    col.joined.add(city["id"])
    city["owner"] = PLAYER
    col.w._city_owner_cache = None
    col.own_since[city["id"]] = col.w.turn
    assert col._city_loyalty(city)["origin"] == "joined"


# ---------------------------------------------------------------- ③ imports
def test_import_without_torch() -> None:
    code = (
        "import sys, sim.t1_anatomy; "
        "assert not {m.split('.')[0] for m in sys.modules} & {'torch', 'rl'}"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)
