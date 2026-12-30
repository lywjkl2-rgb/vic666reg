"""A69 public siege positions and tactical splits."""

import json

import pytest
import test_a67_siege_nmf_and_eval_meta as a67
from test_a64_walled_target_relay import B1, FLAG

from rl import ppo, relay, tactical_eval
from sim.env import Civ6EraEnv

dry = a67.dry
DIST = "--min-rear-siege-dist"


def test_legacy_plans(dry):
    a67.test_gate(dry)  # All 13 pinned plans including weighted pw0.


def test_public_siege_distance():
    env = Civ6EraEnv({"stage": "medieval"})
    env.reset(seed=6150013)
    world = env.world
    ids = world.r.item_by_key
    city = {"owner": 1, "capital": True, "r": 0, "c": 0}
    far = {"owner": 0, "type": ids["WARRIOR"], "hp": 1, "r": 0, "c": 9}
    snap = {"known_cities": {"7": city}, "units": [far], "cities": [city]}
    assert not relay.rear_siege_start(snap, 7, world, 9)
    for key in ("CATAPULT", "TREBUCHET", "BATTERING_RAM", "SIEGE_TOWER"):
        u = far | {"type": ids[key]}
        snap["units"] = [far, u | {"c": 8}, u | {"hp": 0}, u | {"owner": 1}]
        assert not relay.rear_siege_start(snap, 7, world, 9)
        snap["units"].append(u)
        assert relay.rear_siege_start(snap, 7, world, 9)
        assert not relay.rear_siege_start(snap, 7, world, 10)
    assert not relay.rear_siege_start(snap, 8, world, 9)
    for memory in (
        {},
        {7: city | {"capital": False}},
        {7: city | {"owner": 0}},
        {7: city | {"owner": world.n_major}},
    ):
        snap["known_cities"] = memory
        assert not relay.rear_siege_start(snap, 7, world, 9)


@pytest.mark.parametrize("distance", [0, -1, 1.5, True, "5"])
def test_invalid_distance(distance):
    with pytest.raises(ValueError, match=DIST):
        relay.generate(target="capture_countdown", min_rear_siege_dist=distance)


def test_invalid_mode_and_cli():
    with pytest.raises(ValueError, match=DIST):
        relay.generate(target="era", min_rear_siege_dist=1)
    with pytest.raises(SystemExit):
        tactical_eval.main(["--checkpoints", "model=unused.pt", DIST, "0"])


def test_split_repeats_and_empty_group():
    rows = [
        {"start": 0, "won": True},
        {"start": 0, "won": False},
        {"start": 1, "won": True},
    ]
    assert "rear_siege_starts" not in tactical_eval._walled_summary(rows)
    summary = tactical_eval._walled_summary(rows, rear_siege=[True, False])
    assert summary["rear_siege_starts"] == 2
    assert summary["rear_siege_win_rate"] == 0.5
    assert summary["non_rear_siege_starts"] == summary["non_rear_siege_win_rate"] == 1
    empty = tactical_eval._walled_summary(rows, rear_siege=[False, False])
    assert empty["rear_siege_win_rate"] is None


def test_joint_filter_and_tactical_eval(tmp_path, capsys):
    args = [
        *B1,
        FLAG,
        "--target",
        "capture_countdown",
        "--turns-before-capture",
        "16",
        "--size",
        "1",
    ]
    paths = []
    for jobs in ("1", "2"):
        relay.main(
            [
                *args,
                "--seed-start",
                "6150013",
                "--max-seeds",
                "2",
                "--jobs",
                jobs,
                "--min-rear-unit-dist",
                "1",
                DIST,
                "5",
                "--output-prefix",
                str(tmp_path / jobs),
            ]
        )
        paths.append(tmp_path / f"{jobs}_k16.jsonl")
    assert "worker_torch=[False]" in capsys.readouterr().out
    assert paths[0].read_bytes() == paths[1].read_bytes()

    # The other walled start has no qualifying rear siege unit.
    other = [
        *args,
        "--seed-start",
        "6150004",
        "--max-seeds",
        "1",
        "--output-prefix",
        str(tmp_path / "other"),
    ]
    with pytest.raises(RuntimeError, match="Not enough games"):
        relay.main([*other, DIST, "5"])
    relay.main(other)
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_bytes(
        paths[0].read_bytes() + (tmp_path / "other_k16.jsonl").read_bytes()
    )
    model = tmp_path / "model.pt"
    ppo.PPO().save(model)
    report = tmp_path / "report.json"
    tactical_eval.main(
        [
            "--pool-file",
            str(mixed),
            "--stage",
            "k16",
            "--ai-capital-walls",
            "--checkpoints",
            f"model={model}",
            "--device",
            "cpu",
            "--jobs",
            "2",
            "--json",
            str(report),
            DIST,
            "5",
            "--min-rear-unit-dist",
            "1",
        ]
    )
    output = capsys.readouterr().out
    data = json.loads(report.read_text(encoding="utf8"))
    assert data["min_rear_siege_dist"] == 5
    for row in data["policies"].values():
        assert row["rear_starts"] == row["walled_starts"] == row["runs"] == 2
        for group in ("rear_siege", "non_rear_siege"):
            assert f"| policy | {group}_starts" in output
            assert row[f"{group}_starts"] == 1
            assert row[f"{group}_win_rate"] == row[f"{group}_conquests"]
        assert (
            row["rear_siege_conquests"] + row["non_rear_siege_conquests"] == row["won"]
        )
