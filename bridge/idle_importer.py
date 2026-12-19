"""vic666idle -> vic666reg L2 observation importer.

Ports the public-information-only filtering and wire-format parsing rules from
vic666idle (`collector.py`, `scout.py`, `journal.py`, `src/evaluator.py`) into
the `CONTRACT_v0.1.md` `l2_turn_summary` schema.

Non-negotiable rule:
- Unobserved fields remain `None` (mapped to `⬜ 미관측` in L2 calibration) and
  are never fabricated from hidden state.
- Any payload containing forbidden non-public keys raises `ValueError`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# Inherited from vic666idle/src/evaluator.py (G03/G10)
FORBIDDEN_PRIVATE_KEYS: frozenset[str] = frozenset(
    {
        "map_seed",
        "rng_state",
        "ai_production_queue",
        "hidden_wonder_turns_left",
        "hidden_wonder_progress",
        "unrevealed_tiles",
        "fog_unit_positions",
        "unmet_civ_identities",
        "tribal_village_hidden_reward",
    }
)

# Inherited from vic666idle R008 fix: Free Cities must never count as met civs.
FREE_CITY_LABELS: frozenset[str] = frozenset({"자유 도시", "Free Cities", "Free City"})

L2_TURN_SUMMARY_FIELDS: tuple[str, ...] = (
    "turn",
    "cities_count",
    "total_pop",
    "gold",
    "gold_pt",
    "science_pt",
    "culture_pt",
    "faith",
    "faith_pt",
    "era_score",
    "explored_tiles",
    "known_civs",
    "known_city_states",
    "barb_camps_seen",
    "techs_completed",
    "civics_completed",
    "military_strength",
)

STREAM_PREFIXES: tuple[str, ...] = (
    "VIC666|",
    "VIC666S|",
    "VIC666J|",
    "VIC666C03|",
)


def validate_no_forbidden_keys(payload: Any, path: str = "root") -> None:
    """Recursively reject forbidden non-public keys anywhere in input data."""
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if str(key) in FORBIDDEN_PRIVATE_KEYS:
                raise ValueError(
                    f"Forbidden non-public field detected at '{path}.{key}': {key}"
                )
            validate_no_forbidden_keys(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            validate_no_forbidden_keys(item, f"{path}[{idx}]")


def _unique_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key detected in vic666idle payload")
    return result


def _empty_turn_summary(turn: int) -> dict[str, Any]:
    summary: dict[str, Any] = {field: None for field in L2_TURN_SUMMARY_FIELDS}
    summary["turn"] = int(turn)
    return summary


def _extract_prefixed_payload(line: str) -> tuple[str, dict[str, Any]] | None:
    for prefix in STREAM_PREFIXES:
        idx = line.find(prefix)
        if idx != -1:
            raw = line[idx + len(prefix) :].strip()
            if not raw:
                return None
            data = json.loads(raw, object_pairs_hook=_unique_object_pairs)
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object after {prefix}")
            validate_no_forbidden_keys(data, path=prefix.rstrip("|"))
            return prefix, data
    return None


def parse_idle_stream_lines(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Parse sanitized vic666idle event stream lines into turn-aligned L2 summaries.

    Supports:
    - `VIC666|` (C01 turn_start: `turn`, `cities`)
    - `VIC666S|` (C03/T03 scout sample: `revealed`, `contacts`, `points`)
    - `VIC666J|` (C07 journal events: `tech_completed`, `civic_completed`,
      `era_score`, `yields`, `military_strength`, `city_pop`)

    Fields not present in the stream remain `None` so downstream L2 calibration
    records them as `⬜ 미관측` instead of assuming zero.
    """
    by_turn: dict[int, dict[str, Any]] = {}
    seen_techs: set[str] = set()
    seen_civics: set[str] = set()
    seen_camps: set[tuple[int, int]] = set()
    tech_events_present = False
    civic_events_present = False
    camp_events_present = False

    for line in lines:
        extracted = _extract_prefixed_payload(line)
        if extracted is None:
            continue
        prefix, data = extracted
        turn = data.get("turn")
        if type(turn) is not int or turn < 0:
            continue
        rec = by_turn.setdefault(turn, _empty_turn_summary(turn))

        if prefix == "VIC666|" and data.get("kind") == "turn_start":
            cities = data.get("cities")
            if type(cities) is int and cities >= 0:
                rec["cities_count"] = cities

        elif prefix == "VIC666S|":
            revealed = data.get("revealed")
            if type(revealed) is int and revealed >= 0:
                rec["explored_tiles"] = revealed

            contacts = data.get("contacts")
            if isinstance(contacts, list):
                major_ids: set[int] = set()
                minor_ids: set[int] = set()
                for entry in contacts:
                    if not isinstance(entry, list) or len(entry) != 3:
                        continue
                    pid, kind, name = entry
                    if str(name) in FREE_CITY_LABELS:
                        continue
                    if type(pid) is not int:
                        continue
                    if kind == "major":
                        major_ids.add(pid)
                    elif kind == "minor":
                        minor_ids.add(pid)
                rec["known_civs"] = len(major_ids)
                rec["known_city_states"] = len(minor_ids)

            points = data.get("points")
            if isinstance(points, list):
                camp_events_present = True
                for pt in points:
                    if (
                        isinstance(pt, list)
                        and len(pt) >= 3
                        and pt[2] == "camp"
                        and type(pt[0]) is int
                        and type(pt[1]) is int
                    ):
                        seen_camps.add((pt[0], pt[1]))
                rec["barb_camps_seen"] = len(seen_camps)

        elif prefix == "VIC666J|":
            kind = data.get("kind")
            if kind == "tech_completed":
                tech_events_present = True
                name = str(data.get("name") or data.get("type") or f"tech_{turn}")
                seen_techs.add(name)
                rec["techs_completed"] = len(seen_techs)
            elif kind == "civic_completed":
                civic_events_present = True
                name = str(data.get("name") or data.get("type") or f"civic_{turn}")
                seen_civics.add(name)
                rec["civics_completed"] = len(seen_civics)
            elif kind == "yield_snapshot":
                for src_key, dst_key in (
                    ("total_pop", "total_pop"),
                    ("gold", "gold"),
                    ("gold_pt", "gold_pt"),
                    ("science_pt", "science_pt"),
                    ("culture_pt", "culture_pt"),
                    ("faith", "faith"),
                    ("faith_pt", "faith_pt"),
                    ("era_score", "era_score"),
                    ("military_strength", "military_strength"),
                ):
                    val = data.get(src_key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        rec[dst_key] = val

    ordered = [by_turn[t] for t in sorted(by_turn)]
    # Forward-fill cumulative counters only when the corresponding event stream
    # actually appeared earlier in the log.
    last_techs: int | None = None
    last_civics: int | None = None
    last_camps: int | None = None
    for rec in ordered:
        if tech_events_present:
            if rec["techs_completed"] is not None:
                last_techs = rec["techs_completed"]
            elif last_techs is not None:
                rec["techs_completed"] = last_techs
        if civic_events_present:
            if rec["civics_completed"] is not None:
                last_civics = rec["civics_completed"]
            elif last_civics is not None:
                rec["civics_completed"] = last_civics
        if camp_events_present:
            if rec["barb_camps_seen"] is not None:
                last_camps = rec["barb_camps_seen"]
            elif last_camps is not None:
                rec["barb_camps_seen"] = last_camps
    return ordered


def normalize_turn_summaries(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize structured summary dicts (sim or vic666idle JSON) to CONTRACT v0.1."""
    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(records):
        validate_no_forbidden_keys(raw, path=f"records[{idx}]")
        if "turn" not in raw or type(raw["turn"]) is not int:
            raise ValueError(f"Record at index {idx} missing integer 'turn'")
        rec = _empty_turn_summary(raw["turn"])
        for field in L2_TURN_SUMMARY_FIELDS:
            if field == "turn":
                continue
            if field in raw and raw[field] is not None:
                val = raw[field]
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(
                        f"Invalid numeric value for '{field}' at turn {raw['turn']}: {val!r}"
                    )
                rec[field] = val
        normalized.append(rec)
    normalized.sort(key=lambda item: item["turn"])
    return normalized
