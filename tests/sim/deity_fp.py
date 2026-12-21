"""S41 P4: the deity 90/90 fingerprints, computed at most once per test session.

``tests/sim/conftest.py`` exposes one :class:`DeityFingerprints` as the session fixture ``deity_fp``. Each stage's
digest is computed on first use and memoised, so the 26+ files that re-check "rules unchanged" share one computation
per stage (with ``pytest-xdist -n 4``: at most once per worker, i.e. at most 4 times). The expected values and the
hash construction are unchanged: ``legacy`` is ``tests/sim/test_s16_medieval_walls_v035._stage_digest`` (legacy obs
layouts, 60 + 30 episodes) and ``bundle`` is ``tests/sim/test_s33_v04_default_bundle._digest`` on the key-less
(``v0.4`` default bundle) env.
"""

from __future__ import annotations


class DeityFingerprints:
    """Lazy, memoised deity 90/90 digests (``stage`` in ``ancient`` / ``classical`` / ``medieval``)."""

    def __init__(self) -> None:
        self._legacy: dict[str, tuple[str, dict[str, str]]] = {}
        self._bundle: dict[str, str] = {}
        self.computed: list[str] = []  # "legacy/<stage>" / "bundle/<stage>" in computation order (for the tests)

    def legacy(self, stage: str) -> tuple[str, dict[str, str]]:
        """``(digest, {"random-<s>" | "classic-<s>": per-episode hash})`` of the pinned pre-v0.4 (legacy) env."""
        if stage not in self._legacy:
            from tests.sim.test_s16_medieval_walls_v035 import (
                DEITY_FINGERPRINTS,
                _stage_digest,
            )

            n, _want = DEITY_FINGERPRINTS[stage]
            self._legacy[stage] = _stage_digest(stage, n)
            self.computed.append(f"legacy/{stage}")
        digest, out = self._legacy[stage]
        return digest, dict(out)

    def bundle(self, stage: str) -> str:
        """The digest of the key-less env (``v0.4`` default bundle ``nearest_14_10`` + ``cap_reserve_1``)."""
        if stage not in self._bundle:
            from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
            from tests.sim.test_s33_v04_default_bundle import _digest, _keyless_env

            n, _want = DEITY_FINGERPRINTS[stage]
            self._bundle[stage] = _digest(_keyless_env(stage), n)
            self.computed.append(f"bundle/{stage}")
        return self._bundle[stage]
