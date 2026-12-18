"""VIC-Classic: Human-conventional benchmark policy (bridge/classic_policy.py).

Ports the human-designed strategic priorities and G08/G10 barbarian threat
response ideas from `vic666idle` onto the `CONTRACT_v0.1.md` `Civ6EraEnv`
observation & action interface.

IMPORTANT (Anti-Bias Charter):
- `VIC-Classic` is STRICTLY an evaluation benchmark ("인간 정석 기준선").
- Its heuristics must NEVER be injected into `VIC-Zero` rewards or `action_mask`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

# CONTRACT v0.1 Action Indices
ACT_PASS = 0
ACT_MOVE_START = 1      # 1..6 (E, NE, NW, W, SW, SE)
ACT_RANGED_START = 7    # 7..24 (ring1 6 + ring2 12)
ACT_SETTLE = 25
ACT_IMPROVE = 26
ACT_CHOP = 27
ACT_FORTIFY = 28
ACT_PROMOTE = 29
ACT_CITY_PROD_START = 30  # 30..45
ACT_CITY_BUY_START = 46   # 46..51
ACT_TECH_START = 52       # 52..67
ACT_CIVIC_START = 68      # 68..77
ACT_POLICY_START = 78     # 78..85
ACT_PANTHEON_START = 86   # 86..91

# Six axial-adjacent offsets corresponding to local_map (17x17) center=(8, 8)
HEX_DIR_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 1),   # 0: E
    (-1, 1),  # 1: NE
    (-1, 0),  # 2: NW
    (0, -1),  # 3: W
    (1, -1),  # 4: SW
    (1, 0),   # 5: SE
)


@dataclass
class ClassicConfig:
    """Conventional Deity/Online/Rome opening preference order (slot offsets)."""

    # Preferred Ancient production offsets within 30..45:
    # 0:Scout, 1:Warrior, 2:Slinger, 3:Settler, 4:Builder, 5:Trader, ...
    early_unit_opening: tuple[int, ...] = (0, 2, 3, 4, 1, 3, 2, 4, 9, 7)
    # Preferred Ancient tech offsets within 52..67:
    # Animal Husbandry(1), Mining(2), Pottery(0), Archery(6), Bronze Working(9), Writing(7)
    tech_priority: tuple[int, ...] = (1, 2, 0, 6, 9, 7, 5, 8, 10, 3, 4)
    # Preferred Ancient civic offsets within 68..77:
    # Code of Laws(0), Craftsmanship(1), Foreign Trade(2), Early Empire(5), State Workforce(4)
    civic_priority: tuple[int, ...] = (0, 1, 2, 5, 4, 3, 6)
    # Preferred Policy slots within 78..85:
    # Discipline(0), Urban Planning(3), God King(2), Agoge(4), Ilkum(5), Colonization(7)
    policy_priority: tuple[int, ...] = (0, 3, 2, 4, 5, 7, 1, 6)
    # Preferred Pantheon slots within 86..91:
    # Religious Settlements(0), God of the Forge(2), Fertility Rites(1), Divine Spark(3)
    pantheon_priority: tuple[int, ...] = (0, 2, 1, 3, 4, 5)
    heal_hp_threshold: float = 0.45
    barb_response_radius: float = 6.0  # G10 early-game barb threat radius


class VICClassicPolicy:
    """Deterministic human-conventional baseline adhering strictly to action_mask."""

    def __init__(self, config: ClassicConfig | None = None) -> None:
        self.config = config or ClassicConfig()
        self._prod_picks = 0

    def reset(self) -> None:
        self._prod_picks = 0

    def select_action(self, obs: Mapping[str, np.ndarray]) -> int:
        mask = np.asarray(obs["action_mask"], dtype=bool)
        if mask.shape != (96,) or not bool(mask.any()):
            raise ValueError("Invalid CONTRACT v0.1 action_mask (must be bool[96] with >=1 True)")

        g = np.asarray(obs["global"], dtype=np.float32)
        phase_vec = g[11:17]
        phase = int(np.argmax(phase_vec)) if float(phase_vec.max()) > 0.0 else 5

        if phase == 0:
            action = self._choose_priority(mask, ACT_TECH_START, self.config.tech_priority)
        elif phase == 1:
            action = self._choose_priority(mask, ACT_CIVIC_START, self.config.civic_priority)
        elif phase == 2:
            action = self._choose_policy_action(obs, mask)
        elif phase == 3:
            action = self._choose_priority(mask, ACT_PANTHEON_START, self.config.pantheon_priority)
        elif phase == 4:
            action = self._choose_city_action(obs, mask)
        else:
            action = self._choose_unit_action(obs, mask)

        if action is not None and mask[action]:
            return int(action)
        # Guaranteed safe fallback obeying legal_action_mask
        return int(np.flatnonzero(mask)[0])

    @staticmethod
    def _choose_priority(
        mask: np.ndarray, base: int, offsets: tuple[int, ...]
    ) -> int | None:
        for off in offsets:
            idx = base + off
            if 0 <= idx < mask.shape[0] and mask[idx]:
                return idx
        return None

    def _choose_policy_action(
        self, obs: Mapping[str, np.ndarray], mask: np.ndarray
    ) -> int | None:
        # In CONTRACT v0.1, policy actions toggle slots and ACT_PASS confirms the window.
        # Only toggle ON desired policies that are not yet equipped (tech_civic[18..25]).
        tc = np.asarray(obs["tech_civic"], dtype=np.float32)
        for off in self.config.policy_priority:
            idx = ACT_POLICY_START + off
            if 0 <= idx < mask.shape[0] and mask[idx] and tc[18 + off] < 0.5:
                return idx
        if mask[ACT_PASS]:
            return ACT_PASS
        return None

    def _choose_city_action(
        self, obs: Mapping[str, np.ndarray], mask: np.ndarray
    ) -> int | None:
        # When mask[ACT_PASS] is True, the city already has active production and is
        # being revisited for an optional gold purchase. Do NOT overwrite production!
        has_active_prod = bool(mask[ACT_PASS])

        # Check if barbarian threat is close (G10 response): prioritize Slinger(2)/Warrior(1)
        if self._has_nearby_barb_threat(obs):
            for emergency_off in (2, 1):
                buy_idx = ACT_CITY_BUY_START + emergency_off
                if mask[buy_idx]:
                    return buy_idx
                if not has_active_prod:
                    prod_idx = ACT_CITY_PROD_START + emergency_off
                    if mask[prod_idx]:
                        self._prod_picks += 1
                        return prod_idx

        if has_active_prod:
            # Optional gold purchase (Builder=3, Slinger=2, Settler=4); else keep producing
            for buy_off in (3, 2, 4):
                idx = ACT_CITY_BUY_START + buy_off
                if mask[idx]:
                    return idx
            return ACT_PASS

        # Production queue is empty: follow conventional opening production sequence
        opening = self.config.early_unit_opening
        if self._prod_picks < len(opening):
            desired = ACT_CITY_PROD_START + opening[self._prod_picks]
            if mask[desired]:
                self._prod_picks += 1
                return desired

        for off in opening:
            idx = ACT_CITY_PROD_START + off
            if mask[idx]:
                self._prod_picks += 1
                return idx

        for buy_off in (3, 2, 4):
            idx = ACT_CITY_BUY_START + buy_off
            if mask[idx]:
                return idx

        return None

    def _choose_unit_action(
        self, obs: Mapping[str, np.ndarray], mask: np.ndarray
    ) -> int | None:
        # 1. Human convention: Settle immediately when Settler can settle
        if mask[ACT_SETTLE]:
            return ACT_SETTLE

        # 2. Take promotion immediately (+50 HP heal)
        if mask[ACT_PROMOTE]:
            return ACT_PROMOTE

        active_unit = self._get_active_unit(obs)
        unit_hp = float(active_unit[11]) if active_unit is not None else 1.0
        is_builder = bool(active_unit is not None and active_unit[3] > 0.5)
        is_scout = bool(active_unit is not None and active_unit[4] > 0.5)

        # 3. Builder: conventional preference for permanent improvements before chopping
        if is_builder:
            if mask[ACT_IMPROVE]:
                return ACT_IMPROVE
            if mask[ACT_CHOP]:
                return ACT_CHOP

        # 4. Ranged attack if any target legal (prefer closest ring-1 then ring-2)
        for idx in range(ACT_RANGED_START, ACT_RANGED_START + 18):
            if mask[idx]:
                return idx

        # 5. Wounded combat unit heals/fortifies
        if unit_hp < self.config.heal_hp_threshold and mask[ACT_FORTIFY]:
            return ACT_FORTIFY

        # 6. Score legal adjacent hex moves using public local_map cues
        best_dir = self._score_move_direction(obs, mask, is_scout=is_scout)
        if best_dir is not None:
            return best_dir

        if mask[ACT_FORTIFY]:
            return ACT_FORTIFY
        if mask[ACT_PASS]:
            return ACT_PASS
        return None

    @staticmethod
    def _get_active_unit(obs: Mapping[str, np.ndarray]) -> np.ndarray | None:
        units = np.asarray(obs["units"], dtype=np.float32)
        u_mask = np.asarray(obs["units_mask"], dtype=bool)
        for idx in range(units.shape[0]):
            if u_mask[idx] and units[idx, 0] > 0.5:
                return units[idx]
        return None

    def _has_nearby_barb_threat(self, obs: Mapping[str, np.ndarray]) -> bool:
        local_map = np.asarray(obs["local_map"], dtype=np.float32)
        # Channel 13 = barb_camp within 17x17 patch centered at (8, 8)
        camp_coords = np.argwhere(local_map[:, :, 13] > 0.5)
        for r, c in camp_coords:
            dist = abs(int(r) - 8) + abs(int(c) - 8)
            if dist <= self.config.barb_response_radius:
                return True
        # Check currently visible barbarian units (owner_code == -1.0 -> < -0.75)
        units = np.asarray(obs["units"], dtype=np.float32)
        u_mask = np.asarray(obs["units_mask"], dtype=bool)
        for idx in range(units.shape[0]):
            if u_mask[idx] and units[idx, 1] < -0.75:
                dist = (abs(float(units[idx, 9])) + abs(float(units[idx, 10]))) * 16.0
                if dist <= self.config.barb_response_radius:
                    return True
        return False

    def _score_move_direction(
        self,
        obs: Mapping[str, np.ndarray],
        mask: np.ndarray,
        *,
        is_scout: bool,
    ) -> int | None:
        local_map = np.asarray(obs["local_map"], dtype=np.float32)
        best_action: int | None = None
        best_score = -1e9
        center_r, center_c = 8, 8

        for d, (dr, dc) in enumerate(HEX_DIR_OFFSETS):
            act = ACT_MOVE_START + d
            if not mask[act]:
                continue
            nr, nc = center_r + dr, center_c + dc
            score = 0.0
            # Tribal village (ch 12): classic human always grabs huts
            if local_map[nr, nc, 12] > 0.5:
                score += 5.0
            # Barbarian camp (ch 13): combat units engage, scouts avoid
            if local_map[nr, nc, 13] > 0.5:
                score += -3.0 if is_scout else 3.5
            # Frontier exploration bonus: count unexplored (ch 0 == 0) in 3-tile cone
            for step in (1, 2, 3):
                fr, fc = center_r + dr * step, center_c + dc * step
                if 0 <= fr < 17 and 0 <= fc < 17 and local_map[fr, fc, 0] < 0.5:
                    score += 1.5 if is_scout else 0.5
            # Slight preference for hills (ch 3) for vision/defense
            if local_map[nr, nc, 3] > 0.5:
                score += 0.3

            if score > best_score:
                best_score = score
                best_action = act

        return best_action
