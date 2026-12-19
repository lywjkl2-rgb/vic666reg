"""VIC-Classic: Human-conventional benchmark policy (bridge/classic_policy.py).

Ports the human-designed strategic priorities and G08/G10 barbarian threat
response ideas from `vic666idle` onto the `CONTRACT_v0.1.md` `Civ6EraEnv`
observation & action interface.

IMPORTANT (Anti-Bias Charter):
- `VIC-Classic` is STRICTLY an evaluation benchmark ("인간 정석 기준선").
- Its heuristics must NEVER be injected into `VIC-Zero` rewards or `action_mask`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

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
# CONTRACT v0.2 Action Indices (Stage 3 Classical Era)
ACT_BUILD_FARM_HILLS = 92
ACT_DECLARE_WAR = 93
ACT_CITY_STRIKE = 94
ACT_UNIT_UPGRADE = 95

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

    # Preferred Ancient/Classical production offsets within 30..45:
    # 0:Scout, 1:Warrior/Legion, 2:Slinger, 3:Settler, 4:Builder, 5:Trader, 6:Archer, ...
    early_unit_opening: tuple[int, ...] = (0, 2, 3, 4, 1, 6, 3, 2, 4, 15, 11)
    # Preferred tech offsets within 52..67 (Ancient + Classical Rome Legion/Bath):
    tech_priority: tuple[int, ...] = (1, 2, 0, 6, 9, 12, 7, 8, 14, 11, 13, 5, 10, 15, 3, 4)
    # Preferred civic offsets within 68..77 (Code of Laws -> Craftsmanship -> Early Empire -> Political Philosophy):
    civic_priority: tuple[int, ...] = (0, 1, 2, 5, 4, 8, 3, 6, 7, 9)
    # Preferred Policy slots within 78..85:
    # Discipline(0), Urban Planning(3), God King(2), Agoge(4), Ilkum(5), Colonization(7)
    policy_priority: tuple[int, ...] = (0, 3, 2, 4, 5, 7, 1, 6)
    # Preferred Pantheon slots within 86..91:
    # Religious Settlements(0), God of the Forge(2), Fertility Rites(1), Divine Spark(3)
    pantheon_priority: tuple[int, ...] = (0, 2, 1, 3, 4, 5)
    heal_hp_threshold: float = 0.45
    barb_response_radius: float = 6.0  # G10 early-game barb threat radius
    war_defense_radius: float = 8.0    # H03 Deity AI war defense radius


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
        # CONTRACT v0.2: fire walled city ranged strike immediately if legal
        if mask[ACT_CITY_STRIKE]:
            return ACT_CITY_STRIKE

        # When mask[ACT_PASS] is True, the city already has active production and is
        # being revisited for an optional gold purchase. Do NOT overwrite production
        # unless defending a damaged/unwalled capital under active AI war!
        has_active_prod = bool(mask[ACT_PASS])
        ai_war_threat = self._has_ai_war_threat(obs)

        if ai_war_threat:
            # Emergency gold purchase of melee/ranged defender during AI rush
            for emergency_buy in (1, 2):
                buy_idx = ACT_CITY_BUY_START + emergency_buy
                if mask[buy_idx]:
                    return buy_idx
            # If production queue is empty, prioritize Walls -> Archer -> Spearman -> Warrior/Legion -> Slinger
            if not has_active_prod:
                for def_prod in (13, 6, 7, 1, 2):
                    prod_idx = ACT_CITY_PROD_START + def_prod
                    if mask[prod_idx]:
                        self._prod_picks += 1
                        return prod_idx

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

        # 2. Take promotion immediately (+50 HP heal) or upgrade unit (v0.2)
        if mask[ACT_PROMOTE]:
            return ACT_PROMOTE
        if mask[ACT_UNIT_UPGRADE]:
            return ACT_UNIT_UPGRADE

        active_unit = self._get_active_unit(obs)
        unit_hp = float(active_unit[11]) if active_unit is not None else 1.0
        is_settler = bool(active_unit is not None and active_unit[2] > 0.5)
        is_builder = bool(active_unit is not None and active_unit[3] > 0.5)
        is_scout = bool(active_unit is not None and active_unit[4] > 0.5)
        is_combat = not (is_settler or is_builder or is_scout)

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

        # 6. Under Deity AI war threat, hold garrison inside own capital!
        ai_war_threat = self._has_ai_war_threat(obs)
        if ai_war_threat and is_combat and self._is_on_own_capital(obs) and mask[ACT_FORTIFY]:
            return ACT_FORTIFY

        # 7. Score legal adjacent hex moves using public local_map + war defense cues
        best_dir = self._score_move_direction(
            obs, mask, is_scout=is_scout, defend_capital=ai_war_threat and is_combat
        )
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

    @staticmethod
    def _own_capital_rel_offset(obs: Mapping[str, np.ndarray]) -> tuple[float, float] | None:
        """Return (rel_dr, rel_dq) in hexes from current focus to player's own capital."""
        cities = np.asarray(obs["cities"], dtype=np.float32)
        c_mask = np.asarray(obs["cities_mask"], dtype=bool)
        for idx in range(cities.shape[0]):
            if c_mask[idx] and cities[idx, 1] > 0.5 and cities[idx, 3] > 0.5:
                # cities[idx, 4] = rel_dq/16, cities[idx, 5] = rel_dr/16
                return float(cities[idx, 5]) * 16.0, float(cities[idx, 4]) * 16.0
        return None

    def _is_on_own_capital(self, obs: Mapping[str, np.ndarray]) -> bool:
        rel = self._own_capital_rel_offset(obs)
        return rel is not None and abs(rel[0]) < 0.5 and abs(rel[1]) < 0.5

    def _has_ai_war_threat(self, obs: Mapping[str, np.ndarray]) -> bool:
        """Detect active major-civ war or visible hostile AI units within defense radius."""
        g = np.asarray(obs["global"], dtype=np.float32)
        if float(g[24]) > 0.0:
            return True
        units = np.asarray(obs["units"], dtype=np.float32)
        u_mask = np.asarray(obs["units_mask"], dtype=bool)
        for idx in range(units.shape[0]):
            # Hostile AI units have owner_code == -0.5 (barbarians are -1.0, own +1.0)
            if u_mask[idx] and -0.75 <= float(units[idx, 1]) < -0.25:
                dist = (abs(float(units[idx, 9])) + abs(float(units[idx, 10]))) * 16.0
                if dist <= self.config.war_defense_radius:
                    return True
        return False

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
        defend_capital: bool = False,
    ) -> int | None:
        local_map = np.asarray(obs["local_map"], dtype=np.float32)
        cap_rel = self._own_capital_rel_offset(obs) if defend_capital else None
        best_action: int | None = None
        best_score = -1e9
        center_r, center_c = 8, 8

        for d, (dr, dc) in enumerate(HEX_DIR_OFFSETS):
            act = ACT_MOVE_START + d
            if not mask[act]:
                continue
            nr, nc = center_r + dr, center_c + dc
            score = 0.0
            if cap_rel is not None:
                # Pull combat units back toward capital during Deity AI war rush
                cur_dist = abs(cap_rel[0]) + abs(cap_rel[1])
                new_dist = abs(cap_rel[0] - dr) + abs(cap_rel[1] - dc)
                score += (cur_dist - new_dist) * 4.0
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
                    score += 1.5 if is_scout else (0.1 if defend_capital else 0.5)
            # Slight preference for hills (ch 3) for vision/defense
            if local_map[nr, nc, 3] > 0.5:
                score += 0.3

            if score > best_score:
                best_score = score
                best_action = act

        return best_action


class VICClassicConquestPolicy(VICClassicPolicy):
    """Human-conventional Classical Rome conquest benchmark (Legion + Battering Ram).

    Strictly an evaluation benchmark (never injected into VIC-Zero rewards or masks).
    Preserves `VICClassicPolicy` unchanged while offering a non-passive human conquest
    comparison line that techs Bronze -> Iron Working, builds Legions + Battering Ram,
    declares war (`93`), and marches toward observed major AI capitals.
    """

    def __init__(self) -> None:
        super().__init__(
            ClassicConfig(
                # Scout -> Warrior -> Settler -> Builder -> Warrior/Legion -> Ram -> Legion -> Archer -> Catapult/Trebuchet
                early_unit_opening=(0, 1, 3, 4, 1, 9, 1, 6, 1, 2, 9, 6),
                # Actual data/techs.json slots:
                # Mining(2) -> Bronze Working(9) -> Iron Working(12) -> Wheel(10) -> Engineering/Machinery(14)
                # -> Animal Husbandry(1) -> Archery(6) -> Masonry(8) -> Horseback/Stirrups(11) -> Construction/Castles(15)
                tech_priority=(2, 9, 12, 10, 14, 1, 6, 8, 11, 15, 0, 7, 13, 5, 3, 4),
                # Code of Laws(0) -> Craftsmanship(1) -> Early Empire(5) -> State Workforce(4) -> Political Philosophy(8)
                civic_priority=(0, 1, 2, 5, 4, 8, 3, 6, 7, 9),
                # Agoge(4) + Discipline(0) + Urban Planning(3) + Colonization(7)
                policy_priority=(4, 0, 3, 2, 5, 7, 1, 6),
            )
        )

    @staticmethod
    def _count_own_attack_force(obs: Mapping[str, np.ndarray]) -> tuple[int, int]:
        """Return (combat_units_count, battering_rams_count) from public obs['units']."""
        units = np.asarray(obs["units"], dtype=np.float32)
        u_mask = np.asarray(obs["units_mask"], dtype=bool)
        combat = 0
        rams = 0
        for idx in range(units.shape[0]):
            if not u_mask[idx] or units[idx, 1] < 0.5:
                continue
            # classes: 2=settler, 3=builder, 4=scout, 5=melee, 6=ranged, 7=cavalry, 8=support(ram)
            if units[idx, 8] > 0.5:
                rams += 1
            elif units[idx, 5] > 0.5 or units[idx, 6] > 0.5 or units[idx, 7] > 0.5:
                combat += 1
        return combat, rams

    @staticmethod
    def _nearest_major_enemy_city_rel(obs: Mapping[str, np.ndarray]) -> tuple[float, float] | None:
        """Return (rel_dr, rel_dc) to the nearest observed major AI city (preferring capitals)."""
        cities = np.asarray(obs["cities"], dtype=np.float32)
        c_mask = np.asarray(obs["cities_mask"], dtype=bool)
        best: tuple[int, float, tuple[float, float]] | None = None
        for idx in range(cities.shape[0]):
            if not c_mask[idx]:
                continue
            # Own city: cities[idx, 1] > 0.5; City-state: cities[idx, 2] > 0.5
            if cities[idx, 1] > 0.5 or cities[idx, 2] > 0.5:
                continue
            dr = float(cities[idx, 4]) * 16.0
            dc = float(cities[idx, 5]) * 16.0
            dist = abs(dr) + abs(dc)
            # Prioritize original capitals (priority 0) over secondary AI cities (priority 1)
            prio = 0 if cities[idx, 3] > 0.5 else 1
            cand = (prio, dist, (dr, dc))
            if best is None or cand < best:
                best = cand
        return best[2] if best is not None else None

    def _choose_city_action(
        self, obs: Mapping[str, np.ndarray], mask: np.ndarray
    ) -> int | None:
        if mask[ACT_CITY_STRIKE]:
            return ACT_CITY_STRIKE

        # Declare war actively once a classical assault force is ready & an AI city is known
        g = np.asarray(obs["global"], dtype=np.float32)
        at_war = float(g[24]) > 0.0
        combat_cnt, ram_cnt = self._count_own_attack_force(obs)
        if (
            not at_war
            and mask[ACT_DECLARE_WAR]
            and combat_cnt >= 3
            and (ram_cnt >= 1 or combat_cnt >= 4)
            and self._nearest_major_enemy_city_rel(obs) is not None
        ):
            return ACT_DECLARE_WAR

        # When queue is empty, prioritize siege support, melee/Legion, bombard/ranged (never spam Scouts)
        has_active_prod = bool(mask[ACT_PASS])
        if not has_active_prod:
            if ram_cnt == 0 and combat_cnt >= 2 and mask[ACT_CITY_PROD_START + 9]:
                self._prod_picks += 1
                return ACT_CITY_PROD_START + 9
            if combat_cnt < 5 and mask[ACT_CITY_PROD_START + 1] and self._prod_picks >= 4:
                self._prod_picks += 1
                return ACT_CITY_PROD_START + 1
            if self._prod_picks >= len(self.config.early_unit_opening):
                # Alternate bombard/siege (slot 2 Catapult/Trebuchet, slot 9 Ram/Tower) with melee/ranged
                order = (2, 9, 1, 6, 8, 4, 3) if (self._prod_picks % 3 == 0) else (1, 2, 6, 8, 9, 4, 3)
                for off in order:
                    idx = ACT_CITY_PROD_START + off
                    if mask[idx]:
                        self._prod_picks += 1
                        return idx

        return super()._choose_city_action(obs, mask)

    def _choose_unit_action(
        self, obs: Mapping[str, np.ndarray], mask: np.ndarray
    ) -> int | None:
        if mask[ACT_SETTLE]:
            return ACT_SETTLE
        if mask[ACT_PROMOTE]:
            return ACT_PROMOTE
        if mask[ACT_UNIT_UPGRADE]:
            return ACT_UNIT_UPGRADE

        active_unit = self._get_active_unit(obs)
        unit_hp = float(active_unit[11]) if active_unit is not None else 1.0
        is_settler = bool(active_unit is not None and active_unit[2] > 0.5)
        is_builder = bool(active_unit is not None and active_unit[3] > 0.5)
        is_scout = bool(active_unit is not None and active_unit[4] > 0.5)
        is_support = bool(active_unit is not None and active_unit[8] > 0.5)
        is_assault = not (is_settler or is_builder or is_scout)

        if is_builder:
            if mask[ACT_IMPROVE]:
                return ACT_IMPROVE
            if mask[ACT_CHOP]:
                return ACT_CHOP

        for idx in range(ACT_RANGED_START, ACT_RANGED_START + 18):
            if mask[idx]:
                return idx

        if not is_support and unit_hp < self.config.heal_hp_threshold and mask[ACT_FORTIFY]:
            return ACT_FORTIFY

        g = np.asarray(obs["global"], dtype=np.float32)
        at_war = float(g[24]) > 0.0
        enemy_city_rel = self._nearest_major_enemy_city_rel(obs) if (at_war and is_assault) else None

        if enemy_city_rel is not None:
            # March assault units (melee/ranged/cavalry/battering ram) directly onto observed AI capital
            best_act: int | None = None
            best_val = -1e9
            cur_dist = abs(enemy_city_rel[0]) + abs(enemy_city_rel[1])
            for d, (dr, dc) in enumerate(HEX_DIR_OFFSETS):
                act = ACT_MOVE_START + d
                if not mask[act]:
                    continue
                new_dist = abs(enemy_city_rel[0] - dr) + abs(enemy_city_rel[1] - dc)
                val = (cur_dist - new_dist) * 6.0
                if val > best_val:
                    best_val = val
                    best_act = act
            if best_act is not None:
                return best_act

        return super()._choose_unit_action(obs, mask)

