# 시뮬레이터 ↔ 학습기 단일 인터페이스 계약서 (CONTRACT v0.1.1)

> **문서 상태**: 확정 (`v0.1.1` · Stage 1 고대 시대 기준 · `H02` 비파괴 명문화 반영)  
> **관리 주체**: Gemini (`H*`) — 변경 시 Claude(`S*`)와 6.3 아스트라(`A*`)의 양측 영향도를 검토한 뒤 버전을 올립니다.  
> **목적**: Claude(`sim/`), 6.3 아스트라(`rl/`), Gemini(`bridge/`, `eval/`)가 서로의 완성을 기다리지 않고 **병렬 개발 및 무오류 통합**을 진행할 수 있도록 모든 입출력 규격을 단일 출처(Single Source of Truth)로 고정합니다.

---

## 1. 기본 시나리오 및 규칙 프리셋 (Stage 1)

| 항목 | 값 | 구현 참고 (공개 위키·문명백과 기준) |
|---|---|---|
| `ruleset` | `GATHERING_STORM` | 몰려드는 폭풍 기준 |
| `player_civ` | `ROME` (`TRAJAN`) | **트라야누스의 원주**: 도시 건설 시 무료 기념비(+2 문화/턴, +1 충성심/턴) 즉시 생성<br>**모든 길은 로마로**: 수도 교역로 범위 내(육상 15타일) 신규/점령 도시에 무료 교역소 및 수도 연결 도로 자동 생성 |
| `map_type` | `PANGAEA` | 단일 주대륙 + 연안/산맥/강/숲/열대우림/자원 분포 |
| `map_size` | `STANDARD` (중형) | `84 × 54` 육각(Hex) 격자, 주요 문명 8개(플레이어 1 + AI 7), 도시국가 12개 |
| `difficulty` | `DEITY` (신) | AI 시작 개척자 3(초기 1 + 1·2번째 도시 건설 시 각 +1), 시작 전사 5, 건설자 2, 생산/골드 `+100%`, 과학/문화/신앙 `+40%`, 전투력 `+4`, 전투 XP `+50%`, 무료 유레카/영감 5, 도시국가 고대 성벽 시작 |
| `game_speed` | `ONLINE` (`0.5x`) | 모든 생산·성장·과학·문화·신앙 비용 `0.5x` (총 250턴, 고대 시대 **최소 20 ~ 최대 30턴**, 기본 에피소드 상한 `max_turns = 30`) |

> **중요**: 게임 원본 파일(XML/SQLite)을 저장소에 복사하지 않습니다. 공개 수치는 `data/*.json`에 출처 주석과 함께 저장합니다.

---

## 2. Python 환경 API 규격 (`sim/env.py`)

표준 Gymnasium 5-튜플 인터페이스를 따릅니다(Gymnasium 미설치 환경에서도 순수 Python+NumPy로 동작하도록 의존성을 최소화하거나 선택적으로 래핑).

```python
from typing import Any, Optional
import numpy as np

class Civ6EraEnv:
    ACTION_SPACE_SIZE: int = 96
    MAX_CITIES: int = 8
    MAX_UNITS: int = 24
    LOCAL_PATCH_SIZE: int = 17  # 중심 ±8 육각 타일

    def __init__(self, config: Optional[dict[str, Any]] = None) -> None: ...

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """
        options["snapshot"]: (선택) 이전 시대 종료 스냅샷 dict로 복원 (Stage 3 대비).
        반환: (obs, info)
        """

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """
        action: 0 <= action < 96, 반드시 현재 obs["action_mask"][action] == True 이어야 함.
        불법 행동 입력 시 ValueError를 발생시킴 (L1 무결성 검증용).
        반환: (obs, reward, terminated, truncated, info)
        """

    def export_snapshot(self) -> dict[str, Any]:
        """현재 게임 상태를 JSON 직렬화 가능한 dict로 반환."""

    def state_hash(self) -> str:
        """결정론적 시드 재현성 검증용 상태 해시(SHA-256 hex)."""
```

### 필수 기본 `config` 키
```python
DEFAULT_CONFIG = {
    "stage": "ancient",          # "ancient" (T1~T30), 추후 "classical" (T1~T55)
    "max_turns": 30,             # 온라인 속도 고대 시대 상한
    "reward_mode": "sparse",     # "sparse" | "stage1_neutral_end"
    "player_civ": "ROME_TRAJAN",
    "map_type": "PANGAEA",
    "map_size": "STANDARD",      # 84x54, 8 civs, 12 city-states
    "difficulty": "DEITY",
    "game_speed": "ONLINE",
    "data_dir": "data",
}
```

---

## 3. 의사결정 루프(Phase) 및 행동 공간 (`Discrete(96)`)

조합 폭발을 피하고 Action-Masked PPO 효율을 극대화하기 위해, **한 번의 `step(action)`은 현재 활성화된 단일 의사결정(`decision_phase` + 활성 도시/유닛)**을 처리합니다.

### 의사결정 단계 (`decision_phase: int`)
| 코드 | 단계명 | 발생 조건 |
|---|---|---|
| `0` | `TECH_SELECT` | 진행 중인 기술 연구가 없을 때 |
| `1` | `CIVIC_SELECT` | 진행 중인 사회제도 연구가 없을 때 |
| `2` | `POLICY_SELECT` | 사회제도 완료로 무료 정책 교체가 열렸을 때 |
| `3` | `PANTHEON_SELECT` | 신앙이 온라인 속도 종교관 임계치(12, L2 보정 대상)에 도달했고 미선택일 때 |
| `4` | `CITY_DECISION` | 생산 대기열이 비어있거나 골드 구매가 가능한 플레이어 도시별 순회 |
| `5` | `UNIT_DECISION` | 잔여 이동력 > 0인 플레이어 유닛별 순회 |
| `6` | `TURN_ADVANCE` | 내부 자동 턴 종료 처리 (에이전트에게 노출되지 않고 다음 턴 첫 유효 결정으로 바로 진행) |

> **불변식(Invariant)**: `step()` 또는 `reset()`이 에피소드 종료(`terminated or truncated`)가 아닌 상태로 반환할 때, **`obs["action_mask"].any() == True`**(최소 1개 이상 합법 행동 존재)가 **항상 보장**되어야 합니다.

### 고정 행동 인덱스 테이블 (`0 ~ 95`)

| 인덱스 범위 | 개수 | 행동 그룹 | 상세 매핑 |
|---|---:|---|---|
| `0` | 1 | `PASS / SKIP` | 활성 유닛 턴 대기(Skip), 선택적 도시 구매/정책 교체 건너뛰기 |
| `1 .. 6` | 6 | `UNIT_MOVE_OR_MELEE` | 인접 6방향 육각 이동 또는 근접 공격 (`0:E, 1:NE, 2:NW, 3:W, 4:SW, 5:SE`) |
| `7 .. 24` | 18 | `UNIT_RANGED_ATTACK` | 원거리 공격 상대 좌표 (`7..12`: 거리 1의 6방향, `13..24`: 거리 2의 12방향 고정 순서) |
| `25` | 1 | `UNIT_SETTLE` | 개척자 현재 타일에 도시 건설 |
| `26` | 1 | `UNIT_BUILD_IMPROVEMENT` | 건설자 현재 타일에 규칙상 가능한 기본 시설 건설 (광산/농장/목장/야영지/채석장/재배지) |
| `27` | 1 | `UNIT_CHOP_FEATURE` | 건설자 현재 타일의 숲/열대우림/습지/보너스 자원 수확(벌목) |
| `28` | 1 | `UNIT_FORTIFY_HEAL` | 전투 유닛 방어 태세 / 체력 회복 |
| `29` | 1 | `UNIT_PROMOTE` | 진급 가능 시 진급 실행 (+50 HP 회복) |
| `30 .. 45` | 16 | `CITY_PRODUCE` | 도시 생산 선택 (`data/production_catalog.json`의 `0..15` 고정 슬롯) |
| `46 .. 51` | 6 | `CITY_GOLD_BUY` | 골드 즉시 구매 (`0:정찰병, 1:전사, 2:투석병, 3:건설자, 4:개척자, 5:최고산출 인접 타일 구매`) |
| `52 .. 67` | 16 | `SELECT_TECH` | 기술 연구 선택 (`data/techs.json`의 `0..15` 고정 슬롯, 고대 11종 + 고전 진입 예비 5종) |
| `68 .. 77` | 10 | `SELECT_CIVIC` | 사회제도 선택 (`data/civics.json`의 `0..9` 고정 슬롯, 고대 7종 + 고전 진입 예비 3종) |
| `78 .. 85` | 8 | `SELECT_POLICY` | 정책 카드 토글/선택 (`data/policies_pantheons.json`의 정책 `0..7`: 규율·측량·신왕·도시계획·아고게·일쿰·해양산업·식민지화) |
| `86 .. 91` | 6 | `SELECT_PANTHEON` | 종교관 선택 (`data/policies_pantheons.json`의 종교관 `0..5`) |
| `92 .. 95` | 4 | `RESERVED` | Stage 2(`v0.2`) 확장용 예약 슬롯 (`v0.1.x`에서는 항상 `False`) |

> **인간 편향 차단 규칙**: `26(시설 건설)`과 `27(벌목)`을 의도적으로 분리하고, `25(도시 건설)`과 `1..6(개척자 이동)`을 모두 허용해 AI가 1턴 이동 정착·극단적 벌목·개척자 지연 등 비정석 플레이를 스스로 탐색할 수 있게 합니다.

---

## 4. 관측 스키마 (`obs: dict[str, np.ndarray]`)

RTX 3050(VRAM 4 GB)과 16 GB RAM 제약을 지키기 위해, **스텝당 총 관측 크기를 ~18 KB 이내**로 설계합니다.

| 키 | `dtype` | `shape` | 설명 및 Fog of War 규칙 |
|---|---|---|---|
| `global` | `float32` | `(32,)` | `[0]` turn/max_turns, `[1]` era_progress, `[2]` gold/500, `[3]` gold_pt/50, `[4]` science_pt/50, `[5]` culture_pt/50, `[6]` faith/200, `[7]` faith_pt/30, `[8]` era_score/40, `[9]` golden_thresh/40, `[10]` dark_thresh/40, `[11..16]` decision_phase one-hot(6), `[17]` num_player_cities/8, `[18]` num_player_units/24, `[19]` known_civs/7, `[20]` known_cs/12, `[21]` active_tech_progress, `[22]` active_civic_progress, `[23]` pantheon_chosen(0/1), `[24]` at_war_count/7, `[25]` military_strength/300, `[26..31]` 예비(0.0) |
| `local_map` | `float32` | `(17, 17, 14)` | 활성 유닛/도시(없으면 수도) 중심 `17×17` 육각 패치.<br>채널: `[0] explored`, `[1] visible`, `[2] terrain_norm`, `[3] is_hills`, `[4] woods`, `[5] rainforest`, `[6] marsh`, `[7] has_river`, `[8] has_bonus_res`, `[9] has_luxury_res`, `[10] has_strategic_res`, `[11] owner_code(-1적/0중립/+1아군)`, `[12] tribal_village`, `[13] barb_camp`.<br>**미탐험(`explored == 0`) 타일의 `[1..13]` 채널은 반드시 `0.0`!** |
| `cities` | `float32` | `(8, 16)` | 아군 도시 + **탐험/시야로 확인된** 타 문명·도시국가 도시(최대 8개, 거리순).<br>피처: `[0] is_active`, `[1] is_own`, `[2] is_city_state`, `[3] is_capital`, `[4] rel_dq/16`, `[5] rel_dr/16`, `[6] pop/15`, `[7] hp/200`, `[8] defense/50`, `[9] has_walls`, `[10] food_pt/20`, `[11] prod_pt/20`, `[12] sci_pt/20`, `[13] cul_pt/20`, `[14] prod_progress`, `[15] has_monument`. **타 문명 도시의 비공개 생산 진행도는 `0.0` 고정.** |
| `cities_mask` | `bool` | `(8,)` | 유효 도시 슬롯 여부 |
| `units` | `float32` | `(24, 16)` | 아군 유닛 + **현재 시야(`visible == 1`) 내** 야만인/타 문명 유닛(최대 24개).<br>피처: `[0] is_active`, `[1] owner_code(-1야만인/-0.5적AI/+1아군)`, `[2..8]` unit_class one-hot(7: Settler/Builder/Scout/Melee/Ranged/Cavalry/Other), `[9] rel_dq/16`, `[10] rel_dr/16`, `[11] hp/100`, `[12] moves_left/4`, `[13] combat_str/50`, `[14] builder_charges/5`, `[15] can_promote(0/1)`. |
| `units_mask` | `bool` | `(24,)` | 유효 유닛 슬롯 여부 |
| `tech_civic` | `float32` | `(32,)` | `[0..10]` 고대 기술 11종 상태(`0` 미연구 / `0.5` 유레카 / `1.0` 완료), `[11..17]` 고대 사회제도 7종 상태, `[18..25]` 정책 카드 8종 장착 여부(`0`/`1`), `[26..31]` 예비(0.0) |
| `action_mask` | `bool` | `(96,)` | 현재 스텝의 합법 행동 마스크 (`True` 최소 1개 보장) |

---

## 5. `info` 딕셔너리 · 보상 · MAP-Elites 행동 특성 규격

### 매 스텝 `info` 필수 키
```python
info = {
    "turn": int,                 # 현재 턴 (1..30)
    "decision_phase": int,       # 0..5
    "turn_ended": bool,          # 이번 스텝으로 턴이 넘어갔는지 여부
    "l2_turn_summary": dict | None,      # turn_ended == True 일 때 채움
    "episode_metrics": dict | None,      # terminated or truncated 일 때 채움
    "behavior_descriptor": list[float] | None,  # terminated or truncated 일 때 [0, 1]^4
}
```

### `l2_turn_summary` (Gemini `H01` 실기 보정용 — `vic666idle` 스키마 정렬)
```python
{
    "turn": int,
    "cities_count": int,
    "total_pop": int,
    "gold": float,
    "gold_pt": float,
    "science_pt": float,
    "culture_pt": float,
    "faith": float,
    "faith_pt": float,
    "era_score": int,
    "explored_tiles": int,
    "known_civs": int,
    "known_city_states": int,
    "barb_camps_seen": int,
    "techs_completed": int,
    "civics_completed": int,
    "military_strength": int,
}
```

### `episode_metrics` & `behavior_descriptor` (아스트라 `A01` MAP-Elites + PPO용)
- **`episode_metrics`** (원시 결과치 — 아스트라가 보상 어닐링·커스텀 피트니스 계산에 사용):
  - `survived: bool` (수도 생존 여부)
  - `ended_turn: int`
  - `cities_count: int`, `total_pop: int`
  - `cumulative_science: float`, `cumulative_culture: float`, `cumulative_production: float`, `cumulative_gold: float`
  - `military_strength: int`, `units_lost: int`, `enemies_killed: int`, `camps_cleared: int`
  - `era_score: int`, `golden_age_achieved: bool`, `dark_age_triggered: bool`
  - `captured_enemy_cities: int`
- **`behavior_descriptor` (`list[float]`, 길이 4, 각 값 `[0.0, 1.0]` 클리핑)**:
  1. `bd_expansion`: `clip((cities_count - 1) / 4.0, 0, 1)` (1도시 집중 ↔ 빠른 다도시 확장)
  2. `bd_military_share`: 군사 유닛 생산/구매 비용 ÷ 총 생산·구매 투자 비용 (내정 중심 ↔ 군사 올인)
  3. `bd_chop_aggression`: `clip(chops_performed / 6.0, 0, 1)` (지속 시설 중심 ↔ 공격적 벌목 가속)
  4. `bd_exploration_ratio`: `clip(explored_tiles / 250.0, 0, 1)` (국지 방어 ↔ 광역 정찰)

### 기본 보상 (`reward_mode`)
- `reward_mode == "sparse"`:
  - 중간 스텝: `0.0`
  - 종료 스텝: 수도 함락(패배) `-1.0`, 생존 시 `0.0` (Stage 2부터 정복/승리 `+1.0`, 패배 `-1.0`)
- `reward_mode == "stage1_neutral_end"` (Stage 1 `T1~T30` 학습 파이프라인 수렴 테스트용):
  - 중간 스텝: `0.0` (행동별 인간 가중치 금지!)
  - 종료 스텝: 수도 함락 시 `-1.0`, 생존 시 `episode_metrics` 기반 스케일 정규화 출력(구체 가중치는 `rl/rewards.py`에서 분리 관리해 시뮬레이터 본체와 디커플링)

---

## 6. JSON 규칙 데이터 규격 (`data/`)

Claude(`S01`)는 아래 5개 JSON 파일에 공개 수치를 분리 저장합니다(엔진 코드에 매직 넘버 하드코딩 금지).

- `data/game_constants.json`: 온라인 속도 배율(`0.5`), 신 난이도 AI 보너스, 로마(트라야누스) 특성, 시대 턴 범위(`20~30`), 전투 피해 공식 상수
- `data/production_catalog.json`: `0..15` 생산 항목 ID, 기본 비용(표준/온라인), 선행 기술, 유닛 스탯
- `data/techs.json`: `0..15` 고대 기술 11종 + 예비 5종 (비용, 선행 기술, 유레카 조건)
- `data/civics.json`: `0..9` 고대 사회제도 7종 + 예비 3종 (비용, 선행 사회제도, 영감 조건)
- `data/policies_pantheons.json`: 정책 카드 8종 + 종교관 6종 효과 정의

---

## 7. L1 계약 준수 검증 체크리스트

1단계 종료 시 `tests/`에서 아래 항목이 모두 자동 검증되어야 합니다.
- [x] `env.reset(seed=42)` → 동일 액션 시퀀스 2회 실행 시 `state_hash()` 완전 일치
- [x] `obs`의 모든 키·`dtype`·`shape`가 섹션 4 표와 100% 일치
- [x] `obs["local_map"]`에서 `explored == 0`인 모든 타일의 나머지 채널이 `0.0` (Fog of War 무결성)
- [x] 매 스텝 `obs["action_mask"].any() == True` 보장 및 불법 행동 입력 시 `ValueError` 발생
- [x] `VIC-Random` 100에피소드 완주 무오류 + 스텝 처리량(steps/sec) 리포트 출력
- [ ] `rl/` 학습 루프가 `local_rtx3050` 프로파일에서 VRAM `< 2.5 GB`, RAM `< 4.0 GB` 유지 *(RAM 1.33 GB 통과, RTX 3050 VRAM 실측 `A02` 예정)*

---

## 8. `v0.1.1` 비파괴 명문화 조항 (`H02` 조율 확정 · `S01` + `A01` 피드백 반영)

아래 항목은 `v0.1` 텐서 `shape`/`dtype` 및 `Discrete(96)` 구조를 깨지 않고 시뮬레이터(`sim/`)와 학습기(`rl/`) 간 해석 차이를 제거하기 위해 확정되었습니다.

1. **좌표계 및 방향 오프셋 (`C1`, `C2`)**
   - `local_map (17×17)`은 축(axial) 평행사변형 패치(`행=r`, `열=q`, 중심 `[8, 8]`)입니다.
   - 인접 6방향 `1..6`의 `(dr, dc)` 순서: `E(0,+1), NE(-1,+1), NW(-1,0), W(0,-1), SW(+1,-1), SE(+1,0)`.
   - 원거리 2링 `13..24` 순서: 각 방향 `d=0..5`에 대해 `2·dir[d]`, `dir[d]+dir[(d+1)%6]` 순으로 고정합니다.
2. **단계별 세부 동작 규칙 (`C5`, `C6`, `C7`)**
   - **정부(`C5`)**: 고대 법전 완료 시 족장제(Chiefdom) 자동 채택.
   - **정책/종교관(`C6`)**: `PH_POLICY(2)`는 토글 방식(창당 최대 4회) + `PASS(0)`로 확정. `PH_PANTHEON(3)`은 문명 6 규칙대로 필수 선택(`PASS` 불가).
   - **도시 재방문(`C7`)**: `PH_CITY(4)`에서 `action_mask[0] (PASS)`가 `False`이면 생산 대기열이 비어 필수 선택 상태이고, `True`이면 이미 생산 중이며 골드 구매 기회로 재방문한 상태입니다. (Stage 1 `v0.1.x`에서는 현 방식 유지; 매 턴 전 도시 생산 변경 허용 여부는 `v0.2`에서 검토)
3. **종료 플래그·시간제한 부트스트랩·보상 단위 (`C11`, `C13`, 아스트라 Q1/Q2)**
   - **조기 패배(`terminated=True`)**: 수도 함락 또는 첫 도시 건설 전 개척자 상실(도시 0 & 개척자 0) 시 `terminated=True`, 보상 `-1.0`.
   - **시대 상한 도달(`truncated=True`, T30)**: Stage 1(`T1~T30`)에서는 **시대 종료 평가 시점**으로 간주하며, `stage1_neutral_end` / `anneal` 모드에서는 종료 보상 `S / (S + 10 * ended_turn) ∈ [0, 1]`(`S = cumulative_science + cumulative_culture + cumulative_production + cumulative_gold`)을 부여합니다. (단, Stage 2+ 다중 시대 연속 학습의 `sparse` 모드에서는 `truncated=True`에 대해 GAE 가치 부트스트랩 `V(s_T)`을 적용합니다.)
   - **종료 상태 관측/마스크**: 종료 스텝 반환 시 `info["turn"] == ended_turn`, `obs["global"][11:17]`(phase one-hot)은 전부 `0.0`, `obs["action_mask"]`는 `PASS(0)`만 `True`.
   - **보상 계산 책임(`C11`)**: 시뮬레이터의 `reward_mode="stage1_neutral_end"`는 `config["terminal_reward_fn"]` 미지정 시 `0.0`을 반환하므로, **`rl/`은 `collect()`와 `evaluate()` 양쪽 모두 `info["episode_metrics"]` 기반 `rl.rewards.terminal()`을 일관되게 계산**하거나 `terminal_reward_fn`을 명시 전달해야 합니다.
   - **`bd_military_share` 분모 0 규칙**: 총 생산·구매 투자 분모가 `0`이면 `bd_military_share = 0.0`으로 정의합니다.
4. **L2 턴 요약 다중 턴 처리 및 엔티티 정렬 (`C8`, `C14`)**
   - `l2_turn_summary`는 방금 끝난 턴 `T`의 **턴 종료 처리 후** 요약이며, 단일 스텝에 여러 턴이 넘어갈 경우 `info["l2_turn_summaries"]` (`list[dict]`)에 전체 턴 요약을 순서대로 제공합니다.
   - `cities` 정렬: 활성 도시 → 아군(거리순) → 확인된 타 도시(거리순, 마지막 목격값). `units` 정렬: 활성 유닛 → 아군(id순) → 현재 시야 내 외부 유닛(거리순). 타 문명·도시국가 타일 소유 코드는 `-1`.
5. **스냅샷 RNG 상태 포함 의무 (아스트라 Q3)**
   - `export_snapshot()`은 환경의 RNG 상태(`bit_generator.state`)를 반드시 포함해야 하며, `reset(options={"snapshot": snap})` 복원 후 동일 행동 시퀀스에 대해 원본 실행과 비트 단위 결정론성을 보장합니다.
6. **Stage 2 (`CONTRACT_v0.2`) 예정 확장 목록 (`C3`, `C4`, `C9`, `C10`)**
   - 예약 슬롯 `92..95`를 활용한 `BUILD_FARM_HILLS`(`C3`), `DECLARE_WAR` & `CITY_STRIKE`(`C4`), 세계 시대 진행도 `era_progress`(`C9`), 근접/원거리 전투력 분리(`C10`)는 고전 시대(`T1~T55`) 진입 시 `CONTRACT_v0.2`에서 일괄 반영합니다.

