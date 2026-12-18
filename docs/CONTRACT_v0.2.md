# 시뮬레이터 ↔ 학습기 단일 인터페이스 계약서 (CONTRACT v0.2.1 — Stage 3 고대+고전 시대)

> **문서 상태**: 확정 (`v0.2.1` · `H04` 통합 감사 및 `S03.md §5~§6` 결정 반영 · Stage 3 고대+고전 연결 `T1~T55` 기준)  
> **하위 호환성**: `config["stage"] = "ancient"` (`max_turns=30`) 실행 시 기존 `CONTRACT_v0.1.1`과 100% 동일하게 동작합니다.  
> **신경망 호환성**: 모든 관측 텐서 `shape`/`dtype` 및 `Discrete(96)` 차원을 `v0.1.1`과 **동일하게 유지**하므로, `rl/models.py` 구조 변경 없이 `A02`/`A03` 체크포인트를 전이 학습(Warm-Start)할 수 있습니다.

---

## 1. Stage 3 시나리오 확장 범위 (`stage="classical"`)

| 항목 | Stage 1 (`v0.1.1`) | **Stage 3 (`v0.2.1`, 신규 기본)** |
|---|---|---|
| `stage` / `max_turns` | `"ancient"` / `30` | **`"classical"` / `55`** (고대 `T1~T30` + 고전 `T31~T55`, 평균 ~500~900 스텝/판) |
| 핵심 목표 (승패 사건) | 생존 여부(`T30`) + 중립 산출 지표 | **최초 인접 주요 문명 수도 점령 (`+1.0`, `terminated=True`)** vs **플레이어 수도 함락/개척자 소멸 (`-1.0`, `terminated=True`)** |
| 시대 전환 (`T30 → T31`) | 미시뮬레이션 | **고대→고전 시대 전환**: `era_score`에 따라 황금기/평범기/암흑기 판정 및 고전 시대 효과 적용 |
| 로마 고유 콘텐츠 | 무료 기념비, 자동 도로·교역소 | + **군단병 (`LEGION`, CS 40, 벌목/요새 1회 건설력, 온라인 철 10)**, **목욕탕 (`BATH`, 주거 +2, 성장 보너스)** |
| 예약 슬롯 `92..95` | 항상 `False` | **4개 슬롯 정식 활성화** (언덕 농장, 능동 선전포고, 성벽 도시 포격, 유닛 업그레이드) |
| 정부 전환 | 족장제 (2슬롯) | `POLITICAL_PHILOSOPHY` 완료 시 **과두제 (`OLIGARCHY`: 근접 +4 CS, 전투 XP +20%, 정책 4슬롯)** 자동 채택 |

---

## 2. 행동 공간 확장 (`Discrete(96)` — 슬롯 `92..95` 및 고전 생산/업그레이드)

기존 `0..91` 인덱스는 `CONTRACT_v0.1.md`와 100% 동일합니다. `stage="classical"`에서 아래 항목이 활성화됩니다.

### 2.1 신규 활성 행동 슬롯 (`92 ~ 95`)

| 인덱스 | 행동명 | 활성 Phase | 합법 조건 (`action_mask == True`) 및 동작 |
|---:|---|---|---|
| `92` | `UNIT_BUILD_FARM_HILLS` | `PH_UNIT (5)` | 건설자가 언덕 초원/평원(장애 지형·자원·기존 시설 없음) 위에 있을 때 **농장** 건설 (`C3` Anti-Bias: `26` 광산과 독립 선택 허용) |
| `93` | `DIPLO_DECLARE_WAR_NEAREST` | `PH_CITY (4)` | 조우한 주요 AI 문명 중 아직 전쟁 중이 아닌 문명이 1개 이상일 때, **가장 가까운 비전쟁 주요 AI 문명**에 선전포고 (`C4`, 플레이어 능동 정복전 개시 허용; 턴당 1회) |
| `94` | `CITY_RANGED_STRIKE` | `PH_CITY (4)` | 활성 도시가 **고대 성벽**을 보유하고 사거리 2 이내에 적 유닛이 있으며 이번 턴 미사격 시, 사거리 내 최저 HP(동률 시 최단 거리) 적 유닛에 도시 원거리 사격 (`C4`) |
| `95` | `UNIT_UPGRADE` | `PH_UNIT (5)` | 활성 유닛이 아군 영토 내에 있고, 상위 유닛 기술 해금 + 골드/전략 자원 충족 시 즉시 업그레이드 (`WARRIOR → LEGION` [철기 + 온라인 철 10], `SLINGER → ARCHER` [궁술]; 이동력 소모). **GS 공식 골드 식(`v0.2.1`)**: `(2 × (new_cost_std − old_cost_std) + 10) × speed_mult` (온라인 기준 `SLINGER(35)→ARCHER(60)`: `30G`, `WARRIOR(40)→LEGION(110)`: `75G`, 출처: Civ 6 GS 2019-04 패치 공개 공식) |

### 2.2 고전 시대 생산·기술 카탈로그 매핑 (기존 슬롯 유지)

- **`CITY_PRODUCE (30..45)`**:
  - `slot 1 (action 31)`: `WARRIOR` → `IRON_WORKING` 연구 완료 시 로마 고유 유닛 **`LEGION`**(CS 40, 온라인 비용 55, 온라인 철 10, 건설력 1 — 숲 벌목 가능)으로 교체. **단, `v0.2.1` GS 공식 규칙에 따라 철 보유량이 부족(`iron < 10`)한 경우에는 구형 유닛 `WARRIOR` 생산으로 폴백(Fallback) 허용** (전략 자원 부족 시 근접 생산 완전 봉쇄 방지).
  - `slot 10 (action 40)`: `MONUMENT`(로마는 무료라 항상 `False`) → `stage="classical"`에서 로마가 `ENGINEERING` 연구 완료 시 고유 지구 **`BATH` (목욕탕, 온라인 비용 13.5, 주거 +2, 도시 식량 성장 +10%, 강 또는 산 인접 조건)** 슬롯으로 활성화.
- **`SELECT_TECH (52..67)` 예비 슬롯 `11..15` (판게아 육상전 기준 확정)**:
  - `11`: `HORSEBACK_RIDING` (기마술)
  - `12`: `IRON_WORKING` (철기 — **군단병 해금 & 업그레이드**)
  - `13`: `CURRENCY` (화폐 — 도시당 금 +2 교역 경제 보너스)
  - `14`: `ENGINEERING` (공학 — 선행: **`THE_WHEEL`** [`v0.2.1` 공개 GS 기술 트리 정정], **로마 목욕탕 해금**)
  - `15`: `CONSTRUCTION` (건설 — 선행: `MASONRY` + `HORSEBACK_RIDING` 또는 `THE_WHEEL`, 벌목/방어 보강)

### 2.3 고대 성벽 공성 피해 감소 및 공성추 규칙 (`v0.2.1`)

- 성벽 방어 HP(`wall_hp > 0`, 최대 `100`, 도시 HP `200`과 별도 풀)가 남아 있는 도시를 공격할 때 문명 6 공개 공성 규칙을 적용합니다(성벽 무시 러시 악용 차단):
  - **근접 유닛**: 성벽에 주는 피해 `-85%` (`×0.15`)
  - **원거리 유닛**: 성벽에 주는 피해 `-50%` (`×0.50`)
  - **공성추(`BATTERING_RAM`, `slot 9`) 연동**: 공격 대상 도시에 인접(거리 1)한 아군 공성추가 1기 이상 존재하면 근접 유닛은 고대 성벽 상대로 **100% 정상 피해**를 가합니다.
  - **피해 넘침 및 회복 순서 (`H05` 확정 · MVP 규칙)**: 성벽이 파괴되는 타격의 초과 피해는 도시 HP로 넘기지 않으며(`wall_hp = max(0, wall_hp - dmg)`), 매 턴 도시 회복량(`20/턴`)은 **도시 HP를 먼저 회복한 뒤 남는 양으로 성벽을 수리**합니다(`calibration_targets` 유지).



---

## 3. 관측 텐서 예비 슬롯 활용 (기존 `shape`/`dtype` 100% 유지)

`obs`의 8개 키(`global`, `local_map`, `cities`, `cities_mask`, `units`, `units_mask`, `tech_civic`, `action_mask`)의 `shape`와 `dtype`은 `v0.1.1`과 완전히 동일합니다. 기존 예비(`0.0`) 슬롯에 아래 고전 시대 공개 정보를 채웁니다.

| 텐서 슬롯 | `v0.1.1` | **`v0.2` (`stage="classical"`) 정의** |
|---|---|---|
| `global[1]` | `turn / 30` | **현재 세계 시대 내 진행도** (`(turn - era_start) / era_len`, `C9`) |
| `global[26]` | `0.0` | `current_era` (`0.0` = 고대, `1.0` = 고전) |
| `global[27]` | `0.0` | `age_type` (`-1.0` = 암흑기, `0.0` = 평범기, `+1.0` = 황금기) |
| `global[28]` | `0.0` | `government_tier` (`0.0` = 족장제, `1.0` = 과두제) |
| `global[29]` | `0.0` | `iron_stockpile / 40.0` (보유 철 전략 자원) |
| `global[30]` | `0.0` | `horses_stockpile / 40.0` (보유 말 전략 자원) |
| `global[31]` | `0.0` | `captured_ai_capitals / 3.0` (점령한 주요 AI 수도 수) |
| `tech_civic[26..30]` | `0.0` | 고전 진입 기술 `11..15` 상태 (`0.0` 미연구 / `0.5` 유레카 / `1.0` 완료) |
| `tech_civic[31]` | `0.0` | 고전 사회제도 `POLITICAL_PHILOSOPHY (slot 8)` 상태 (`0.0` / `0.5` / `1.0`) |

---

## 4. 고대→고전 시대 전환 및 역사적 순간 보강 (`T30 → T31`)

1. **시대 점수 순간 추가** (`S02`의 평균 5.42점 부족 해소, `data/game_constants.json`에 출처 기록):
   - 고대 시대 기존 6종 + **최초 궁수/특수지구/군단병(고유유닛 `+4`)/목욕탕(고유지구 `+4`)/고대 성벽 건설(`+1`) / 첫 정복 도시(`+3`) / 신 대륙·고유 자원 첫 개량(`+1`)** 중 시뮬레이터에서 추적 가능한 공개 사건을 반영합니다.
   - **`v0.2.1` Stage 3 MVP 시대 판정 임계값 보정 (`🔄 의도된 변경` · `calibration_targets` 유지)**:
     - 전체 게임 공개 기준(`dark=12 / golden=24`)을 `data/game_constants.json`에 기준값으로 보존하되, 현재 Stage 3에 불가사의·자연경관·위인·세계 최초 사건이 미구현되어 `VIC-Classic` 중앙값이 `6점`(암흑 96% / 평범 3% / 황금 0%)에 머무르므로, **`stage="classical"` MVP 구간에서는 조정 임계값 `dark_threshold = 6` (`era_score < 6` 암흑기), `golden_threshold = 14` (`era_score >= 14` 황금기)**를 적용합니다(`global[27]` 상수화 방지).
     - 추후 `vic666idle` 실기 고대 종료 로그가 도착하거나 불가사의·자연경관이 추가되면 실측 분포에 맞춰 즉시 재보정합니다.
2. **고전 시대(`T31~T55`) 시대 효과 (MVP)**:
   - **황금기**: 도시 모든 산출 `+10%`, 모든 유닛 이동력 `+0` (또는 공약 효과로 건설자/개척자 생산 `+15%`)
   - **평범기**: 기본값
   - **암흑기**: 도시 성장·문화 `-10%` (단, 공격적 군사 반전 여지 보존)

---

## 5. 승패 보상 · GAE 경계 · 행동 특성(BD) 규격

### 5.1 종료 조건 및 `sparse` 보상 (인간 정석 비주입)
- **정복 승리 (`terminated=True`, `reward = +1.0`)**: 주요 AI 문명의 **원래 수도 1곳 이상 점령** (`captured_ai_capitals >= 1`).
- **패배 (`terminated=True`, `reward = -1.0`)**: 플레이어 수도 함락 또는 도시 0·개척자 0.
- **시간 만료 (`truncated=True`, `T55` 종료)**:
  - `reward_mode == "sparse"`: `reward = 0.0` (패배도 승리도 아님). **GAE는 `terminated`에서만 부트스트랩을 끊고(`discount = 0`), `truncated`에서는 `V(s_T)`로 부트스트랩**합니다!
  - `reward_mode == "stage3_conquest_anneal"` (`rl/rewards.py`에서 분리 계산): 초기 학습 구간에서는 `captured_enemy_cities`·생존·중립 산출을 소폭 보조 신호로 쓰되, `anneal` 일정에 따라 **0으로 수렴시켜 최종적으로 순수 `+1.0 / -1.0` 승패 보상만 남깁니다** (그리고 `sparse` 단독 대조군을 반드시 병행합니다).
  - **고전 단계 롤아웃 권장 길이 (`v0.2.1` 실측 반영)**: `stage="classical"`은 1판당 평균 `501~908`스텝이므로, 1회 롤아웃 창 안에 에피소드 종료 신호가 포착되도록 `--steps 512` 이상을 권장합니다(4워커 버퍼 약 38 MB, 총 RAM 예산 4 GB 이내).

### 5.2 `episode_metrics` 추가 키 (기존 16키 유지 + 3키 추가)
- `captured_ai_capitals: int` (주요 AI 수도 점령 수 — Stage 3 공식 승패 기준)
- `wars_declared_by_player: int` (플레이어가 `93`으로 능동 선포한 전쟁 횟수)
- `legions_trained: int` (생산/업그레이드된 로마 군단병 수)

### 5.3 `behavior_descriptor` (`[0, 1]^4`, 기존 4축 유지)
- `[0]` `bd_expansion`: `clip((cities_count - 1) / 5.0, 0, 1)` (Stage 3 55턴 스케일)
- `[1]` `bd_military_share`: 군사 생산·구매·업그레이드 비용 ÷ 총 투자 비용 (분모 0이면 `0.0`)
- `[2]` `bd_chop_aggression`: `clip(chops_performed / 8.0, 0, 1)`
- `[3]` `bd_exploration_ratio`: `clip(explored_tiles / 400.0, 0, 1)`

---

## 6. L1 계약 검증 기준 (`eval/contract_checker.py`)

`verify_env_contract(..., contract_version="0.2")`가 아래 항목을 자동 검증합니다.
- `stage="ancient"` (`contract_version="0.1"`): `92..95` 항상 `False`, 기존 테스트 100% 하위 호환.
- `stage="classical"` (`contract_version="0.2"`): `max_turns=55`, `92..95` 합법 조건 시 활성화 가능, `obs` 8개 키 `shape`/`dtype`/FoW 불변식 유지, `captured_ai_capitals` 포함, `state_hash()` 시드 결정론성 및 스냅샷 저장/복원(`export_snapshot()` / `load_snapshot()` — Stage 4 시대 릴레이 기반) 통과.

