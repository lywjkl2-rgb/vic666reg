# 시뮬레이터 ↔ 학습기 단일 인터페이스 계약서 (CONTRACT v0.3 — Stage 4 시대 릴레이 & 중세 시대)

> **문서 상태**: 확정 (`v0.3` · Stage 4 시대 릴레이 커리큘럼 + 중세 정복전 `T1~T80` 기준)  
> **하위 호환성**:
> - `config["stage"] = "ancient"` (`max_turns=30`) → `CONTRACT v0.1.1`과 100% 동일.
> - `config["stage"] = "classical"` (`max_turns=55`) → `CONTRACT v0.2.1`과 100% 동일.
> **신경망 호환성**: 모든 관측 텐서 `shape`/`dtype` 및 `Discrete(96)` 차원을 **`v0.1` / `v0.2`와 100% 동일하게 유지**하므로, `rl/models.py` 구조 변경 없이 `Ancient → Classical → Medieval` 체크포인트 전이 학습(`--init-weights`)이 가능합니다.

---

## 1. Stage 4 확장 범위 (`stage="medieval"` & 시대 릴레이 커리큘럼)

| 항목 | Stage 3 (`v0.2.1`, `"classical"`) | **Stage 4 (`v0.3`, `"medieval"` + 릴레이)** |
|---|---|---|
| `stage` / `max_turns` | `"classical"` / `55` | **`"medieval"` / `80`** (`T1~T30` 고대 + `T31~T55` 고전 + **`T56~T80` 중세**) |
| 시대 릴레이 시작 (`Era Relay`) | `T31` 스냅샷 풀 (`sim/snapshot_pool.py`) | **`T31` 고전 릴레이(`T31~T55`)** + **`T56` 중세 릴레이(`T56~T80`)** 공식 지원 (`reset(options={"snapshot": ...})`) |
| 핵심 목표 (승패 사건) | 주요 AI 수도 1곳 이상 점령 (`+1.0`) vs 수도 함락 (`-1.0`) | 동일 (단, 중세 방어선: 중세 성벽·석궁병·기사·공성탑 공방까지 확장) |
| 시대 전환 | `T30 → T31` (고대→고전) | + **`T55 → T56` (고전→중세 시대 전환)**: `era_score` 판정 및 중세 시대 효과 적용 |
| 중세 핵심 유닛/건물 | 군단병·목욕탕·공성추·고대 성벽 | **무장병(`MAN_AT_ARMS`) · 석궁병(`CROSSBOWMAN`) · 기사(`KNIGHT`) · 공성탑(`SIEGE_TOWER`) · 중세 성벽(`MEDIEVAL_WALLS`)** |

---

## 2. 텐서·행동 공간 무변경 확장 규격 (`Discrete(96)` 유지)

### 2.1 점진적 생산 슬롯 승급 (`CITY_PRODUCE 30..45` & `UNIT_UPGRADE 95`)

`stage="medieval"`에서는 기존 생산 슬롯 인덱스를 유지하되, 상위 중세 기술이 완료되면 문명 6 공식 유닛 교체 규칙에 따라 해당 슬롯이 중세 유닛/성벽으로 자동 승급됩니다(전략 자원 부족 시 하위 유닛 폴백 규칙 유지).

| 슬롯 (행동) | 고전 (`v0.2.1`) | **중세 (`v0.3`, 해금 기술)** | 주요 스펙 (온라인 `0.5x`, 출처: Civ 6 GS 공개 위키) | 업그레이드 경로 (`action 95`) |
|---|---|---|---|---|
| `slot 1 (31)` | `LEGION` (철 10) / 폴백 `WARRIOR` | **`MAN_AT_ARMS`** (`APPRENTICESHIP`) | CS `45`, 표준 비용 `160` (온라인 `80`), 온라인 철 `10` (부족 시 `WARRIOR` 폴백) | `LEGION(110) → MAN_AT_ARMS(160)` (`55G` + 철 10) |
| `slot 6 (36)` | `ARCHER` | **`CROSSBOWMAN`** (`MACHINERY`) | 원거리 CS `40` / 방어 CS `30`, 표준 `180` (온라인 `90`) | `ARCHER(60) → CROSSBOWMAN(180)` (`125G`) |
| `slot 8 (38)` | `HEAVY_CHARIOT` | **`KNIGHT`** (`STIRRUPS`) | CS `50`, 이동 `4`, 표준 `220` (온라인 `110`), 온라인 철 `10` (부족 시 `HEAVY_CHARIOT` 폴백) | `HEAVY_CHARIOT(65) → KNIGHT(220)` (`160G` + 철 10) |
| `slot 9 (39)` | `BATTERING_RAM` | **`SIEGE_TOWER`** (`CONSTRUCTION`) | 지원 유닛, 표준 `100` (온라인 `50`) — **고대·중세 성벽 모두 인접 시 근접 100% 관통** | 업그레이드 없음 |
| `slot 13 (43)` | `ANCIENT_WALLS` (`wall_hp=100`) | **`MEDIEVAL_WALLS`** (`CASTLES`, 고대 성벽 보유 도시 한정) | 추가 방벽 `wall_hp +200` (최대 `300`), 도시 CS `+3` 추가(누적 `+6`), 표준 `225` (온라인 `112.5`) | — |

- **업그레이드 골드 공식 (`v0.2.1` 동일)**: `(2 × (new_cost_std − old_cost_std) + 10) × speed_mult`.
- **중세 성벽 vs 공성추/공성탑 규칙 (`v0.3`)**:
  - `ANCIENT_WALLS` (`wall_level == 1`): 공성추(`BATTERING_RAM`) 또는 공성탑(`SIEGE_TOWER`) 인접 시 근접 `100%` 피해 (미인접 시 근접 `×0.15`, 원거리 `×0.50`).
  - `MEDIEVAL_WALLS` (`wall_level == 2`): **공성추 무효**(근접 `×0.15` 유지), **공성탑(`SIEGE_TOWER`) 인접 시에만 근접 `100%` 피해** (원거리 `×0.50`, 문명 6 GS 공식 규칙).

### 2.2 중세 기술 티어-2 슬롯 승급 (`SELECT_TECH 52..67`, `stage="medieval"` 전용)

`Discrete(96)` 차원을 늘리지 않고 중세 핵심 4기술을 연구할 수 있도록, `stage="medieval"`에서만 선행 고전 기술이 완료된 4개 슬롯이 자동으로 대응 중세 기술로 승급됩니다.

| 기술 슬롯 (행동) | 1차 고전 기술 | **2차 중세 기술 (선행 완료 시 자동 승급)** | 해금 효과 |
|---|---|---|---|
| `slot 11 (63)` | `HORSEBACK_RIDING` | **`STIRRUPS`** (등자) | `KNIGHT` 해금 |
| `slot 12 (64)` | `IRON_WORKING` | **`APPRENTICESHIP`** (도제 제도) | `MAN_AT_ARMS` 해금, 모든 광산 생산 `+1` |
| `slot 14 (66)` | `ENGINEERING` | **`MACHINERY`** (기계공학) | `CROSSBOWMAN` 해금 |
| `slot 15 (67)` | `CONSTRUCTION` | **`CASTLES`** (성곽) | `MEDIEVAL_WALLS` 해금 |

### 2.3 관측 텐서 확장 의미 (`shape`/`dtype` 100% 동일)

- `global[1]`: 현재 세계 시대 내 진행도 `(turn - era_start) / era_len` (`T1~30`, `T31~55`, `T56~80`).
- `global[26]`: `current_era` (`0.0` = 고대, `1.0` = 고전, **`2.0` = 중세**).
- `tech_civic[26..30]`: `stage="ancient"`/`"classical"`에서는 기존과 동일(`0.0 / 0.5 / 1.0`). `stage="medieval"`에서는 승급 가능 4슬롯(`11, 12, 14, 15`)이 `0.0`(미연구) → `0.25`(고전 유레카) → `0.5`(고전 완료) → `0.75`(중세 유레카) → `1.0`(중세 완료)로 표현됩니다.

---

## 3. 시대 릴레이 커리큘럼 (`Era Relay`) 계약 (`sim/snapshot_pool.py` ↔ `rl/ppo.py`)

`A04` 분석 결과 `T1`부터 시작하면 전체 스텝의 ~60%가 고대 시대에 소모되어 고전·중세 정복전 샘플 효율이 낮아집니다. Stage 4부터 다음 릴레이 인터페이스를 표준화합니다.

1. **스냅샷 풀 형식**: `sim/snapshot_pool.py`의 JSONL 파일(한 줄 = `export_snapshot()` 1건).
   - `play_to_era_relay(env, policy, seed, target_era=1)` (`target_era=1`: `T31` 고전 시작, `target_era=2`: `T56` 중세 시작).
2. **환경 복원 계약**:
   - `env.load_snapshot(snap)` 또는 `env.reset(options={"snapshot": snap})`으로 즉시 해당 시대 첫 결정에서 에피소드를 시작합니다.
   - `stage`가 다른 스냅샷 전달 시 `ValueError`를 발생시킵니다.
3. **학습기 커리큘럼 (`rl/ppo.py`)**:
   - `--relay-pool <path.jsonl>` 옵션 지정 시, 워커가 에피소드 초기화마다 풀에서 스냅샷을 무작위 샘플링해 `T31~T55`(고전 정복 집중) 또는 `T56~T80`(중세 정복 집중)을 고속 학습합니다.
   - 릴레이 학습으로 획득한 가중치는 `--init-weights`로 **전체 `T1~T55` / `T1~T80` End-to-End 파인튜닝**에 전이하며, 공식 평가(`rl/eval_compare.py`)는 **반드시 `T1` 시작 미학습 시드**로 수행합니다(평가 편향 차단).

---

## 4. `T55 → T56` 중세 시대 전환 & Deity AI 중세 강화 (`calibration_targets`)

- `T55` 종료 시 고전 동안 누적한 시대 점수 증가분으로 중세 황금기/평범기/암흑기를 판정합니다(초기 MVP 기준 `dark_delta < 6`, `golden_delta >= 14`, `calibration_targets` 기록).
- Deity AI 중세 강화(단순화 MVP, `calibration_targets` 기록): `T56`부터 AI 수도가 `MEDIEVAL_WALLS`를 보강하고, AI 공격대/방어대가 `MAN_AT_ARMS` / `CROSSBOWMAN`으로 순차 업그레이드됩니다.
- `behavior_descriptor` (`[0, 1]^4`)와 `episode_metrics`(19키)는 `v0.2.1` 스키마를 그대로 유지합니다.
