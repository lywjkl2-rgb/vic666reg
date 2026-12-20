# 시뮬레이터 ↔ 학습기 단일 인터페이스 계약서 (CONTRACT v0.3.5 — Stage 4 시대 릴레이 & 중세 시대)

> **문서 상태**: 확정 (`v0.3.5` · `H16` 통합 감사 · Civ 6 GS 공개 위키 검증 기반 `MEDIEVAL_WALLS` `wall_hp` `300→200` 보정 · 비중복 HP 구간 & 다중 풀 혼합 커리큘럼 확정 · Stage 4 `T1~T80` 기준)  
> **하위 호환성**:
> - `config["stage"] = "ancient"` (`max_turns=30`) → `CONTRACT v0.1.1`과 100% 동일.
> - `config["stage"] = "classical"` (`max_turns=55`) → `CONTRACT v0.2.1`과 100% 동일.
> **신경망 호환성**: 모든 관측 텐서 `shape`/`dtype` 및 `Discrete(96)` 차원을 **`v0.1` / `v0.2`와 100% 동일하게 유지**하므로, `rl/models.py` 구조 변경 없이 `Ancient → Classical → Medieval` 체크포인트 전이 학습(`--init-weights`)이 가능합니다.

---

## 1. Stage 4 확장 범위 (`stage="medieval"` & 시대 릴레이 커리큘럼)

| 항목 | Stage 3 (`v0.2.1`, `"classical"`) | **Stage 4 (`v0.3.5`, `"medieval"` + 릴레이)** |
|---|---|---|
| `stage` / `max_turns` | `"classical"` / `55` | **`"medieval"` / `80`** (`T1~T30` 고대 + `T31~T55` 고전 + **`T56~T80` 중세**) |
| 시대 릴레이 시작 (`Era Relay`) | `T31` 스냅샷 풀 (`sim/snapshot_pool.py`) | **`T31` 고전 릴레이(`T31~T55`)** + **`T56` 중세 릴레이(`T56~T80`)** 공식 지원 (`reset(options={"snapshot": ...})`) |
| 핵심 목표 (승패 사건) | 주요 AI 수도 1곳 이상 점령 (`+1.0`) vs 수도 함락 (`-1.0`) | 동일 (중세 방어선: 중세 성벽·석궁병·기사·공성탑·투석기/트레뷰셋 + **공식 포위·지원 동반 배치**) |
| 시대 전환 | `T30 → T31` (고대→고전) | + **`T55 → T56` (고전→중세 시대 전환)**: 고전 구간 `era_score` 증분 판정 및 중세 시대 효과 적용 |
| 중세 핵심 유닛/건물 | 군단병·목욕탕·공성추·고대 성벽 | **무장병(`MAN_AT_ARMS`) · 석궁병(`CROSSBOWMAN`) · 기사(`KNIGHT`) · 투석기(`CATAPULT`) · 트레뷰셋(`TREBUCHET`) · 공성탑(`SIEGE_TOWER`) · 중세 성벽(`MEDIEVAL_WALLS`)** |

---

## 2. 텐서·행동 공간 무변경 확장 규격 (`Discrete(96)` 유지)

### 2.1 점진적 생산 슬롯 승급 (`CITY_PRODUCE 30..45` & `UNIT_UPGRADE 95`)

`stage="medieval"`에서는 기존 생산 슬롯 인덱스를 유지하되, 상위 기술 완료 시 문명 6 공식 유닛 교체 규칙에 따라 해당 슬롯이 승급됩니다(전략 자원 부족 시 하위 유닛 폴백 유지).

| 슬롯 (행동) | 고전 (`v0.2.1`) | **중세 (`v0.3.5`, 해금 기술)** | 주요 스펙 (온라인 `0.5x`, 출처: Civ 6 GS 공개 위키) | 업그레이드 경로 (`action 95`) |
|---|---|---|---|---|
| `slot 1 (31)` | `LEGION` (철 10) / 폴백 `WARRIOR` | **`MAN_AT_ARMS`** (`APPRENTICESHIP`) | CS `45`, 표준 `160` (온라인 `80`), 온라인 철 `10` (부족 시 `WARRIOR` 폴백) | `LEGION(110) → MAN_AT_ARMS(160)` (`55G` + 철 10) |
| `slot 2 (32)` | `SLINGER` | **`CATAPULT`** (`ENGINEERING`) → **`TREBUCHET`** (`MACHINERY`) | **공성 원거리(Bombard, 사거리 2, 모든 성벽·도시 `100%` 피해, 대 유닛 `-17 CS`)**: `CATAPULT` (방어 `23` / 포격 `35`, 온라인 `60`), `TREBUCHET` (방어 `35` / 포격 `45`, 온라인 `100`) | `CATAPULT(120) → TREBUCHET(200)` (`85G`) |
| `slot 6 (36)` | `ARCHER` | **`CROSSBOWMAN`** (`MACHINERY`) | 원거리 CS `40` / 방어 CS `30`, 표준 `180` (온라인 `90`) | `ARCHER(60) → CROSSBOWMAN(180)` (`125G`) |
| `slot 8 (38)` | `HEAVY_CHARIOT` | **`KNIGHT`** (`STIRRUPS`) | CS `50`, 이동 `4`, 표준 `220` (온라인 `110`), 온라인 철 `10` (부족 시 `HEAVY_CHARIOT` 폴백) | `HEAVY_CHARIOT(65) → KNIGHT(220)` (`160G` + 철 10) |
| `slot 9 (39)` | `BATTERING_RAM` | **`SIEGE_TOWER`** (`CONSTRUCTION`) | **지원 레이어 유닛** (군사 유닛과 동반 배치 가능), 온라인 `50` — 성벽 관통(`85%` 도시 HP 직접 피해) | 업그레이드 없음 |
| `slot 13 (43)` | `ANCIENT_WALLS` (`wall_hp=100`) | **`MEDIEVAL_WALLS`** (`CASTLES`, 고대 성벽 보유 도시 한정) | **(`v0.3.5` · `🔄 의도된 변경` · Civ 6 GS 위키 검증)**: 추가 방벽 **`wall_hp +100` (누적 최대 `200`)**, 도시 CS `+3` 추가(누적 `+6`), GS 표준 **`220` (온라인 `110`)** | — |

- **업그레이드 골드 공식 (`v0.2.1` 동일)**: `(2 × (new_cost_std − old_cost_std) + 10) × speed_mult`.
- **성벽 vs 공성추 / 공성탑 / 공성 원거리(Bombard) 규칙 (`v0.3.2`)**:
  - **일반 근접 유닛 (지원 없음)**: `wall_hp > 0` 도시 공격 시 성벽에 `×0.15` 피해.
  - **일반 원거리 유닛 (`ARCHER`, `CROSSBOWMAN` 등)**: `wall_hp > 0` 도시 공격 시 성벽에 `×0.50` 피해.
  - **공성 원거리 유닛 (`CATAPULT`, `TREBUCHET`, `bombard=true`)**: 사거리 2에서 반격 없이 성벽(`wall_hp`) 및 도시 HP에 **`×1.00` 정상 피해**. 비도시 유닛 공격 시 문명 6 GS 공식 **`-17 CS`** 페널티 적용(`H07` 공식 확정; 이동 후 사격 불가 제약은 Stage 4 MVP에서 미적용 · `calibration_targets` 유지).
  - **공성추 (`BATTERING_RAM`)**: `ANCIENT_WALLS` (`wall_level == 1`) 인접 시 근접 `×1.00`을 성벽(`wall_hp`)에 적용. `MEDIEVAL_WALLS` (`wall_level == 2`)에는 무효(`×0.15` 유지).
  - **공성탑 (`SIEGE_TOWER`)**: `ANCIENT_WALLS` 또는 `MEDIEVAL_WALLS` 보유 도시에 인접(거리 1)한 아군 공성탑이 존재하면, 근접 공격은 성벽을 우회해 **피해의 `85%`를 도시 본체 HP(`city.hp`, 최대 200)에 직접 가하고 `15%`를 성벽(`wall_hp`)에 가합니다** (`city.hp <= 0` 도달 시 성벽 잔여 여부와 무관하게 점령 가능).
- **문명 6 GS 공식 포위 회복 중단 & 지원 레이어 동반 배치 (`v0.3.2` · `stage="medieval"` 전용 — `S06 §6` 확정)**:
  - **성벽 회복 3턴 쿨다운**: 손상된 성벽(`wall_hp`)은 공격받은 직후 자동 재생하지 않으며, 도시가 **3턴 연속 피해를 입지 않은 경우(`turn - last_damaged_turn >= 3`)에만** 턴당 회복이 허용됩니다(문명 6 공식 *외벽 수리* 3턴 무피격 규칙의 MVP 반영; 포위 중이라도 3턴 무피격이면 수리 가능하므로 현 규칙 유지 · `calibration_targets`).
  - **도시 포위(Under Siege) 시 회복 중단**: 도시에 인접한 모든 통행 가능 타일(링 1, 물·산 제외)이 적 전투 유닛에 점유되어 있거나 적 근접/기병 유닛의 통제 구역(ZoC: 인접 1타일) 내에 있으면 **포위 상태**로 판정하며, 포위 중인 도시의 본체 HP(`city.hp`)는 **턴당 회복량이 `0`**이 됩니다(비포위 시 기존 `+20/턴` 회복 유지; 해군 도입 전까지 통행 가능 링-1 타일이 없는 고립·해안 도시는 비포위 처리 — `H08` 확정).
  - **지원 레이어 동반 배치(Support Escort Stacking)**: 지원 유닛(`support=true`: `BATTERING_RAM`, `SIEGE_TOWER`)은 아군 군사 전투 유닛(`melee`/`ranged`/`cavalry`/`siege`) 1기와 **같은 타일을 공유**할 수 있습니다(군사↔지원 상호 진입 허용, 단 지원 2기 또는 군사 2기 중첩 불가). 아군 전투 유닛과 같은 타일에 동반 배치된 지원 유닛은 **호위 전투 유닛이 격파되기 전까지 적의 공격 대상이 되지 않습니다**(`obs` 텐서 및 `Discrete(96)` 차원 100% 무변경; AI 호위 이동은 Stage 4 MVP 미도입 · `T65` 중세 성벽 공략은 `vic666idle` L2 보정 대상 유지 — `H08` 확정).


### 2.2 중세 기술 티어-2 슬롯 승급 (`SELECT_TECH 52..67`, `stage="medieval"` 전용)

| 기술 슬롯 (행동) | 1차 고전 기술 | **2차 중세 기술 (선행 완료 시 자동 승급)** | 해금 효과 |
|---|---|---|---|
| `slot 11 (63)` | `HORSEBACK_RIDING` | **`STIRRUPS`** (등자) | `KNIGHT` 해금 |
| `slot 12 (64)` | `IRON_WORKING` | **`APPRENTICESHIP`** (도제 제도) | `MAN_AT_ARMS` 해금, 모든 광산 생산 `+1` |
| `slot 14 (66)` | `ENGINEERING` | **`MACHINERY`** (기계공학) | `CROSSBOWMAN` · **`TREBUCHET`** 해금 (`ENGINEERING` 완료 시 `CATAPULT` 선행 해금) |
| `slot 15 (67)` | `CONSTRUCTION` | **`CASTLES`** (성곽) | `MEDIEVAL_WALLS` 해금 |

### 2.3 관측 텐서 확장 의미 (`shape`/`dtype` 100% 동일)

- `global[1]`: 현재 세계 시대 내 진행도 `(turn - era_start) / era_len` (`T1~30`, `T31~55`, `T56~80`).
- `global[26]`: `current_era` (`0.0` = 고대, `1.0` = 고전, **`2.0` = 중세**).
- `tech_civic[26..30]`: `stage="ancient"`/`"classical"`에서는 `0.0 / 0.5 / 1.0`. `stage="medieval"`에서는 승급 4슬롯(`11, 12, 14, 15`)이 `0.0`(미연구) → `0.25`(고전 유레카) → `0.5`(고전 완료) → `0.75`(중세 유레카) → `1.0`(중세 완료).
- `cities[:, 7]` (`v0.3.5` · `S16 §6.2` 반영): 도시 총 HP(`city_hp + wall_hp`) ÷ `200.0`. `MEDIEVAL_WALLS` 보정(`wall_hp 300→200`)으로 중세 성벽 도시 최대 총 HP가 `400`이 되면서 이 열의 최대값이 `2.5`에서 **`2.0`**으로 내려갑니다(`shape`/`dtype` 불변, 기존 체크포인트 호환).
- **`obs["units"]` 옵트인 관측 인코딩 (`config["obs_units_layout"]`, `v0.3.5` 부록 · `S27`/`A26` · `H28` 확정)**:
  - 허용 값: `"legacy"`(**기본값**, 대소문자 무관 정규화) | `"nearest_14_10"` (`S26` C안; 그 외 값은 `ValueError`).
  - **`"legacy"` (기본값)**: 기존 `CONTRACT v0.1 §C14` 정렬(활성 유닛 → 아군 id순 → 가시 외부 유닛 거리순)을 그대로 사용하며 `env.config`에 키를 남기지 않아 기존 관측·스냅샷·`state_hash()` 및 `deity 90/90` 지문이 100% 바이트 불변입니다.
  - **`"nearest_14_10"` (옵트인)**: `shape=(24, 16)`·피처식·공개 정보 집합은 100% 동일하되, 활성 유닛(`units[0]`) + 관측 중심 거리순 아군(최대 13기 추가, 총 14행) + 관측 중심 거리순 가시 외부 유닛(최소 10행 예약)으로 행을 선별하며, 한쪽이 예약 슬롯을 다 쓰지 못하면 남는 슬롯을 다른 쪽이 채웁니다.
  - **스냅샷·해시 비포함 및 체크포인트 귀속**: `obs_units_layout`은 게임 세계 상태가 아니라 관측 투영 인코딩이므로 `export_snapshot()` 및 `state_hash()`에 기록하지 않으며, 기존 `"legacy"` 스냅샷 풀을 `"nearest_14_10"` 환경에(또는 반대로) 100% 무손실 재사용할 수 있습니다. 대신 학습기(`rl/ppo.py`)는 체크포인트(`.pt`)와 `train.jsonl`에 `"obs_units_layout"` 메타데이터를 명시 기록하고 평가/재개 시 자동 복원합니다(키 부재 구형 파일은 `"legacy"` 간주).
  - **기본값 승격 정책 (`v0.4` 후보 · `S28 §3` 체크리스트 반영)**: 기본값은 RTX 3050 공정 A/B 및 `Gate-G` 완주 검증 완료까지 `"legacy"`를 유지합니다. 추후 `v0.4` 기본값 승격 시 `sim/env.py` 기본값 1줄과 `tests/sim/test_s16_medieval_walls_v035.DEITY_FINGERPRINTS`를 `S28` 사전 계측 예상 지문(`ancient c4f8b37074ed2bb6cd5752e8` · `classical 34ec53fe42008e1e64ff419e` · `medieval 7bbac47b306dad7b13e4b4fb`)으로 재기준화(`🔄 의도된 변경`)합니다(`VIC-Classic`/`Conquest` 성적은 Fisher $p=1.0$으로 통계적 동등).
- **`obs["cities"]` 옵트인 관측 인코딩 (`config["obs_cities_layout"]`, `v0.3.5` 부록 · `S28`/`S29`/`S30`/`A29` · `H32` 확정)**:
  - **배경 (`S28 §2` · `S29`)**: 후반(`T50~T79`) 관측 중심에서 6칸 이내 적 AI 수도는 4개 난이도 모두 절단 `0건`이나, 원거리 후방 결정에서는 더 가까운 외국 도시(도시국가 포함)에 밀려 최근접 적 AI 수도가 `MAX_CITIES=8` 밖으로 빠지는 비율이 `prince 10.8%` / `king 1.4%` / `emperor 9.1%` / `deity 9.2%` (`deity contact` 후방 `27~28%`, 21차 `val_k8` `4.4%`)로 관측됩니다. `S29` 반사실 감사(164,457결정)에서 안 B(`cap_reserve_1`)가 **자국 도시 손실 0건**으로 후반 최근접 적 수도 `89.2~98.6% → 99.9~100%`, `deity contact` 후방 `73.4% → 100%`를 회복함이 확인되었습니다.
  - **허용 값**: `OBS_CITIES_LAYOUTS = ("legacy", "cap_reserve_1")` (`"legacy"` 기본값, 대소문자 무관 정규화, 그 외 값은 `ValueError`).
  - **`"legacy"` (기본값)**: 기존 `CONTRACT v0.1 §C14` 정렬(활성 도시 → 자국 도시 거리순 → 알려진 외국 도시 거리순, 8행 절단)을 그대로 사용하며 `env.config`에서 `"obs_cities_layout"` 키를 제거해 기존 관측·스냅샷·`state_hash()` 및 `deity 90/90` 고정 지문 3종이 100% 바이트 불변입니다.
  - **`"cap_reserve_1"` (옵트인 · `S30`)**: `shape=(8, 16)`·피처식·공개 정보(`world.known_cities` 기억 + 본인 외교 상태)는 100% 동일하되, 기억된 주요 AI 수도(`1 <= kc["owner"] < n_major` and `kc["capital"]`) 중 **1행**을 `(전쟁 중인 AI 우선, 거리 d 오름차순)`으로 예약하고 나머지 행은 `"legacy"` 순서로 채운 뒤 선택된 행들 사이에서 `"legacy"` 상대 순서를 유지합니다(활성 도시 항상 0행).
  - **스냅샷·해시 비포함 및 체크포인트 귀속**: `obs_units_layout`과 동일하게 `_export_state()` 및 `state_hash()`에서 제외되므로 기존 `"legacy"` 스냅샷 풀을 `cap_reserve_1` 또는 번들(`nearest_14_10 + cap_reserve_1`) 환경에 100% 무손실 재사용할 수 있습니다. 학습기(`rl/ppo.py`, `A29`)는 체크포인트(`.pt`)·`train.jsonl`·평가 요약에 `"obs_cities_layout"`을 기록·자동 복원합니다(키 부재 구형 파일은 `"legacy"` 간주).
  - **번들 `v0.4` 기본값 승격 후보 (`S30` 실측 확인)**: `nearest_14_10 + cap_reserve_1` 번들의 `deity 90/90` 지문은 실제 `Civ6EraEnv`에서 `S29` 예상값과 정확히 일치합니다(`ancient c4f8b37074ed2bb6cd5752e8` · `classical a504c9e069b33e570fb9f669` · `medieval 2c4bbae21c3eb18ce322b16c`). 기본값은 RTX 3050 22차 `Gate-G` 실기 A/B 및 `S31` 30시드 기준선 동등성 검증 완료까지 `"legacy"`를 유지합니다.

---

## 3. 시대 릴레이 커리큘럼 (`Era Relay`) 계약 (`sim/snapshot_pool.py` ↔ `rl/ppo.py`)

1. **스냅샷 풀 형식**: `sim/snapshot_pool.py` JSONL (`play_to_era_relay(env, policy, seed, target_era=1|2)`). `S17`부터 `export_snapshot()`은 최상위 선택 키 `"contract_version": "0.3.5"`를 기록합니다(`state_hash()` 계산에서 제외되어 90/90 지문 100% 불변; 키가 없으면 `v0.3.4` 이하 구형으로 간주하며 기본 모드에서 100% 하위 호환 로드, `SnapshotPool.load(..., contract_version=...)` / `load_snapshot(..., require_version=True)` 지정 시에만 불일치 `ValueError` — `S16 §6.1` · `S17 §5.1`).
2. **환경 복원**: `env.load_snapshot(snap)` / `env.reset(options={"snapshot": snap})`, 단계 불일치 시 `ValueError`.
3. **학습기 연동**: `--relay-pool <path.jsonl>`(또는 다중 풀 혼합 `a.jsonl,b.jsonl` + `--relay-pool-weights`)로 학습 시드 `1000000+` 대역 스냅샷만 샘플링하며, 공식 held-out 평가(`rl/eval_compare.py`)는 반드시 `T1` 시작 미학습 시드(`200000+`)와 순수 `sparse` 점수로 수행합니다.

---

## 4. `T55 → T56` 중세 전환 · Deity AI 중세 완만화 · `behavior_descriptor` (`v0.3.1`)

- **`T55` 고전→중세 MVP 시대 판정 임계값 (`v0.3.1` · `🔄 의도된 변경` · `calibration_targets`)**:
  - `S05` 실측에서 고전 구간 증분 중앙값이 `2~3`점(암흑기 `73~87%`)에 머물렀으므로, 불가사의·위인 미구현 MVP 구간에서는 **`dark_delta = 3` (`delta < 3` 암흑기), `golden_delta = 8` (`delta >= 8` 황금기)**로 조정합니다(실기 로그 도착 시 L2 재보정).
- **Deity AI 중세 강화 완만화 (`v0.3.1` · `🔄 의도된 변경` · `calibration_targets`)**:
  - `S05`의 `T56` 즉시 중세 성벽 + 턴당 2기 무료 업그레이드는 `T60` 수도를 공략 불가능한 `CS 58+` 벙커로 만들었습니다.
  - **`v0.3.1` 기준**: Deity AI 수도 `MEDIEVAL_WALLS` 보강은 **`T62`**부터 적용(고전 성벽 `T35`와 동일한 +5~6턴 유예), AI 무료 중세 업그레이드는 **2턴당 최대 1기**(`turn >= 56 and turn % 2 == 0`)로 완화합니다.
- **`behavior_descriptor` (`[0, 1]^4`, `stage="medieval"` `T80` 스케일 공식 확정 — `S05 §7.4`)**:
  - `[0]` `bd_expansion`: `clip((cities_count - 1) / 6.0, 0, 1)`
  - `[1]` `bd_military_share`: 군사 투자 비용 ÷ 총 투자 비용
  - `[2]` `bd_chop_aggression`: `clip(chops_performed / 10.0, 0, 1)`
  - `[3]` `bd_exploration_ratio`: `clip(explored_tiles / 550.0, 0, 1)`
- `episode_metrics`(19키) 스키마는 `v0.2.1`과 동일하게 유지합니다.

---

## 5. 시뮬레이터 유지보수 · L2 표준 절차 · 난이도 커리큘럼 (`H11` 보강)

1. **시야 캐시 무결성 (`S10 §8.2`)**: 외부 테스트나 유틸리티가 `World`의 시야 입력 배열(`_VISION_ARRAYS`)을 제자리(in-place) 수정할 경우 반드시 `world.touch_vision()` 또는 `world.reindex()`를 호출해야 합니다.
2. **L2 실기 대조 표준 절차 (`S10 §8.1`)**: `vic666idle` 실기 요약 파일이 확보되면 아래 단일 CLI로 시뮬레이터 예측과 실기 로그를 대조합니다(금지 키 0건 자동 검증):
   ```bash
   python -m sim.l2_runner --stage <ancient|classical|medieval> --policy <classic|conquest|random> --seed <seed> --real <실기_요약_파일>
   ```
3. **난이도 커리큘럼 설정 (`config["difficulty"]`, `S11`/`A11`/`S12`/`A12` 확장 · 기본값 `"deity"` 100% 하위 호환)**:
   - 인간 정석 보상을 주입하지 않고 순수 승패(`+1.0 / -1.0`)만으로 초기 정복 경험을 확보하기 위해 문명 6 공개 4단계 난이도 사다리를 지원합니다(`obs`/`Discrete(96)` 무변경):
     - **표기 규약 (`S11 §6.1` 확정)**: `config["difficulty"]` 입력은 대소문자 무관(`"prince" | "king" | "emperor" | "deity"`), 내부 `env.config["difficulty"]` 및 스냅샷 저장값은 대문자 키(`"PRINCE"`, `"KING"`, `"EMPEROR"`, `"DEITY"`)로 정규화하여 기존 `DEITY` `state_hash()` 바이트 동일성을 유지합니다. CLI 인자와 결과 JSON(`difficulty` 필드)은 소문자로 표시합니다.
     - `"prince"` (왕자): AI 시작 개척자 1 · 전사 1 · 건설자 0, 산출 보너스 `×1.0`, 전투력 `+0`, 도시국가 성벽 없음, `ai_classical_capital_walls = False`, `ai_medieval_capital_walls = False`, `ai_medieval_free_upgrades = False` (`S11`에서 중세 정복 9/30 = 30%, 평균 보상 `+0.200` 확인)
     - `"king"` (왕 · `S12` 구현 · 왕자→황제 절벽 완화): AI 시작 개척자 1 · 전사 2 · 건설자 0, 생산/골드 `×1.2` · 과학/문화/신앙 `×1.08`, 전투력 `+1`, 도시국가 성벽 없음, `ai_classical_capital_walls = True` (`T35` 고대 성벽 ON — 공성추/투석기 공성 학습 단계), `ai_medieval_capital_walls = False`, `ai_medieval_free_upgrades = False` (`S12`에서 중세 정복 4/30 = 13.3%, 평균 보상 `+0.067` 확인)
     - `"emperor"` (황제): AI 시작 개척자 2 · 전사 3 · 건설자 1, 생산/골드 `×1.4` · 과학/문화/신앙 `×1.16`, 전투력 `+2`, 도시국가 성벽 없음, `ai_classical_capital_walls = True`, `ai_medieval_capital_walls = True`, `ai_medieval_free_upgrades = True`
     - `"deity"` (신 · **기본값 · 공식 평가 전용**): 기존과 100% 동일 (시작 개척자 3 · 전사 5 · 건설자 2, 생산/골드 `×2.0` · 과학/문화/신앙 `×1.4`, 전투력 `+4`, 도시국가 고대 성벽 시작, 3종 AI 스위치 모두 `True`)
   - **공식 평가 가드 (`S11 §6.4` · `H12` 구현)**: `eval/discovery_report.py`는 `difficulty != "deity"` 또는 `official == False`인 평가 JSON을 `[진단용·비공식]`으로 표시하고 L3 실전 브리핑 후보에서 자동 차단합니다(`--require-official` 지정 시 즉시 오류 종료).
4. **개발자 진단 모듈 경계 & 역방향 커리큘럼 스냅샷 규약 (`H13` 확정 · `S12 §7.3`, `S13`/`A13` 공통 계약)**:
   - **개발자 전용 공성 해부 (`sim/siege_anatomy.py`)**: 숨은 상태를 읽어 실패 원인(공성추 돌파 타격, 도시 포격 손실 등)을 사후 분석하는 개발자 전용 진단 도구입니다. **어떠한 경우에도 `obs`, `reward`, `legal_action_mask`, 또는 정책 입력으로 노출·참조하지 않습니다**(Zero Information Leakage 절대 준수).
   - **역방향 커리큘럼 스냅샷 풀 (`relay_mode = "siege_contact"`, `S13`/`A13` 확장)**:
     - 기존 시대 릴레이(`T31`/`T56`) 스냅샷 풀은 `relay_mode` 생략 또는 `"era"`로 간주하며 기존 동작과 100% 호환됩니다.
     - 희소 보상(`+1.0` 수도 정복) 초기 탐색 장벽을 **인간 정석 보상 주입 없이** 돌파하기 위해, 학습 시드(`1,000,000+`)에서 합법적으로 도달 가능한 **실제 전선 접촉 상태(`relay_mode = "siege_contact"`)** 스냅샷 풀을 허용합니다:
       - 조건(플레이어 공개 정보 기준): 주요 AI 문명과 전쟁 중 AND 플레이어 군사 유닛 ≥ 2기가 플레이어가 이미 알고 있는(`known_cities`) 해당 적 AI 수도의 헥스 거리 ≤ 3 이내에 위치한 첫 턴의 도달 가능 스냅샷.
       - **선택 공개 임계값 `max_known_hp: float | None = None` (`v0.3.3` · `S13 §7.1` 확정)**: `S13` 실측에서 기본 접촉(`None`)은 점령까지 중앙값 480결정 거리라 무작위 `+1.0`이 `0/300`이었으나, 플레이어가 마지막으로 관측·기억한 공개 수도 HP(`known_cities[cid]["hp"]`, 도시+성벽 합산) 상한을 걸면 **`max_known_hp=25`에서 `35.3%` (`106/300`)**, **`max_known_hp=50`에서 `19.7%` (`59/300`)**로 무작위 정책도 즉각 `+1.0` 신호를 획득합니다(숨은 실제 도시 상태 미열람 — Zero Information Leakage 100% 준수).
       - **공식 역방향 커리큘럼 단계 (`v0.3.5` · `S15 §7.1` & Gate-B 절벽 반영)**: `prince (0, 25]` (`32.0%`) → `prince (25, 50]` (`13.0%`) → `prince (50, 100]` (`4.5%`) / `[징검다리: hp75 → hp100 → hp150]` → `prince contact` → `prince (T56)` → `prince (T1)` → **`[선택: king (0, 25]]`** (`19.7%`) → `king (T1)` → `emperor (T1)` → `deity (T1, 공식)`.
       - **단일 패스 다중 임계값 헬퍼 & 비중복 HP 구간 (`S14`/`S15` 확정)**: `sim/snapshot_pool.py`의 `play_to_siege_ladder(...)`는 기존 상한(`None, 100, 50, 25`)과 비중복 구간 튜플(`(min_hp, max_hp)`, `min_known_hp < known_hp <= max_known_hp` — 배타적 하한이므로 `(0, 25]`는 기억 HP `0`을 제외, `0` 포함은 단일 상한 `25` 사용)을 모두 지원합니다(공개 기억 `known_cities[cid]["hp"]`만 참조, 숨은 상태 미열람).
       - **학습 전용 릴레이 에피소드 상한 · 접촉 검증 · 다중 풀 혼합 (`A15`/`A16` 확장)**:
         - `--relay-max-turns <K>`: 릴레이 에피소드 조기 절단(`truncated=True`, `reward=0.0`, 보상 편향 0%, `A15` 실측 완료 에피소드 `3.05×`).
         - `--eval-relay-pool <path>`: 접촉/릴레이 구간 `best_ppo.pt` 선발용 보류 접촉 풀 검증(`official=false`).
         - **다중 풀 혼합 (`A16`, `--relay-pool poolA,poolB --relay-pool-weights wA,wB`)**: 어려운 다음 구간(`75%`)과 이미 돌파한 직전 구간(`25%`)을 함께 샘플링해 `+1.0` 정복 신호 및 SIL 버퍼가 `0`으로 꺼지는 파국적 망각(catastrophic forgetting)을 방지합니다.
       - **처리량 표준 정책 (`v0.3.4` · `S14 §6.3` 확정)**: 시뮬레이터 단일 스레드 순수 Python/Cython 최적화 트랙은 공식 종료하고, `A14`에서 실증된 다중 워커 + 워커당 다중 환경 Sub-batching(`--workers 6 --envs-per-worker 2`, Windows 실측 `607~657 steps/s`)을 표준 가속 방식으로 채택합니다.
       - **중세 성벽 공개 위키 보정 (`v0.3.5` · `S16` 적용 · `🔄 의도된 변경`)**: Civilization VI Gathering Storm 공개 위키(`Ancient_Walls_(Civ6)`, `Medieval_Walls_(Civ6)`) 교차 검증 결과 `MEDIEVAL_WALLS`는 고대 성벽(`100`) 위에 **`+100` (누적 최대 `200`)**, GS 생산 비용 표준 **`220` (온라인 `110`)**입니다(`300`은 르네상스 성벽 누적치 오기). `stage="ancient"` (`40/40`) 및 `stage="classical"` (`30/30`) 지문은 100% 불변을 유지하고, `stage="medieval"` (`20/20`) 지문만 `S16`에서 공식 재기준화합니다.
       - 스냅샷 메타데이터: 기존 `seed`, `config`, `turn`, `state`를 그대로 유지하고 최상위 선택 키 `"relay_mode": "siege_contact"`만 기록합니다(`S20` 역방향 시간 계단 풀은 학습 전용 선택 키 `"turns_before_capture": int`를 추가 기록하며 `state_hash()`·관측·평가에는 사용하지 않습니다). 풀 생성 정책·`min/max_known_hp`·시드 범위는 생성 로그 및 제출 보고서에 함께 기록합니다(`S13 §7.4` · `S20 §5.2` 확정).
       - `rl/relay.py` `validate()`는 `relay_mode == "siege_contact"` 풀에 대해 고정 단일 턴(`31`/`56`) 제약을 완화하되 `seed >= 1_000_000`, `1 <= turn < max_turns`, `stage`·`difficulty` 일치 검증(`SnapshotPool.load(..., difficulty=..., relay_mode=...)` + `check_env()`)은 동일하게 강제합니다. 풀 생성 시 `max_turn = max_turns - 1`을 전달해 마지막 턴(`T80`) 폐기 낭비를 방지합니다.
       - **황제→신 승격 판정 기준 (`S13 §7.3` 확정)**: 60시드 기준 고정 정책의 수도 정복이 황제(`1/60`)와 신(`1/60`)에서 동률이므로, `emperor → deity` 단계 승격 및 비교는 수도 정복률 단독이 아니라 **평균 sparse 보상 + 생존율**(또는 60시드 이상 평가)을 함께 사용해 판정합니다.
       - **공식 평가 불변**: `siege_contact` 풀·`--relay-max-turns`·`--eval-relay-pool`·다중 풀 혼합은 오직 학습/진단 커리큘럼(`official=false`)으로만 사용하며, 공식 held-out 평가(`rl/eval_compare.py`, `eval/discovery_report.py --require-official`)는 반드시 `T1` 시작 · `difficulty="deity"` · 순수 `sparse` `+1/0/-1`을 유지합니다.


