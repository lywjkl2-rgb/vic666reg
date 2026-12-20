# 시뮬레이터 ↔ 학습기 단일 인터페이스 계약서 (CONTRACT v0.4 — 관측 번들 기본값 승격)

> **문서 상태**: 확정 (`v0.4` · `H37` 통합 감사 · `S33` PR #103 + `A32` PR #102 + `H36` PR #104 병합 `main` `3c96f76` 기준 · 2026-12-20)  
> **상속 기준**: [CONTRACT v0.3.5](CONTRACT_v0.3.md)의 모든 게임 규칙·행동 공간(`Discrete(96)`)·관측 텐서 `shape`/`dtype`·보상·난이도(`prince`/`king`/`emperor`/`deity`)·시대 릴레이·스냅샷 형식(`contract_version = "0.3.5"`)을 **100% 그대로 계승**합니다.  
> **v0.3.5 → v0.4 변경 범위**: **규칙·보상·합법 행동 마스크·스냅샷·`state_hash()` 변경 0건**. 오직 `Civ6EraEnv`의 기본 관측 행 정렬 번들(`obs_units_layout`, `obs_cities_layout`) 승격과 `env.config` 명시 보관 규칙(안 B)만 확정합니다.

---

## 1. 핵심 변경 요약 (`v0.3.5` → `v0.4`)

| 항목 | `CONTRACT v0.3.5` (이전) | **`CONTRACT v0.4` (확정 · `S33` PR #103)** | 판정 |
|---|---|---|---|
| `obs_units_layout` 기본값 | `"legacy"` | **`"nearest_14_10"`** (`DEFAULT_OBS_UNITS_LAYOUT`) | 🔄 의도된 변경 |
| `obs_cities_layout` 기본값 | `"legacy"` | **`"cap_reserve_1"`** (`DEFAULT_OBS_CITIES_LAYOUT`) | 🔄 의도된 변경 |
| `env.config` 보관 규칙 | `"legacy"`일 때 키 삭제 | **안 B: 기본값·명시 `"legacy"` 무관하게 두 키를 항상 소문자로 명시 보관** | 🔄 의도된 변경 |
| 스냅샷 / `state_hash()` | `_NOT_STATE_CONFIG` 제외 | **동일 (`_NOT_STATE_CONFIG` 제외 · 바이트 100% 불변)** | ✅ 통과 |
| 스냅샷 `contract_version` | `"0.3.5"` | **`"0.3.5"` 유지** (스냅샷 스키마·세계 상태 무변경 → 기존 풀 100% 재사용) | ✅ 통과 |
| `obs` 텐서 `shape`/`dtype` · `Discrete(96)` | 불변 | **100% 불변** (공개 정보 집합·피처식 동일, 행 선택/정렬만 변경) | ✅ 통과 |
| 규칙·보상·`action_mask` | 불변 | **락스텝 1,000+스텝 바이트 동일** (`test_s33_v04_default_bundle.py` 검증) | ✅ 통과 |

---

## 2. 관측 레이아웃 기본값 및 허용 규약

### 2.1 허용값 및 정규화
- **`obs_units_layout`**: `OBS_UNITS_LAYOUTS = ("legacy", "nearest_14_10")`, 기본값 **`"nearest_14_10"`**.
  - `"nearest_14_10"` (`S26` 안 C · `S27`): 활성 유닛(`units[0]`) + 관측 중심 거리순 아군(최대 13기 추가, 총 14행) + 관측 중심 거리순 가시 외부 유닛(최소 10행 예약; 한쪽 미사용 슬롯은 다른 쪽이 채움).
  - `"legacy"`: `CONTRACT v0.1 §C14` 순서(활성 유닛 → 아군 id순 → 가시 외부 유닛 거리순).
- **`obs_cities_layout`**: `OBS_CITIES_LAYOUTS = ("legacy", "cap_reserve_1")`, 기본값 **`"cap_reserve_1"`**.
  - `"cap_reserve_1"` (`S29` 안 B · `S30`): `world.known_cities` 기억(공개 정보) 중 주요 AI 수도(`1 <= owner < n_major` and `capital`) 1행을 `(전쟁 중 AI 우선, 거리 오름차순)`으로 예약하고 나머지 행은 `"legacy"` 순서로 채운 뒤, 선택된 행들 사이에서 `"legacy"` 상대 순서를 유지(활성 도시 항상 0행).
  - `"legacy"`: `CONTRACT v0.1 §C14` 순서(활성 도시 → 자국 도시 거리순 → 알려진 외국 도시 거리순, 8행 절단).
- 두 키 모두 **대소문자 무시** 후 소문자 정규화하며, 허용 목록 외 값은 `ValueError`를 발생시킵니다.

### 2.2 `env.config` 보관 규칙(안 B) 및 스냅샷 불변성
- `Civ6EraEnv.__init__`는 키가 생략되든 `"legacy"`가 명시되든 **`env.config["obs_units_layout"]`와 `env.config["obs_cities_layout"]`를 항상 소문자로 기록**합니다.
- 따라서 `Civ6EraEnv(env.config)`로 재구성한 환경은 항상 원본과 동일한 레이아웃을 가집니다.
- 두 키는 `_NOT_STATE_CONFIG = ("terminal_reward_fn", "obs_units_layout", "obs_cities_layout")`에 포함되어 **`export_snapshot()`과 `state_hash()`에는 절대 기록되지 않습니다**.
- 스냅샷 파일의 `contract_version`은 **`"0.3.5"`를 유지**합니다(`H37` 확정). 게임 세계 상태와 스냅샷 직렬화 형식이 변하지 않았으므로, 기존 `"legacy"` 풀(`runs/*.jsonl`)을 `v0.4` 기본 환경에(또는 반대로) 100% 무손실 왕복 로드할 수 있습니다.

---

## 3. 공식 `deity 90/90` 지문 기준표 (`S33` 고정)

| 단계 (`stage`) | 시드 수 (`random`+`classic`) | **`v0.4` 기본 번들 지문 (키 없음)** | 명시 `"legacy"` 지문 (`LEGACY_OBS_LAYOUTS`) |
|---|---:|---|---|
| `ancient` | `15 + 15` (`n=15`) | `c4f8b37074ed2bb6cd5752e8` | `522adbe5…` (불변) |
| `classical` | `15 + 15` (`n=15`) | `a504c9e069b33e570fb9f669` | `4c70e435…` (불변) |
| `medieval` | `15 + 15` (`n=15`) | `2c4bbae21c3eb18ce322b16c` | `8df6b35e…` (불변) |

- 검증 근거: `tests/sim/test_s33_v04_default_bundle.py` (19건 통과) 및 `tests/sim -k deity_fingerprints` (legacy 60건 + 기본 번들 3건 = 63건 통과).

---

## 4. 하위 호환 · `"legacy"` 고정 경로 및 학습기 메타데이터 규약

1. **시뮬레이터 내 `"legacy"` 명시 고정 경로 (`S33`)**:
   - L2 실기 대조(`vic666idle`) 및 과거 감사 연속성 보호를 위해 `sim/l2_runner.py` CLI, `sim/replay_inspector.py` CLI, `sim/benchmark.py` (`run_benchmark` 미지정 시), `sim/obs_audit.py`·`sim/siege_anatomy.py` 과거 진단 함수, `CitiesLayoutEnv`, `tests/sim` 기존 지문 헬퍼 4곳은 `LEGACY_OBS_LAYOUTS`를 명시 전달합니다.
   - `sim/l2_runner.py`·`sim/replay_inspector.py`의 옵트인 `--obs-units-layout` / `--obs-cities-layout` CLI 개방은 35단계 `S34`에서 추가합니다(기본값은 `"legacy"` 유지).
2. **학습기·평가기 메타데이터 귀속 (`A26`/`A29`/`A31`/`A32`)**:
   - `rl/obs_layout.py`의 `with_layout`/`with_layouts`는 `"legacy"`를 포함해 항상 두 키를 명시 전달합니다(`legacy_agent_pinned = True`).
   - `rl/relay.py:env_config()`는 `Civ6EraEnv` 릴레이 풀 생성 재현성을 위해 `"legacy"` 두 키를 명시 전달합니다(`A32` PR #102).
   - 체크포인트(`.pt`)·`train.jsonl`·평가 요약 JSON에 `"obs_units_layout"`·`"obs_cities_layout"`이 없을 경우 구형 `"legacy"`로 해석하고, 명시된 경우 그대로 복원합니다.

---

## 5. 공개 정보 · 인간 정석 비주입 감사 (`H37` 확정)

- **공개 정보 (Zero Information Leakage)**: `nearest_14_10`은 플레이어가 시야 내에서 이미 볼 수 있는 외부 유닛만 거리순 예약하며, `cap_reserve_1`은 `world.known_cities`(탐험·기억된 도시)와 본인의 전쟁 상태만 참조합니다. 미탐험 안개(FoW) 정보 유출 **0건** (**✅ 통과**).
- **인간 정석 비주입 (Anti-Bias)**: 합법 행동 마스크(`Discrete(96)`)와 규칙·보상 변경 **0건**. `S31` 30시드 `VIC-Classic`/`Conquest` 동등성 검증 `Fisher p = 1.000` (**✅ 통과**).
