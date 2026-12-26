# 시뮬레이터 ↔ 학습기 단일 인터페이스 계약서 (CONTRACT v0.6 — 장기 정복 · 외교 · 내정 옵트인 규격 통합)

> **문서 상태**: 확정 (`v0.6` · `H60` 갱신 · `S44~S53` / `A45~A53` / `H51~H60` 기준 · 2026-12-26)  
> **상속 기준**: [CONTRACT v0.4](CONTRACT_v0.4.md) (및 `v0.1.1` · `v0.2.1` · `v0.3.5`)의 기본 규칙·관측 번들(`nearest_14_10`, `cap_reserve_1`)·`deity 90/90` 지문을 **100% 그대로 계승**합니다.  
> **기본값 100% 하위 호환**: 모든 `v0.6` 옵션은 **기본 꺼짐(`False` / `"sparse"` / `"all"` / `16열`)** 이며, 기본 실행 시 스냅샷 `contract_version`, `state_hash()`, `Gate-F/G/H/I` 드라이런 SHA-256이 `v0.4`와 바이트 동일합니다.

---

## 1. `v0.6` 옵트인 규칙 플래그 (`sim/env.py` `V06_DEFAULTS`)

모든 `v0.6b` (`b1~b5`) 키는 **켰을 때만** `env.v06` · 스냅샷 · `state_hash()`에 기록됩니다. `ancient` 단계에서는 `v0.6` 불리언 옵션을 모두 거부(`ValueError`)합니다.

| 구분 | 키 / 기본값 | 허용 조합 · 제약 | 효과 요약 | 출처 과제 |
|---|---|---|---|---|
| `v0.6a` | `ai_noncapital_walls=False` | `classical`/`medieval` | AI 주요 문명이 비수도 도시에도 성벽 건설 | `S44` |
| `v0.6a` | `continue_after_capital=False` | `classical`/`medieval` | 첫 AI 수도 점령으로 즉시 종료하지 않음 | `S44` |
| `v0.6a` | `victory_capitals="all"` | `1..7` 또는 `"all"` (`continue_after_capital=True` 필수) | 보유해야 하는 원래 AI 수도 수($K$) | `S44` |
| `v0.6a` | `timeout_reward_mode="sparse"` | `"sparse"` / `"yield_gap"` (`stage1_neutral_end`와 공존 불가) | 시간 종료 시 누적 산출 격차 $R_T \in [-0.5, 0.5]$ (`YIELD_GAP_BETA=0.5`) | `S44` |
| `b1` | `conquest_edge_fixes=False` | `classical`/`medieval` | 도시당 점령 점수 1회, 멸망 처리 및 안개(`fog_defeat`) 비노출 | `S47` |
| `b1` | `rome_capture_effects=False` | `classical`/`medieval` | 로마가 점령한 도시에 자동 교역소·수도 도로 | `S47` |
| `b2` | `peace_treaty=False` | `classical`/`medieval` | `PH_CITY`에서 **행동 `92`** 로 강화 제안, 휴전 턴 적용 | `S48` |
| `b3` | `loyalty=False` | `classical`/`medieval` | 시민 충성도 압력, 0 도달 시 자유도시/전향 (`fog_defeat` 활성) | `S49` |
| `b4` | `amenities=False` | `classical`/`medieval` (플레이어 도시 전용 `⚠️`) | 쾌적도 잉여 $A$에 따른 산출/성장 배율 (`food=1.0`, 양수 `growth=1.2/1.1`은 L2 재확인 `⚠️`) | `S50`·`S51` |
| `b5` | `war_weariness=False` | `classical`/`medieval`, **`amenities=True` 필수** (플레이어 전용 `⚠️`) | 상대 주요 문명별 $W_i$, 감쇠, 강화 시 `-min(2000, W_i)`, **점령 도시 `4*N(pop)` 상한·우선 배분(`weary_at`)** | `S51`·`S52` |

- **명시적 `T120` 확장 (`A51`~`A53` · `S53`)**: `stage="medieval"` 기본 상한은 **`T80`** 유지. `rl.relay`·`rl.ppo`·`rl.eval_compare`·`rl.run_gate` (`--max-turns 120` 또는 `--preset gate_t120`)·`sim.l2_runner` (`--stage medieval --max-turns 120`)에 명시할 때만 `T120`으로 확장되며, T80/T120 풀 및 재개 로그 혼용은 거부됩니다. (`sim.l2_runner`는 `v0.6` 플래그 미지정 시 기존 바이트 출력 100% 유지, 활성화 시 공개 화면 지표 `v06_options`·`l2_v06`만 내보내며 비공개 `yield_gap` 수치는 미노출.)
- **결정론적 병렬 풀 생성 (`A52`)**: `rl.relay --jobs 1..64` (기본 `1`, 워커 내 `torch` 미임포트 보장, 오름차순 시드 결정론 유지) 및 `rl.run_gate --relay-jobs`.
- **`CONTRACT v0.2` 문서 정정 메모**: `CONTRACT_v0.2.md` §2.2 L39의 `MONUMENT` / `BATH` 슬롯 설명 중 `BATH`의 쾌적도 `+1` 효과는 `amenities=True` 옵션에서만 적용됩니다.

---

## 2. 행동 공간 (`Discrete(96)`) 변경 요약

기존 `0..91` 및 `93..95`는 `v0.2.1`과 동일합니다.

| 인덱스 | Phase | 옵션 꺼짐 | 옵션 켜짐 (`b2 peace_treaty=True`) |
|---:|---|---|---|
| `92` | `PH_UNIT (5)` | `UNIT_BUILD_FARM_HILLS` (동일) | `UNIT_BUILD_FARM_HILLS` (동일) |
| `92` | `PH_CITY (4)` | 항상 `False` | **`DIPLO_PROPOSE_PEACE`** (강화 제안, `peace_treaty=True`) |

- 서로 다른 Phase(`PH_UNIT` vs `PH_CITY`)에서 `92`번 인덱스를 재사용하므로 `Discrete(96)` 차원은 불변입니다.

---

## 3. 관측 텐서 20열 확장 (`obs_cities_columns`: 기본 `16`, 옵트인 `20`)

`obs_cities_columns`는 `_NOT_STATE_CONFIG` 표시 옵션으로 **스냅샷과 `state_hash()`에 기록되지 않습니다.** 기본값 `16`에서는 기존 `v0.4` `(8, 16)`과 동일합니다. `20`열 선택 시(`v3` 이상 신경망 필수, `A50`에서 `v3~v8` `16→20` 무손실 0-패딩 확장 지원) 아래 4개 열을 추가합니다.

| 열 | 자국 도시 행 (`cities[:, 1] >= 0.5`) | 기억된 외국 도시 행 (`cities[:, 1] < 0.5`) | 값 범위 · 검증 (`contract_checker.py`) |
|---:|---|---|---|
| `16` | `loyalty / 100.0` (`loyalty=False` 시 `0.0`) | **`0.0` 고정 (FoW)** | 외국 행 `0.0` 엄수 |
| `17` | `clip(loyalty_delta / 20.0, -1.5, 1.5)` (합계만 공개) | **`0.0` 고정 (FoW)** | 외국 행 `0.0` 엄수 |
| `18` | `clip(amenity_surplus / 5.0, -2.0, 2.0)` (`amenities=False` 시 `0.0`) | **`0.0` 고정 (FoW)** | 자국 `[-2.0, 2.0]`, 외국 `0.0` |
| `19` | `clip(city_weariness / 5.0, 0.0, 2.0)` (`war_weariness=False` 시 `0.0`) | 공개 외교 상태 `diplo` (`1.0` 전쟁 등) | 자국 `[0.0, 2.0]`, 외국 공개 `diplo` |

- **상대 좌표 축 정의 명시 (`S53 §3` 감사 반영)**: `obs["cities"][:, 4]`는 `(city_r - focus_r) / 16.0` (행 오프셋 `rel_dr`), `obs["cities"][:, 5]`는 `(city_q - focus_q) / 16.0` (열 오프셋 `rel_dq`)입니다(`obs["units"][:, 9:11]`도 동일한 `(dr, dq)` 순서). 기존 `bridge/classic_policy.py` `_own_capital_rel_offset`의 축 역전은 `deity 90/90` 지문·`v0.6a~b5` 해시·기존 릴레이 풀 연속성 유지를 위해 기본 정책에서는 동결(`🔄 기준선 연속성 동결`)합니다.

---

## 4. 공개 정보(FoW) · 비대칭 · L2 보정 유보 항목 (`⚠️ 확인 필요`)

1. **FoW 준수 (`✅ 통과`)**:
   - `fog_defeat` (`conquest_edge_fixes` 또는 `loyalty`): 안개 속 주요 문명 멸망을 비노출.
   - `_weariness_turn()`: `_publicly_alive(pl)`만 참조해 안개 속 멸망이 감쇠 속도로 새지 않도록 차단.
   - 외국 도시 행 `16..18`열은 항상 `0.0` 고정 (`eval/contract_checker.py` 자동 검사).
2. **비대칭·미검증 수치 (`⚠️ 확인 필요`, L2 실기 대조 대기)**:
   - `amenities`: 양수 단계 `food=1.0, growth=1.2/1.1` vs GS 위키 `All yields +20%/+10%`, 필요 쾌적도 식 `floor((pop-1)/2)` vs `ceil(pop/2)`, 플레이어 전용 비대칭(AI 중립 고정), 사치 자원 3그룹 제한.
   - `war_weariness`: `S52`에서 **점령 도시 4배 상한(`occupied_cap_mult=4`) + 우선순위 배분(타 문명 창건→인구→최근 전투 `weary_at` 거리→id)** 반영 완료(`🔄 의도된 변경`). **남은 L2 확인 항목(`S52 §6` 9건, 최우선 #1 필요 쾌적도 · #4 인구 1~2 점령 도시 상한)**: 도시 전투 2배, 다중 전쟁 최댓값, 기습 전쟁 구분, 온라인 속도 보정 배율, 충성도 전향 도시 4배 여부, 플레이어 전용 비대칭(AI 미적용).
   - `peace_treaty`: 온라인 속도 휴전 턴 스케일링.
   - `rome_capture_effects`: `K=2` 패배 증가(`43→55`) 원인 L2 확인.
3. **풀 호환성 주의**:
   - `war_weariness` 등 상태 변경 옵션이 다른 스냅샷 풀은 자동 거부됩니다.
   - `amenities=True`(`S51` 이전) 또는 `war_weariness=True`(`S52` 이전)로 생성된 기존 풀은 메타데이터로 구별되지 않으므로 새로 생성해야 합니다.
