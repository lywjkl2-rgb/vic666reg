# 74단계 업무 지시 프롬프트 (`docs/PROMPTS_PHASE74.md`) — `S72` (Claude) ∥ `A72` (6.3 아스트라)

> **작성 기준**: `H80` 완료 (`S71` #226 · `A71` #227 · `H80` 자동 병합 후 최신 `main`, `CONTRACT v0.7 §10` 승인, `S71` 3.6배 거짓 셰이핑 잡음 규명, Kaggle `B-24` ∥ `B-24b` `shaping_coef 0.05 vs 0.0` 커밋 SHA 고정 가동 중)  
> **실행 순서 (`multi-order-sequencing`)**:
> 1. **`[1단계 · 지금 전달 · 병렬 가능]`**: **`S72` (Claude, `sim/`)** 와 **`A72` (6.3 아스트라, `rl/`)** 는 수정 디렉터리가 100% 분리되어 있고, `CONTRACT v0.7 §10.2`에서 `info["known_foreign_capital_missing_hp"]` 인터페이스를 확정했으므로 (`A72`는 모의 `info`로 독립 단위 시험 가능) **새 Claude 채팅창과 새 Codex 채팅창에서 동시에 시작**합니다.
> 2. **`[2단계 · 1단계 + Kaggle B-24/B-24b 완료 후 · 순차]`**: **Gemini (`H81`)** 가 `S72`·`A72` PR 감사·병합 + `B-24`/`B-24b`(`shaping 0.05 vs 0.0`) 결과를 종합해 `B-25` (`shaping=0.0` vs `S72+A72` 무잡음 `public_damage` 셰이핑 최종 대조)를 투입합니다.

---

## `[1단계 · 지금 전달 · 병렬 1]` Claude (`S72`) — 새 Claude 채팅창 (1회 복붙)

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude (`S72`)** 담당이다. 브랜치 `s72-public-capital-missing-hp-and-support-melee`, 최신 `origin/main` (`H80` 병합 직후: `git checkout main && git pull origin main`) 기준. 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, `docs/submissions/S72.md`만 수정(`rl/`, `eval/`, `docs/CONTRACT_*.md`, `AGENTS.md` 수정 금지).
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수(`fog_city_memory` 활성 시 숨겨진 `w.cities` 절대 참조 금지, 오직 `w.known_cities`만 사용), 인간 정석 비주입, `sim/` 내 `torch`/`rl` 미임포트, RTX 3050 예산, **기본값 100% 하위 호환**(`support_melee_class_only=False` 기본 시 `obs`·마스크·스냅샷·`state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시·`t1_anatomy` 바이트 100% 불변!).
3. 직전 맥락 요약: `S71`(#226)에서 `rl/rewards.py`의 3.6배 거짓 셰이핑 잡음(`2.956` vs `0.820`)과 망치의 기병·정찰병 적용 불일치를 규명해 주셨습니다. `H80`에서 이를 **`CONTRACT v0.7 §10`**(`§10.1 support_melee_class_only` 옵트인 + `§10.2 info["known_foreign_capital_missing_hp"]` 공개 셰이핑 키)으로 승인했고, 현재 Kaggle `B-24`/`B-24b`는 현행 `shaping 0.05 vs 0.0`을 검증 중입니다. 이번 `S72`에서 `§10.1`과 `§10.2`의 시뮬레이터 측을 구현·검증합니다.
4. 필독 최소 파일 목록: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§9~§10), `sim/env.py`, `sim/world.py`, `sim/t1_anatomy.py`, `docs/submissions/S71.md`, `docs/submissions/H80.md`. (저장소 전체 탐색 금지)
5. 완료·제출 규칙: L1 검증(`ruff check sim tests/sim`, 수정/신규 파일 `ruff format --check`, `pytest -m "not slow" -n 4 tests/sim` [노트북 `-n 2`], 관련 slow 시험) 통과 → `docs/submissions/S72.md` 작성 → `S72: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

[본 지시 — S72 CONTRACT v0.7 §10.1·§10.2 구현 및 검증 요구사항]
- P5 예상 소요·권장 `--jobs`: 구현 + 집중 시험 ~10분, 거짓 셰이핑 `2.956→0.000` 실측 & 64판 민감도(`--jobs 4`) ~8분, `tests/sim` L1 시험 ~5~7분, 총 ~25분.
1. [P0 · `CONTRACT v0.7 §10.2`: `sim/env.py` `_info()`에 무잡음 공개 셰이핑 키 `known_foreign_capital_missing_hp` 추가]
   - `sim/env.py` `_info()`(및 `reset()` 반환 `info` 포함 — 첫 스텝부터 이전 상태 `current`가 누락되지 않도록!)에 읽기 전용 스칼라 `info["known_foreign_capital_missing_hp"]` (`float >= 0.0`)를 추가하세요.
   - 계산 규칙(**FoW 절대 엄수!**):
     - `w.known_cities`만 순회해 기억된 외국 주요 문명 수도(`owner < w.n_major`, `owner != PLAYER`, `capital == True`; `fog_city_memory`가 꺼진 레거시 모드에서만 기존 `_obs_cities`와 동일하게 `live` 검사)에 대해 **`max(0.0, remembered_max_hp - remembered_hp)`의 합**을 반환하세요.
     - **성벽 완성/신규 발견 무잡음 보장**: `remembered_max_hp`는 `w.known_cities`의 공개 성벽 상태(예: `kc`에 공개 `max_hp`를 기억하거나 `200 + walls_hp`의 공개 상한 — 단 `w.known_cities` 스냅샷 하위 호환을 깨지 않도록 기존 스냅샷 로드 시 `max_hp` 누락에 안전 폴백!)를 사용해, ① 새 풀HP 수도를 처음 발견할 때 `missing_hp = 0.0`, ② 적이 성벽을 완성해 `hp`와 `max_hp`가 함께 오를 때도 `missing_hp` 변화 `0.0`, ③ 활성 유닛이 바뀌어 `obs["cities"]` 8행이 교체돼도 `missing_hp` 변화 `0.0`이 되도록 설계하세요!
     - **검증 실측 (`S71 §5.2 #3` 직접 대조)**: `b16b_conq` (`ckpt-b16`, `prince+성벽`, `210000..210063`, 64판)에서 `known_foreign_capital_missing_hp / 200` 잠재 함수로 계산한 비공격 행동 `|셰이핑|` 합이 기존 **`2.956` → `0.000`** 으로 떨어지고(단, 실제 적 수도가 턴 종료 시 자연 회복하거나 포격·점령돼 공개 기억이 갱신되는 턴 경계 분리는 명확히 구분 보고!), `king` 풀 다중 수도 타격 누락(`17~21%`)이 **`0%`** 로 해소됨을 실측 표로 보고하세요!
   - **하위 호환·FoW 확인**: `obs`, `legal_action_mask`, `state_hash()`, `deity 90/90` 지문, 기존 `t1_anatomy` JSON 바이트가 1바이트도 변하지 않고 `check_public()` 금지 키 0건임을 확인하세요.
2. [P0 · `CONTRACT v0.7 §10.1`: 옵트인 `support_melee_class_only` 구현 (`V06_DEFAULTS["support_melee_class_only"] = False`)]
   - `sim/env.py` `V06_DEFAULTS["support_melee_class_only"] = False` 추가(`ancient` 거부, `sim/t1_anatomy.py --rules-on support_melee_class_only` 연결).
   - `sim/world.py` `siege_breach()`에서 `support_melee_class_only=True`일 때 근접·대기병 공격자만 인접 망치/공성탑 성벽 돌파 보너스를 받도록 하고, 기병·정찰병은 기본 성벽 배율(`×0.15`)을 적용하세요(`False` 기본 시 100% 무흔적!).
   - **64판 민감도 실측 (`210000..210063`, `--jobs 4`)**: `prince+성벽`과 `king overflow_cap=ON`에서 `support_melee_class_only` OFF vs ON으로 교사·`b16b_conq` (`ckpt-b16`)의 승패·성벽 피해 차이를 보고하세요.
3. [P1 · 단위·회귀 시험(`tests/sim/test_s72_public_shaping_and_support_melee.py`) & `docs/submissions/S72.md`]
   - ① 활성 유닛 전환·8도시 초과 슬롯 교체·신규 풀HP 수도 발견·성벽 완성·안개 너머 미탐험 수도 피해(FoW 불변!)에서 `known_foreign_capital_missing_hp` 정확성 검증, ② `support_melee_class_only` OFF vs ON(전사/창병/군단병 vs 기병/정찰병) + 기본값 `state_hash()`/`deity 90/90` 불변 검증.
   - `docs/submissions/S72.md`에 5종 판정 용어(`✅/❌/⚠️/⬜/🔄`) 표로 구현·거짓 셰이핑 해소 실측·민감도·L1 결과를 간결히 보고하세요.
```

---

## `[1단계 · 지금 전달 · 병렬 2]` 6.3 아스트라 (`A72`) — 새 Codex 채팅창 (1회 복붙)

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라 (`A72`)** 담당이다. 브랜치 `a72-public-damage-shaping-mode`, 최신 `origin/main` (`H80` 병합 직후: `git checkout main && git pull origin main`) 기준. 전담 디렉터리 `rl/`, `tests/rl/`, `docs/submissions/A72.md`만 수정(`sim/`, `data/`, `tests/sim/`, `eval/`, `docs/CONTRACT_*.md`, `AGENTS.md` 수정 금지).
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수, 인간 정석 비주입(행동 미저장·하드코딩 보상 금지 — 오직 공개 수도 피해량 잠재 함수만 사용), `worker_torch=[False]` 엄수, RTX 3050 예산(VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB), **기본값 100% 하위 호환**(`--shaping-mode legacy` 기본 시 기존 13종 드라이런 SHA-256 + PPO/릴레이 바이트 100% 불변!).
3. 직전 맥락 요약: `A71`(#227)이 `main`에 병합돼 방금 Kaggle `B-24`/`B-24b`에 `--jobs 4` 고속 자체 릴레이와 `--shaping-coef 0.05 vs 0.0` 교차 실험이 투입됐습니다. `S71`(#226)이 기존 `rl/rewards.py` `known_capital_hp(obs)`의 3.6배 거짓 셰이핑 잡음(`2.956` vs `0.820`)을 규명했고, `H80`이 **`CONTRACT v0.7 §10.2`**(`info["known_foreign_capital_missing_hp"]` + `--shaping-mode {legacy,public_damage}`)를 승인했습니다. `S72`가 `sim/env.py`에 `info` 키를 넣는 동안, `A72`는 `rl/` 측 `--shaping-mode`를 병렬 구현합니다.
4. 필독 최소 파일 목록: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§9~§10), `rl/rewards.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/watch.py`, `docs/submissions/S71.md`, `docs/submissions/H80.md`. (저장소 전체 탐색 금지)
5. 완료·제출 규칙: L1 검증(`ruff check rl tests/rl`, `ruff format --check rl tests/rl`, `python -m pytest -q -m "not slow" tests/rl` 직렬 1회, 13종 드라이런 SHA-256 무변경 확인) 통과 → `docs/submissions/A72.md` 작성 → `A72: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

[본 지시 — A72 무잡음 공개 셰이핑 모드(`CONTRACT v0.7 §10.2`) 구현 요구사항]
- P5 예상 소요·권장 `--jobs`: 구현 + 집중 시험 ~8분, `tests/rl` 직렬 전체 1회 ~12~15분, 총 ~25분.
1. [P0 · `rl/rewards.py`: `--shaping-mode {legacy,public_damage}` 순수 잠재 기반 셰이핑 구현 (`CONTRACT v0.7 §10.2`)]
   - `SHAPING_MODES = ("legacy", "public_damage")` 상수를 정의하고 `shaping_rewards(..., shaping_mode="legacy", prev_infos=None)` (또는 등가의 깔끔한 시그니처, 기존 위치/키워드 호출 100% 하위 호환!)를 확장하세요.
   - **`legacy` (기본값)**: 기존 `known_capital_hp(obs)` 동작 100% 바이트 불변!
   - **`public_damage`**:
     - 각 환경의 이전 스텝 `info`와 현재 스텝 `info`에서 `known_foreign_capital_missing_hp` (`float >= 0.0`, 없으면 `0.0` 안전 폴백)를 읽어 잠재 함수 $\Phi(s) = \text{missing\_hp}(s) / 200.0$ 을 계산합니다.
     - 에피소드 종료(`done[i]`): 진정한 종료(`terminated[i]`, 또는 레거시 호출 시 `not bootstrap[i]`)면 $\Phi_{\text{next}} = 0.0$ (Ng et al. 1999 흡수 상태 0 잠재), 절단(`truncated`)이면 `info.get("known_foreign_capital_missing_hp", 0.0) / 200.0`을 사용합니다!
     - 스텝 셰이핑 보상: `result[i] = coef * (discount * phi_next - phi_curr)` (참고: `missing_hp`가 증가 = 적 수도가 피해를 입음 → `phi_next > phi_curr` → **양수 셰이핑 보상!** 비공격 스텝에서 `missing_hp`가 동일하고 `discount == 1.0`(동일 턴 내 스텝!)이면 `result[i] == 0.0`!).
     - **중요 — 에피소드 리셋 시 `prev_infos` 정합**: `rl/ppo.py`의 `VectorizedEnv` / 롤아웃 루프에서 `reset()` 직후의 `info`와 매 스텝의 `next_info`를 각 워커/환경 슬롯별로 정확히 추적해, 에피소드가 끝나고 자동 리셋된 다음 스텝에서 이전 에피소드의 `missing_hp`가 새 에피소드로 새어 나가지 않도록 처리하세요! (단, `VecEnv` 자동 리셋 시 `info`에 리셋 직후 `reset_info` 또는 `prev_missing_hp = 0.0` 초기화가 깔끔히 보장되어야 합니다 — 단위 시험으로 에피소드 경계 누수 `0.0`을 반드시 검증!)
2. [P0 · `rl/ppo.py` · `rl/run_gate.py` · `rl/watch.py` CLI 연결 및 재개 정합성]
   - `rl/ppo.py`에 `--shaping-mode {legacy,public_damage}` (기본 `"legacy"`)를 추가하고:
     - `train.jsonl` / 체크포인트 메타데이터에 `shaping_mode`를 기록(단, 기본 `"legacy"`일 때 기존 드라이런·초기 가중치·재개 로그 하위 호환 100% 유지 — 기존 로그에 키가 없으면 `"legacy"`로 간주!).
     - `--resume` 시 `shaping_mode` 불일치를 `ValueError`로 거부하세요.
     - `rl/ppo.py`의 롤아웃 통계(예: `train.jsonl`에 가볍게 추가할 수 있는 진단 스칼라)로 `shaping_abs_mean` 등을 기록할 때 기존 키를 깨지 않도록 주의하세요.
   - `rl/run_gate.py`에 선택적 `--shaping-mode`를 전달하되, 기본 `"legacy"` 시 기존 13종 드라이런 SHA-256이 1바이트도 변하지 않아야 합니다.
3. [P1 · 단위·통합 시험(`tests/rl/test_a72_public_damage_shaping.py`) & `docs/submissions/A72.md`]
   - ① `public_damage` 모의 `info` 시험: 활성 유닛 전환(`obs["cities"]` 교체) 시 `missing_hp` 불변 → `shaping == 0.0`, 다중 수도 중 2번째 수도 피해 시 정확한 양수 셰이핑, 진정 종료 vs 절단(`terminated` vs `truncated`), 에피소드 자동 리셋 경계 누수 `0.0`, `MockEnv` 키 부재 시 안전 `0.0` 폴백!
   - ② `rl/ppo.py` `public_damage` 1회 학습 + 정상 재개 + `legacy`↔`public_damage` 불일치 재개 거부 + `worker_torch=[False]` + 기존 13종 드라이런 SHA-256 100% 불변!
   - ③ `docs/submissions/A72.md`에 5종 판정 용어(`✅/❌/⚠️/⬜/🔄`) 표로 구현·경계 검증·메모리·L1 결과를 간결히 보고하세요.
```
