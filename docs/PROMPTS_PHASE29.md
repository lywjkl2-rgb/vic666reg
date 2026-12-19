# 29단계 작업 프롬프트 (docs/PROMPTS_PHASE29.md)

> **실행 순서 안내 (`S28` PR #84 + `A27` PR #86 + `H30` 병합 후 RTX 3050 20차와 2-AI 모두 새 채팅창 병렬 진행)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`S28` (PR #84)**, **`A27` (PR #86)**, **`H30` (신규 PR)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[즉시 병행 · 사용자 RTX 3050 20차 greedy 승계 Gate-G 돌파]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`A27 contact_eval` → `19차 latest.pt` (`greedy 40.6%`) 승계 `--eval-policy greedy` +35회 → `rl.run_gate` 자동 완주**를 실행합니다!
> 3. **`[29단계 · 2-AI 모두 새 채팅창 병렬 전달 · AGENTS.md §4.5 적용]`**:
>    - **Claude (`S29` · 새 Claude 채팅창)**: `obs["cities"]` 주요 AI 수도 1~2행 예약 반사실 감사 (`S28 §5.3` 채택, 읽기 전용).
>    - **6.3 아스트라 (`A28` · 새 Codex 채팅창)**: 19차 `lr 1.36e-4` 스파이크 방지(`--lr-max` + `run_gate.py --lr`/`--lr-max` & `gate_g --init-weights`) + 공개 관측 기반 `rollout_frontline_unit_ratio` 로깅 (`S28 §5.1`).

---

## `[29단계 · 병렬 1]` Claude (`S29`) 프롬프트 (새 Claude 채팅 전용 · 인수인계 포함)

> 아래 블록 전체를 복사해 **새 Claude Code 채팅창**에 그대로 전달하세요. (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개 원칙 적용)

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S29]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S29`** 1건만 수행한다.
  - 기준 `main`: PR #84(`S28`), PR #86(`A27`), `H30` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `s29-cities-capital-reservation-audit` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S29.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A28` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **이 과제에서는 `sim/env.py`(기본값 `"legacy"`), `sim/world.py`, `data/`, 게임 규칙, 관측 바이트, 보상, 마스크, `deity 90/90` 지문 3종을 단 1비트도 바꾸지 말 것** (순수 읽기 전용 반사실 감사)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #82 (S27)`: `sim/env.py` 옵트인 `config["obs_units_layout"] = "legacy" | "nearest_14_10"` 구현 완료.
  - `PR #84 (S28)`: `nearest_14_10` 전선/후방 결정 밀도 감사, `v0.4` 예상 지문 3종(`ancient c4f8b37074ed2bb6cd5752e8` · `classical 34ec53fe42008e1e64ff419e` · `medieval 7bbac47b306dad7b13e4b4fb`) 산출, 그리고 후반(T50~79) `obs["cities"]`에서 더 가까운 외국 도시·도시국가에 밀려 최근접 적 AI 수도가 8행 밖으로 절단되는 비율이 `prince 10.8% / king 1.4% / emperor 9.1% / deity 9.2%` (`deity contact` 후방 27~28%, 6칸 이내 0%)임을 발견.
  - `RTX 3050 19차 (v2 nearest_14_10 70회)` vs `18차 (legacy 70회)`: `H30` CUDA 재측정 결과 70회 `latest.pt` 기준 **`nearest_14_10` `greedy = 13/32 (40.6%)` (`own>=24` `50.0%`)** vs `legacy` `9/32 (28.1%)`로 **`+12.5%p` 압승**! 현재 사용자는 `nearest_14_10` + `--eval-policy greedy`로 20차 `Gate-G` 돌파를 실행 중.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/CONTRACT_v0.3.md` (`v0.3.5` + §2.3 `obs_units_layout` 및 `obs["cities"]` 제약)
  - `docs/submissions/S26.md` (반사실 감사 패턴 참고), `docs/submissions/S28.md` (§2·§5.3), `docs/submissions/H30.md`
  - `sim/env.py` (`_obs_cities` 읽기 전용 참조), `sim/obs_audit.py`
- 완료·제출 규칙:
  - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 + `deity 90/90` 고정 지문 불변 확인
  - `docs/submissions/S29.md` 작성 후 `S29: ...` 제목으로 `main` 대상 PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — S29: `obs["cities"]` (`MAX_CITIES=8`) 주요 AI 수도 행 예약 반사실 정량 감사 (`S28 §5.3` 채택 · 읽기 전용)]

1. [P0 · `S26` 방식 반사실 비교기 확장 (`sim/obs_audit.py`)]
   - `sim/env.py`의 `_obs_cities()`와 동일한 공개 입력(아군 도시 + `known_cities`에 등록된 외국 도시, 같은 16차원 피처식, `shape=(8, 16)`) 위에서 정렬·예약만 바꾸는 반사실 비교기(`city_candidates` / `layout_cities`)를 추가하세요:
     - **안 A (현행 `legacy`)**: 활성 도시 → 자국 도시(거리순) → 외국 도시(거리순), 8행 절단.
       - 반드시 **실제 `env.get_observation()["cities"]`·`cities_mask`와 100% 바이트 일치**하는지 선행 검증하세요(`S26` 5,758스텝 검증 패턴).
     - **안 B (`cap_reserve_1`)**: 알려진 주요 AI 수도(`owner < n_major` and `capital == True`, 현재 전쟁 중 적 수도 우선 또는 최근접 주요 AI 수도) 중 최소 **1행**을 예약하고, 나머지 7행(및 미사용 예약 슬롯)은 기존 A 규칙으로 채움.
     - **안 C (`cap_reserve_2`)**: 알려진 주요 AI 수도 중 최소 **2행**을 예약하고, 나머지 슬롯은 기존 A 규칙으로 채움.
   - 주의: 숨은 미조우 AI 수도는 절대 참조하지 말고 오직 플레이어가 이미 알고 있는 `known_cities`만 사용하세요(Zero Information Leakage 100% 준수).

2. [P0 · 4개 난이도 정량 비교 및 트레이드오프 분석]
   - `S28`과 동일한 표본(4개 난이도 `prince`/`king`/`emperor`/`deity` 후반 `T50~T79` + `contact`/`assembly` 후방 결정)에서 안 A vs B vs C를 비교해 다음 3지표를 보고하세요:
     1. **최근접 적 AI 수도 포함률** (전체 후반 스텝 / 후방 결정 / `deity contact` 후방 결정 — 기존 72~73%가 몇 %로 회복되는지!)
     2. **자국 도시 포함률** (예약 때문에 아군 도시가 밀리는 빈도가 몇 %인지 — 대가 정량화!)
     3. **`CONTRACT v0.4` 번들링 권장안**: `nearest_14_10`과 함께 `obs["cities"]` 예약을 `v0.4`에 묶을 가치가 있는지(안 B vs 안 C vs 현행 유지 A) 근거 수치와 함께 권고하세요.

3. L1 검증 및 제출 (`docs/submissions/S29.md`)
   - 신규 `tests/sim/test_s29_cities_reservation_audit.py`에 ① 안 A가 실제 `env.get_observation()["cities"]`와 바이트 일치, ② 안 B/C가 `known_cities` 공개 정보만 사용하고 `shape=(8, 16)` 유지, ③ 원거리 적 수도 절단 시드에서 안 B/C가 적 수도를 보존하는 검증, ④ `sim/env.py` 기본값 `"legacy"` 및 `deity 90/90` 지문 불변 테스트를 추가하세요.
   - `ruff check` (0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 후 `docs/submissions/S29.md` 작성, `S29: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[29단계 · 병렬 2]` 6.3 아스트라 (`A28`) 프롬프트 (새 Codex 채팅 전용 · 인수인계 포함)

> 아래 블록 전체를 복사해 **새 Codex 채팅창**에 그대로 전달하세요. (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개 원칙 적용)

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A28]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A28`** 1건만 수행한다.
  - 기준 `main`: PR #84(`S28`), PR #86(`A27`), `H30` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `a28-lr-max-cap-and-frontline-log` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A28.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S29` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 — **롤아웃 로깅도 반드시 공개 `obs`에서만 계산하고 숨은 `world` 상태를 절대 참조하지 말 것**
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 기존 CLI 기본값·체크포인트·구형 로그 100% 하위 호환
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #86 (A27)`: `S27+A26` 실제 `Civ6EraEnv` E2E 검증, `rl/run_gate.py --eval-policy {stochastic,greedy}`, `rl/contact_eval.py --eval-policy both` + 짝지은 95% CI 구현 완료(`693 passed`).
  - `PR #84 (S28)`: 4턴 릴레이 `85~138결정 / PH_UNIT 92~95%`가 환경 구조임을 증명하고, 롤아웃 로그에 전선/후방 유닛 결정 비율을 남길 것을 제안(`S28 §5.1`).
  - `RTX 3050 19차 (v2 nearest_14_10 70회)` 분석(`H30`):
    - 70회 `latest.pt`가 `greedy = 13/32 (40.6%)`, `own>=24` `50.0%`로 18차 `legacy`(`28.1%`)를 `+12.5%p` 압승! (현재 사용자는 `19차 latest.pt`를 승계해 `--eval-policy greedy`로 20차 `Gate-G` 돌파를 실행 중)
    - 단, 19차 초반 워밍업(1~35회) 동안 KL이 낮게 나오자 `rl/ppo.py`의 `adaptive_lr` 상한(`3e-4` 하드코딩) 때문에 `lr`이 `1.36e-4`까지 치솟아 후반(36~70회) KL 스파이크(`approx_kl=0.0302`, `kl_batch_fraction` 평균 `0.841`, 최소 `0.06`)가 반복 발생함.
    - 또한 `rl/run_gate.py`가 `--init-weights`를 `gate_h`/`gate_i`에서만 허용하고 `gate_g`에서는 막아(`line 731`), `gate_g`에 사전 학습 가중치를 승계할 때 `rl.ppo`를 1회 따로 띄워야 했음.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/CONTRACT_v0.3.md` (`v0.3.5`)
  - `docs/submissions/A27.md`, `docs/submissions/S28.md` (§5.1), `docs/submissions/H30.md`
  - `rl/ppo.py` (`adaptive_lr`, `collect`, `train`, CLI), `rl/run_gate.py`, `rl/log_summary.py`
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인
  - `docs/submissions/A28.md` 작성 후 `A28: ...` 제목으로 `main` 대상 PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A28: `adaptive_lr` 상한 제어(`--lr-max`) · `run_gate.py` `--lr`/`--lr-max`/`gate_g --init-weights` 개방 · 공개 관측 기반 전선 유닛 결정 비율 로깅]

1. [P0 · 19차 `lr 1.36e-4` 스파이크 & `kl_batch_fraction=0.841` 근치]
   - `rl/ppo.py`:
     - `adaptive_lr(lr, approx_kl, target_kl, fraction=1.0, *, max_lr=3e-4)`로 상한 파라미터를 분리하고, CLI에 선택 옵션 **`--lr-max <float>`** (기본값 `None` → 미지정 시 기존 `3e-4`와 100% 동일!)을 추가하세요.
     - `train.jsonl`에 `"lr_max"`를 기록하고(미지정 시 기존 호환 유지), 유효성 검증(`--lr-max`는 유한 양수이며 `--lr`보다 작을 수 없음 또는 `min(lr, lr_max)` 명확 규칙)을 추가하세요.
   - `rl/run_gate.py`:
     - 선택 옵션 **`--lr <float>`** 및 **`--lr-max <float>`** (기본값 `None` → 미지정 시 기존 프리셋 명령·드라이런 100% 불변!)을 PPO 단계에만 전달하도록 추가하세요.
     - **`--preset gate_g`에서도 `--init-weights <path>`를 허용**하세요(`gate_g()`가 `countdown_gate(..., init_weights)`로 전달하도록 연결하고 `gate_f`만 기존처럼 제외하거나 검증). 기존 `gate_g` 미지정 드라이런은 100% 불변이어야 합니다.

2. [P1 · `S28 §5.1` 채택 — 공개 관측 기반 `rollout_frontline_unit_ratio` 로깅]
   - 롤아웃 `collect()`에서 숨은 `world` 상태를 전혀 읽지 않고 **오직 공개 `obs` 텐서(`obs["units"]`, `obs["units_mask"]`, `obs["cities"]`, `obs["cities_mask"]`)만 사용**해, 유닛 결정(`PH_UNIT`: `units_mask[0]` 및 `units[0, 0] > 0.5`) 중 **전선 결정 비율(`rollout_frontline_unit_ratio`)**을 계산·로깅하세요:
     - 정의(공개 관측 기준, `S28`과 정합): 활성 유닛 위치 `(0, 0)` 기준으로 `obs["cities"]` 내 알려진 적 주요 AI 수도(`cities_mask` 참, 비자국·비도시국가·`capital > 0.5`)와의 헥스 거리 ≤ 3 **또는** `obs["units"]` 내 가시 적 유닛(`units_mask` 참, `units[:, 1] < 0`)과의 헥스 거리 ≤ 2인 유닛 결정 비율(좌표는 `obs`에 `/ 16.0` 정규화된 상대 오프셋 `(dr, dc)`로 들어 있으므로 `round(dr*16), round(dc*16)`으로 헥스 거리 즉시 복원 가능!).
   - `rl/log_summary.py`에도 `rollout_frontline_unit_ratio`가 로그에 있을 때 최종/누적 평균을 출력하도록 연결하되, 구형 `train.jsonl`(키 없음)과 100% 하위 호환을 유지하세요.

3. L1 검증 및 제출 (`docs/submissions/A28.md`)
   - 신규 `tests/rl/test_a28_lr_cap_and_frontline.py`에 ① `adaptive_lr(..., max_lr=...)` 상한 고정 검증 및 기본 `3e-4` 불변, ② `run_gate.py --preset gate_g --init-weights ... --lr 5e-5 --lr-max 7.5e-5 --dry-run` 및 기본 드라이런 불변 검증, ③ 공개 `obs` 기반 `rollout_frontline_unit_ratio` 정확성·구형 `log_summary` 하위 호환·`worker_torch=[False]` 검증을 추가하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인 후, `--lr 5e-5 --lr-max 7.5e-5 --eval-policy greedy` 적용 1줄 Windows CMD 예시(드라이런 검증 완료)와 함께 `docs/submissions/A28.md` 작성, `A28: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
