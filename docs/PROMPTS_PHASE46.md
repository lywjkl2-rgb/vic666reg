# 46단계 작업 프롬프트 (docs/PROMPTS_PHASE46.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[46단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`A44` · 새 Codex 채팅창 · 최우선 `P0`)**: 옵트인 **`--logit-l2-coef`** (`MOVE` 공통 로짓 드리프트 원천 억제) + **`--eval-at-start`** (`u0` 기준선 평가) + 로짓 진단 필드 로깅.
>    - **섹션 2 (`S44` · 새 Claude Code 채팅창 · 병렬 2)**: `S43` 설계 메모 기반 옵트인 **`v0.6a`** (`ai_noncapital_walls`, `continue_after_capital`, `victory_capitals`, `timeout_reward_mode`) + §2.2 버그 5건 수정 + `env.py:796` FoW 기억 점검 (**기본 꺼짐 시 지문 90/90 불변**).
> 2. **`[수동 Merge · 사용자 검토 후]`**: `H49` PR, `A44` PR, `S44` PR을 `main`에 병합합니다. (`CONTRACT v0.4` 기본값 동결 유지)
> 3. **`[35차 GPU-33 · A44 병합 직후]`**: [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`GPU-33`** 실행 + `tr/va` 통합 128~256시드 재검증([KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) 활용 가능).

---

## 0. Phase 42+ 공통 L1 실행 규칙 (`P1~P5`)

| # | 규칙 | 적용 대상 | 내용 |
|---|---|---|---|
| **P1** | `pytest-xdist` 병렬 기본값 | `tests/sim` / `tests/rl` | **`tests/sim tests/eval`**: 클라우드 `-n 4`, 노트북 로컬 `-n 2` *(미설치 시 1코어 폴백)*. **`tests/rl`**: **1코어(직렬) 기본**. |
| **P2** | `--pool-cache` / `--render-from` | `S*` (`sim/`) | `--pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 `--render-from <json>`. |
| **P3** | 2단계 L1 (`@pytest.mark.slow`) | `S*` · `A*` 공통 | 작업 중 `-m "not slow"` + 관련 파일만, **제출 직전에만 전체 1회**. |
| **P4** | `deity 90/90` 공용 `session` fixture | `S*` (`tests/sim`) | `tests/sim/deity_fp.py` `deity_fp` 사용. |
| **P5** | 예상 시간·권장 `--jobs` 명시 | `PROMPTS` 공통 | 모든 본 지시에 1줄 명시. |

---

## `[46단계 · 병렬 1 · 최우선 P0]` 6.3 아스트라 (`A44`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A44]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A44`** 1건만 수행한다.
  - 기준 `main`: `H49` PR 병합 후 최신 `main` (직전 `A43` PR #138 `52844bf` 기병합)
  - 작업 브랜치: `a44-logit-l2-and-eval-at-start` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A44.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 준수 · 인간 정석 비주입(특정 행동 강제/마스킹/보상 페널티 절대 금지 — 합법 행동 전체에 대칭인 수학적 정규화만 허용)
  - `worker_torch=[False]`, RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB; 목표 `VRAM ≤ 75 MiB`, `RAM ≤ 2.6 GiB`)
  - 모든 신규 옵션 기본값 비활성(`--logit-l2-coef 0.0`, `--eval-at-start` off), `v1~v7` 및 **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`Gate-I`: `414458fb...`)
- 직전 맥락 요약:
  - `A43`(#138) `--arch v7`로 원거리 대칭성이 성공적으로 복원됨(`r34_k4`의 `va_cd_k8` 제로샷 평가 **`43.8% (14/32)`**, `원거리 ATK 90.0%`, `pingpong 35.6%`, `H49`).
  - 그러나 `GPU-32` `k8` 본 학습(`u1..70`, `kl_stops=0/45`, `lr=1.5e-4` 고정)에서 **`self.move` 가중치 노름이 `+25.8%`(`6.08→7.65`) 팽창**하며 원본 평균 로짓이 `M -0.390 → +5.169` (`+5.56`)로 단독 폭주해 `R`(`+0.519→+1.918`)과 `F`(`-0.875→-5.215`)를 매몰시킴(`maxR-maxM: +0.602 → -4.656`, `RNG_atk: 90.2% → 5.6%`, `k8 0.3125→0.0625`).
  - 또한 `k8`이 `u0`(`r34_k4` `0.4375`)를 평가하지 않고 `u5`(`0.3125`)부터 `best_ppo.pt`를 기록해 최고점을 놓침.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/H49.md`
  - `rl/ppo.py` (`PPO.update`, `train`, CLI argparse, `train.jsonl` 로깅), `rl/run_gate.py` (CLI passthrough)
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 단독 스모크 1~2분.

[구현 요구사항]
1. [P0 · 옵트인 `--logit-l2-coef` (`rl/ppo.py`, `rl/run_gate.py`, 기본 `0.0`)]
   - `PPO.update()`에서 `logit_l2_coef > 0`일 때 **합법 행동(`action_mask == True`) 로짓만** 추출(`legal = logits.masked_fill(~mask, 0.0)`, `-1e9` 제외)해 `logit_l2 = (legal.square().sum(-1) / mask.sum(-1).clamp_min(1)).mean()`을 액터 손실에 `+ logit_l2_coef * logit_l2`로 더하세요.
   - `rl/models.py` 구조·파라미터 변경 0건(`v1~v7` 체크포인트 100% 호환). `train.jsonl`에 `logit_l2_coef`, `logit_l2_loss` 기록(기본 `0.0` 시에도 안전한 수치).
   - `rl/ppo.py`와 `rl/run_gate.py` CLI에 `--logit-l2-coef` (float, 기본 `0.0`)를 추가하세요. 기본값(`0.0`)일 때 `run_gate` 명령줄/SHA-256에 어떠한 영향도 없어야 합니다.
2. [P0 · 옵트인 `--eval-at-start` (`rl/ppo.py`, `rl/run_gate.py`, 기본 `False`)]
   - 켜지면 `iteration=1` 학습 전에 현재(`init_weights`) 정책을 동일한 평가 경로(`eval_seeds`, `eval_policy`, `eval_relay_pool`)로 평가해 `best_ppo.pt`·`best_ppo_fitness`·`best_iteration=0` 기준선에 포함하세요(단 `min_stage_updates`·`stop_best_fitness` 조기 종료 조건은 기존대로 `u >= min_stage_updates`에서만 작동).
   - 기본값(`False`)일 때 기존 학습 루프와 완전히 동일해야 합니다.
3. [P1 · 읽기 전용 `train.jsonl` 로짓 진단 필드 (`rl/ppo.py`)]
   - 롤아웃 `PH_UNIT` 결정(추가 forward 0회, 롤아웃 중 수집된 기존 로짓·마스크 사용)에서 `rollout_logit_mean_p`, `rollout_logit_mean_f`, `rollout_logit_mean_m`, `rollout_logit_mean_r`, `rollout_logit_maxr_minus_maxm` (해당 행동 합법 샘플 평균, 없으면 `None`)을 기록하세요. 학습 신호·RNG·체크포인트 불변.
4. [P1 · 단위 테스트 및 35차 `GPU-33` `--dry-run`]
   - 신규 `tests/rl/test_a44_logit_l2_and_eval_at_start.py` 작성:
     ① `logit_l2_coef=0.0`일 때 직전 `PPO.update` 결과·그래디언트 완전 동일, `> 0`일 때 공통 오프셋(`+5.0`)이 있는 합법 로짓에 유한 패널티·수축 그래디언트 생성 및 `masked(-1e9)` 미포함·크리틱 그래디언트 격리 검증.
     ② `--eval-at-start` 활성 시 `init_weights`가 `u0` 평가로 `best_ppo.pt`에 기록됨(이후 학습 성능이 낮아도 유지) & 조기 종료는 `min_stage_updates` 이전 미발동 검증.
     ③ 읽기 전용 `rollout_logit_*` 필드의 정확성 및 `rng`·`worker_torch=[False]*6` 불변 검증.
     ④ `Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변(`I: 414458fb...`).
     ⑤ `logit_l2_coef=0.001` 대 `0.0`의 짧은 스모크(`v7`, `k8` 유사)에서 `M-R`/`M-F` 드리프트 억제 수치 보고(적정 계수 `0.001` vs `0.0005` 권장안 1줄 포함).
   - 35차 `GPU-33` **`--dry-run`** 결과를 `docs/submissions/A44.md`에 수록하세요:
     .venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --arch v7 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 --run-tag a44_r35_v7_l2 --handover-weights best --min-stage-updates 10 --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 --logit-l2-coef 0.001 --eval-at-start --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 --lr 5e-5 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass --dry-run
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a44_logit_l2_and_eval_at_start.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)
  - `docs/submissions/A44.md` 작성 후 `A44: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[46단계 · 병렬 2 · v0.6a 옵트인 기반]` Claude (`S44`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S44]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S44`** 1건만 수행한다.
  - 기준 `main`: `H49` PR 병합 후 최신 `main` (직전 `S43` PR #137 `229de87` 기병합)
  - 작업 브랜치: `s44-v06a-optin-continue-and-walls` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S44.md`
  - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입(점령 횟수/건물/빌드 순서 보너스 절대 금지) · Windows CRLF 호환(`\r\n → \n`)
  - **모든 신규 규칙은 옵트인(기본값 꺼짐)** — 기본 상태(`ai_noncapital_walls=False`, `continue_after_capital=False`, `victory_capitals="all"`, `timeout_reward_mode="sparse"`)에서는 **`Gate-G/H/I` 및 `deity 90/90` 지문이 바이트 단위로 100% 불변**이어야 함!
- 직전 맥락 요약 (`S43` 설계 메모 + `H49` §3 확정 결정 5건):
  - `S43`(#137)에서 `v0.6a`(계속 진행 + AI 비수도 성벽 + §2.2 버그 5건) / `v0.6b`(충성도·쾌적도·전쟁피로도 + `cities` 20열) 분리가 확정됨.
  - `H49` 확정 결정: ① 시간 종료 보상 `0` 기본 + 산출 격차(`β=0.5`, 종료 1회·`obs`/크리틱 비노출) 옵트인 A/B, ② `victory_capitals=K` 커리큘럼 허용, ③ 강화(평화조약) 규칙은 `v0.6b` 전 별도 결정(이번 범위 밖), ④ `cities` 20열은 `v0.6b` 전용(`v0.6a`는 `(8, 16)` 유지), ⑤ 트라야누스 점령 도시 효과는 원문 대조 전까지 미변경(`⚠️ 확인 필요`).
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/submissions/S43.md`, `docs/submissions/H49.md`
  - `sim/world.py` (`_capture_city`, `found_city`, `_ai_turn` 성벽 건설·생산 overflow, `cap_pos`, `alive`), `sim/env.py` (`_check_defeat`, `_reward`, `_export_state`, `_restore`, `_obs_cities` L796)
  - `tests/sim/deity_fp.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 2~5분.

[구현 요구사항]
1. [P0 · 옵트인 `v0.6a` 규칙 스위치 (`sim/env.py`, `sim/world.py`)]
   - 기본값 모두 비활성으로 아래 4개 config 키를 지원하세요(옵션이 켜진 경우에만 `state`/`config`에 신규 키 및 `contract_version="0.6"` 반영, 꺼지면 기존 지문·버전 100% 불변):
     - `ai_noncapital_walls: bool = False` (S43 §1.3: 비수도 고대 성벽 KING T50 / EMPEROR T45 / DEITY T40, 비수도 중세 성벽 DEITY T70, 문명당 동시 건설 1곳, 수도 우선→id 오름차순, 성벽 착수 시 overflow는 1턴 생산량 상한 적용)
     - `continue_after_capital: bool = False` (첫 원수도 점령으로 즉시 종료하지 않음)
     - `victory_capitals: str | int = "all"` (`continue_after_capital=True`일 때 자기 원수도를 유지하며 보유한 타 주요 문명 원수도 수 >= K 또는 전체면 승리; 야만인 파괴 원수도는 제외)
     - `timeout_reward_mode: str = "sparse"` (`"sparse"` = `0.0`, `"yield_gap"` = `0.5 * (E_P - mean(E_AI)) / (E_P + mean(E_AI))`, `turn > max_turns` 종료 1회에만 계산, `obs`/중간 `info` 비노출)
2. [P0 · `S43 §2.2` 버그 5건 수정 (`continue_after_capital=True` 시 적용)]
   - ① `_capture_city`에서 `overflow = 0` 초기화
   - ② 원수도 점령 판정을 누적 카운트가 아닌 **현재 보유 중인 타 주요 문명 원수도 집합**으로 계산
   - ③ `found_city`에서 수도 상실 문명의 재건 도시에 `orig_capital=True`를 부여하지 않음(첫 도시만 원수도)
   - ④ 수도를 잃은 AI는 인구가 가장 많은 도시로 궁전(`capital=True`, `cap_pos`) 이전
   - ⑤ `alive=False`(멸망) 문명의 잔여 유닛 제거
   - *(주의: 기본 꺼짐 상태에서 기존 `Gate-G/H/I` 및 `deity 90/90` 지문이 달라지지 않도록 `continue_after_capital=True` 가드 뒤에 두세요. `overflow=0`만 별도 동작 영향 여부 수치 보고.)*
3. [P1 · `sim/env.py:796` FoW 미세 누출 점검]
   - 안개 속에서 파괴된 도시가 `_obs_cities`에서 즉시 삭제되는지 재현 테스트로 확인하고, 옵트인(`continue_after_capital=True` 또는 별도 최소 수정)으로 `known_cities` 마지막 기억을 유지하는 방안을 구현하거나 영향이 없으면 근거를 보고하세요.
4. [P1 · L1 검증 및 처리량 A/B]
   - 신규 `tests/sim/test_s44_v06a_optin.py`로 아래 검증:
     ① 기본 꺼짐 상태 `deity_fp` 90/90 지문 100% 불변.
     ② `ai_noncapital_walls=True`: 난이도별 해금 턴(PRINCE 없음, KING T50, EMPEROR T45, DEITY T40/T70), 문명당 동시 1곳, overflow 상한 1턴 생산량, 결정론 검증.
     ③ `continue_after_capital=True`: §2.2 버그 5건 각각 단위 재현·해소 검증, `victory_capitals=2`·`"all"`, `timeout_reward_mode="yield_gap"` 범위 `[-0.5, 0.5]` 및 `obs`/`info` 미노출 검증.
     ④ `state_hash()` 결정론·스냅샷 저장/복원(`T80` 풀과 `T120`·옵션 불일치 풀 거부) 검증.
   - 같은 기계에서 옵션 끔 vs 켬 짧은 처리량 A/B(목표: 끔 ±1% 이내, 켬 -20% 이내) 수치를 `docs/submissions/S44.md`에 보고하세요.
- 완료·제출 규칙:
  - `ruff check sim tests/sim` (0건), `ruff format --check sim tests/sim`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s44_v06a_optin.py`
  - 제출 직전(1회): `python -m pytest -q -n 2 tests/sim` (클라우드 `-n 4`, 0 failed)
  - `docs/submissions/S44.md` 작성 후 `S44: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[35차 GPU-33 · A44 병합 직후]` 실행 명령

```bat
rem [35차 GPU-33] A44 병합 후 v7 + 합법 로짓 L2(--logit-l2-coef 0.001) + u0 평가(--eval-at-start) + lr 보수화(5e-5/1e-4)
.venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 ^
  --arch v7 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 ^
  --run-tag a44_r35_v7_l2 --handover-weights best --min-stage-updates 10 ^
  --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 ^
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 ^
  --logit-l2-coef 0.001 --eval-at-start ^
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools ^
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 ^
  --lr 5e-5 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass
```
