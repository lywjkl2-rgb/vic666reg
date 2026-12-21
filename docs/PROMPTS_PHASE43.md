# 43단계 작업 프롬프트 (docs/PROMPTS_PHASE43.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **PR #130 (`S41` · ✅ 통과)** 와 **`H46` PR (Gemini · ✅ 통과)** 을 `main`에 병합합니다. (`A40` PR #129 기병합, `CONTRACT v0.4` 동결 유지)
> 2. **`[43단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**: 병합 직후 아래 **섹션 1 (`A41` · 새 Codex 채팅창 · 최우선 `P0`)** 과 **섹션 2 (`S42` · 새 Claude Code 채팅창 · 경량 선택)** 을 병렬 착수합니다.
> 3. **`[32차 GPU-30 · A41 병합 직후 최유력 Gate-G 완주]`**: [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`GPU-30`** (`--arch v5 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 --sil-coef 0 --entropy-coef 0.001 --min-stage-updates 15 --handover-weights best --lr 1.5e-4 --lr-max 1.5e-4`)을 실행합니다. (`A41` `--dry-run` 확인 필수)

---

## 0. Phase 42+ 공통 L1 실행 규칙 (`P1~P5` · `S41` 실측 반영)

| # | 규칙 | 적용 대상 | 내용 |
|---|---|---|---|
| **P1** | `pytest-xdist` 병렬 기본값 | `tests/sim` / `tests/rl` | **`tests/sim tests/eval`**: 클라우드 **`-n 4`**, 노트북 로컬 **`-n 2`** *(실측 단일 워커 `69.2 MiB` → `-n 2` ≈ `140~200 MiB`, 미설치 시 1코어 폴백)*. **`tests/rl`**: **1코어(직렬) 기본** *(PyTorch/CUDA 경합 및 RAM 4 GB 보호)*. 의존성 기록은 문서 안내만 유지 |
| **P2** | `siege_anatomy --pool-cache <path>` | `S*` (`sim/`) | **`--pool-cache runs/pools_<난이도>.json.gz`** 로 시작점 풀 저장·재사용(`S41` 실측: `king` 8풀 `2m39s → 0.7s`). 표/요약만 수정할 때는 캐시 재사용 필수 (`runs/`는 `.gitignore` 대상) |
| **P3** | 2단계 L1 (`@pytest.mark.slow`) | `S*` · `A*` 공통 | 작업 중 **`-m "not slow"` + 신규·관련 파일만** 빠르게 실행(`S41` 실측 `tests/sim`: 616건 `3m05s~3m41s`), **제출 직전에만 전체 1회** 실행 |
| **P4** | `deity 90/90` 공용 `session` fixture | `S*` (`tests/sim`) | `S41` `tests/sim/deity_fp.py` `deity_fp` session fixture로 통합 완료(`-n 4` 전체 `10m31s → 8m59s`, 기대값 불변) |
| **P5** | 예상 시간·권장 `--jobs` 명시 | `PROMPTS` 공통 | 모든 본 지시에 **예상 실행 시간·권장 `--jobs`** 1줄 포함, 70분+ 수집은 분할 또는 표본 상한 지정 |

---

## `[43단계 · 병렬 1 · 최우선 P0]` 6.3 아스트라 (`A41`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A41]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A41`** 1건만 수행한다.
  - 기준 `main`: `PR #130 (S41)`, `H46` PR 병합 후 최신 `main` (`A40` PR #129 기병합)
  - 작업 브랜치: `a41-turn-based-gae-lambda` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A41.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (`S42` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 — `PASS`/`FORT` 마스크 차단·보상 페널티 등 인간 정석 하드코딩 절대 금지!
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 모든 신규 옵션은 옵트인, 기본값(`--gae-lambda-mode step`, `--gamma-mode step`) 및 **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`Gate-I`: `414458fb...`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `A40`(#129) `--gamma-mode turn`으로 31차 `GPU-29B`(`v5`) 실기에서 **`FORTIFY` 악용이 `33.3% → 0.2%`로 완치**됨(`H46`).
  - 그러나 **`rl/ppo.py` `gae()`의 `lam=0.995`가 여전히 매 의사결정마다 곱해져** `k8` 450스텝에서 `0.995^450=0.105` (90% 소실), `contact` 1,100스텝에서 `0.004` (99.6% 소실)가 발생하며 1결정 `PASS`가 2결정 이동 대비 잔여 편향을 유지함.
  - 또한 `min_stage_updates=0, ent=0.002` 조기 진입으로 `r31_k4` 미성숙(`원거리 65.0%`) 및 6분할 `argmax` 함정(`PASS 53~68%`) 발생 → `GPU-30`에서 `min_stage_updates=15, ent=0.001` 동시 적용 예정.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`
  - `docs/submissions/H46.md`, `docs/submissions/A40.md`
  - `rl/ppo.py` (`turn_discounts`, `gae`, `collect`, `train`, `restore`, CLI), `rl/run_gate.py` (현재 `--gae-lambda` 미노출 확인됨)
- 완료·제출 규칙 (Phase 42+ 2단계 L1):
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" <신규·관련 테스트 파일>`
  - 제출 직전(1회): **`python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본 — PyTorch/CUDA 및 RAM 4 GB 보호; 0 failed)**
  - `docs/submissions/A41.md` 작성 후 `A41: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A41: 옵트인 `--gae-lambda-mode {step,turn}` + `rl/run_gate.py` `--gae-lambda` 전달]
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분 (`A40` 실측 578s 기준), 프로파일 단독 실행 1~2분.

1. [P0 · 옵트인 `--gae-lambda-mode {step,turn}` (`rl/ppo.py`, `rl/run_gate.py`)]
   - 기본값은 `gae_lambda_mode="step"`으로 두어 기존 `A40`·`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종을 100% 보존하세요.
   - `turn` 모드에서는 공개 `turn` 정보(`obs["global"][:, 0]` 증가 또는 종료·절단 경계; 숨은 상태 접근 금지!)에서만 `λ_t = gae_lambda`, 같은 게임 턴 안의 연속 유닛 결정에는 `λ_t = 1.0`을 적용하세요:
     - `gae(..., lambdas=...)` (미전달 시 기존 스칼라 `lam`과 완전 동일) 및 `collect()` 연동.
     - `turn_discounts(obs, next_obs, done, gamma)`를 재사용하거나 `turn_boundaries` 헬퍼로 `gammas`와 `lambdas`가 동일한 공개 경계를 공유하게 하세요.
     - 체크포인트 저장/복원·`train.jsonl` 로깅(`gae_lambda_mode`, `gae_lambda`)·`resume`/`rollback` 불일치 거부를 `A40`의 `gamma_mode` 패턴과 동일하게 구현하세요(구형 체크포인트 누락 시 `step` 해석).
   - `rl/run_gate.py`에 옵트인 `--gae-lambda-mode {step,turn}` 및 `--gae-lambda <float>` 플래그를 추가해 6개 PPO 명령에 전달하고, `resume` 시 불일치를 거부하세요(옵션 미지정 시 기존 기본 명령·SHA-256 4종 불변!).

2. [P1 · 단위 검증 및 32차 `GPU-30` `--dry-run`]
   - 신규 `tests/rl/test_a41_turn_gae_lambda.py`로 아래 4항목을 검증하세요:
     ① **일반 GAE($\lambda < 1$, 예: $\gamma=0.5, \lambda=0.8$) 결정 수 불변성**: 같은 턴 내 `extra=0` vs `extra=2` 결정 경로에서 동일 가치 추정(예: $V=0$)·동일 턴 승패일 때 **어드밴티지/리턴이 `gae_lambda_mode="turn"`(with `gamma_mode="turn"`)에서 정확히 동일**하고, `gamma_mode="turn"` + `gae_lambda_mode="step"`에서는 달라짐을 증명하세요.
     ② 공개 `global[0]` 경계·자동 리셋·절단 부트스트랩(`truncated & ~terminated`) 정합성 및 `lambdas=None` 기존 스칼라 `gae()` 완전 동일성.
     ③ 체크포인트 저장/복원·`resume`/`rollback` 불일치 거부·구형 `step` 호환·`rl/run_gate.py` `resume` 거부.
     ④ `Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변(`I: 414458fb...`) 및 `GPU-30` 명령 6개 모두 `--gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 --min-stage-updates 15 --entropy-coef 0.001 --handover-weights best` 포함 확인.
   - 32차 `GPU-30` **`--dry-run`** 결과를 `docs/submissions/A41.md`에 수록하세요:
     ```powershell
     .venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 `
       --arch v5 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 `
       --run-tag a41_r32_v5_turn_glam --handover-weights best --min-stage-updates 15 `
       --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 `
       --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.001 `
       --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools `
       --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 `
       --lr 1.5e-4 --lr-max 1.5e-4 --eval-policy greedy --stop-on-gate-pass --dry-run
     ```
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, 제출 직전 1회 `python -m pytest -q tests/rl tests/eval` (0 failed).
```

---

## `[43단계 · 병렬 2 · 경량 선택]` Claude (`S42`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S42]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S42`** 1건만 수행한다.
  - 기준 `main`: `PR #130 (S41)`, `H46` PR 병합 후 최신 `main`
  - 작업 브랜치: `s42-render-from-and-v05-wall-strata` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S42.md`
  - 수정 금지: `rl/`, `tests/rl/` (`A41` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `sim/env.py`·`sim/world.py`·`sim/rules.py`·`data/`·규칙·보상·마스크·`state_hash()`·`deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 100% 불변
  - Windows CRLF 안전성 필수 (`_sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `S41`(#130)으로 `king v0.5(R16+R18) × horizon(max_turn=59/51)` 통과선 표(`contact θ=0.08` 유지 / `assembly θ=0.14→0.12` `H46` 채택), `--pool-cache`, `slow` 마커, `deity_fp` session fixture 완료.
  - `S41` 자체 제안(§5.3): 표 문구/요약만 다시 그릴 때 롤아웃(7m47s)을 생략하기 위한 `--render-from <json>` 추가 및 `contact` 시작 성벽 비중 `41.7%→18.8%` 변화에 따른 `wall` 층별 정복률 병기 보강.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`
  - `docs/submissions/H46.md`, `docs/submissions/S41.md`
  - `sim/siege_anatomy.py` (`format_v05_horizon_tables`, `format_gate_tables`, `format_v05_table`, `format_horizon_tables`, `summarize_v05_cell`, `main`)
- 완료·제출 규칙 (Phase 42+ 2단계 L1):
  - `ruff check` (수정·신규 파일 0건)
  - 작업 중(반복): `python -m pytest -q -m "not slow" <신규·관련 테스트 파일>`
  - 제출 직전(1회): 클라우드 `python -m pytest -q -n 4 tests/sim tests/eval` (노트북 로컬은 `-n 2`, 미설치 시 1코어; 0 failed)
  - `docs/submissions/S42.md` 작성 후 `S42: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — S42: 읽기 전용 `--render-from <json>` + `v0.5×horizon` `wall` 층별 정복률 요약]
- 예상 실행 시간 · 권장 `--jobs`: 전체 `pytest -n 4` 약 8~9분, `--render-from` 재렌더링 < 2초, `king v0.5×horizon` (`--pool-cache` 재사용, `--jobs 4`) 약 7~8분.

1. [P1 · `sim/siege_anatomy.py --render-from <json>` (읽기 전용 표 재렌더링)]
   - 저장된 JSON(`--json` 출력, 스키마 자동 판별: `v05_horizon_table/1`, `v05_table`, `gate_anatomy`, `horizon_whatif` 중 지원 스키마 명시)을 읽어 **풀 수집·플레이 없이** Markdown 표만 즉시 재출력하는 `--render-from <path>` 옵션을 추가하세요.
   - 미지원/손상 스키마는 명확한 `SystemExit` 오류로 거부하고, 기존 CLI 출력과 **바이트 단위 동일**함을 L1으로 검증하세요.

2. [P1 · `S41` `king` `v0.5×horizon` `wall` 층별 정복률 요약 보강 (읽기 전용)]
   - `S41`의 `summarize_v05_cell` / `format_v05_horizon_tables`에 **옵트인** 또는 하위 호환(기존 키·값 불변)으로 시작 시점 `wall` 층별(`wall_standing` / `wall_open`) 판수·승수·정복률을 병기하세요(표 재작성 시 `--pool-cache runs/pools_king.json.gz` 활용).
   - `docs/submissions/S42.md`에 `king assembly`(`max_turn=59`)·`contact`(`max_turn=51`)의 `gate·v0.4` vs `horizon·v0.5` `wall` 층별 정복률 표를 수록하세요.

3. [L1 검증 및 제출 (`docs/submissions/S42.md`)]
   - 신규 `tests/sim/test_s42_render_from_and_wall_strata.py`로 ① `--render-from` 바이트 동일 및 오류 거부, ② `wall` 층별 판수/승수 합 정합성 및 `max_turn=79`·기존 `S37`/`S41` 호환, ③ Windows CRLF 안전 해시, ④ `deity_fp` 기반 `deity 90/90` 불변을 검증하세요.
   - 2단계 L1 준수: 작업 중 `-m "not slow"` + 관련 파일, 제출 직전 1회 `pytest -q -n 4 tests/sim tests/eval` + `ruff check` 0건.
```
