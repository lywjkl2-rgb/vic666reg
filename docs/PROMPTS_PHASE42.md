# 42단계 작업 프롬프트 (docs/PROMPTS_PHASE42.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **PR #125 (`A39` · ✅ 통과)**, **PR #127 (`S40` · ✅ 통과)**, **`H45` PR (Gemini · ✅ 통과)** 을 `main`에 병합합니다. (`CONTRACT v0.4` 동결 유지, PR #126 Fast-Track L1 규칙 기병합)
> 2. **`[42단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**: `PR #125`·`#127`·`H45` 병합 직후 아래 **섹션 1 (`S41` · 새 Claude Code 채팅창)** 과 **섹션 2 (`A40` · 새 Codex 채팅창)** 을 병렬 착수합니다.
> 3. **`[31차 GPU-29 · A40 병합 직후 최유력 Gate-G 완주]`**: [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`GPU-29`** (`--arch v5 --gamma-mode turn --gamma 0.98 --sil-coef 0 --handover-weights best`)를 실행합니다. (`A40` `--dry-run` 확인 필수)

---

## 0. Phase 42+ 공통 L1 실행 규칙 (`P1~P5` · Fast-Track 확정)

| # | 규칙 | 적용 대상 | 내용 |
|---|---|---|---|
| **P1** | `pytest-xdist` 병렬 기본값 | `tests/sim` / `tests/rl` | **`tests/sim tests/eval`**: 클라우드 **`-n 4`**, 노트북 로컬 **`-n 2`** *(실측 단일 워커 `69.2 MiB` → `-n 2` ≈ `140~200 MiB`, RAM 4 GB 예산 대비 ~5%; 미설치 시 1코어 폴백)*. **`tests/rl`**: **1코어(직렬) 기본** *(PyTorch/CUDA 경합 및 RTX 3050 VRAM/RAM 4 GB 보호)*. 의존성 기록은 문서 안내만 유지(파일 추가 없음) |
| **P2** | `siege_anatomy --pool-cache <path>` | `S*` (`sim/`) | 수집한 시작점 풀을 캐시로 저장·재사용. **표/요약만 추가·수정할 때는 캐시 재사용 필수**. 캐시 유무와 무관하게 JSON 바이트 동일을 L1에서 검증 |
| **P3** | 2단계 L1 (`@pytest.mark.slow`) | `S*` · `A*` 공통 | 작업 중에는 **`-m "not slow"` + 신규·관련 파일만** 빠르게 실행, **제출 직전에만 전체 1회** 실행. 루트 `pytest.ini`가 없으므로 `PytestUnknownMarkWarning` 방지를 위해 각 `conftest.py`의 `pytest_configure`에 `slow` 마커 등록 |
| **P4** | `deity 90/90` 공용 `session` fixture | `S*` (`tests/sim`) | `tests/sim/conftest.py`에 `session`-scope 공용 fixture로 통합해 26+개 파일 중복 계산 제거(기대값 불변). *(`xdist -n 4`에서는 워커당 1회·최대 4회 실행되나 여전히 대폭 단축; `A*`는 선택 보류)* |
| **P5** | 예상 시간·권장 `--jobs` 명시 | `PROMPTS` 공통 | 모든 본 지시에 **예상 실행 시간·권장 `--jobs`** 1줄을 포함하고, 70분 이상 수집(`emperor` 등)은 과제 분할 또는 표본 크기 상한을 명시 |

---

## `[42단계 · 병렬 1]` Claude (`S41`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S41]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S41`** 1건만 수행한다.
  - 기준 `main`: `PR #125 (A39)`, `PR #127 (S40)`, `H45` PR 병합 후 최신 `main`
  - 작업 브랜치: `s41-pool-cache-l1-speedup-and-v05-horizon` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S41.md`
  - 수정 금지: `rl/`, `tests/rl/` (`A40` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `sim/env.py`·`sim/world.py`·`sim/rules.py`·`data/`·규칙·보상·마스크·`state_hash()`·`deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 100% 불변
  - Windows CRLF 안전성 필수: 바이트 해시 테스트 시 `lf = b.replace(b"\r\n", b"\n"); assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))` 패턴 준수
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - Fast-Track `P1~P5` L1 실행 규칙 병합 완료(`HANDOFF.md` §3, `PR #126`).
  - `S40`(#127)으로 `Gate-H (king)` `contact` 기준표(`교사 10.6%`, `ε25 5.2%`, 성벽 48.1%/신축 85.9%) 및 `horizon` 필터 수율(`max_turn=59/51`, 8개 풀 모두 예산 안) 확보.
  - `H45` 심의 결과 **`v0.5` 규칙 꾸러미(`R16+R18`) × `horizon` 필터(`max_turn=59/51`) 동시 적용 `king` 통과선 표**를 `S41` `P0`로 확정.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`
  - `docs/submissions/H45.md`, `docs/submissions/S40.md`, `docs/submissions/S37.md`
  - `sim/siege_anatomy.py` (`collect_gate_pool`, `run_v05_gate_table`, `run_horizon_whatif`), `tests/sim/conftest.py`
- 완료·제출 규칙 (Phase 42+ 2단계 L1):
  - `ruff check` (수정·신규 파일 0건)
  - 작업 중(반복): `python -m pytest -q -m "not slow" <신규·관련 테스트 파일>`
  - 제출 직전(1회): 클라우드 `python -m pytest -q -n 4 tests/sim tests/eval` (노트북 로컬은 `-n 2`, `pytest-xdist` 미설치 시 `-n` 생략해 1코어 실행; 0 failed)
  - `docs/submissions/S41.md` 작성 후 `S41: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — S41: `v0.5(R16+R18)×horizon` `king` 통과선 표 + L1 고속화(`P2`·`P3`·`P4`)]
- 예상 실행 시간 · 권장 `--jobs`: 전체 `pytest -n 4` 약 6~8분, `king` (`n_tr=64, n_va=32`) `v0.5×horizon` 분석 `--jobs 4` 약 10~15분(캐시 재사용 시 1분 이내). 70분 이상 수집(`emperor` 등)은 범위 외!

1. [P0 · `S40` 후속: `v0.5 (R16+R18)` × `horizon` 필터(`max_turn=59/51`) `king` 통과선 표 (읽기 전용)]
   - `sim/siege_anatomy.py`의 `run_v05_gate_table`에 옵트인 `max_turn` 인자를 추가하세요(기본값 `79` → 기존 `S37` 출력 바이트 단위 불변!).
   - **`difficulty="king"`, `assembly`(`max_turn=59`)·`contact`(`max_turn=51`), `n_tr=64, n_va=32`**에서 `v0.4` 기본 vs `v0.5(R16+R18)` × `horizon` 필터 적용/미적용 비교표(교사·`ε25`·`ε50` 정복률, $h_s$, `va` 통과선 권고안, `S35 2b`/`1b`·성벽 신축률 변화)를 `docs/submissions/S41.md`에 보고하세요.
   - *참고(`P2`)*: 출력 표·요약만 추가/수정할 때는 풀 수집을 반복하지 말고 아래 `--pool-cache`를 재사용하세요.

2. [P1 · `P2`: `sim/siege_anatomy.py --pool-cache <path>` 추가]
   - `siege_anatomy`가 수집한 시작점 풀을 지정 파일로 저장·재사용하는 읽기 전용 `--pool-cache <path>` 옵션을 추가하세요.
   - L1에서 **캐시 미사용 vs 캐시 생성 vs 캐시 재사용**의 JSON 출력이 **바이트 단위 동일**함을 검증하세요(CRLF 안전 해시 포함). `state_hash()`·규칙·`deity 90/90` 불변.

3. [P1 · `P3` + `P4`: `@pytest.mark.slow` 등록 및 `deity 90/90` `session` fixture 통합]
   - `tests/sim/conftest.py`의 `pytest_configure`에 `slow` 마커를 등록해 `PytestUnknownMarkWarning`을 차단하고, 무거운 지문·풀 수집 테스트에 `@pytest.mark.slow`를 표시하세요.
   - *(P4 · 선택 권장)* 26+개 파일에서 중복 계산하는 `deity 90/90` 지문을 `tests/sim/conftest.py`의 `session`-scope 공용 fixture로 통합하세요(기대값 불변; `xdist -n 4`에서는 워커당 1회·최대 4회 실행).

4. [L1 검증 및 제출 (`docs/submissions/S41.md`)]
   - 신규 `tests/sim/test_s41_pool_cache_and_v05_horizon.py`로 ① `--pool-cache` 바이트 동일·무누수·`state_hash()` 불변, ② `run_v05_gate_table` `max_turn=79` 하위 호환 및 필터 산술 정합성, ③ `deity 90/90` 불변, ④ Windows CRLF 안전 CLI JSON 해시를 검증하세요.
   - 2단계 L1 준수: 작업 중 `-m "not slow"` + 관련 파일, 제출 직전 1회 `pytest -q -n 4 tests/sim tests/eval`(미설치 시 1코어) + `ruff check` 0건. 실제 `-n 4` 소요 시간과 캐시 재사용 효과를 1~2줄 기록하세요.
```

---

## `[42단계 · 병렬 2]` 6.3 아스트라 (`A40`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A40]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A40`** 1건만 수행한다.
  - 기준 `main`: `PR #125 (A39)`, `PR #127 (S40)`, `H45` PR 병합 후 최신 `main`
  - 작업 브랜치: `a40-turn-based-gamma-discount` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A40.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (`S41` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 — `PASS`/`FORT` 마스크 차단·보상 페널티 등 인간 정석 하드코딩 절대 금지!
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 모든 신규 옵션은 옵트인, 기본값(`--gamma-mode step`) 및 **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`Gate-I`: `414458fb...`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - Fast-Track `P1~P5` L1 실행 규칙 병합 완료(`HANDOFF.md` §3, `PR #126`).
  - `H45` `GPU-28B`(`v5`, `sil=0`, `cw=3`, `min_upd=15`, `latest`) 해부 결과 **`v5` 공간 추론 100% 대성공**(`원거리 ATK 97.6~100%`, `4..8 [C] 60.1~62.8%`, `≥9 [C] 64.5~66.9%`, `pingpong 31.9%`, `assembly 0.375` 역대 최고, 합집합 `7/32` 승!).
  - 단 **`rl/ppo.py` `gae()`가 게임 턴이 아닌 개별 의사결정 스텝마다 `×0.999` 할인**하는 MDP 결함으로, 후방 유닛이 `PASS/FORT`로 결정 수를 절반(`k8 409→224`, `contact 1112→492`)으로 줄여 `+12~26%` 할인 보상을 챙기는 악용(`PASS+FORT 75.6~86.1%`)이 발생함!
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`
  - `docs/submissions/H45.md`, `docs/submissions/A38.md`, `docs/submissions/A39.md`
  - `rl/ppo.py` (`gae`, rollout, CLI, resume 검증), `rl/rewards.py` (`shaping_rewards`), `rl/run_gate.py`, `sim/env.py` (`_obs_global` 공개 `turn` 슬롯 확인 전용)
- 완료·제출 규칙 (Phase 42+ 2단계 L1):
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" <신규·관련 테스트 파일>`
  - 제출 직전(1회): **`python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본 — PyTorch/CUDA 및 RAM 4 GB 예산 보호, `-n 4` 비권장; 0 failed)**
  - `docs/submissions/A40.md` 작성 후 `A40: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A40: 옵트인 `--gamma-mode {step,turn}` (턴 단위 GAE·PBRS 할인) + `P3` `slow` 마커]
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 14~17분, `rl.tactical_eval --jobs 4` (GPU 미사용·`worker_torch=False`), 프로파일 단독 실행.

1. [P0 · 옵트인 `--gamma-mode {step,turn}` (`rl/ppo.py`, `rl/rewards.py`, `rl/run_gate.py`)]
   - 기본값은 `step`으로 두어 기존 학습·체크포인트·`Gate-F/G/H/I` SHA-256 4종을 100% 보존하세요.
   - `turn` 모드에서는 공개 `turn` 정보(예: `obs["global"]`의 공개 턴 슬롯 또는 `info["turn"]` — 숨은 상태 접근 금지!)가 **실제로 증가한 전환(및 에피소드 종료/절단)에만 `γ_t = gamma`**, **같은 턴 안의 연속 유닛 결정에는 `γ_t = 1.0`** 을 적용하세요:
     - `gae(..., gammas=...)` 지원 (미전달 시 기존 스칼라 `gamma`와 완전 동일).
     - `shaping_rewards(..., gammas=...)` PBRS도 동일한 `γ_t`를 사용해 포텐셜 셰이핑의 망원 합 불변성($\gamma_t \Phi(s_{t+1}) - \Phi(s_t)$)을 깨지 않게 하세요.
     - 체크포인트 저장/복원·`resume` 일치 검증·`train.jsonl` 로깅(`gamma_mode`)에 반영하고, `rl/run_gate.py`에서도 `--gamma-mode`를 전달하세요.
   - **결정 수 불변성 단위 테스트**: 같은 게임 턴 안에 유닛 1기가 1번 행동하는 경로와 `PASS`/`FORT`로 결정 수만 다른 경로에서, 최종 동일 턴 승패의 **할인된 리턴이 `gamma_mode="turn"`에서 정확히 동일(`step`에서는 달라짐!)**함을 테스트로 고정하세요.
   - **`SIL` 리턴 확인**: `sil_coef > 0`일 때 `SIL` 몬테카를로 리턴에도 동일 `γ_t`가 적용되는지 확인·테스트하세요(`GPU-29`는 `sil=0`이나 정합성 확보).

2. [P2 · `P3`: `tests/rl/conftest.py` `slow` 마커 등록 (선택)]
   - `tests/rl/conftest.py`의 `pytest_configure`에 `slow` 마커를 등록하고, 무거운 장기/통합 테스트에 `@pytest.mark.slow`를 표시해 작업 중 반복 실행 시간을 줄이세요(`pytest -q tests/rl tests/eval` 제출 직전 1회 전체 실행 유지, `Gate` SHA-256 4종 불변).
   - *참고(`P1`)*: 노트북 RTX 3050 환경에서 `tests/rl`은 PyTorch/CUDA·`SubprocVecEnv` 경합 방지를 위해 **1코어(직렬) 기본**을 유지합니다.

3. [L1 검증 및 제출 (`docs/submissions/A40.md`)]
   - 신규 `tests/rl/test_a40_turn_gamma.py`로 ① `turn` vs `step` 동일 턴 결정 수 불변성·PBRS 망원 합 불변성·`SIL` 정합성, ② 체크포인트 저장/복원·`resume` 불일치 거부·공개 정보만 사용, ③ 기본 `step` 하위 호환 및 `Gate-F/G/H/I` SHA-256 4종 불변을 검증하세요.
   - 31차 `GPU-29` (`--arch v5 --gamma-mode turn --gamma 0.98 --sil-coef 0 --critic-warmup-updates 3 --entropy-coef 0.002 --lr 1e-4 --lr-max 1.5e-4 --handover-weights best`) **`--dry-run`** 결과를 `docs/submissions/A40.md`에 수록하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, 제출 직전 1회 `python -m pytest -q tests/rl tests/eval` (0 failed).
```
