# 55단계 작업 프롬프트 (docs/PROMPTS_PHASE55.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[수동 Merge · 선행]`**: `A52` PR #166 → `S52` PR #167 → `H58` PR 순으로 `main` 병합 (`git checkout main && git pull origin main`).
> 2. **`[클라우드 B-5 / B-5b · 병합 직후 즉시 투입]`**: [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 B-5** (`v0.6a+b1 K=1` 순차 `k16→k24→k36`) 및 선택 병렬 **셀 B-5b** (`v0.6a+b1~b5 K=1` 20열) 를 각각 새 Kaggle 노트북에서 **`Save Version → Save & Run All`** (`Accelerator: None` 권장 — 대기열 없음!).
> 3. **`[55단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S53` · 새 Claude Code 채팅창 · 병렬 1)**: `sim/l2_runner.py`에 `v0.6` (`b1~b5`) 옵트인 L2 대조 연결 + 읽기 전용 **`T1 → k36` 초반 경제·확장 격차 진단** (규칙 변경 0건).
>    - **섹션 2 (`A53` · 새 Codex 채팅창 · 병렬 2)**: `rl/run_gate.py` `--max-turns {120}` 패스스루 + 신규 **`--preset gate_t120`** (`prince T120` `k8→k16→k24→k36`, `Gate-F/G/H/I` 4종 SHA-256 불변) + RTX 3050 드라이런/프로파일.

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

## `[55단계 · 병렬 1 · L2 v0.6 대조 정비 + 읽기 전용 T1→k36 격차 진단]` Claude (`S53`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S53]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S53`** (`sim/l2_runner.py`에 `v0.6 b1~b5` 옵트인 연결 + 읽기 전용 `T1 → k36` 초반 경제·확장 격차 진단) 1건만 수행한다.
  - 기준 `main`: `A52` PR #166, `S52` PR #167, `H58` PR 병합 후 최신 `main`
  - 작업 브랜치: `s53-l2-v06-runner-and-t1-k36-diag` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S53.md`
  - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · Windows CRLF 호환(`\r\n → \n`)
  - **규칙·보상·`action_mask` 변경 0건**! 기본값 `"legacy"` 100% 하위 호환(`deity 90/90` 지문 및 `v0.6a`~`b5` 해시 전부 불변).
- 직전 맥락 요약:
  - `S52`(#167)·`A52`(#166)가 `H58`에서 `✅ 통과`(격리 통합 `181 passed`, `jobs1==jobs2 SHA256=0a52ef742a6a6114`, 로컬 처리량 `off -0.75%` / `b5_new vs b5_old -4.20%`).
  - `S52 §1` 판단 3건 모두 승인 완료. **`S52 §6` L2 체크리스트 9항목**(최우선 #1 필요 쾌적도, #4 인구 1~2 점령 도시 상한)은 실기 `vic666idle` 대조 대기 중.
  - `B-4` X-Ray 진단 결과: `fresh T1` 조기 혼합이 `FORTIFY 99.6% / PASS 78.7%` 파국적 망각을 유발 → `B-5`는 **`k16 → k24 → k36` 순차 커리큘럼**으로 돌파 예정(`k36` 다음 `T1` 최종 연결 `B-6` 설계를 위해 **`T1` vs `k36` 초반 차이의 정량 진단**이 필요함).
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/S52.md` (§3, §6), `docs/submissions/H58.md`
  - `sim/l2_runner.py`, `sim/env.py` (`V06_DEFAULTS`, `OBS_CITIES_COLUMNS`), `tests/sim/deity_fp.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 6~9분.

[구현 요구사항]
1. [P0 · `sim/l2_runner.py` 옵트인 `v0.6` (`b1~b5`) + 20열 CLI/요약 지원]
   - 기존 기본값(`LEGACY_OBS_LAYOUTS`, `v0.6` 전부 꺼짐, `obs_cities_columns=16`)을 바이트 단위로 유지하면서, 옵트인 플래그(`--continue-after-capital`, `--victory-capitals`, `--timeout-reward-mode`, `--conquest-edge-fixes`, `--rome-capture-effects`, `--peace-treaty`, `--loyalty`, `--amenities`, `--war-weariness`, `--obs-cities-columns`, `--max-turns {120}`)를 추가하세요(`ancient` 및 `amenities` 없는 `war_weariness` 거부).
   - 켰을 때 `l2_runner` 요약 JSON에 `S52 §6` #1~#9 대조용 공개 지표(예: 인구 3~4 도시 쾌적도 필요량·잉여 분포, 점령 vs 자국 도시 `W_city`, `peace_count`, 충성도 전향 수)를 포함하세요(FoW 위반 0건).
   - 기존 `tests/sim` L2 테스트가 있으면 통과를 유지하고, 신규 단위 테스트(`tests/sim/test_s53_l2_v06_runner.py`)로 기본값 불변·옵트인 요약·불법 조합 거부·FoW를 검증하세요.
2. [P1 · 읽기 전용 `T1 → k36` 초반 경제·확장 격차 진단 (`prince T120`)]
   - `VIC-Classic`과 `VICClassicConquestPolicy` 각 100시드(또는 200시드, 예산 내)로 `v0.6a+b1 K=1` 및 `v0.6a+b1~b5 K=1`에서 **`T1~T25` / `k36` 시작점 / `k24` 시작점** 의 구조 차이를 비교해 표로 보고하세요:
     - 도시 수, 유닛 수(정찰/투석/전사/궁수/개척자/건설자), `met` 주요 문명 수, `explored`, 선전포고 합법 첫 턴·실제 선포 턴, 첫 전투 턴, `yield_gap` 누적 격차 분포.
   - `k36` 이후 `T1` 최종 연결(`B-6`) 시 **인간 정석 비주입(Anti-Bias)** 을 지키면서 어떤 상태 지표가 병목인지(예: 개척자·궁수 업그레이드·탐험·선전포고) 5줄 이내 해석을 `S53.md`에 남기세요. (시뮬레이터 규칙/보상/마스크 변경 금지!)
3. [P1 · L1 검증]
   - `deity_fp 90/90` · `v0.6a~b5` 해시 전부 기존 고정값과 일치 확인.
- 완료·제출 규칙:
  - `ruff check sim tests/sim` (0건), 신규/수정 파일 `ruff format --check`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s53_l2_v06_runner.py`
  - 제출 직전(1회): `python -m pytest -n 4 tests/sim` (로컬 `-n 2`, 0 failed)
  - `docs/submissions/S53.md` 작성 후 `S53: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[55단계 · 병렬 2 · run_gate --preset gate_t120 + --max-turns 120]` 6.3 아스트라 (`A53`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A53]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A53`** (`rl/run_gate.py` `--max-turns {120}` 패스스루 + 신규 `--preset gate_t120` [`k8 → k16 → k24 → k36` 순차 커리큘럼] + 드라이런/RTX 3050 검증) 1건만 수행한다.
  - 기준 `main`: `A52` PR #166, `S52` PR #167, `H58` PR 병합 후 최신 `main`
  - 작업 브랜치: `a53-gate-t120-preset` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A53.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]`, RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - **기존 4개 프리셋 100% 하위 호환**: **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변**.
- 직전 맥락 요약:
  - `A52`(#166)·`S52`(#167)가 `H58`에서 `✅ 통과`(`jobs1==jobs2` 2.99배 가속, `tactical_eval` `emperor/deity` 확장, `B-4` 20열 RTX 3050 RSS `2.03 GB` / CUDA `116 MiB`).
  - `B-4` X-Ray 결과: `fresh T1` 조기 혼합이 **`FORTIFY 99.6% / PASS 78.7%` 파국적 망각** 유발 → `B-5`는 **`fresh T1`을 제거(`relay_ratio=1.0`)하고 `k16 (80/20 k8) → k24 (80/20 k16) → k36 (80/20 k24)` 순차 역방향 커리큘럼**으로 돌파 예정.
  - 현재 `rl/run_gate.py`에는 `--max-turns` 및 `gate_t120` 프리셋이 없어 `KAGGLE_GUIDE.md`에서 `rl.relay`·`rl.ppo`를 수동 5줄로 호출하고 있음 → 이를 단일 `run_gate --preset gate_t120`으로 통합.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/A52.md`, `docs/submissions/H58.md`
  - `rl/run_gate.py` (`countdown_gate`, `execute`, `main`), `rl/relay.py` (`horizon`), `tests/rl/test_a52_parallel_relay.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 15~30초.

[구현 요구사항]
1. [P0 · `rl/run_gate.py` `--max-turns {120}` 패스스루]
   - `main()` 파서에 `--max-turns` (`type=int`, `choices=[120]`, 기본 `None`)를 추가해 `relay`·`ppo`·`eval_compare`에 전달하세요(`medieval` 외 거부, 미지정 시 드라이런 stdout 완전 불변).
2. [P0 · 신규 `--preset gate_t120` (`prince`, `T120`, `k8 → k16 → k24 → k36`)]
   - `countdown_gate`를 재사용하거나 최소 확장해 **`t120` 태그**로 `tr`/`va` `turns-before-capture 8,16,24,36` 풀을 생성하고(`--relay-jobs` 연동), 아래 4단계 순차 PPO(`relay_ratio=1.0`, `80/20` 이전 풀 혼합, `--max-turns 120` 자동 포함)를 정의하세요:
     - `k8` (`limit=16`, `gate >= 0.50`, `min_pool0_conquests=25` if 첫 단계)
     - `k16` (`limit=32`, `gate >= 0.45`)
     - `k24` (`limit=48`, `gate >= 0.35`)
     - `k36` (`limit=72`, `gate >= 0.25`)
   - `--start-from-step` 및 `--init-weights`로 `k16`부터 시작(`I-1 k8.pt` 투입)하는 경로를 지원하세요(`run_gate` 기존 계약 유지).
   - `v0.6a+b1 K=1` 및 `v0.6a+b1~b5 K=1` 20열(`--relay-jobs 4`) 드라이런 stdout을 검증하고, **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변**을 증명하세요.
3. [P1 · `gate_t120` 소규모 통합 스모크 + `t120` 체크포인트 핸드오버 확인]
   - `tests/rl/test_a53_gate_t120.py`: ① `Gate-F/G/H/I` 불변, ② `gate_t120` 드라이런(전 명령 `--max-turns 120`, `--relay-ratio` 1.0 기본, `--jobs 4`가 `relay`에만 전달, `ancient`/잘못된 조합 거부), ③ `k16 → k24` 1-step 실행/resume 메타데이터 일치(Mock 또는 소규모 시뮬레이터)를 검증하세요.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a53_gate_t120.py tests/rl/test_a52_parallel_relay.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (직렬, 0 failed)
  - `docs/submissions/A53.md` 작성 후 `A53: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```
