# 57단계 작업 프롬프트 (docs/PROMPTS_PHASE57.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용)**:
> 1. **`[선행 자동 완료]`**: `S54`(#174)·`A54`(#173)·`H61`(#175)·`H62`가 모두 `main`에 병합되었고, `B-5`·`B-5b` 체크포인트(`b5_k16`, `b5_k24`, `b5b_k16`)가 `ckpt-b5` Release에 동기화되었습니다. 또한 Kaggle에서 **`B-6` (`vic666-b6-v06ab1-sil-k48`) ∥ `B-6b` (`vic666-b6b-v06b5-sil-k48`)** (`SIL=0.10`, `k24 → k36 → k48`)가 무브라우저 백그라운드로 병렬 실행 중입니다.
> 2. **`[57단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S55` · 새 Claude Code 채팅창 · 병렬 1)**: 읽기 전용 **`pre_contact` 선전포고 이후 굳기(`fortify 59.4%`) 원인 해부** (조우→선전포고→적 수도 첫 시야 확보 턴·공개 관측 전이 분석; 규칙·보상·마스크 변경 0건).
>    - **섹션 2 (`A55` · 새 Codex 채팅창 · 병렬 2)**: ① GitHub Actions Ubuntu CI `test_a53_stdout` 경로 구분자 정규화(100% 초록불 복구), ② `rl/tactical_eval.py` `saved_pool(..., jobs=...)` `--jobs 1` 직렬 존중 안정화, ③ `rl/run_gate.py` `gate_t120` SIL 옵션 패스스루 + `k48 → T1` 최종 혼합 브릿지 옵션 준비.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 원스톱으로 감사·자동 병합·`B-6`/`B-6b` 회수·쉬운 강화학습 해설 보고서까지 한 번에 마무리합니다.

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

## `[57단계 · 병렬 1 · 읽기 전용 pre_contact 선전포고 후 적 도시 미발견/굳기 원인 해부]` Claude (`S55`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 진단)** 담당이다. 이번 새 채팅에서는 과제 **`S55`** (읽기 전용 `pre_contact` 선전포고 후 굳기 원인 해부 — 조우→선전포고→적 수도 첫 시야 확보까지 공개 관측 전이 분석) 1건만 수행한다.
   - 기준 `main`: `S54`(#174)·`A54`(#173)·`H61`(#175)·`H62` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s55-precontact-city-sighting-anatomy`
   - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S55.md` (읽기 전용 분석 보고서 중심; 코드·데이터 변경 0건 원칙)
   - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수 · 인간 정석 비주입(탐험·시야·선전포고 보상/마스크 조작 금지) · **시뮬레이터 규칙·보상·`action_mask`·`data/` 변경 0건** · `deity 90/90` 지문 및 `v0.6a~b5` 해시 100% 불변.
3. 직전 맥락 요약:
   - `B-5`·`B-5b` 회수 X-Ray(`H62`) 결과: `B-4`의 파국적 망각은 100% 해소되었고(`B-5` `k16 43.8%`, `k24 28.1%`, `pre_war` 자력 선전포고 정복 `1/7`), `B-5b`(20열 `b1~b5`)는 `k36 at_war`에서 **`30.0%` (`pass 0.9%`)** 를 기록했다.
   - 그러나 **`B-5b`가 `k36 pre_contact`에서 64.3% 선전포고까지는 성공하고도 `fortify 59.4%`로 굳어 `0/14` 정복**에 머물렀다. 현재 Kaggle에서 `SIL=0.10` 기반 `B-6` ∥ `B-6b` (`k24→k36→k48`)가 가동 중이다.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/S54.md`, `docs/submissions/H62.md`
   - `sim/env.py` (관측 `cities` / `cities_mask` 적 도시 기록 조건), `tests/sim/deity_fp.py`
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` (0건), `sim/`·`data/`·`tests/sim/` 변경 0건 확인 및 지문·해시 스모크 1회
   - `docs/submissions/S55.md` 작성 후 `S55: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S55 분석 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 200시드 읽기 전용 관측 추적 약 3~5분.
1. [P0 · `pre_contact` / `pre_war`에서 `적 주요 도시 첫 관측(cities_mask)`까지의 공개 전이 해부 (`prince T120`, `b1` & `b1~b5`)]
   - `legacy` 배치(실제 풀 교사) 및 기본 배치(`nearest_14_10`, `cap_reserve_1`)에서 `conquest` 교사 200시드(시드 0~199)의 **`k36`·`k48` 중 `met==0` / `at_war==0` 시작 판**을 추적해 아래를 표로 보고하세요:
     - ① 첫 조우(`global[19] > 0`) 시점에 **이미 적 도시가 `obs["cities"]`에 보이는 비율** vs **유닛만 만나고 적 도시는 아직 안 보이는 비율**
     - ② 첫 조우 턴 → 첫 적 주요 도시 시야 확보(`obs["cities"]`에 적 주요 도시 행 최초 출현) 턴 → 첫 적 수도 시야 확보 턴 → 교사 선전포고 턴의 중앙값 및 IQR(간격 턴 수)
     - ③ `b5b`처럼 **적 도시가 아직 `obs["cities"]`에 없는 상태에서 선전포고(행동 93)를 먼저 눌러버릴 때**, 공개 관측(`obs["cities"]`·`obs["units"]`·`obs["local_map"]`)에 적 방향 단서가 얼마나 남아 있는지(예: 국경 타일·적 유닛 방향·`explored` 경계) 정량 점검.
2. [P1 · 비편향(`Anti-Bias`) 해석 및 `B-7` (`k48 → T1`) 설계 제언]
   - 규칙/보상/마스크를 건드리지 않고, `B-6` (`SIL + k48`) 이후 `T1` 최종 혼합(`B-7`)으로 넘어갈 때 **관측 정보 부족인지(표현 병목) 아니면 학습 시간/SIL 탐색 문제인지** 5줄 이내 근거 기반 결론을 `S55.md`에 남기세요.
3. [P1 · 무변경 확인]
   - `sim/`·`data/`·`tests/sim/` `git diff` 0건 및 `ruff check sim tests/sim` 0건 확인.
```

---

## `[57단계 · 병렬 2 · Ubuntu CI 정규화 + tactical_eval --jobs 안정화 + gate_t120 SIL/T1 준비]` 6.3 아스트라 (`A55`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A55`** (① Ubuntu GitHub Actions CI `test_a53_stdout` 경로 구분자 정규화, ② `rl/tactical_eval.py` `saved_pool` `--jobs 1` 직렬 존중 안정화, ③ `rl/run_gate.py` `gate_t120` SIL·`k48→T1` 혼합 옵션 지원) 1건만 수행한다.
   - 기준 `main`: `S54`(#174)·`A54`(#173)·`H61`(#175)·`H62` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a55-ci-posix-tactical-jobs-and-sil-t1-bridge`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A55.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB) · **`Gate-F/G/H/I` 4종 및 기본 `gate_t120` 2종 드라이런(옵트인 미지정) 하위 호환 유지**.
3. 직전 맥락 요약:
   - `A54`(#173)는 Windows에서 100% 통과했으나 Ubuntu GitHub Actions CI에서 `test_a54_k48_and_contact_split.py::test_a53_stdout` 1건만 실패함(원인: `run_gate.py:486` `post_eval`이 `Path` 객체를 문자열화해 Windows `runs\t120_eval_compare.json` vs Linux `runs/t120_eval_compare.json` 차이가 발생).
   - `H62` 실측 중 `tactical_eval.saved_pool()`이 `ThreadPoolExecutor` 내부에서 `--jobs 1`일 때도 `len(snaps) > 3`이면 `ProcessPoolExecutor(4, spawn)`을 무조건 호출해 Windows 제한 환경에서 교착 위험이 확인됨.
   - `B-5`·`B-5b` 분석 결과 `SIL=0`로 인한 장기 희귀 승리 희석이 확인되어 현재 Kaggle에서 `SIL=0.10`(`episode_uniform`, `--sil-balance-pools`, `--sil-max-per-seed 4`) 기반 `B-6` ∥ `B-6b` (`k24→k36→k48`)가 실행 중이며, 직후 `B-7` (`k48 → T1` 혼합, `S54` A안)을 `run_gate` 단일 명령으로 실행할 수 있어야 함.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/A54.md`, `docs/submissions/H62.md`
   - `rl/run_gate.py` (`post_eval`, `gate_t120`, `execute`, `main`), `rl/tactical_eval.py` (`saved_pool`, `main`), `tests/rl/test_a54_k48_and_contact_split.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a55_ci_jobs_sil_t1.py tests/rl/test_a54_k48_and_contact_split.py tests/rl/test_a53_gate_t120.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A55.md` 작성 후 `A55: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A55 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 20~40초, `pytest -q -m "not slow" tests/rl` 직렬 약 4~6분.
1. [P0 · Ubuntu GitHub Actions `RL L1` 100% 초록불 복구 (`test_a53_stdout` OS 경로 정규화)]
   - `test_a54_k48_and_contact_split.py::test_a53_stdout`에서 Windows/Linux 모두 동일한 해시가 나오도록 경로 구분자 정규화(또는 `run_gate.py` `post_eval`에서 `Gate-F/G/H/I` 기본 출력은 그대로 유지하고 `test_a53_stdout`이 Windows/POSIX 양쪽에서 일관 검증되도록 수정 — `Gate-F/G/H/I` 4종 SHA-256 절대 불변!). GitHub Actions `ubuntu-latest`에서 `RL L1`이 반드시 `✅ 통과`해야 합니다.
2. [P0 · `rl/tactical_eval.py` `saved_pool(..., jobs=1)` `--jobs` 존중 안정화]
   - `saved_pool()`에 `jobs: int = 1` 인자를 추가하고 `main()`에서 `args.jobs`를 전달하세요.
   - `jobs <= 1`일 때는 `ProcessPoolExecutor`를 절대 생성하지 않고 단일 프로세스 `map()`으로 실행하며, `jobs > 1`일 때도 `ThreadPoolExecutor` 안에서 `ProcessPoolExecutor`를 중첩 호출하지 않고 안전하게 실행되도록 정비하세요(기존 `tactical_eval` JSON/Markdown 출력 및 `A35/A37/A54` 테스트 100% 통과).
3. [P1 · `rl/run_gate.py` `SIL` 세부 플래그 패스스루 및 `gate_t120` 옵트인 `--include-t1` (`B-7` 브릿지 준비)]
   - `run_gate.py`에 기존 미지정 시 드라이런 완전 불변인 옵트인 플래그 `--sil-eviction`, `--sil-balance-pools`, `--sil-max-per-episode`, `--sil-max-per-seed`를 추가해 `rl.ppo`로 패스스루하세요.
   - `--preset gate_t120 --include-k48 --include-t1` 지정 시(`--include-t1`은 `--preset gate_t120 --include-k48`와 함께만 허용, 단독 거부) `t120_k48` 뒤에 최종 단계 **`t120_t1`** (`--relay-pool k48,k36` + `--relay-ratio 0.50` [`fresh T1` 50% 혼합], `--relay-max-turns 120`, 순수 `T1` 평가 `eval_relay_pool` 없음, `gate >= 0.05` 또는 옵트인)을 추가하고 `--start-from-step t120_t1 --init-weights <b6_k48.pt>` 경로를 검증하세요.
   - `tests/rl/test_a55_ci_jobs_sil_t1.py`로 ① OS 무관 `test_a53_stdout` 정합성, ② `saved_pool(jobs=1)` 무프로세스 실행, ③ `SIL` 패스스루 및 `--include-t1` 드라이런·제약 검사를 검증하세요.
```
