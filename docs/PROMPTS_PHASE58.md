# 58단계 작업 프롬프트 (docs/PROMPTS_PHASE58.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용)**:
> 1. **`[선행 자동 완료]`**: `A55`(#177)·`S55`(#178)·`H63`가 모두 `main`에 자동 병합되었고, **`B-6 k48`이 순수 1턴(`T1 → T120`) 제로샷 32판에서 역사상 첫 자력 정복 `4/32 (12.5%)` (`met 29/32`, `city 26/32`)** 을 달성했습니다! 현재 Kaggle에서 대망의 `T1` 본학습 **`B-7` (16열 `T1` 50%→80%) ∥ `B-7b` (20열 `k48` 50u 집중→`T1` 50%)** 가 백그라운드 병렬 가동 중입니다.
> 2. **`[58단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S56` · 새 Claude Code 채팅창 · 병렬 1)**: 읽기 전용 **`B-6` 순수 `T1` 4승·24무·4패 궤적 해부**(선전포고 주체·건설/탐험/정복 턴) + **`S55 §5` 공개 관측 표현 개선(`주요 문명 vs 도시국가`·`전쟁 상대` 구분) 옵트인 설계 메모** (코드·규칙 변경 0건).
>    - **섹션 2 (`A56` · 새 Codex 채팅창 · 병렬 2)**: `rl/eval_compare.py`의 순수 `T1 → T120` 승률·패배율·`met`/`city`/`war_decl` 퍼널 통합 리포트 + `rl/run_gate.py` `--t1-relay-ratio` 옵트인 확장.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 원스톱으로 감사·자동 병합·`B-7`/`B-7b` 회수·쉬운 강화학습 해설 보고서까지 한 번에 처리합니다.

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

## `[58단계 · 병렬 1 · 읽기 전용 B-6 순수 T1 4승 궤적 해부 + 공개 관측 표현 설계 메모]` Claude (`S56`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 진단)** 담당이다. 이번 새 채팅에서는 과제 **`S56`** (읽기 전용 `B-6` 순수 `T1 → T120` 32판 궤적 해부 + `S55 §5` 공개 정보 표현 개선 옵트인 설계 메모) 1건만 수행한다.
   - 기준 `main`: `A55`(#177)·`S55`(#178)·`H63` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s56-b6-t1-anatomy-and-public-obs-memo`
   - 전담 경로(수정 허용): `docs/submissions/S56.md` (읽기 전용 보고서; `sim/`·`data/`·`tests/sim/` 코드·규칙 변경 0건 원칙)
   - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수 · 인간 정석 비주입(탐험·선전포고 보상/마스크 개입 금지) · **시뮬레이터 규칙·보상·`action_mask`·`data/` 변경 0건** · `deity 90/90` 지문 및 `v0.6a~b5` 해시 100% 불변.
3. 직전 맥락 요약:
   - `B-6` (`SIL=0.10`, 16열 `b1`)이 `k48`을 30업데이트 만에 **`0.21875`** 로 조기 통과했고, 단 한 번도 `T1` 훈련을 받지 않은 채 **순수 `T1 → T120` 미학습 32판(시드 10000~10031) 제로샷에서 역사상 최초 `4/32 (12.5%)` 자력 정복(`met 29/32`, `city 26/32`, `cap 8/32`, `mv 68.1%`)** 을 달성했다!
   - 특이점: `B-6 k48`이 `T1`에서 26판이나 적 도시를 찾고도 **`93번(선전포고)` 실행률은 `2/32 (6.2%)`** 에 불과했고(나머지 승리는 AI 선전포고 또는 공격 유발 전쟁 추정), `B-6`은 현재 Kaggle `B-7` (`T1` 50%→80% 혼합) 본학습에 투입되었다.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/S55.md`, `docs/submissions/H63.md`
   - `sim/env.py` (`units` 1번 열 소유자 코드, `local_map` 11번 국경 채널, `cities` 열 구조)
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` (0건), `sim/`·`data/`·`tests/sim/` `git diff` 0건 확인
   - `docs/submissions/S56.md` 작성 후 `S56: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S56 분석·설계 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: `b6_k48.pt` 32시드 재생 및 궤적 해부 약 2~4분.
1. [P0 · `B-6 k48` 순수 `T1 → T120` 32판(시드 10000~10031) 실전 전략 해부 (읽기 전용)]
   - `python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6_k48 --dest runs/synced_ckpts`로 `b6_k48.pt`를 내려받아 `prince T120` `v0.6a+b1 K=1` (`nearest_14_10`, `cap_reserve_1`, 16열, `greedy`) 시드 `10000..10031`을 재생하고, **승(4판) / 시간 종료(24판) / 패배(4판)** 별로 아래 항목을 표로 비교하세요:
     - 첫 수도 건설 턴, 최종 도시 수, 생산 빌드(초반 3개 생산물 분포 — 인간 정석과 다른 파격 패턴이 있는지!), 첫 조우 턴, 첫 적 도시·수도 시야 확보 턴, **전쟁 개시 주체(플레이어 `93번` vs AI 선포 vs 공격 유발)**, 정복 턴 및 패배 원인.
   - 특히 **`24`판 시간 종료 판에서 적 도시를 보고도(26/32) 정복으로 이어지지 못한 가장 큰 병목**(예: 전쟁 미선포 탓인지, 공성 망치 미생산 탓인지, 병력 부족/행군 분산인지)을 정량적으로 규명하세요.
2. [P1 · `S55 §5` 공개 관측 표현 개선 옵트인 설계 메모 (`CONTRACT v0.7` 후보, 코드 변경 0건)]
   - `S55`에서 확인된 대로 현재 관측에서 합쳐져 있는 **"주요 문명 vs 도시국가 구분"** 및 **"현재 전쟁 상대 여부"**(실제 문명 6 UI에서 100% 공개)를 옵트인으로 추가할 때:
     - ① 어떤 텐서(`obs["units"]` 열 확장 vs 기존 소유자 코드 세분화 vs `obs["local_map"]` 채널 추가)가 신경망(`v8` 무손실 가중치 이식)과 FoW 엄수 측면에서 가장 깔끔한지 2개 대안을 비교하고 권장안 1개를 제시하세요.
     - ② `B-7` 결과에서 어떤 조건일 때 이 표현 개선을 도입하고, 어떤 조건이면 불필요한지 명확한 의사결정 기준을 3줄로 제시하세요.
3. [P1 · 무변경 확인]
   - `sim/`·`data/`·`tests/sim/` `git diff` 0건 및 `ruff check sim tests/sim` 0건 확인.
```

---

## `[58단계 · 병렬 2 · eval_compare T1 퍼널·승패 분리 리포트 + run_gate --t1-relay-ratio]` 6.3 아스트라 (`A56`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A56`** (`rl/eval_compare.py`의 순수 `T1 → T120` 승률·패배율·공개 퍼널 통합 지표 추가 + `rl/run_gate.py` `--t1-relay-ratio` 옵트인 확장) 1건만 수행한다.
   - 기준 `main`: `A55`(#177)·`S55`(#178)·`H63` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a56-t1-eval-funnel-and-relay-ratio`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A56.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수(퍼널 집계는 반드시 `obs["global"]`·`obs["cities"]`·`obs["cities_mask"]` 및 행동 인덱스만 사용, 내부 `env.world` 접근 금지!) · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB) · **`Gate-F/G/H/I` 4종 + `gate_t120` 기본 2종 드라이런 SHA-256 6종 불변** · **Ubuntu/Windows CI 100% 통과**.
3. 직전 맥락 요약:
   - `A55`(#177)로 Ubuntu GitHub Actions `RL L1`이 100% 초록불로 복구되었고 `--include-t1` 브릿지가 병합되었다.
   - `B-6` (`SIL=0.10`)이 `k48`을 **`0.21875`**(`B-6b` 20열 **`0.2500`**)로 돌파했고, **`B-6 k48`이 순수 `T1 → T120` 제로샷 32판에서 최초 `4/32 (12.5%)` 자력 정복**을 달성했다!
   - 현재 Kaggle에서 `B-7` (`T1` 50%→80%) ∥ `B-7b` (20열 `k48` 50u→`T1` 50%) 본학습이 진행 중이며, 회수 직후 `VIC-Classic`·`VIC-Random`·`conquest` 대비 200시드 공식 `T1 → T120` A/B 통계 검증을 돌릴 때 승률·패배율·`fitness`와 `met`/`city`/`war_decl` 퍼널을 한 번에 비교할 수 있어야 한다.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/A55.md`, `docs/submissions/H63.md`
   - `rl/eval_compare.py`, `rl/run_gate.py` (`gate_t120`, `main`), `tests/rl/test_a55_ci_jobs_sil_t1.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a56_t1_eval_funnel_and_ratio.py tests/rl/test_a55_ci_jobs_sil_t1.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A56.md` 작성 후 `A56: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A56 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 20~40초, `pytest -q -m "not slow" tests/rl` 직렬 약 4~6분.
1. [P0 · `rl/eval_compare.py` 순수 `T1` 승패 분리 및 공개 퍼널 집계 추가 (기존 JSON·`eval.discovery_report` 100% 하위 호환)]
   - 각 정책(`VIC-Zero`, `--extra-checkpoints`, `VIC-Classic`, `VIC-Random` 등)의 에피소드 결과에 기존 필드를 그대로 유지하면서 아래 공개 요약 지표(`t1_diagnostics` 또는 동등한 깔끔한 하위 키)를 추가하고 콘솔 요약 표에도 함께 출력하세요:
     - **결과 분리 (`A55` 제안 반영)**: `win_rate` (수도 점령 승률), `loss_rate` (멸망 패배율), `timeout_rate` (시간 종료 비율), `fitness` (`win_rate - loss_rate`)
     - **공개 관측 퍼널 (FoW 엄수 — `obs`와 선택 행동만 참조)**: `met_rate` (에피소드 중 `obs["global"][19] > 0` 도달 비율), `enemy_city_sighted_rate` (`obs["cities"]`에 적 주요 문명 도시 최초 관측 비율), `enemy_capital_sighted_rate` (적 주요 문명 수도 최초 관측 비율), `declare_war_rate` (`ACT_DECLARE_WAR=93` 1회 이상 실행 비율), `move_rate` / `fortify_rate` / `pass_rate`.
   - `eval.discovery_report`가 생성된 JSON을 그대로 읽어 보고서를 정상 출력함을 회귀 테스트로 증명하세요.
2. [P0 · `rl/run_gate.py` `--t1-relay-ratio` 옵트인 (`t120_t1` 전용, 기본값 `0.50` 불변)]
   - `--t1-relay-ratio` (`type=float`, 기본 `None`, 허용 범위 `[0.0, 0.9]`)를 추가해 `--include-t1`과 함께 지정 시 `t120_t1` 단계의 `--relay-ratio`를 설정하세요(`--include-t1` 없이 지정하거나 범위 외/NaN이면 `parser.error` 거부; 미지정 시 기존 `A55` 기본값 `0.50` 및 드라이런 100% 불변).
   - `--t1-relay-ratio 0.0`일 때 `t120_t1` 단독 시작(`--start-from-step t120_t1`)에서는 릴레이 풀을 전혀 생성하지 않고 순수 `T1` 100% 파인튜닝 명령만 생성되도록 지원하세요.
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a56_t1_eval_funnel_and_ratio.py`)]
   - ① 기존 6종 드라이런 SHA-256 + `A55` 기본 `--include-t1` 드라이런 불변 확인 (Windows/Linux OS 무관 통과!)
   - ② `--t1-relay-ratio` (`0.20`, `0.0` 무풀 단독 시작, 범위/조합 거부) 검증
   - ③ `eval_compare` 신규 `win_rate`/`loss_rate`/`timeout_rate`/`fitness` 및 공개 퍼널(`met`, `city`, `cap`, `war_decl`, `move/fortify/pass`) 계산 정확성, `env.world` 미접근, `eval.discovery_report` 호환성 및 `worker_torch=[False]` 검증.
```
