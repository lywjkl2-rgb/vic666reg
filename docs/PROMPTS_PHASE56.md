# 56단계 작업 프롬프트 (docs/PROMPTS_PHASE56.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용)**:
> 1. **`[선행 자동 완료]`**: `S53`(#169) · `A53`(#170) · `H59`(#171) · `H60` PR은 이미 `main`에 자동 병합되었으며, Kaggle에서도 **`B-5` (`vic666-b5-v06ab1-seq`) ∥ `B-5b` (`vic666-b5b-v06b5-seq`)** 가 무브라우저 백그라운드로 병렬 실행 중(`RUNNING`)입니다.
> 2. **`[56단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S54` · 새 Claude Code 채팅창 · 병렬 1)**: 읽기 전용 **`k48` (`turns_before_capture=48`) 도달성·초기 조우(`met==0`) 분포 해부** + **`king T120` (`v0.6a+b1~b5 K=1`) 교사 풀 수율 사전 점검** (규칙·보상·마스크 변경 0건).
>    - **섹션 2 (`A54` · 새 Codex 채팅창 · 병렬 2)**: `rl/run_gate.py` `--preset gate_t120`에 옵트인 **`--include-k48`** 추가(`B-6` 브릿지 준비, 기본 해시 6종 100% 불변) + `rl/tactical_eval.py` 공개 관측 기반 **`pre-contact (met==0)` vs `met>=1` / `pre-war` 분리 성공률 집계**.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 원스톱으로 감사·자동 병합·Kaggle `B-5`/`B-5b` 회수 및 `B-6` 자동 투입까지 처리합니다.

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

## `[56단계 · 병렬 1 · 읽기 전용 k48 도달성·미조우 분포 해부 + king T120 수율 진단]` Claude (`S54`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 진단)** 담당이다. 이번 새 채팅에서는 과제 **`S54`** (읽기 전용 `k48` [`turns_before_capture=48`] 도달성·미조우 분포 해부 + `king T120` [`v0.6a+b1~b5 K=1`] 교사 풀 수율 사전 점검) 1건만 수행한다.
   - 기준 `main`: `S53`(#169)·`A53`(#170)·`H59`(#171)·`H60` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s54-k48-bridge-and-king-t120-anatomy`
   - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S54.md` (이번 과제는 읽기 전용 진단 보고서 중심이며, 재사용 가치가 있는 읽기 전용 진단 CLI/테스트만 최소 추가 가능)
   - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수 · 인간 정석 비주입(탐험·조우·병력 보상/마스크 조작 금지) · **시뮬레이터 규칙·보상·`action_mask`·`data/` 변경 0건** · 기본값/`deity 90/90` 지문 및 `v0.6a~b5` 해시 100% 불변.
3. 직전 맥락 요약:
   - `S53`(#169)에서 `T1 → k36` 핵심 병목이 궁수·내정이 아니라 **`탐험 → 첫 조우(met>=1) → 선전포고 합법화(action 93)`** 임을 규명했고, 편향 없는 연결 단계로 **`k48` (시작 중앙값 `~T13`)** 을 제안함(`bridge/classic_policy.py` 좌표 역전 건은 지문·풀 연속성을 위해 `H60`에서 기본 동결 결정).
   - 현재 Kaggle에서 `B-5`(`b1` 16열) ∥ `B-5b`(`b1~b5` 20열) `k16 → k24 → k36` 학습이 병렬 가동 중이며, 직후 `B-6`(`k36 → k48 → T1`) 및 `king T120` 확장을 설계해야 함.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/S53.md` (§2, §3), `docs/submissions/H60.md`
   - `sim/siege_anatomy.py` (또는 `sim/env.py` `V06_DEFAULTS`), `tests/sim/deity_fp.py`
5. 완료·제출 규칙:
   - L1 검증: `ruff check sim tests/sim` (코드 수정 시 `ruff format --check` 및 `python -m pytest -n 4 tests/sim`, 로컬 `-n 2`; 문서만 작성 시 변경 0건 확인 및 관련 빠른 스모크 1회)
   - `docs/submissions/S54.md` 작성 후 `S54: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S54 구현·분석 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 200~300시드 읽기 전용 시뮬레이션 약 3~6분 (`tests/sim` 실행 시 `-n 4` 클라우드 / `-n 2` 로컬).
1. [P0 · `prince T120` `k48` (및 `k56`/`k60` 비교) 스냅샷 풀 해부 (`b1 K=1` vs `b1~b5 K=1`)]
   - 200시드(필요 시 300시드) `conquest` 교사 궤적에서 `turns_before_capture = 36, 48, 56` 스냅샷을 추출할 때 다음 공개 상태 분포를 정량 비교하세요:
     - ① 유효 스냅샷 수율(128개 훈련 풀 확보에 필요한 최소 `--max-seeds` 예산), ② 시작 턴 중앙값·IQR 및 **`T1` 미개척(`cities==0`, 개척자 보유) 스냅샷 포함 비율**, ③ **`시작 시 미조우(met==0)` 비율**, ④ **`시작 시 전쟁 전(at_war==0)` 비율**, ⑤ 평균 도시·전투 유닛·공성 망치·탐험 타일 수.
   - `B-6`에서 **(A안) `k48 (80/20 k36)` 단독 돌파 후 `T1` 혼합** vs **(B안) `k48` 스냅샷 자체가 이미 `T1~T15` 미조우 구간을 충분히 덮는지** 를 5줄 이내로 판정해 주세요(규칙/보상 개입 제안 금지).
2. [P1 · `king T120` (`v0.6a+b1 K=1` 및 `v0.6a+b1~b5 K=1`) 교사 도달률 사전 점검]
   - 동일 200시드에서 난이도만 `king` (`--max-turns 120`)으로 올렸을 때 `conquest` 교사의 `T120` 내 첫 수도 점령 성공률, 점령 턴 분포, `k8/k16/k24/k36/k48` 유효 풀 수율 및 `128`개 풀 생성용 권장 `--max-seeds` 배수를 표로 제시하세요(`king`에서 `ai_noncapital_walls` 유무 차이가 크면 함께 보고).
3. [P1 · 불변성 확인]
   - 시뮬레이터 코드·데이터 무변경(`git diff sim/ data/` 0건, 또는 읽기 전용 보조 도구만 추가 시 기존 해시·`deity_fp` 100% 불변)을 명시하세요.
```

---

## `[56단계 · 병렬 2 · gate_t120 옵트인 --include-k48 + tactical_eval 미조우(met==0) 분리 진단]` 6.3 아스트라 (`A54`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A54`** (`rl/run_gate.py` `gate_t120` 옵트인 `--include-k48` 확장 + `rl/tactical_eval.py` 공개 관측 `met==0` / `at_war==0` 서브그룹 분리 집계) 1건만 수행한다.
   - 기준 `main`: `S53`(#169)·`A53`(#170)·`H59`(#171)·`H60` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a54-k48-optin-and-contact-split-eval`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A54.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수(서브그룹 분류는 반드시 공개 관측 텐서 `obs["global"]`만 사용, 내부 `env.world` 접근 금지!) · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB) · **`Gate-F/G/H/I` 4종 + `A53` 기본 `gate_t120` 2종 드라이런 SHA-256 총 6종 100% 불변**.
3. 직전 맥락 요약:
   - `A53`(#170) `gate_t120`(`k8→k16→k24→k36`)이 병합되었고, 현재 Kaggle에서 `B-5`(`b1`)·`B-5b`(`b1~b5` 20열)가 병렬 실행 중이다.
   - `S53`(#169) 진단 결과: `k36` 스냅샷의 27~30%는 **조우 전(`met==0`)**, 62~64%는 **선전포고 전(`at_war==0`)** 에 시작하며, `T1` 최종 연결(`B-6`)의 편향 없는 징검다리는 **`k48` (`turns_before_capture=48`, 시작 중앙값 `~T13`)** 이다.
   - `B-5` 회수 즉시 ① `b5_k36.pt`가 `met==0` 스냅샷에서도 스스로 탐험·선전포고·정복하는지 X-Ray로 분리 측정하고, ② 단일 명령으로 `t120_k48` 단계를 이어 돌릴 수 있어야 한다.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/A53.md`, `docs/submissions/S53.md` (§2.7, §5.3), `docs/submissions/H60.md`
   - `rl/run_gate.py` (`gate_t120`, `countdown_gate`, `main`), `rl/tactical_eval.py`, `tests/rl/test_a53_gate_t120.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a54_k48_and_contact_split.py tests/rl/test_a53_gate_t120.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed; 신규 slow 테스트가 있으면 포함 확인)
   - `docs/submissions/A54.md` 작성 후 `A54: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A54 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 20~40초, `pytest -q -m "not slow" tests/rl` 직렬 약 3~5분.
1. [P0 · `rl/run_gate.py` 옵트인 `--include-k48` (`gate_t120` 전용 확장)]
   - 기본값(`--include-k48` 미지정)에서는 `Gate-F/G/H/I` 4종 및 `A53`의 `gate_t120` (`b1`, `b1~b5 20열`) 드라이런 stdout SHA-256 **총 6종이 1바이트도 바뀌지 않아야 합니다.**
   - `--preset gate_t120 --include-k48` 지정 시(`gate_t120` 외 프리셋에서 지정하면 `parser.error` 거부):
     - `tr`/`va` `capture_countdown` 풀을 `--turns-before-capture 8,16,24,36,48`로 생성하고 탐색 예산 `cd_budget`을 `max(1500, n * 30)`으로 상향합니다(`S53` 기준 200시드당 `k48` ~52판 수율 반영).
     - 기존 `k8 → k16 → k24 → k36` 뒤에 5번째 PPO 단계 **`t120_k48`** (`80/20 k48+k36`, `--relay-max-turns 96`, `--relay-ratio 1.0`, `gate >= 0.15`)을 추가합니다.
     - `--start-from-step t120_k48 --init-weights <b5_k36.pt>`로 `k48` 단계만 단독 시작(누락 풀 자동 준비 포함)하는 경로가 동작해야 합니다.
2. [P0 · `rl/tactical_eval.py` 공개 관측 기반 초기 상태 서브그룹(`pre_contact` / `post_contact` / `pre_war`) 분리 집계]
   - 각 평가 에피소드의 **리셋 직후 첫 공개 관측(`obs["global"]`)** 만 읽어(내부 시뮬레이터 `world` 참조 절대 금지):
     - `met_at_start = obs["global"][19] > 0.0` (`pre_contact`: `False`, `post_contact`: `True`)
     - `war_at_start = obs["global"][24] > 0.0` (`pre_war`: `False`, `at_war`: `True`)
   - 기존 전체 집계 출력/JSON 필드를 100% 유지하면서, 결과 JSON(및 요약 표/콘솔 출력)에 `subgroups` (`pre_contact`, `post_contact`, `pre_war`, `at_war`: 표본 수 `n`, 정복/승리 수 및 비율, 선전포고 실행 판 비율, `move%`/`fortify%`/`pass%`)를 추가하세요.
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a54_k48_and_contact_split.py`)]
   - ① 기존 6종 드라이런 SHA-256(`F`, `G`, `H`, `I`, `T120 b1`, `T120 b1~b5 20열`) 불변 검증
   - ② `--include-k48` 드라이런(`8,16,24,36,48`, `--max-seeds`, `--relay-max-turns 96`, `--stop-best-fitness 0.15`, `--start-from-step t120_k48` 풀 준비 및 비호환 프리셋 거부) 검증
   - ③ `tactical_eval` 서브그룹(`pre_contact` vs `post_contact`, `pre_war` vs `at_war`) 분리 집계가 전체 합계(`n`, 승리 수)와 정확히 일치하고 비공개 상태를 읽지 않음을 검증하세요.
```
