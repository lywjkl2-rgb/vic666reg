# 61단계 작업 프롬프트 (docs/PROMPTS_PHASE61.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용)**:
> 1. **`[선행 자동 완료]`**: `A58`(#186)·`S58`(#187)·`H66`이 모두 `main`에 자동 병합되었습니다. `B-9` 128시드 held-out 결과에서 **`b9_best`가 사상 최초 양수 피트니스 `+0.0547` (`15/128 = 11.7%`, 생존 `93.8%`, `b6_k48` 대비 `+0.1328`, $p=0.023$ ✅)** 을 달성했고, `S58` 해부로 **`18u+20c`(`B-9b`)의 비상대 도시 행군 오차가 `17.1% → 8.3%`로 절반 이상 격감 + 3칸 이내 접근 `58.2%` 최고치**를 확인하는 동시에 **"거북이 PASS 함정 (`yield_gap` + 조기 저온 + `best_ppo` 동점 덮어쓰기)"** 2대 원인을 규명했습니다. 현재 Kaggle에서 **`B-10` (16열 `b9_t1` 출발) ∥ `B-10b` (`18u+20c` `b6_k48` 출발)** — 양쪽 모두 **거북이 차단(`--mode conquest_draw_penalty -0.25`) + `A58` 연속 선형 어닐링(`temp 1.0→0.7`, `relay 0.50→0.20`)** — 128시드 평가 + `S58` 해부 자동 파이프라인이 가동 중입니다.
> 2. **`[61단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S59` · 새 Claude Code 채팅창 · 병렬 1)**: `sim/t1_anatomy.py` 다중 체크포인트 라벨 개선(`--label` + 상위 폴더명 자동 표기) 및 **읽기 전용 `loyalty` 상실 원인 + `king T120` (`b1` vs `b1~b5`, `ai_noncapital_walls`) 정밀 진단**(규칙·보상·마스크·`data/` 변경 0건).
>    - **섹션 2 (`A59` · 새 Codex 채팅창 · 병렬 2)**: `B-9b`에서 규명된 **"5% 거북이가 16% 정복자를 덮어쓰는 `best_ppo` 선정 함정"** 근본 해소 — 옵트인 `--eval-score-mode {sparse,draw_penalty}` + `--save-best-conquest` (`best_conquest.pt`) 구현.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 원스톱(`intake` → 감사 → `ship`)으로 회수·병합·다음 단계 투입까지 최소 승인 횟수로 처리합니다.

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

## `[61단계 · 병렬 1 · t1_anatomy 라벨 개선 + loyalty 상실·king T120 읽기 전용 진단]` Claude (`S59`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S59`** (`sim/t1_anatomy.py` 다중 체크포인트 라벨 구분 보강 + `loyalty` 30도시 상실 원인 및 `king T120` `b1` 대 `b1~b5` 읽기 전용 진단) 1건만 수행한다.
   - 기준 `main`: `A58`(#186)·`S58`(#187)·`H66` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s59-anatomy-labels-loyalty-and-king-diag`
   - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S59.md`
   - 수정 금지: `data/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **시뮬레이터 규칙·관측·보상·`action_mask`·`data/` 변경 0건** (`sim/env.py`·`sim/world.py` 무수정, `deity 90/90` 및 `v0.6a~b5` 해시 100% 불변).
   - 공개 정보(FoW) 엄수: 재생 중 정책 입력은 `obs` 전용, 출력 JSON은 비공개 키 0건(`check_public` 통과).
   - `sim/t1_anatomy.py` 최상단 `torch`/`rl` 미임포트 유지.
3. 직전 맥락 요약:
   - `S58`(#187) `sim/t1_anatomy.py`로 `B-6`·`B-9`·`B-9b` 실가중치 3종을 해부한 결과, `18u+20c`(`B-9b`)의 비상대 도시 행군이 `17.1% → 8.3%`로 절반 이상 격감하고 3칸 이내 접근이 `58.2%`로 개선됨을 실증함. 다만 세 파일 모두 파일명이 `best_ppo.pt`여서 `--render-from` 표 머리글이 동일하게 찍히는 작은 불편이 있었음.
   - `S58`에서 `b6_k48`이 `b1` 14승 → `b1~b5` 9승으로 줄며 충성도로 30도시를 잃었고 `loyalty`만 끄면 13승으로 복구됨을 발견했고, `prince`에서는 `ai_noncapital_walls`가 0회 발동이었음. `B-11`에서 `v0.6b5` 또는 `king T120`으로 확장하기 전에 두 가지 원인을 정확히 짚어야 함.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S58.md`, `docs/submissions/H66.md`
   - `sim/t1_anatomy.py`, `tests/sim/test_s58_t1_anatomy.py`
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` · 신규/수정 파일 `ruff format --check` (위반 0건)
   - `python -m pytest -q -m "not slow" tests/sim/test_s58_t1_anatomy.py tests/sim/test_s59_anatomy_labels_and_loyalty.py` (0 failed, `sim/env.py`·`sim/world.py`·`data/` 무변경 확인!)
   - `docs/submissions/S59.md` 작성 후 `S59: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S59 구현 및 진단 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 구현 + L1 테스트 ~2~3분, `king T120` 32시드 + `loyalty` 분해 진단 ~3~5분(`--jobs 4` 또는 로컬 `--jobs 2`).
1. [P0 · `sim/t1_anatomy.py` 다중 체크포인트 라벨 구분 및 `loyalty` 상실 유형 집계]
   - `--label TEXT` 옵션을 추가하고, `--label` 미지정 시 체크포인트 파일명이 `best_ppo.pt`/`latest.pt`처럼 일반명일 경우 `<상위폴더명>/<파일명>`(또는 깔끔한 run_dir 축약명)을 기본 라벨로 써 `--render-from a.json b.json c.json` 표에서 열 구분이 즉시 되도록 개선하세요(기존 JSON 스키마 100% 하위 호환!).
   - `b5`(`loyalty=True`) 실행 시 충성도로 잃은 도시의 원인 분해 카운터(예: `loyalty_lost_captured_noncapital`, `loyalty_lost_captured_capital`, `loyalty_lost_own_settled`, 및 상실 시점 주둔 유닛 유무 `garrisoned` / `ungarrisoned`)를 공개 집계 JSON(`check_public` 통과)에 추가하세요.
2. [P0 · 읽기 전용 진단 2건 (`docs/submissions/S59.md` 보고)]
   - **진단 A (`prince b1~b5`, 32~64시드 `200000..`, `VICClassicConquestPolicy` 및 로컬/동기화 가용 시 `b9_t1` 또는 `b6_k48`)**: 충성도 상실 도시가 주로 **점령 직후 비수도 무주둔 도시**인지, **1도시 압력 부족** 때문인지, 실제 승리 실패(5판 낙차)로 이어지는 경로를 분해 보고.
   - **진단 B (`king T120`, 32시드 `200000..200031`, `VICClassicConquestPolicy`, `b1` vs `b1~b5`)**: `king` 난이도에서 `ai_noncapital_walls`가 실제로 몇 번 발동하는지, 성벽 있는 비수도/수도 공격 비중·승률·패배율·`b2~b5` 낙차를 측정하고 **`B-11` (`king T120` vs `prince b1~b5`) 우선순위 권고**를 제시하세요.
3. [P1 · L1 테스트 (`tests/sim/test_s59_anatomy_labels_and_loyalty.py`)]
   - ① `--label` 지정 및 `best_ppo.pt` 상위폴더명 자동 구분 + `--render-from` 표 출력 확인, ② `loyalty` 상실 유형 분해(점령 비수도/주둔 여부) 및 `check_public` 통과·`state_hash()` 불변 검증, ③ `sim.t1_anatomy` 임포트 시 `torch` 미로드 및 기존 `test_s58_t1_anatomy.py` 전체 통과 확인.
```

---

## `[61단계 · 병렬 2 · 거북이 덮어쓰기 방지(--eval-score-mode draw_penalty) + --save-best-conquest]` 6.3 아스트라 (`A59`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A59`** (`B-9b`에서 규명된 `best_ppo.pt` 거북이 덮어쓰기 함정 해소: 옵트인 `--eval-score-mode {sparse,draw_penalty}` + `--save-best-conquest`) 1건만 수행한다.
   - 기준 `main`: `A58`(#186)·`S58`(#187)·`H66` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a59-eval-score-mode-and-best-conquest`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A59.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - 공개 정보(FoW) 엄수 · 인간 정석 비주입(순수 게임 결과 기반 평가만 사용) · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB).
   - **100% 하위 호환**: `--eval-score-mode` 기본값은 `"sparse"`, `--save-best-conquest` 기본값은 `False`로 두어 미지정 시 기존 동작·`train.jsonl`·**7종 드라이런 SHA-256 (`F/G/H/I`, `T120 b1`, `T120 b1~b5`, `A55 T1`)이 1바이트도 바뀌지 않아야 함**.
   - Ubuntu/Windows CI (`tests/rl`) 100% 통과.
3. 직전 맥락 요약:
   - `B-9` 128시드에서 `b9_best`가 `+0.0547` (`15/128`, 생존 `93.8%`, `b6_k48` 대비 $p=0.023$ ✅) 신기록을 세웠고, `S58` 해부에서 `B-9b` (`18u+20c`)의 비상대 도시 행군 오차가 `17.1% → 8.3%`로 절반 이상 격감함.
   - 그러나 `B-9b` 학습 중 `u10`에서 `fit=0.000, surv=0.84, conq=0.16` (정복 16%)을 기록했는데도, `u50`에서 `fit=0.000, surv=0.95, conq=0.05` (정복 5%, `pass 46.4%` 거북이)가 `eval_tie` 동점 규칙으로 `best_ppo.pt`를 덮어써 버린 치명적 선정 함정이 발견됨! 현재 `B-10` ∥ `B-10b`는 훈련에 `--mode conquest_draw_penalty -0.25`를 켰지만 `evaluate()` 선정 점수 자체는 여전히 `sparse` (`win - loss`) 고정이라 `0승 0패` 거북이가 `14승 17패` 정복자를 이길 수 있음.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/A58.md`, `docs/submissions/H66.md`
   - `rl/ppo.py` (`evaluate`, `evaluate_candidate`, `train`, `main`), `rl/rewards.py` (`terminal`), `rl/run_gate.py`, `tests/rl/test_a58_annealing_and_war_metrics.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a59_eval_score_and_best_conquest.py tests/rl/test_a58_annealing_and_war_metrics.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A59.md` 작성 후 `A59: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A59 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 20~40초, `pytest -q -m "not slow" tests/rl` 직렬 약 5~7분.
1. [P0 · PPO·Gate 옵트인 `--eval-score-mode {sparse,draw_penalty}` (기본 `"sparse"`)]
   - `rl/ppo.py` (및 `rl/run_gate.py` 패스스루, 기본 `"sparse"`는 드라이런 CLI에서 생략해 SHA-256 100% 불변!):
     - `--eval-score-mode draw_penalty`는 `--mode conquest_draw_penalty`와 함께만 허용(그 외 `ValueError`).
     - `evaluate()`에서 `eval_score_mode == "draw_penalty"`일 때 반환 점수 `score`를 `terminal(m, "conquest_draw_penalty", draw_penalty=draw_penalty)` 평균으로 계산해, **시간 종료(거북이)가 `-0.25`로 감점되고 정복 승리가 `+1.0`으로 강하게 우대**되도록 합니다(예: `0%승/0%패` 거북이 `-0.25` < `16%승/16%패` 정복자 `-0.17` < `20%승/6%패` 챔피언 `-0.045`).
     - 또한 `draw_penalty` 평가 모드에서는 `train.jsonl`에 기존 `fitness`(=선택 점수)와 함께 참고용 `eval_sparse_fitness`(`win - loss`) 및 `eval_score_mode`를 기록하고, 동점 시 `eval_tie` 대신 `(conquest_rate, survival_rate, eval_tie)` 순으로 우대하며, `--resume` 시 `eval_score_mode` 불일치를 거부하세요.
2. [P0 · 옵트인 `--save-best-conquest` (기본 `False`)]
   - `rl/ppo.py` (및 `rl/run_gate.py` 패스스루): `--save-best-conquest` 지정 시 평가마다 `(conquest_rate, survival_rate)`가 신기록(또는 동률 시 최신)을 경신하면 `out / "best_conquest.pt"`를 별도 저장하고 `train.jsonl`에 `best_conquest_rate`, `best_conquest_iteration`을 기록하세요(`--resume` 시 이전 기록 이어받기, 기본 `False` 시 파일·로그 키 0건 변경).
   - `rl/eval_compare.py`의 `--ppo-checkpoint` 선택지에 `"best_conquest.pt"`를 허용하거나 `--extra-checkpoints`로 `best_conquest.pt`가 문제없이 로드되는지 확인하세요(기존 `"latest.pt"` 기본값 100% 불변!).
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a59_eval_score_and_best_conquest.py`)]
   - ① `--eval-score-mode draw_penalty`에서 `16%승/16%패`가 `0%승/0%패` 거북이 및 `5%승/5%패`보다 엄격히 높은 점수를 받아 `best_ppo.pt`로 보존됨을 검증, ② `--mode sparse`와 `--eval-score-mode draw_penalty` 조합 거부 및 `--resume` 불일치 거부 검증, ③ `--save-best-conquest`로 `best_conquest.pt` 저장·재개·로드 검증, ④ `worker_torch=[False]`, RTX 3050 예산, 기존 7종 드라이런 SHA-256 100% 불변 확인.
```
