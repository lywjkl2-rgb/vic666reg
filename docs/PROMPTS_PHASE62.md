# 62단계 작업 프롬프트 (docs/PROMPTS_PHASE62.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용)**:
> 1. **`[선행 자동 완료]`**: `A59`(#189)·`S59`(#190)·`H67`이 모두 `main`에 자동 병합되었습니다. `B-10` 128시드에서 **무승부 페널티(`-0.25`)가 `PASS 32.5% → 10.7%` 격감 + 적 도시 발견 `55.5% → 71.9%` 복구 + 생존 `93.0%` 유지**를 입증한 동시에, **`A58` 전쟁 개시 주체 지표로 결정적 병목이 규명**되었습니다: **우리 모델(`b9_t1` `15/128`, `b10_best` `13/128`)은 AI 선포 전쟁 승수에서 이미 교사(`VIC-Classic-Conquest` `15/128`)와 동급(`15 == 15`)이며, 교사(`49/128`)와의 격차 100%가 '플레이어 자발 선전포고 승리(`pWarW`: 0 vs 34)'에서 발생합니다!** 현재 Kaggle에서 **`B-11` (`prince b1` · `draw_penalty -0.40` · `A59` 선정·`best_conquest.pt` · `relay 0.30→0.00`) ∥ `B-11b` (`S59` 1순위 권고 `prince b1~b5` 풀규칙 + `18u+20c` · `b9_t1` 무손실 출발 · `A59` 선정)** 가 가동 중입니다.
> 2. **`[62단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S60` · 새 Claude Code 채팅창 · 병렬 1)**: 읽기 전용 **평화→개전(`pre-war`) 기회 진단**(`sim/t1_anatomy.py`에 "병력 준비 완료 상태에서 선포 안 한 평화 턴 / 행동 `93` 합법·확률 분포" 추가) + **`king T120 b1` 릴레이 풀 수확률 사전 진단**(규칙·보상·마스크·`data/` 변경 0건).
>    - **섹션 2 (`A60` · 새 Codex 채팅창 · 병렬 2)**: `pWarW = 0 vs 34` 병목을 정면 돌파하는 **인간 공략 비주입 순수 상태 커리큘럼 `rl/relay.py --target pre_war_countdown`** (승리 판의 개전 직전 평화 상태 스냅샷만 저장, 행동 모방 0%!) + `rl/run_gate.py` 연동.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 일괄 `intake` → 감사 → 일괄 `ship`으로 최소한의 승인만으로 `B-12` (`pre_war_countdown` 혼합으로 `pWarW` 첫 개척!) 투입까지 완료합니다.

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

## `[62단계 · 병렬 1 · 평화→개전(pre-war) 기회 진단 + king T120 풀 수확률 진단]` Claude (`S60`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S60`** (`sim/t1_anatomy.py`에 읽기 전용 평화→개전 기회·행동 `93` 확률 진단 추가 + `b9_t1`/`b10_best` 평화 병목 해부 및 `king T120 b1` 릴레이 풀 수확률 사전 측정) 1건만 수행한다.
   - 기준 `main`: `A59`(#189)·`S59`(#190)·`H67` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s60-prewar-opportunity-and-king-pool-diag`
   - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S60.md`
   - 수정 금지: `data/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **시뮬레이터 규칙·관측·보상·`action_mask`·`data/` 변경 0건** (`sim/env.py`·`sim/world.py` 무수정, `deity 90/90` 및 `v0.6a~b5` 해시 100% 불변).
   - 공개 정보(FoW) 엄수: 재생 중 정책에는 `obs`만 전달, 출력 JSON은 비공개 키 0건(`check_public` 통과).
   - `sim/t1_anatomy.py` 최상단 `torch`/`rl` 미임포트 유지.
3. 직전 맥락 요약:
   - `B-10` 128시드에서 `A58` 전쟁 개시 주체 분리를 측정한 결과, `VIC-Classic-Conquest`가 `pWarW=34 / aWarW=15 (49/128)`인 반면 `b9_t1`은 `pWarW=0 / aWarW=15 (15/128)`, `b10_best`는 `pWarW=0 / aWarW=13 (13/128)`임이 드러남! 즉 **AI가 선포한 전쟁은 이미 교사와 동급(`15==15`)이고, 남은 격차 100%가 자발 선전포고(`action 93`) 부재(`0 vs 34`)** 임.
   - 동시에 `A60`이 `rl/relay.py`에 개전 직전 평화 상태 스냅샷 풀(`--target pre_war_countdown`)을 구현 중이므로, `S60`은 `b9_t1`·`b10_best`가 평화 상태에서 얼마나 자주 공격 준비가 되어 있는데도 `93`을 안 누르는지(및 그때 모델의 `P(action 93)`이 얼마인지) 정량 측정해 `B-12` 설계 근거를 제공해야 함.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S59.md`, `docs/submissions/H67.md`
   - `sim/t1_anatomy.py`, `tests/sim/test_s59_anatomy_labels_and_loyalty.py`
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` · 수정/신규 파일 `ruff format --check` (위반 0건)
   - `python -m pytest -q -m "not slow" tests/sim/test_s58_t1_anatomy.py tests/sim/test_s59_anatomy_labels_and_loyalty.py tests/sim/test_s60_prewar_diag.py` (0 failed, `sim/env.py`·`sim/world.py`·`data/` 무변경 확인!)
   - `docs/submissions/S60.md` 작성 후 `S60: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S60 구현 및 진단 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 구현 + L1 테스트 ~2~3분, 32~64시드 진단 ~2~4분(`--jobs 4` 또는 로컬 `--jobs 2`).
1. [P0 · `sim/t1_anatomy.py` 평화→개전 기회 진단 지표 추가 (기존 JSON 스키마 100% 하위 호환)]
   - 공개 집계(`summary.pre_war` 등)에 아래 항목을 추가하세요(`check_public` 통과, `state_hash()` 불변):
     - `declare_war_legal_decisions`: `PH_CITY`에서 행동 `93` (`A_DECLARE_WAR`)이 합법이었던 결정 수
     - `peace_ready_episodes` / `peace_ready_decisions`: 평화 중(`at_war == False`)이면서 **알려진 비전쟁 주요 문명 도시 5칸 이내에 아군 전투 유닛이 4기 이상** 모인 상태에서 행동 `93`이 합법이었던 판수 및 결정 수
     - `declare_war_chosen_when_ready`: 위 `peace_ready` 결정에서 실제 `93`을 선택한 횟수
     - (체크포인트 실행 시) `declare_war_prob_when_legal_mean`, `declare_war_prob_when_ready_mean`, `declare_war_prob_when_ready_max`: 모델 `softmax(logits)[93]`의 평균·최댓값 (교사/랜덤 정책에서는 `null`).
   - `--render-from` 표에 `평화 준비 기회 (판/결정)` 및 `준비 시 93 선택 / 평균 확률` 2줄을 표시하세요(구형 JSON에서는 `—`로 안전 폴백).
2. [P0 · 읽기 전용 진단 2건 (`docs/submissions/S60.md` 보고)]
   - **진단 A (`prince b1`, 32~64시드 `200000..`, `VICClassicConquestPolicy` · `b9_t1` · `b10_best`)**: `b9_t1`과 `b10_best`가 평화 준비 상태에서 `93`을 놓치는 판이 실제로 몇 판인지, 그때 `P(action 93)`이 `0.001` 수준으로 눌려 있는지 실측 보고 + **`B-12` `pre_war_countdown` 커리큘럼 도입 타당성 판정**.
   - **진단 B (`king T120 b1`, 교사 `VICClassicConquestPolicy`, 시드 `4700000..` 중 256~512판 스캔)**: `king` 난이도에서 `capture_countdown` (`k16/k24/k36/k48`) 및 개전 직전 평화 상태(`pre_war` 4~8턴 전)의 **시드당 수확률(%)과 128스냅샷 확보에 필요한 예상 `max_seeds`·소요 시간**을 측정해 `king` 풀 설계 수치를 제공하세요.
3. [P1 · L1 테스트 (`tests/sim/test_s60_prewar_diag.py`)]
   - ① `pre_war` 지표 정확성(평화 준비 판·`93` 합법·선택·확률 집계, `torch` 미임포트, 구형 `S58`/`S59` JSON `--render-from` 하위 호환), ② `check_public` 통과 및 `state_hash()` 불변, ③ `sim/env.py`·`sim/world.py`·`data/` 무변경 확인.
```

---

## `[62단계 · 병렬 2 · 순수 상태 개전 직전 커리큘럼(--target pre_war_countdown)]` 6.3 아스트라 (`A60`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·릴레이 커리큘럼)** 담당이다. 이번 새 채팅에서는 과제 **`A60`** (`pWarW = 0 vs 34` 병목 해소용 순수 게임 상태 커리큘럼 `rl/relay.py --target pre_war_countdown` + `rl/run_gate.py` 연동) 1건만 수행한다.
   - 기준 `main`: `A59`(#189)·`S59`(#190)·`H67` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a60-prewar-countdown-relay-target`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A60.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **인간 정석 비주입(Anti-Bias) 엄수**: `rl/relay.py`의 기존 철학(`"No policy actions are saved."`)을 100% 준수해 **오직 평화 상태 스냅샷만 저장**하며, 교사 행동 모방·행동 `93` 강제 마스크·선전포고 대리 보상을 절대 넣지 말 것!
   - 공개 정보(FoW) 엄수 · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB).
   - **100% 하위 호환**: 기존 `--target {era,siege_contact,capture_countdown}` 및 **7종 드라이런 SHA-256 (`F/G/H/I`, `T120 b1`, `T120 b1~b5`, `A55 T1`)이 1바이트도 바뀌지 않아야 함**.
   - Ubuntu/Windows CI (`tests/rl`) 100% 통과.
3. 직전 맥락 요약:
   - `B-10` 128시드(`A58` 전쟁 개시 주체 지표)에서 충격적인 사실이 규명됨: `VIC-Classic-Conquest`는 `pWarW=34 / aWarW=15 (49/128)`인데, `b9_t1`은 `pWarW=0 / aWarW=15 (15/128)`, `b10_best`는 `pWarW=0 / aWarW=13 (13/128)`. 즉 **AI가 선포한 전쟁은 이미 교사와 동급(`15==15`)이고, 격차 100%가 자발 선포(`action 93`) 부재**에서 옴.
   - 근본 원인: 기존 `capture_countdown` (`k8..k48`) 스냅샷은 거의 전부 **이미 전쟁 중인 상태(`at_war=True`)** 에서 시작하므로 PPO가 평화 상태에서 "병력이 모였을 때 `93`을 눌러 개전하면 +1.0, 안 누르면 -0.40"을 짧은 구간에서 학습할 기회가 없었음!
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/A59.md`, `docs/submissions/H67.md`
   - `rl/relay.py` (`capture_countdown` 구현·`--jobs` 병렬화·스냅샷 메타데이터), `rl/ppo.py` (`relay_pool` 로딩·메타데이터 검증), `rl/run_gate.py`, `tests/rl/test_a52_parallel_relay_and_b5.py` (또는 기존 `capture_countdown` 테스트)
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a60_prewar_countdown.py tests/rl/test_a59_eval_score_and_best_conquest.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A60.md` 작성 후 `A60: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A60 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 25~45초, `pytest -q -m "not slow" tests/rl` 직렬 약 5~7분.
1. [P0 · `rl/relay.py` 옵트인 `--target pre_war_countdown` (순수 상태 스냅샷 전용)]
   - `--target` 선택지에 `"pre_war_countdown"` 추가 (`--turns-before-war` 또는 기존 `--turns-before-capture` 재사용 — 혼동 없도록 `--turns-before-war` [기본 `"1,4,8"`, 양의 정수 목록, `--output-prefix`로 `<prefix>_pw{k}.jsonl` 저장] 추가를 권장).
   - **수집 조건 (100% 공개 결과 기반, 행동 미저장)**:
     - 정복 승리(`conquest_won(metrics) == True`)로 끝난 에피소드 중, **플레이어가 직접 선전포고(`action == 93`)하여 승리한 전쟁의 개시 턴 $T_{\text{war}}$** 를 찾고(공개 관측 `obs["global"][24]` 및 행동 `93` 기록으로 추적; 만약 `k`턴 전 스냅샷 시점 $T_{\text{snap}} = T_{\text{war}} - k \ge 1$에서 **플레이어가 현재 어떤 주요 문명과도 전쟁 중이 아닌 평화 상태(`obs["global"][24] == 0.0`)** 이고 **알려진 외국 주요 도시가 1개 이상(`enemy_city_sighted`)** 인 경우에만 채택!).
     - 저장되는 JSONL 레코드는 기존 `capture_countdown`과 동일한 안전한 스냅샷 포맷(`turns_before_war: k` 메타 추가, 행동/정책/내부 누출 0건)을 사용하며, **`--jobs 1..64` 병렬 생성 결정론성(오름차순 시드 동일 출력, 워커 내 `torch` 미임포트)** 을 보장하세요!
2. [P0 · `rl/ppo.py` 다중 풀 혼합 호환성 검증]
   - `rl/ppo.py --relay-pool <pw4.jsonl>,<cd36.jsonl> --relay-pool-weights 0.60,0.40 --relay-ratio 0.50 --relay-ratio-end 0.15`처럼 **`pre_war_countdown` 풀과 기존 `capture_countdown` 풀 + 순수 `T1`을 자유롭게 혼합**할 수 있는지 확인하고, 필요 시 `relay_pool_modes` 메타데이터 처리(`pre_war_countdown` 인식)를 보강하세요.
   - `train.jsonl`에 풀별 정복 횟수(`rollout_pool_conquests`)가 기존처럼 깔끔히 기록되는지 확인하세요.
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a60_prewar_countdown.py`)]
   - ① 실제 `Civ6EraEnv` (`prince b1 T120`, `conquest` 정책)로 `pre_war_countdown` 소규모 생성(`--size 2 --turns-before-war 1,4 --jobs 2`) 검증: 저장된 모든 스냅샷이 **로드 시점에 `obs["global"][24] == 0.0` (평화!) + 알려진 외국 도시 ≥ 1** 임을 확인하고 `--jobs 1` vs `--jobs 2` 바이트 결정론성 검증,
   - ② 생성된 `pre_war_countdown` 풀 + `capture_countdown` 풀을 함께 `rl/ppo.py` (`--mode conquest_draw_penalty --eval-score-mode draw_penalty --save-best-conquest`)에 1업데이트 학습·재개 스모크(`worker_torch=[False]`),
   - ③ `worker_torch=[False]`, RTX 3050 메모리 예산, **기존 7종 드라이런 SHA-256 100% 불변** 확인.
```
