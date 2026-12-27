# 60단계 작업 프롬프트 (docs/PROMPTS_PHASE60.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용)**:
> 1. **`[선행 자동 완료]`**: `A57`(#183)·`S57`(#184)·`H65`가 모두 `main`에 자동 병합되어 **`CONTRACT v0.7`** (`obs_units_columns=18`, `--rollout-temperature`, 종료 프레임 제외 필터)이 확정되었습니다. 또한 `B-8` 64시드 `T1` 신기록(`+0.141 / conq 20% / surv 94%`) 검증 및 `kaggle_runner` `try...finally` 패킹·`seed-start 200000` 하드닝을 마치고, 현재 Kaggle에서 **`B-9` (16열 + `rollout-temp 0.7`) ∥ `B-9b` (18열 유닛 + 20열 도시 + `rollout-temp 0.7`)** 128시드 자동 비교가 가동 중입니다.
> 2. **`[60단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S58` · 새 Claude Code 채팅창 · 병렬 1)**: 읽기 전용 `CONTRACT v0.7` (`16/18`열 유닛 · `16/20`열 도시 · `b1` vs `b1~b5`) `T1` 궤적 해부 도구 **`sim/t1_anatomy.py`** 구축 + `b1` 대 `b1~b5` 실패 원인 기준선 진단(규칙·보상·마스크·`data/` 변경 0건).
>    - **섹션 2 (`A58` · 새 Codex 채팅창 · 병렬 2)**: `B-10` 순수 `T1` 완주 및 `v0.6b5` 대비 옵트인 **연속 선형 어닐링(`--rollout-temperature-end`, `--relay-ratio-end`)** + `eval_compare` **전쟁 개시 주체별 승률(`S56 §6`)** & `18u+20c` 전략 카드 호환성 완성.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 원스톱으로 감사·자동 병합·`B-9`/`B-9b` 회수 및 `S58` 해부·`B-10` 투입까지 한 번에 진행합니다.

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

## `[60단계 · 병렬 1 · 읽기 전용 v0.7 T1 궤적 해부기 + b1 vs b1~b5 실패 진단]` Claude (`S58`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S58`** (읽기 전용 `CONTRACT v0.7` `T1` 궤적 해부 도구 `sim/t1_anatomy.py` 구축 + `b1` 대 `b1~b5` 실패 요인 기준선 진단) 1건만 수행한다.
   - 기준 `main`: `A57`(#183)·`S57`(#184)·`H65` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s58-v07-t1-anatomy-tool-and-b5-diag`
   - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S58.md`
   - 수정 금지: `data/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **시뮬레이터 규칙·관측·보상·`action_mask`·`data/` 변경 0건** (`sim/env.py`·`sim/world.py` 무수정, `deity 90/90` 지문 및 `v0.6a~b5` 해시 100% 불변).
   - 공개 정보(FoW) 엄수: 재생 중 정책에는 오직 공개 `obs`만 전달하고, 내부 상태는 **사후 채점·진단 집계**에만 사용. 출력 JSON에는 비공개 키(`rng`, `seed_state`, `players`, `ai_units`, `ai_cities`, `terrain` 등) 절대 미포함.
   - 경량 임포트 유지: `sim/t1_anatomy.py` 최상단에서 `torch` / `rl`을 임포트하지 말 것(`--checkpoint` 사용 시에만 지연 임포트해 `tests/sim` 및 경량 실행 유지).
3. 직전 맥락 요약:
   - `S57`(#184)·`A57`(#183)·`H65` 병합으로 `CONTRACT v0.7` (`obs_units_columns=18`, `--rollout-temperature`, 종료 프레임 제외)이 확정되었고, Kaggle에서 `B-9` (16열+temp 0.7) ∥ `B-9b` (`18u+20c`+temp 0.7) 128시드 실험이 진행 중임.
   - `B-9`·`B-9b` 귀환 직후 두 모델의 **전선 집결·전쟁 개시 주체·18열/20열 피아 혼동 감소율**을 즉시 비교하고, 동시에 과거 `B-7b` (`v0.6b5`)가 왜 `0/32`로 주저앉았는지 (`loyalty`/`amenities`/`war_weariness`/`ai_noncapital_walls` 중 어느 요인이 가장 치명적인지) 기준선 데이터를 확보해야 `B-10`을 설계할 수 있음.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S56.md`, `docs/submissions/S57.md`, `docs/submissions/H65.md`
   - `sim/env.py` (`V06_DEFAULTS`, `OBS_UNITS_COLUMNS`, `OBS_CITIES_COLUMNS`), `sim/l2_runner.py`, `bridge/classic_policy.py` (`VICClassicConquestPolicy`)
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` · 신규/수정 파일 `ruff format --check` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s58_t1_anatomy.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/sim/test_s57_units_18col.py tests/sim/test_s58_t1_anatomy.py` (규칙 파일 무변경 확인 `git diff --name-only sim/env.py sim/world.py data/` 비어 있음 필수!)
   - `docs/submissions/S58.md` 작성 후 `S58: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S58 구현 및 진단 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 구현 + 단위 테스트 ~3~5분, 32시드 `b1` vs `b1~b5` 기준선 비교 ~2~4분(`--jobs 4` 또는 로컬 `--jobs 2`).
1. [P0 · 재사용 가능한 읽기 전용 `T1` 궤적 해부기 `sim/t1_anatomy.py`]
   - CLI: `python -m sim.t1_anatomy --policy {conquest,classic,random,checkpoint} [--checkpoint PATH] --v06-preset {b1,b5} --difficulty {prince,king,emperor,deity} --obs-units-columns {16,18} --obs-cities-columns {16,20} --seed-start 200000 --episodes 32 [--jobs 1..16] [--json-out PATH] [--render-from PATH]` (P2 `--render-from` 지원!).
   - 집계 항목 (`S56`·`S56 §6` 표준화):
     - ① 승/시간종료/패배율 + **승리 전쟁 개시 주체 분리** (`wins_player_declared_war`, `wins_ai_declared_war`, `wins_no_war`)
     - ② 공개 퍼널 (`met_major`, `enemy_city_sighted` [종료 프레임 제외!], `enemy_cap_sighted`, `war_declared`) + **전쟁 중 적 도시 3칸 안 최대 아군 전투 유닛 수(중앙값/평균)**
     - ③ **외교·피아 혼동 지표**: 외국 유닛 중 도시국가 비율, 전쟁 중 외국 유닛 보임 결정 중 비전쟁 유닛만 보이는 비율, 전쟁 중 외국 도시가 모두 비상대 문명인 결정 비율 (`16열` vs `18u+20c` 비교용)
     - ④ **초반 빌드·`v0.6b5` 내정/성벽 마찰 지표**: 첫 3생산 최빈 항목, 평균 최종 도시 수, 판당 골드 정찰병 구매 수, (그리고 `b5` 활성 시) 충성도 상실 도시 수, 쾌적도 적자 턴 비율, 전쟁 피로 페널티 발생 턴 비율, 휴전 횟수, 비수도 성벽 도시 공격 조우 횟수.
   - `--checkpoint` 지정 시 `rl.ppo.PPO`를 지연 임포트해 `obs_units_columns`/`obs_cities_columns` 자동 일치·`greedy` 재생 지원(체크포인트가 없는 테스트는 `conquest`/`classic`/`random`만으로 100% 동작).
2. [P0 · `b1` vs `b1~b5` (`prince T120`, `VICClassicConquestPolicy`, 32시드 `200000..200031`) 기준선 비교]
   - `sim/t1_anatomy.py`로 `prince v0.6a+b1`과 `prince v0.6a+b1~b5` (`18u+20c`) 각 32판을 측정하고, `docs/submissions/S58.md`에 **승률 낙차와 4대 `b2~b5` 마찰 요인(`peace_treaty`, `loyalty`, `amenities+war_weariness`, `ai_noncapital_walls`)별 기여도**를 표로 요약하세요(`B-10` 커리큘럼 설계 근거).
3. [P1 · L1 테스트 (`tests/sim/test_s58_t1_anatomy.py`)]
   - ① `conquest` 정책으로 `b1`(16/16) 및 `b5`(18/20) 소규모 실행 + JSON 스키마·비공개 키 부재·결정론성(동일 시드 2회 실행 동일 결과) 검증, ② `--render-from` 재출력 검증, ③ 종료 프레임 적 도시 미집계 및 전쟁 개시 주체 분리 단위 테스트, ④ `sim.t1_anatomy` 임포트 시 `torch` 미로드 확인, ⑤ `sim/env.py`·`sim/world.py`·`data/` 무변경 확인.
```

---

## `[60단계 · 병렬 2 · 연속 T1 어닐링(--rollout-temperature-end, --relay-ratio-end) + 전쟁 개시 주체별 평가]` 6.3 아스트라 (`A58`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A58`** (① PPO/Gate 옵트인 선형 어닐링 `--rollout-temperature-end` · `--relay-ratio-end`, ② `eval_compare` 전쟁 개시 주체별 승률 [`S56 §6`] 및 `18u+20c` 전략 카드 호환성) 1건만 수행한다.
   - 기준 `main`: `A57`(#183)·`S57`(#184)·`H65` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a58-smooth-t1-annealing-and-war-metrics`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A58.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB).
   - **100% 하위 호환**: `--rollout-temperature-end`와 `--relay-ratio-end`의 기본값은 모두 `None`(기존 상수 동작 바이트 동일)이며, **기존 7종 드라이런 SHA-256 (`F/G/H/I`, `T120 b1`, `T120 b1~b5`, `A55 T1`)이 1바이트도 바뀌지 않아야 함**.
   - Ubuntu/Windows CI (`tests/rl`) 100% 통과 (경로 구분자 이식성·시드 범위 엄수).
3. 직전 맥락 요약:
   - `A57`(#183)·`S57`(#184)이 병합되어 `CONTRACT v0.7`이 확정되었고, `B-8` 64시드 `T1` 신기록(`+0.141 / conq 20%`)에 이어 Kaggle에서 `B-9` (16열+temp 0.7) ∥ `B-9b` (`18u+20c`+temp 0.7)가 가동 중임.
   - 현재 `B-8`/`B-9`는 `--relay-ratio 0.50`과 상수 온도로 고정해 학습 중인데, 과거 `B-7`처럼 단계 경계에서 `relay_ratio`를 `0.50 → 0.20`으로 급격히 꺾으면 분포 충격으로 망각이 발생함. 다음 `B-10`에서 한 번의 연속 실행 안에 `relay_ratio 0.50 → 0.10` + `rollout_temperature 0.8 → 0.5`로 부드럽게 순수 `T1`에 안착시키려면 선형 어닐링이 필요함.
   - `S56 §6` 잔여 요청: `eval_compare`에서 승리 판의 전쟁 개시 주체(플레이어 선포 vs AI 선포)를 공개 지표로 분리해야 `B-9`/`B-10`의 승률 상승이 자발적 선포인지 AI 선포 의존인지 판별 가능.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S56.md` (§6), `docs/submissions/A57.md`, `docs/submissions/H65.md`
   - `rl/ppo.py`, `rl/sil.py`, `rl/run_gate.py`, `rl/eval_compare.py`, `rl/strategy_card.py` (또는 전략 카드 생성 모듈), `tests/rl/test_a57_units18_and_rollout_temp.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a58_annealing_and_war_metrics.py tests/rl/test_a57_units18_and_rollout_temp.py tests/rl/test_a56_t1_eval_funnel_and_ratio.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A58.md` 작성 후 `A58: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A58 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 25~45초, `pytest -q -m "not slow" tests/rl` 직렬 약 5~7분.
1. [P0 · PPO 옵트인 선형 어닐링 `--rollout-temperature-end` 및 `--relay-ratio-end`]
   - `rl/ppo.py` (및 `rl/run_gate.py` 패스스루):
     - `--rollout-temperature-end` (기본 `None`, 지정 시 `(0.1, 2.0]` 검증): `updates == 1`이면 `rollout_temperature`, 그 외 업데이트 `u ∈ [1, updates]`에서 선형 보간 `t = (u - 1) / (updates - 1)`, `cur_temp = start + t * (end - start)`. **해당 업데이트의 `collect()`, `update()`, `sil_loss()`가 모두 동일한 `cur_temp`를 사용해 매 업데이트 첫 미니배치 `approx_kl == 0.0` (on-policy 무편향)을 보장**하세요!
     - `--relay-ratio-end` (기본 `None`, 지정 시 `[0.0, 1.0]` 검증 및 `--relay-pool` 필수): 업데이트 `u ∈ [1, updates]`에서 선형 보간해 해당 업데이트 수집(`collect`)의 `relay_ratio`로 전달하세요(`relay_ratio` 미지정/기본 `None` 시 기존 동작 100% 불변).
     - `train.jsonl` 및 체크포인트에 목표 끝값(`rollout_temperature_end`, `relay_ratio_end`)과 해당 턴 적용값(`current_rollout_temperature`, `current_relay_ratio` — 끝값이 설정된 경우 또는 항상 일관되게, 단 기존 테스트 키 호환성 유지!)을 기록하고, `--resume` 시 끝값 불일치를 거부하며 재개된 `iteration` 번호 기준으로 선형 스케줄이 연속 이어지게 구현하세요.
2. [P0 · `rl/eval_compare.py` 전쟁 개시 주체별 승률(`S56 §6`) 및 `18u+20c` 전략 카드 호환성]
   - `T1DiagnosticsEnv`에서 **공개 관측/공개 지표만 사용**해(예: `episode_metrics["wars_declared_by_player"]` + 공개 `obs["global"][24]` 전쟁 상태 변화 및 행동 `93` 실행 여부) 승리 에피소드를 `player_declared_war_win` / `ai_declared_war_win` / `peaceful_win`으로 분류하고, `summary`의 `t1_diagnostics` (또는 기존 퍼널 딕셔너리)에 `player_declared_war_win_rate`, `ai_declared_war_win_rate` 및 건수를 추가하세요.
   - `rl/eval_compare.py --strategy-card-out` (및 `rl/strategy_card.py` 등)가 `obs_units_columns=18`, `obs_cities_columns=20` 체크포인트로도 폭 충돌 없이 대표 게임 전략 카드를 생성할 수 있는지 확인하고, 필요 시 열 폭 전달을 보강하세요.
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a58_annealing_and_war_metrics.py`)]
   - ① `--rollout-temperature 1.0 --rollout-temperature-end 0.5` (3 업데이트)에서 각 업데이트 적용 온도 `[1.0, 0.75, 0.5]`, 매 업데이트 첫 스텝 `approx_kl == 0.0`, 재개 연속성 및 불일치 거부 검증,
   - ② `--relay-ratio 0.5 --relay-ratio-end 0.1` 선형 스케줄, 범위/풀 부재/재개 불일치 거부 검증,
   - ③ `eval_compare` 전쟁 개시 주체 분리(플레이어 선포 승 vs AI 선포 승) 단위 테스트 + 실제 `Civ6EraEnv` 18열 유닛+20열 도시 `--strategy-card-out` 1시드 스모크,
   - ④ `worker_torch=[False]`, RTX 3050 메모리 예산, 기존 7종 드라이런 SHA-256 100% 불변 확인.
```
