# 3단계 AI별 착수 프롬프트 (docs/PROMPTS_PHASE3.md)

## 실행 순서 요약 (선행 · 병렬 의존성)

1. **`[3단계-0 · 선행 완료]`** Gemini (`H03`): `docs/CONTRACT_v0.2.md` 확정, `VIC-Classic` AI 전쟁 방어 보강, `eval/contract_checker.py` v0.2 지원, Windows RTX 3050 가이드 작성 (`H03` PR 병합 후 다음 단계 진행).
2. **`[3단계-1 · 병렬 · H03 PR 병합 직후 동시 전달]`** 아래 **Claude (`S03`)**와 **6.3 아스트라 (`A03`)** 프롬프트를 **서로 기다리지 않고 지금 바로 동시에 전달**하세요.
   - **병렬 가능 이유**: `docs/CONTRACT_v0.2.md`가 고전 시대(`T1~T55`)의 모든 관측 텐서 `shape`/`dtype`(기존 `v0.1.1`과 100% 동일), `Discrete(96)` 슬롯 `92..95`, `episode_metrics` 추가 3키(`captured_ai_capitals`, `wars_declared_by_player`, `legions_trained`)를 고정했고, 작업 디렉터리(`sim/`·`data/` vs `rl/`)가 완전히 분리되어 있습니다.
3. **`[3단계-2 · 후행 · S03 + A03 모두 main 병합 후]`** Gemini (`H04`): `v0.2` 통합 감사(`verify_env_contract(..., contract_version="0.2")`) + `T1~T55` 정복전 `VIC-Zero` / `VIC-Diversity` vs `VIC-Classic` / `VIC-Random` 통계 검증 리포트 발행 및 4단계(중세~르네상스 스냅샷 릴레이) 전환.

---

## `[3단계-1 · 병렬 · H03 PR 병합 직후 전달]` Claude용 프롬프트 (`S03`: 고대+고전 `T1~T55` 확장 및 `CONTRACT_v0.2` 구현)

> 아래 블록을 그대로 복사해서 Claude에게 전달하세요. (첫 줄에 PR #6 질문 답변이 포함되어 있습니다.)

```text
PR #6은 main에 병합 완료했습니다. PR #6 리뷰/CI 대기는 종료하시고, Gemini의 H03 계약서 v0.2와 3단계 계획에 따라 아래 S03 작업으로 바로 이어가 주세요.

[과제 ID: S03 — 3단계 병렬 작업 (H03 PR 병합 직후 착수)]
저장소: https://github.com/lywjkl2-rgb/vic666reg

먼저 최신 `main`을 pull하고 `docs/CONTRACT_v0.2.md`와 `docs/submissions/H03.md`를 읽어주세요.
참고로 S02에서 제안하신 `VIC-Classic`의 AI 전쟁 방어 부재 문제는 Gemini가 `H03`에서 수정해 100판 생존율을 끌어올렸습니다.
6.3 아스트라(`A03`)가 현재 `CONTRACT_v0.2.md`를 기준으로 고전 시대 정복전 RL/MAP-Elites를 동시에 개발 중입니다.

### 이번 과제(S03) 목표
기존 `stage="ancient"` (`T1~T30`, `v0.1.1`) 100% 하위 호환을 유지하면서, **`docs/CONTRACT_v0.2.md` 기반 `stage="classical"` (`T1~T55`, 고대+고전 연결 & 초반 정복전)**을 구현하세요.

### 필수 구현 범위 (`sim/`, `data/`, `tests/sim/`)
1. **계약 v0.2 신규 행동 슬롯 `92..95` 활성화 (`stage="classical"`에서만 활성, `stage="ancient"`는 기존대로 `False`)**
   - `92`: `UNIT_BUILD_FARM_HILLS` (`C3` Anti-Bias: 언덕 초원/평원에 장애물·자원·기존 시설이 없으면 `26` 광산과 별개로 농장 건설 허용)
   - `93`: `DIPLO_DECLARE_WAR_NEAREST` (`C4`: `PH_CITY`에서 조우한 비전쟁 주요 AI 문명이 있을 때 가장 가까운 비전쟁 주요 AI에 선전포고, 턴당 1회)
   - `94`: `CITY_RANGED_STRIKE` (`C4`: `PH_CITY`에서 고대 성벽 보유 도시 사거리 2 내 적이 있을 때 수동 사격 — `stage="classical"`에서는 자동 사격 대신 에이전트가 제어)
   - `95`: `UNIT_UPGRADE` (`PH_UNIT`에서 아군 영토 내 `WARRIOR → LEGION` [철기 + 온라인 철 10 + 업그레이드 골드], `SLINGER → ARCHER` [궁술 + 업그레이드 골드] 업그레이드)
2. **고전 시대(`T1~T55`) 로마 고유 콘텐츠 및 전략 자원**
   - 전략 자원 비축(`iron_stockpile`, `horses_stockpile`): 철/말 타일 개량 시 턴당 자원 획득(온라인 기준 턴당 +2, 최대 40) 및 `global[29..30]` 노출.
   - 로마 고유 유닛 **`LEGION` (군단병)**: `IRON_WORKING` 완료 시 `CITY_PRODUCE slot 1 (action 31)`에서 `WARRIOR`를 대체. CS 40, 온라인 비용 55, 온라인 철 10 소모, **건설력 1회(숲 벌목 `action 27` 가능!)**.
   - 로마 고유 지구 **`BATH` (목욕탕)**: `ENGINEERING` (`tech slot 14`) 완료 시 `CITY_PRODUCE slot 10 (action 40)` 활성화(주거 +2, 성장 보너스).
   - 고전 기술 `11..15` (`HORSEBACK_RIDING`, `IRON_WORKING`, `CURRENCY`, `ENGINEERING`, `CONSTRUCTION`) 및 고전 사회제도 `POLITICAL_PHILOSOPHY (slot 8)` 완료 시 **과두제 (`OLIGARCHY`: 근접 +4 CS, 전투 XP +20%, 정책 4슬롯)** 자동 전환.
3. **고대→고전 시대 전환 (`T30 → T31`) 및 시대 순간 보강**
   - `T30` 종료 시 `era_score`로 황금기/평범기/암흑기 판정(`global[27]`) 및 고전 시대 효과 적용, `global[1]`(현재 시대 내 진행도), `global[26]`(현재 시대 `0.0/1.0`) 반영.
   - 고대/고전 역사적 순간 보강(고유 유닛/지구 최초 건설 `+4`, 최초 특수지구/성벽/정복 도시 등)으로 100판 기준 `VIC-Classic`의 평범기/황금기/암흑기 분포가 현실적으로 갈리는지 보고서에 기록.
4. **객관적 정복 승패 조건 및 `episode_metrics` 확장**
   - `stage="classical"`에서 **주요 AI 원래 수도 1곳 이상 점령(`captured_ai_capitals >= 1`) 시 `terminated=True`, `reward = +1.0`**!
   - 플레이어 수도 함락/개척자 소멸 시 `terminated=True`, `reward = -1.0`. `T55` 만료 시 `truncated=True`, `sparse` 보상 `0.0`.
   - `episode_metrics`에 `captured_ai_capitals`, `wars_declared_by_player`, `legions_trained` 3키 추가.
   - `behavior_descriptor`는 `CONTRACT_v0.2.md` §5.3의 55턴 스케일 반영.
5. **속도·하위 호환성·L1 테스트 (`tests/sim/`)**
   - 기존 `stage="ancient"` 테스트 전량 통과 유지 + 신규 `tests/sim/test_s03_classical.py` 작성 (로마 군단병 생산·벌목·업그레이드, 목욕탕, `92..95` 슬롯, 고대→고전 시대 전환, AI 수도 점령 `+1.0` 승리, `eval.contract_checker.verify_env_contract(..., contract_version="0.2")` 통과).
   - `stage="classical"` 50~100판 벤치마크(`steps/sec`, `VIC-Random` vs `VIC-Classic` 생존율·정복률·시대 분포·피크 RSS) 측정.

### 제출 규칙
- 최신 `main`(`H03` 병합 후)에서 `s03-classical-era-v02` 브랜치를 생성해 작업하고, `docs/submissions/S03.md` 보고서 작성 후 `main` 대상 PR을 열어주세요.
- 타 담당 디렉터리(`rl/`, `bridge/`, `eval/`, `docs/CONTRACT_v0.2.md`)는 직접 수정하지 마세요.
```

---

## `[3단계-1 · 병렬 · H03 PR 병합 직후 전달]` 6.3 아스트라용 프롬프트 (`A03`: `CONTRACT_v0.2` 정복 커리큘럼 · GAE 분리 · 무도시 붕괴 해소 · MAP-Elites 고도화)

> 아래 블록을 그대로 복사해서 **Claude(`S03`)와 동시에** 6.3 아스트라에게 전달하세요.

```text
[과제 ID: A03 — 3단계 병렬 작업 (H03 PR 병합 직후 착수)]
저장소: https://github.com/lywjkl2-rgb/vic666reg

먼저 최신 `main`을 pull하고 `docs/CONTRACT_v0.2.md`와 `docs/submissions/H03.md`를 읽어주세요.
Claude(`S03`)가 현재 `CONTRACT_v0.2.md` 기반 `stage="classical"` (`T1~T55`, 정복 승리 `+1.0` / 패배 `-1.0`, 로마 군단병·목욕탕·`92..95` 슬롯)을 동시에 구현 중입니다.
`CONTRACT_v0.2.md`는 모든 관측 텐서 `shape`/`dtype`과 `Discrete(96)`을 `v0.1.1`과 동일하게 유지하므로, 이번 `A03`에서는 **`S03`을 기다리지 않고 Mock v0.2 및 현재 `S02` 시뮬레이터 위에서 학습·탐색 알고리즘을 고도화**하세요.

### 이번 과제(A03) 목표
`A02`에서 발견된 **무도시 붕괴(0-city local minimum)** 및 단기 스모크 한계를 해결하고, **`CONTRACT_v0.2.md` (`T1~T55` 정복전 · 희소 승패 보상)**에 바로 투입할 수 있는 PPO + MAP-Elites 엔진을 완성하세요.

### 필수 구현 및 개선 범위 (`rl/`, `tests/rl/`)
1. **GAE `terminated` vs `truncated` 엄격 분리 (`rl/ppo.py`)**
   - `CONTRACT_v0.2.md` §5.1 및 `S02` 제안 반영:
     - `terminated=True` (승리 `+1.0` 또는 패배 `-1.0`): 미래 가치 차단(`discount = 0.0`).
     - `truncated=True` (시간 만료): `sparse` 및 `stage3_conquest_anneal` 모드에서는 다음 상태 가치 `V(s_T)`로 **부트스트랩**할 수 있도록(`bootstrap_on_truncation=True` 옵션, `stage="ancient"` 단독 비교 시 하위 호환 유지) GAE와 `VecEnv`의 `final_obs` 처리를 정확히 구현하세요.
2. **`A02` 무도시 붕괴(0-city collapse) 원인 해소 및 학습 안정화 (`rl/ppo.py`, `rl/rewards.py`)**
   - **원인 진단 반영**: `A02`에서 `VIC-Zero 중립`이 4회 갱신(4,096스텝) 후 `argmax` 평가 시 도시를 안 짓고 도망쳐 0점만 받는 국소 최적해로 붕괴했습니다.
   - 개선 사항:
     1. **엔트로피 바닥(floor) 및 스케줄 안정화**: 엔트로피 계수가 너무 빨리 0으로 떨어지지 않도록 최소 하한(예: `0.02 → 0.005` 코사인/선형 스케줄)과 선택적 KL 조기 종료(`target_kl`) 지원.
     2. **평가 방식 보강**: `evaluate()`에서 `greedy`와 `stochastic(temperature)` 평가를 선택·비교 가능하게 하고, **에피소드당 평균 도시 수·생존율·정복 승률**을 `train.jsonl`에 함께 기록해 무도시 붕괴를 즉시 감지하세요.
     3. **Stage 3 정복 어닐링 보상 (`rl/rewards.py`)**: `mode="stage3_conquest_anneal"` 추가 — `captured_ai_capitals >= 1` 시 항상 `+1.0`, 패배 시 `-1.0`, 미결 시 초기에는 `captured_enemy_cities`·중립 산출을 소폭 보조 신호로 주되 진행률 `progress`에 따라 **0으로 완전 어닐링**해 순수 `+1.0 / -1.0` 승패 보상과 연결. **순수 `sparse` 대조 모드도 반드시 유지**하세요.
     4. **전이 학습(Warm-Start) 지원 (`--init-weights`)**: `stage="ancient"` 체크포인트의 가중치만 불러와 `stage="classical"`에서 새 옵티마이저로 시작할 수 있게 지원하세요 (`shape`가 `v0.1.1`과 `v0.2`가 100% 동일하므로 즉시 가능!).
3. **`CONTRACT_v0.2` 호환 Mock 확장 및 `--stage {ancient,classical}` CLI 통합 (`rl/mock_env.py`, `rl/ppo.py`, `rl/eval_compare.py`)**
   - `MockEnv`에 `stage="classical"` (`max_turns=55`, 슬롯 `92..95` 합법 상태, `captured_ai_capitals` 승리 `+1.0`, `episode_metrics` v0.2 3키 포함) 모드를 추가해 `eval.contract_checker.verify_env_contract(..., contract_version="0.2")`를 통과시키세요.
   - `rl/ppo.py` 및 `rl/eval_compare.py`에 `--stage {ancient,classical}` 플래그를 추가해 `S03` 병합 즉시 `Civ6EraEnv({"stage": "classical"})`로 전환 실행 가능하게 하세요.
4. **MAP-Elites 고도화 및 실제 `S02` 중기 수렴 검증 (`rl/map_elites.py`, `rl/evolve.py`)**
   - 현재 `S02`(`stage="ancient"`) 환경에서 `A02`보다 긴 학습(예: CPU 가능 범위 내 16~32회 업데이트 또는 `evolve` 결합)으로 **무도시 붕괴 없이 `VIC-Zero` / `VIC-Diversity`가 안정적으로 도시를 건설하고 `Archive Coverage`를 확장**하는지 검증하세요.
   - 메모리 예산 엄수 (`local_rtx3050`: RAM < 4.0 GB, VRAM <= 2.5 GB, `--amp` BF16/FP16 안전 지원).
5. **L1 테스트 (`tests/rl/test_a03.py`)**
   - `terminated` vs `truncated` 부트스트랩 GAE 정확성 단위 테스트
   - `MockEnv(stage="classical")`의 `CONTRACT_v0.2` 감사 통과 테스트
   - `stage3_conquest_anneal` 어닐링 경계(`progress=0 → 1`) 및 `+1.0 / -1.0` 불변성 테스트
   - `--init-weights` 전이 학습 로드 및 `--stage` CLI 스모크 테스트

### 제출 규칙
- 최신 `main`(`H03` 병합 후)에서 `a03-classical-ppo-curriculum` 브랜치를 생성해 작업하고, `docs/submissions/A03.md` 보고서(L1 테스트 결과, 무도시 붕괴 해소 검증 수치, `S03` 병합 후 로컬 RTX 3050에서 실행할 `T1~T55` 학습 1줄 명령어 포함)를 작성한 뒤 `main` 대상 PR을 열어주세요.
- 타 담당 디렉터리(`sim/`, `data/`, `bridge/`, `eval/`, `docs/CONTRACT_v0.2.md`)는 직접 수정하지 마세요.
```
