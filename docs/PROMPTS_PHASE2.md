# 2단계 AI별 착수 프롬프트 (docs/PROMPTS_PHASE2.md)

## 실행 순서 요약 (선행 · 순차 의존성)

> **2단계는 병렬이 아니라 순차 실행입니다!** (`H02` → `S02` → `A02`)

1. **`[2단계-A · 선행 완료]`** Gemini (`H02`): 3-AI 통합 감사, `VIC-Classic` 버그 수정, `CONTRACT_v0.1.1` 확정, L2 규칙/수치 보정 리포트 작성 (PR #5 병합 후 다음 단계 진행).
2. **`[2단계-B · 선행 · PR #5 병합 직후 Claude에게 먼저 전달]`** Claude (`S02`): `H02`에서 식별한 **P0/P1 시뮬레이터 규칙 버그 5건**(벌목 진행도 비례식, 유레카/영감 40%, 공식 도시 방어력, 역사적 순간 시대 점수, 신 난이도 AI 초기 압박) 보정.
   - **선행 이유**: 현재 벌목이 T1 기준 2.5배 과다하고 수도 방어력이 비정상적으로 높아 무방비 정책도 100% 생존합니다. 이 버그를 먼저 고치지 않으면 6.3 아스트라의 `A02`가 "버그 악용 가짜 전략"을 학습해 재학습이 불가피합니다.
3. **`[2단계-C · 후행 · S02 PR 병합 완료 후 6.3 아스트라에게 전달]`** 6.3 아스트라 (`A02`): `evaluate()`의 `fitness=0.0` 연동 결함 수정 + `--env sim` CLI 연결 + 보정된 `S02` 실제 `Civ6EraEnv`에서 첫 백지 학습(`VIC-Zero` / `VIC-Diversity`) 및 로컬 RTX 3050 VRAM 실측 실행.

---

## `[2단계-B · 선행 · PR #5 병합 직후 전달]` Claude용 프롬프트 (`S02`: L2 규칙 보정 및 신 난이도 압박 정상화)

> 아래 블록을 그대로 복사해서 Claude에게 전달하세요. (첫 줄에 PR #4 질문 답변이 포함되어 있습니다.)

```text
PR #4는 main에 병합 완료했습니다. PR #4 리뷰/CI 대기는 종료하시고, Gemini의 H02 통합 감사 및 L2 보정 리포트를 반영해 아래 S02 작업으로 바로 이어가 주세요.

[과제 ID: S02 — 2단계 선행 작업 (H02 PR #5 병합 직후 착수)]
저장소: https://github.com/lywjkl2-rgb/vic666reg

먼저 최신 `main`을 pull하고 `docs/CONTRACT_v0.1.md`(v0.1.1 섹션 8 포함)와 `docs/submissions/H02.md`를 읽어주세요.
참고로 S01에서 짚어주신 `VIC-Classic` 생산 재방문 덮어쓰기 버그는 Gemini가 `H02`에서 수정 완료했습니다(30시드 평균 도시 1.47, `VIC-Random` 대비 `p=0.0005`).

### 이번 과제(S02) 목표
`A02`(실제 시뮬레이터 첫 백지 RL 학습) 직전에, 강화학습이 시뮬레이터 근사 오차를 악용해 "가짜 파격 전략"을 학습하는 것을 차단하기 위해 `H02`에서 식별된 **P0/P1 규칙·수치 5건**을 보정하세요.

### 필수 보정 범위 (`sim/`, `data/`, `tests/sim/`)
1. **[P0 · 치명] 벌목/수확 공식 정상화 (`chop.yield_standard` & `sim/world.py`)**
   - 현재 고정 `50.0`(온라인 `25.0`)은 T1 기준 실제 문명 6 대비 2.5배 과다해 RL의 벌목 악용 위험이 큽니다.
   - 문명 6 몰려드는 폭풍 공식 적용: `yield = base * (1 + 9 * progress) * speed_mult` (`progress = max(완료기술/77, 완료사회제도/61)` 또는 공개 GS 전체 기술/사회제도 수 명시).
     - `WOODS`: `base = 20.0` 생산 (온라인 T1 ≈ `10.0`)
     - `RAINFOREST`: `base = 10.0` 생산 + `base = 10.0` 식량 (생산과 식량 절반씩 동시 지급)
     - `MARSH`: `base = 20.0` 식량 (기존 `0.0` 복구)
     - `BONUS_RESOURCE`: `base = 25.0` (해당 자원 수확 산출 유형)
2. **[P0] 유레카 / 영감 비율 보정 (`boost`)**
   - `eureka_fraction`과 `inspiration_fraction`을 바닐라 `0.5`에서 몰려드는 폭풍 공식 **`0.40`**으로 변경하세요.
3. **[P0] 도시 방어력 공식 정상화 (`city.defense_*` & `sim/world.py`)**
   - 기존 `15 + 2 * pop` + 성벽 `+6`을 제거하고 공식 `City combat (Civ6)` 규칙으로 교체하세요:
     - `base = max(10, 해당 문명이 보유/생산한 역대 최대 근접유닛 CS - 10, 주둔 유닛 기본 CS)`
     - `+3` (수도 궁전 보너스) + `+3` (언덕 타일) + `+2` (특수지구당) + `+3` (고대 성벽 보유 시)
   - 고대 초기 수도 방어력이 현실적인 `13~16 CS`로 낮아져야 방어를 완전히 포기했을 때 실제 수도 함락이 발생합니다.
4. **[P1] 신 난이도 AI 초기 압박 현실화 (`ai_behaviour` & `sim/world.py`)**
   - 기존 300판 중 플레이어 수도 함락 0회는 무방비 전략이 벌칙 없이 통과되는 문제를 만듭니다.
   - `war_min_turn`을 `8`로 앞당기고, 조우한 인접 AI(예: 수도 18타일 이내)가 플레이어 대비 군사력 우세(예: `ai_mil >= 1.8 * player_mil`)일 때 선전포고 확률을 높이며(`war_declare_chance` 조건부 상향), 공격 투입 병력을 `war_raiders = 4~5`로 보강해 실제 신 난이도 초반 전사 러시 압박을 구현하세요.
   - 검증 목표: 100판 벤치마크에서 무방비 `VIC-Random`은 일부 판에서 실제 조기 패배(`terminated=True`, `-1.0`)가 발생하고, 군사 대응을 하는 `VIC-Classic`의 생존율이 `VIC-Random`보다 높거나 안정적으로 방어하는지 확인해 보고서에 기록하세요.
5. **[P1] 고대 시대 역사적 순간 시대 점수 보정 (`era.moments`)**
   - 현재 `VIC-Classic` 30턴 평균 시대 점수가 `2.3`점으로 황금기(24)/암흑기(12) 판정이 작동하지 않습니다.
   - GS 공식 값 반영: 야만인 주둔지 제거 `+3`(플레이어 도시 6타일 내, 그 외 `+2`), 종교관 창시 `+2`, 부족 마을 방문 `+1`(고대), 타 문명 조우 `+1`, 도시국가 최초 조우 `+1`.
6. **계약 v0.1.1 호환 및 회귀 테스트 유지**
   - `docs/CONTRACT_v0.1.md` v0.1.1(섹션 8)의 텐서 `shape`/`dtype`/`Discrete(96)`을 100% 유지하세요 (`92..95`는 `v0.2` 전까지 `False` 유지).
   - `tests/sim/`에 위 5개 보정 항목 단위 테스트를 추가하고, `pytest tests/sim tests/eval` 전량 통과 + 100판 벤치마크(`steps/sec`, 생존율, 평균 도시/시대 점수)를 측정하세요.

### 제출 규칙
- 최신 `main`에서 `s02-l2-calibration-fixes` 브랜치를 생성해 작업하고, `docs/submissions/S02.md` 보고서 작성 후 `main` 대상 PR을 열어주세요.
- 타 담당 디렉터리(`rl/`, `bridge/`, `eval/`, `docs/CONTRACT_v0.1.md`)는 직접 수정하지 마세요.
```

---

## `[2단계-C · 후행 · S02 PR 병합 완료 후 전달]` 6.3 아스트라용 프롬프트 (`A02`: 실제 시뮬레이터 연동 · 첫 백지 학습 · RTX 3050 VRAM 실측)

> **주의**: 반드시 Claude의 **`S02` PR이 `main`에 병합된 뒤** 아래 블록을 복사해 6.3 아스트라에게 전달하세요!

```text
[과제 ID: A02 — 2단계 후행 작업 (S02 병합 완료 후 착수)]
저장소: https://github.com/lywjkl2-rgb/vic666reg

먼저 최신 `main`을 pull하고 `docs/CONTRACT_v0.1.md`(v0.1.1 섹션 8 포함), `docs/submissions/H02.md`, `docs/submissions/S02.md`를 읽어주세요.
Gemini의 `H02` 통합 감사에서 `Civ6EraEnv` ↔ `rl/ppo.py`의 텐서·마스크 연동은 100% 통과했으나, 실제 시뮬레이터 평가 시 중요한 연동 결함 1건이 확인되었습니다. 이번 `A02`에서 이를 수정하고 보정된 `S02` 실제 시뮬레이터에서 **첫 백지 학습(`VIC-Zero` / `VIC-Diversity`)**을 연결하세요.

### 필수 구현 및 실험 범위 (`rl/`, `tests/rl/`)
1. **[필수 버그 수정] `PPO.evaluate()`의 `Civ6EraEnv` 피트니스 0.0 결함 수정 (`rl/ppo.py`)**
   - `H02` 확인 사항: `Civ6EraEnv`는 `config["terminal_reward_fn"]` 미지정 시 생존 보상을 `0.0`으로 반환하므로, 현재 `PPO.evaluate()`가 원시 `r[i]`만 읽으면 `Civ6EraEnv`에서 MAP-Elites `fitness`가 전부 `0.0`으로 기록됩니다(`CONTRACT_v0.1.md` 섹션 8.3 참조).
   - `evaluate()`도 `collect()`와 동일하게 `infos[i]["episode_metrics"]` 기반 `rl.rewards.terminal(..., mode="stage1_neutral_end", progress=0.0)`을 계산(또는 `terminal_reward_fn` 전달)하도록 일관화하세요.
   - `collect()`의 기본 롤아웃 길이(`--steps`)를 설정 가능하게 하고, `Civ6EraEnv` 평균 에피소드 길이(~206 스텝)에 맞춰 `local_rtx3050` 기본값을 `steps=256`(4워커 × 256 = 1,024 스텝/업데이트, 버퍼 ~19 MB)으로 조정하세요.
2. **실제 시뮬레이터 CLI 연동 및 로컬 RTX 3050 프로파일링 (`rl/ppo.py`)**
   - CLI에 `--env {mock,sim}` 옵션(기본 `sim` 또는 명시 지정)과 `--eval-seeds` 옵션을 추가해, 사용자가 로컬 노트북에서 아래 한 줄로 바로 실행·검증할 수 있게 하세요:
     `python -m rl.ppo --env sim --profile local_rtx3050 --workers 4 --steps 256 --updates 50 --mode stage1_neutral_end --out runs/a02_sim`
   - CUDA 환경에서 `torch.cuda.max_memory_allocated()` / `max_memory_reserved()`(VRAM <= 2.5 GB)와 부모+자식 RSS 합계(RAM <= 4.0 GB)를 `train.jsonl`에 기록하고, 선택적 AMP(`--amp`) 지원 여부를 검토하세요.
3. **실제 `Civ6EraEnv` 1차 백지 학습 스모크 및 3종 기준선 비교 (`rl/eval_compare.py` 또는 `rl/ppo.py`)**
   - 보정된 `S02` `Civ6EraEnv` 위에서 `stage1_neutral_end` 및 `anneal` 모드로 초기 학습을 실행하고, 미학습 시드(최소 30개 동일 시드, 예: `seed=200000..200029`)에서 아래 3개 계통을 `eval.ab_verifier.compare_strategies()`로 비교하세요:
     - `VIC-Random`
     - `VIC-Classic` (`bridge.classic_policy.VICClassicPolicy`)
     - `VIC-Zero` (학습된 PPO) & `VIC-Diversity` (MAP-Elites 상위 엘리트)
   - 주의: 평가 시 `VIC-Classic`이나 `VIC-Random`의 휴리스틱은 학습 보상이나 정책 초기화에 절대 주입하지 마세요(순수 비교 평가 전용).
4. **MAP-Elites 실제 탐색 루프 연결 (`rl/map_elites.py`)**
   - `S02` 시뮬레이터에서 다양한 행동 특성(`bd_expansion × bd_military_share`, 또는 4D 투영)이 실제로 여러 셀에 채워지는지(Archive Coverage > 1/64, QD-Score 추이) 확인하고, 경량 변이/다중 엔트로피 시드 탐색으로 아카이브 다양성을 높이는 `evolve` 실행 예시를 포함하세요.
5. **L1 통합 테스트 (`tests/rl/`)**
   - 실제 `Civ6EraEnv`를 대상으로 `PPO.evaluate()`가 0이 아닌 정상 피트니스를 반환하고, `train(factory=Civ6EraEnv, updates=1)` → `--resume` 복원이 무오류 통과하는 통합 회귀 테스트를 추가하세요.

### 제출 규칙
- 최신 `main`(`S02` 병합 후)에서 `a02-sim-ppo-train` 브랜치를 생성해 작업하고, `docs/submissions/A02.md` 보고서(L1 테스트 결과, `VIC-Zero` vs `VIC-Classic` vs `VIC-Random` 30시드 비교표, MAP-Elites 커버리지, 사용자 노트북 RTX 3050 VRAM 실측용 1줄 실행 명령어 포함)를 작성한 뒤 `main` 대상 PR을 열어주세요.
- 타 담당 디렉터리(`sim/`, `data/`, `bridge/`, `eval/`, `docs/CONTRACT_v0.1.md`)는 직접 수정하지 마세요.
```
