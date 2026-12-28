# 64단계 작업 프롬프트 (docs/PROMPTS_PHASE64.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용 · `H70`)**:
> 1. **`[선행 자동 완료 — 역사적 pWarW = 19 돌파 & 교사 피트니스 최초 추월!!]`**:
>    - **`B-13` (`b13_conq`, `u100`)**이 200 미학습 시드(`prince b1`)에서 **사상 최초로 직접 선전포고 승리 19판(`pWarW = 19`, 선전포고율 44.5%, `PASS 35.5% → 15.9%`)**을 돌파하고, **피트니스 `+0.2300` (`56/200 = 28.0%`, 생존 `95.0%`)으로 인간 정복 교사(`+0.1900`, 생존 `85.5%`)를 사상 최초 점추정 추월**했습니다(`VIC-Classic` $p=0.0002$ ✅, 교사 대비 통계적 유의 우위는 아직 $p=0.576$ ⚠️). 로컬 제로샷 해부에서도 **풀규칙 `b1~b5` `8/32 (25.0%, 무패 100%, pWarW 3)`**, **`king b1`은 정찰 `93.8%`·선포 `53.1%`·생존 `93.8%`·전선 `6.19기`인데 오직 성벽 수도 공격 `110회`에서만 막힘(`0/32`)**을 확인했습니다.
>    - **`B-13b`**(`king k24/k36/k48 → T1`)는 성벽 돌파 전술 부재로 `1/128 (0.8%)` 실패(`❌`), 이를 교훈 삼아 현재 Kaggle에서 **`B-14` (`b13_conq` + `A61 pw0` `0.15→0.00` 100u 교사 통계적 우위 $p<0.05$ 도전) ∥ `B-14b` (`king b1` 초근거리 성벽 공성 사다리 `k4/k8 → k12/k16 → k24` 3단계)** 가 가동 중입니다.
>    - **PR #196 (`A61`) · PR #197 (`S61`)** 자동 병합 완료, **`docs/CONTRACT_v0.7.md §6`** 에 `ai_capital_walls` 기본 꺼짐 옵트인 규칙을 승인 완료했습니다.
> 2. **`[64단계 · 2-AI 새 채팅창 병렬 전달 (100% 상호 무충돌 설계)]`**:
>    - **섹션 1 (`S62` · 새 Claude Code 채팅창 · 병렬 1)**: `CONTRACT v0.7 §6` 승인 규칙 **`ai_capital_walls` (기본 꺼짐 옵트인: `prince` 수도 성벽 분리 테스트/학습용)** 구현 + `S61 §5.5` **`sim/t1_anatomy.py` 성벽 피해·투석기 생산·개전 시점 집결 병력 정식 탑재**.
>    - **섹션 2 (`A62` · 새 Codex 채팅창 · 병렬 2)**: `sim/` 변경 의존성 0건으로 병렬 안전하게 — ① **`rl/run_gate.py`** 에 검증된 `B-11~B-14` 레시피(`--mode conquest_draw_penalty`, `--eval-score-mode`, `--save-best-conquest`, `--rollout-temperature-end`, `--relay-ratio-end`) 및 **`king` 근거리 공성 진입(`k8,k12` 포함 옵션)** 연결, ② **`rl/eval_compare.py`** 전략 카드에 **투석기(`CATAPULT`)·궁수(`ARCHER`)·전사(`WARRIOR`) 생산량과 `pWarW / aWarW` 승수** 추가 (`S61 §5.1` 반영).
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 `intake` 1회 → 감사 → `ship --merge-pr` 1회로 총 2회 승인만으로 전체 마감합니다.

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

## `[64단계 · 병렬 1 · ai_capital_walls 옵트인 (CONTRACT v0.7 §6) + sim/t1_anatomy 성벽/투석기 지표 정식화]` Claude (`S62`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S62`** (`docs/CONTRACT_v0.7.md §6`에서 승인된 기본 꺼짐 옵트인 규칙 `ai_capital_walls` 구현 + `S61 §5.5`가 제안한 성벽 피해/투석기 생산/개전 시점 집결 지표를 `sim/t1_anatomy.py`에 정식 탑재) 1건만 수행한다.
   - 기준 `main`: `A61`(#196)·`S61`(#197)·`H70` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s62-ai-capital-walls-and-siege-anatomy`
   - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S62.md` (`data/`는 수정 불필요; 필요 시 근거 명시)
   - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - 공개 정보(FoW) 엄수 · 인간 정석 비주입(행동 마스크·보상 편향 금지) · **100% 하위 호환**: 기본값(`ai_capital_walls=False`) 실행 시 `deity 90/90` 지문, 기존 `v0.6a~b5` 스냅샷·`state_hash()`, `sim/t1_anatomy.py`의 기존 JSON 키·해시가 1바이트도 바뀌지 않아야 함.
   - `sim/t1_anatomy.py`는 완전 읽기 전용(`state_hash()` 불변성 테스트 필수, `torch` 미임포트 원칙 유지).
3. 직전 맥락 요약:
   - `S61`(#197)이 `king` 실패(`0~1/64`)의 유일한 주원인이 **AI 수도 고대 성벽(`T35~36`)** 이고, 성벽만 끄면 `b11_t1` `0→15승`·`b12_t1` `1→11승`으로 돌아옴을 입증함.
   - `B-13` (`b13_conq`)이 `prince b1` 200시드에서 사상 최초로 **`pWarW = 19`, 피트니스 `+0.230` (교사 `+0.190` 점추정 추월, 생존 95.0%)** 을 달성했고 `king` 제로샷에서도 선포 `53.1%`·생존 `93.8%`·전선 `6.19기`까지 해냈으나 성벽 수도 공격 `110회`에서 막힘(`0/32`).
   - 이에 `H70`이 `docs/CONTRACT_v0.7.md §6`에 `ai_capital_walls` 옵트인 규격을 승인했고, 현재 Kaggle `B-14b` (`king k4/k8→k12/k16→k24`)가 성벽 공성 학습 중임.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6 필독), `docs/submissions/S61.md` (§3·§5), `docs/submissions/H70.md`
   - `sim/env.py` (`V06_DEFAULTS`·`World` 생성·스냅샷 구간), `sim/world.py` (`_ai_cls_walls`·`ai_noncapital_walls` 구간), `sim/t1_anatomy.py`, `tests/sim/test_s60_prewar_diag.py`
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` · `ruff format --check sim tests/sim` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -n 2 -m "not slow" tests/sim/test_s62_capital_walls_and_siege_anatomy.py tests/sim/test_s60_prewar_diag.py tests/sim/test_s58_t1_anatomy.py`
   - 제출 직전(1회): `python -m pytest -q -n 2 -m "not slow" tests/sim` (및 `deity 90/90` 불변성 검증 통과, 0 failed)
   - `docs/submissions/S62.md` 작성 후 `S62: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S62 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 20~40초, `pytest -q -n 2 -m "not slow" tests/sim` 약 1.5~2.5분.
1. [P0 · `sim/env.py` · `sim/world.py`: `ai_capital_walls` 옵트인 규칙 구현 (`CONTRACT v0.7 §6`)]
   - `sim/env.py` `V06_DEFAULTS["ai_capital_walls"] = False` 추가 및 `World(..., ai_capital_walls=...)` 전달, 스냅샷 저장/복원(`save_snapshot`/`load_snapshot`) 일관성 보장(`False` 기본값일 때 기존 `v0.6` 스냅샷·`state_hash()` 100% 바이트 동일!).
   - `ai_capital_walls=True`일 때 `prince` 난이도에서도 AI 주요 문명 수도가 `king`과 동일한 고전 성벽 규칙(`ai_behaviour.classical`)을 적용받도록 구현하세요(`ai_noncapital_walls=True`와 동시 사용 시에도 `prince` 수도 성벽이 정상 작동하는지 확인·명시!).
   - `sim/t1_anatomy.py` `ABLATION_RULES`에 `"ai_capital_walls"`를 추가해 `--rules-on ai_capital_walls`로 `prince` + 성벽 대조를 1줄로 실행할 수 있게 하세요(기존 `--v06-preset b1`/`b5` 기본값은 `False` 유지!).
2. [P0 · `sim/t1_anatomy.py`: 성벽 돌파·투석기·개전 집결 지표 정식 탑재 (`S61 §5.1` · `§5.5`)]
   - `S61`에서 임시 탐침으로 잰 핵심 지표를 공식 `T1Collector` / JSON / Markdown 표에 읽기 전용으로 추가하세요:
     - ① **성벽 공성 지표 (`siege`)**: 판당 공성/원거리 유닛 생산 수(`CATAPULT`, `BATTERING_RAM`, `TREBUCHET`, `SIEGE_TOWER`, `ARCHER`, `SLINGER`), 성벽 있는 수도 공격의 유닛별 횟수 및 **1타 평균 성벽 피해**, **성벽을 0까지 허문 판 수(`walls_broken_games`)**.
     - ② **개전 순간 집결 지표**: AI 또는 플레이어가 선전포고한 그 턴에 대상 적 도시 3칸 안에 모여 있던 전투 유닛 수(중앙값/평균, 승리 판 vs 비승리 판 구분).
   - `state_hash()` 무변경 불변성, 공개 정보만 요약(좌표/문명 ID 미저장), 기존 `--render-from` 하위 호환(구버전 JSON에서도 `—` 처리로 크래시 없음!)을 보장하세요.
3. [P1 · 단위·불변성·실측 검증 (`tests/sim/test_s62_capital_walls_and_siege_anatomy.py` + `S62.md`)]
   - ① `ai_capital_walls=False` 기본값에서 `prince`/`king`/`deity` `state_hash()` 및 `deity 90/90` 지문 100% 불변 검증 + `prince` + `ai_capital_walls=True`에서 T35 이후 실제 AI 수도 성벽 건설 및 스냅샷 복원 일치 검증 (`b1` 단독 및 `b5` 조합 모두).
   - ② `sim/t1_anatomy.py` 신규 성벽/집결 지표 정확성 + `state_hash()` 무변경 + 구버전 JSON `--render-from` 호환 테스트.
   - ③ `S62.md`에 `prince + ai_capital_walls=True` 32시드(`200000..200031`)에서 `VICClassicConquestPolicy` vs `b13_conq` (`ckpt-b13` pull) 실측 성벽 지표 표 1건을 기록해 `B-15` 중간 커리큘럼 설계 근거를 제공하세요.
```

---

## `[64단계 · 병렬 2 · run_gate draw_penalty·근거리 공성 진입 + eval_compare 전략 카드 성벽/투석기/pWarW 확장]` 6.3 아스트라 (`A62`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·릴레이 커리큘럼)** 담당이다. 이번 새 채팅에서는 과제 **`A62`** (`sim/` 변경 의존성 없이 병렬 안전하게 ① `rl/run_gate.py`에 검증된 `B-11~B-14` `draw_penalty`/`save-best-conquest`/온도·릴레이 어닐링 및 `king` 근거리 공성 진입(`k8,k12`) 지원 추가 + ② `rl/eval_compare.py` 전략 카드에 투석기/궁수/전사 생산량과 `pWarW/aWarW` 승수 표시 확장) 1건만 수행한다.
   - 기준 `main`: `A61`(#196)·`S61`(#197)·`H70` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a62-rungate-siege-entry-and-card-metrics`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A62.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
   - *참고*: `S62`가 병렬로 `sim/env.py`에 `ai_capital_walls`를 추가 중이므로, `A62`는 **`sim/` 변경을 전혀 가정하지 말고 현재 `main` 기준으로 100% 독립 통과**해야 합니다(`--ai-capital-walls` `rl/` 연동은 `S62` 병합 후 `A63`에서 진행).
2. 절대 원칙·제약 요약:
   - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB).
   - **100% 하위 호환**: 모든 신규 옵션은 기본 꺼짐/미지정(`None`/`False`)이며, **기존 7종 드라이런 SHA-256 (`F/G/H/I`, `T120 b1`, `T120 b1~b5`, `A55 T1`)과 기존 CLI 출력이 1바이트도 바뀌지 않아야 함**.
   - Ubuntu/Windows CI (`tests/rl`) 100% 통과.
3. 직전 맥락 요약:
   - `A61`(#196) 병합 완료(`pw0` 25.4% 수확 + `gate_t120 --difficulty` 난이도별 예산).
   - `B-13` (`b13_conq`)이 `prince b1` 200시드에서 사상 최초 **`pWarW = 19`, 피트니스 `+0.230` (교사 `+0.190` 추월)** 달성! 반면 `B-13b` (`king k24/k36/k48 → T1`)는 전사만 뽑던 정책을 `k24/k36`부터 시작해 `1/128` 실패(`S61`: 성벽 돌파용 투석기 운용이 먼저 필요).
   - 현재 Kaggle에서 `B-14` (`b13_conq` + `A61 pw0`) ∥ `B-14b` (`king k4/k8 → k12/k16 → k24`)가 가동 중이며, `rl/run_gate.py`가 아직 `draw_penalty`/`save-best-conquest`/`rollout-temperature-end`/`relay-ratio-end`/`k8,k12` 근거리 공성 진입을 자동 조합하지 못해 수동 CLI가 길어지는 병목이 있음.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/A61.md`, `docs/submissions/S61.md` (§3·§5), `docs/submissions/H70.md`
   - `rl/run_gate.py`, `rl/eval_compare.py`, `rl/ppo.py` (CLI 플래그 확인용), `tests/rl/test_a61_prewar_k0_and_king.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a62_rungate_siege_and_card.py tests/rl/test_a61_prewar_k0_and_king.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A62.md` 작성 후 `A62: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A62 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 25~45초, `pytest -q -m "not slow" tests/rl` 직렬 약 5~7분.
1. [P0 · `rl/run_gate.py`: `B-11~B-14` 검증 레시피 플래그 패스스루 + `gate_t120` 근거리 공성 진입(`--include-close-siege`)]
   - `rl/run_gate.py`에 아래 옵트인 패스스루(모두 기본 `None`/`False`로 기존 드라이런 100% 불변!)를 추가해 `rl/ppo.py` 호출에 전달하세요:
     - `--mode` / `--draw-penalty` / `--eval-score-mode` / `--save-best-conquest` (`conquest_draw_penalty` 모드 지정 시 `--timeout-reward-mode yield_gap` 충돌을 자동 제거 또는 명시적 검증!)
     - `--rollout-temperature-end` / `--t1-relay-ratio-end` (A58 연속 어닐링 연동)
   - `gate_t120` 전용 옵트인 **`--include-close-siege`** (기본 `False`)를 추가해 활성화 시 `k4,k8,k12` 풀을 함께 생성하고 `t120_k16` 앞에 **`t120_k8` (`k8/k4`, `relay_max_turns=24`)** 단계를 앞세우며(`t120_k16`은 `k16/k12` 혼합), `--start-from-step t120_k8`도 정상 지원되게 하세요! (기존 기본 `gate_t120` 및 7종 드라이런 SHA-256 100% 불변!)
2. [P0 · `rl/eval_compare.py`: 다중 시드 전략 카드(`--strategy-card-out`) 성벽/유닛/개전 지표 확장]
   - 현재 `b13_strategy_card.md`는 `벌목/군단병/트레뷰셋/공성탑/공성추/업그레이드`만 표시해 핵심 유닛인 **`전사(WARRIOR)`·`투석기(CATAPULT)`·`궁수(ARCHER)`·`투석병(SLINGER)`** 생산 수와 **`직접 선포 승(pWarW)` / `AI 선포 승(aWarW)`** 가 빠져 있습니다(`S61 §3.3` · `§5.1`).
   - 공개 행동/진단 기록만 사용해 전략 카드(`write_panel` / `eval_compare.py`)에 위 항목들을 추가하고(금지 키 0건 유지!), 선택 옵션 **`--strategy-card-policy <이름>`** (기본 `None` = 기존처럼 최고 점수 정책 자동 선택)을 추가해 원하는 체크포인트의 전략 카드를 지정 생성할 수 있게 하세요.
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a62_rungate_siege_and_card.py`)]
   - ① `rl/run_gate.py --preset gate_t120 --difficulty king --include-close-siege --include-k48 --include-t1 --t1-pre-war-k 0 --mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty --save-best-conquest --rollout-temperature 0.9 --rollout-temperature-end 0.7 --t1-relay-ratio 0.2 --t1-relay-ratio-end 0.0 --dry-run` 검증(충돌 없는 명령 생성, 단계 순서 `t120_k8 → k16 → k24 → k36 → k48 → t1` 및 `--start-from-step t120_k8` 확인).
   - ② **기존 7종 드라이런 SHA-256 100% 불변** 회귀 검증.
   - ③ 실제 `Civ6EraEnv`에서 `rl/eval_compare.py --episodes 2 --card-seeds 2 --strategy-card-out ... --strategy-card-policy ...` 실행 시 `투석기`/`전사`/`pWarW`/`aWarW` 표기 및 금지 키 0건 확인.
```
