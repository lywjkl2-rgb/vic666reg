# 4단계 AI별 작업 프롬프트 (docs/PROMPTS_PHASE4.md)

> **⚠️ 실행 순서 주의 (순차 실행 — 병렬 금지!)**:  
> 이번 4단계는 **`H04` PR #11 병합 → `[1단계 · 선행]` Claude (`S04`) → `S04` PR 병합 → `[2단계 · 후행]` 6.3 아스트라 (`A04`)** 순서로 **반드시 순차 전달**하세요.
>
> - **순차 실행 이유**: `S04`가 `CONTRACT v0.2.1`의 핵심 악용 차단 규칙(고대 성벽 근접 `-85%`/원거리 `-50%` 피해 감소 + 공성추 연동, GS 업그레이드 골드 `75G/30G` 정정, 철 부족 시 전사 폴백, 공학 선행 `THE_WHEEL`, 고전 시대 임계값 `6/14`)을 먼저 반영해야 합니다. `S04` 병합 전에 `A04`가 실환경 고전 학습을 돌리면 성벽 무시·헐값 업그레이드 버그를 악용한 가짜 전략을 학습하게 됩니다.

---

## `[1단계 · 선행 · H04 PR #11 병합 직후 전달]` Claude (`S04`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #10은 main에 병합 완료했습니다. PR #10 리뷰/CI 대기는 종료하시고, Gemini의 H04 통합 감사 및 CONTRACT v0.2.1 결정 사항을 반영해 아래 S04 작업으로 바로 이어가 주세요.

[vic666reg — S04: CONTRACT v0.2.1 고전 규칙 보정 & 시대 릴레이 스냅샷 기반 정비]

최신 `main`(H04 PR #11 병합 후)에서 `s04-classical-v021-fixes` 브랜치를 만들고, `docs/CONTRACT_v0.2.md`(v0.2.1)와 `docs/submissions/H04.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S04.md`만 수정)

1. `CONTRACT v0.2.1` 5대 규칙 보정 (S03.md §5~§6 H04 확정 사항)
   - (1) 공학(`ENGINEERING`) 선행 기술: `MASONRY` → `THE_WHEEL`로 정정 (`data/techs.json` `stage_overrides.classical`).
   - (2) 유닛 업그레이드 골드 공식 (`data/production_catalog.json` + `sim/world.py`):
     Civ 6 GS 공식 `(2 * (new_cost_std - old_cost_std) + 10) * speed_mult` 적용 (온라인 기준 투석병→궁수 `30G`, 전사→군단병 `75G`). `calibration_targets` 유지.
   - (3) 철기(`IRON_WORKING`) 완료 후 철 부족(`iron < 10`) 시 `slot 1 (action 31)`:
     Civ 6 GS 공식 패치 규칙대로 `LEGION` 대신 구형 유닛 `WARRIOR` 생산으로 폴백(Fallback) 허용 (`iron >= 10`이면 기존대로 `LEGION`).
   - (4) 고대 성벽 공성 피해 감소 + 공성추(`BATTERING_RAM`, `slot 9`) 연동 (`sim/world.py`):
     성벽 방어 HP(`wall_hp > 0`)가 남은 도시 공격 시 근접 유닛 피해 `-85%` (`×0.15`), 원거리 유닛 피해 `-50%` (`×0.50`). 단, 공격 대상 도시에 인접(거리 1)한 아군 공성추가 1기 이상 있으면 근접 유닛이 고대 성벽에 100% 정상 피해를 가하도록 구현.
   - (5) 고대→고전(`T30`) MVP 시대 판정 임계값 보정 (`data/game_constants.json` + `sim/world.py`):
     전체 게임 공식 기준(`12/24`)은 메타/기준 필드로 보존하되, `stage="classical"` MVP 실행에서는 조정 임계값 `dark_threshold = 6` (`era_score < 6` 암흑기), `golden_threshold = 14` (`era_score >= 14` 황금기)를 적용해 `global[27]` 상수화 해소 (`calibration_targets` 유지).

2. Stage 4 시대 릴레이 준비용 스냅샷 유틸 (`sim/env.py` 또는 `sim/snapshot_pool.py`)
   - 기존 `export_snapshot()` / `load_snapshot()`이 `stage="classical"`의 `T30` 시대 전환 직후 상태(철/말 비축, 고전 시대 판정, 과두제, 성벽 HP, 공성추 포함)를 JSON으로 손실 없이 저장·복원하고, 복원 후 동일 행동 시 `state_hash()`가 100% 일치함을 보장해 주세요.
   - 고대 단계(`stage="ancient"`) 40판 하위 호환성은 그대로 유지해야 합니다.

3. L1 검증 & 벤치마크 (`docs/submissions/S04.md`)
   - 신규 `tests/sim/test_s04_v021_rules.py`에 위 5대 규칙(특히 성벽 도시 공성추 유무 피해 비교, 철 부족 시 전사 폴백, 75G/30G 업그레이드, 공학=바퀴 선행, T30 스냅샷 복원 결정론성) 단위 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과를 확인하세요.
   - `stage="classical"` 100판 A/B(`VIC-Random` vs `VIC-Classic`)에서 갱신된 시대 판정 분포(암흑/평범/황금)와 처리 속도(`steps/s`, RSS)를 측정하고, 공성 탐침(군단병 단독 vs 군단병+공성추) 결과를 `docs/submissions/S04.md`에 보고하세요.
   - 커밋/PR 제목은 `S04: ...`로 시작해 `main` 대상 PR을 열어 주세요.
```

---

## `[2단계 · 후행 · Claude S04 PR 병합 완료 후 전달]` 6.3 아스트라 (`A04`) 프롬프트

> ⚠️ **반드시 Claude의 `S04` PR이 `main`에 병합된 뒤** 아래 블록 전체를 복사해 6.3 아스트라에게 전달하세요.

```text
[vic666reg — A04: S04 보정 실환경 고전 정복전(T1~T55) 본격 학습 & MAP-Elites·A/B 검증]

최신 `main`(H04 PR #11 및 Claude S04 PR 병합 완료)에서 `a04-classical-sim-train` 브랜치를 만들고, `docs/CONTRACT_v0.2.md`(v0.2.1)와 `docs/submissions/H04.md`, `docs/submissions/S04.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A04.md`만 수정)

1. H04 통합 감사 지적 사항 2건 반영 (`rl/ppo.py`, `rl/evolve.py`, `rl/eval_compare.py`)
   - (1) 고전 단계 롤아웃 길이 대응: `stage="classical"`은 1판당 평균 500~900스텝이므로, 기본/권장 `--steps 512`로 학습·검증하여 1회 업데이트 안에 에피소드 종료와 GAE 신용 할당이 안정적으로 포착되도록 하세요(4워커 × 512 = 2,048 스텝/업데이트, 총 RAM 4.0 GB 이하 엄수).
   - (2) 초기 정복률 0% (`sparse == 0.0`) 평탄 구간 진단 및 개선:
     - 공식 held-out 평가(`rl/eval_compare.py`)와 최종 보고서의 승패 점수는 **반드시 순수 `sparse` (`+1.0 / 0.0 / -1.0`)를 유지**하고 인간 정석 피처를 넣지 마세요.
     - 단, 학습 로그(`train.jsonl`)에 `captured_enemy_cities`, `legions_trained`, `wars_declared_by_player` 평균과 `stage3_conquest_anneal` 평균 보상을 함께 기록하고, `best_ppo.pt` 선택·롤백이나 `archive.insert()`가 `sparse == 0.0` 동률 구간에서 첫 체크포인트에 영구 고착되지 않도록 합리적인 동률 처리(예: `stage3_conquest_anneal` 학습 구간 내 순수 `sparse` 우선 + 동률 시 중립/점령 보조 타이브레이커 또는 검증 지표 분리)를 검토·구현하세요.
   - (3) `A03` 잔여 과제 확인: `Greedy` 평가 시 생존 중 무도시(3/28) 잔존 현상이 `--steps 512` 및 고전 단계 학습에서 어떻게 변하는지 수치로 보고하세요.

2. 보정된 `S04` 실환경 `stage="classical"` (`T1~T55`) 첫 본격 학습 실험
   - 클라우드 CPU 예산 내에서 재현 가능한 2개 대조 실험을 실제 `Civ6EraEnv({"stage": "classical"})` 위에서 실행하세요:
     - 실험 A: `stage3_conquest_anneal` (백지 시작 또는 고대 체크포인트 `--init-weights` 전이 비교)
     - 실험 B: 순수 `sparse` 대조군 (`--mode sparse`)
   - `rl/evolve.py` MAP-Elites 변이·재학습을 최소 1회 이상 실환경 고전 아카이브에 적용해 커버리지(`x/64`)와 QD 변화를 확인하세요.
   - 미학습 시드 30판(`220000..220029`)에서 `rl/eval_compare.py --env sim --stage classical --eval-policy both`로 `VIC-Random`, `VIC-Classic`, `VIC-Zero`, `VIC-Diversity`의 생존율·정복률·무도시율·군단병/선전포고 지표·부트스트랩 95% CI를 보고하세요.

3. 메모리·L1 검증 & 보고서 (`docs/submissions/A04.md`)
   - `--steps 512` × 4워커 실측 `rss_bytes` (< 4.0 GB) 및 `buffer_bytes`, `--amp` CUDA 경로 단위 테스트를 유지하세요.
   - `pytest tests/rl tests/eval` 전체 통과를 확인하고, 사용자 로컬 RTX 3050(4GB)에서 장기 고전 정복 학습(예: 150~300 updates)을 실행할 최신 1줄 명령어를 `docs/submissions/A04.md`에 명시하세요.
   - 커밋/PR 제목은 `A04: ...`로 시작해 `main` 대상 PR을 열어 주세요.
```
