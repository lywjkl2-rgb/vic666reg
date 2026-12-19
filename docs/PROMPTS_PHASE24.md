# 24단계 작업 프롬프트 (docs/PROMPTS_PHASE24.md)

> **실행 순서 안내 (정상 3-AI 병렬 + RTX 3050 Gate-G 64/32 무인 실행 동시 진행)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`A22` (PR #69)**, **`S23` (PR #70)**, **`H24` (PR #71)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[즉시 병행 · 사용자 RTX 3050 Gate-G 64/32 확장 실행]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2의 **`g20_k2` 전략 요약 진단 + `rl.run_gate --preset gate_g --train-size 64 --val-size 32 --sil-balance-pools --shaping-coef 0.05 --stop-on-gate-pass`**를 실행합니다!
> 3. **`[24단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **6.3 아스트라 (`A23` · `rl/`, `tests/rl/`)**: 일반화·과적합 억제 보강(`--sil-max-per-seed`, 옵트인 `--weight-decay`, `log_summary` 훈련-보류 일반화 격차) + `rl/run_gate.py --post-eval` (`eval_compare` + `export_summary` + `discovery_report --strategy-diff` 원스톱 리포트 자동화).
>    - **Claude (`S24` · `sim/`, `data/`, `tests/sim/`)**: 4단계 난이도 물리 사다리 완결 — 최종 목표인 **`difficulty="deity"`** 1,000판 전수 채집률(`contact`/`assembly`/`hp150`/`countdown`) & `deity` 중세 성벽 `--tower-probe` 물리 기준선 확정 + `deity 90/90` 지문 불변 검증.

---

## `[24단계 · 병렬 1]` 6.3 아스트라 (`A23`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라(ChatGPT/Codex)에 그대로 전달하세요.

```text
PR #69(A22), PR #70(S23), PR #71(H24) 모두 main에 병합 완료했습니다!
RTX 3050 15차 실측(`g20_k2`, 32시드)에서 균형 SIL(`3,635:3,631`)과 높은 훈련 정복률(`k2 34.7%`·`k1 47.3%`)에도 불구하고 보류 16시드가 `0.1875`에서 30회 정체되어 32시드 과적합이 재확인되었고, 이제 사용자가 방금 올려 주신 `A22`의 `--train-size 64 --val-size 32 --stop-on-gate-pass`로 바로 진입합니다!

64/32 확장에서도 특정 쉬운 시드 몇 개를 SIL이 집중 암기하지 못하도록 일반화 안전장치를 보강하고, Gate 종료 후 공식 평가·전략 비교 리포트까지 한 번에 연결하는 `A23`을 Claude `S24`와 병렬로 진행해 주세요.

[vic666reg — A23: SIL 시드당 상한(`--sil-max-per-seed`) + 옵트인 `--weight-decay` · 일반화 격차 로깅 + `rl/run_gate.py --post-eval` 원스톱 리포트 자동화]

최신 `main`(PR #69 + #70 + #71 병합 후)에서 `a23-generalization-and-post-eval` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/A22.md`, `docs/submissions/H24.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `rl/`, `tests/rl/`, 보고서 `docs/submissions/A23.md`만 수정 · `sim/`은 Claude가 병렬로 `S24` 작업 중이므로 건드리지 마세요! Zero Information Leakage · `worker_torch=[False]` · RTX 3050 예산 VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB · 기존 CLI 기본값 100% 하위 호환을 준수하세요.)

1. [P0 · 과적합 억제] 시드당 SIL 보관 상한 (`--sil-max-per-seed`) & 옵트인 `--weight-decay` (`rl/sil.py`, `rl/ppo.py`, `rl/log_summary.py`)
   - **배경**: 64시드로 늘려도 특정 쉬운 시드 5~10개가 성공을 반복하면 SIL 버퍼를 점령해 해당 시드 배치만 암기할 위험이 있습니다.
   - `SILBuffer`에 `max_per_seed: int = 0` (기본 `0` = 무제한 → 100% 하위 호환) 및 `rl/ppo.py`에 `--sil-max-per-seed <int>` (권장 실험값 `3`~`4`)를 추가하세요:
     - `add_episode(..., seed: int | None = None)`로 에피소드 출처 스냅샷 시드를 기록하고, `max_per_seed > 0`이면 같은 `(pool_key, seed)`에 보관된 에피소드가 상한을 넘을 때 해당 시드의 가장 오래된/낮은 리턴 에피소드를 교체(축출)합니다.
     - `train.jsonl`에 `sil_unique_seeds` (현재 SIL 버퍼에 포함된 고유 시드 수)를 기록해 다양성을 바로 확인할 수 있게 하세요.
   - `rl/ppo.py`에 옵트인 `--weight-decay <float>` (기본 `0.0` → 기존 `Adam` 100% 불변; `> 0`이면 `AdamW(weight_decay=...)` 적용)를 추가하고, `rl/run_gate.py`에서도 `--sil-max-per-seed`와 `--weight-decay`를 학습 스텝에 전달할 수 있게 연결하세요.
   - `rl/log_summary.py`에 주력 풀 누적 훈련 정복률(`train_conq_rate`)과 보류 최고 점수(`best_fitness`)의 차이(`overfit_gap = train_conq_rate - best_fitness`)를 요약 표에 한 줄 추가하세요(구형 `train.jsonl` 100% 하위 호환).

2. [P1 · 원스톱 전략 발굴 파이프라인] `rl/run_gate.py --post-eval` 자동 연계
   - Gate 실행 종료 후(마지막 통과 단계의 `best_ppo.pt`가 존재할 때), `--post-eval` 플래그(기본 `False`)가 켜져 있으면 아래 3단계를 자동으로 실행하고 출력 경로를 요약에 표시하세요:
     1. `python -m rl.eval_compare <last_passed_dir> --env sim --stage medieval --difficulty <preset_diff> --ppo-checkpoint best_ppo.pt --eval-policy greedy --output <log_dir>/<tag>_eval_compare.json`
     2. `python -m rl.export_summary <last_passed_dir>/best_ppo.pt --stage medieval --difficulty <preset_diff> --seeds 0:30 --policy-name VIC-Zero-<tag> --eval-policy greedy --out <log_dir>/<tag>_summary.json`
     3. 기준선 요약 JSON(`runs/base_<diff>_classic_30.json`이 없으면 `sim.replay_inspector`로 자동 생성)과 묶어 `python -m eval.discovery_report <eval_compare.json> --strategy-diff <base.json> <summary.json> --out <log_dir>/<tag>_discovery_report.md` 생성!
   - `--dry-run`에서도 `--post-eval` 명령 체인이 그대로 미리보기 되도록 지원하세요.

3. L1 검증 및 제출 (`docs/submissions/A23.md`)
   - 신규 `tests/rl/test_a23.py`에 ① `SILBuffer(max_per_seed=2)`에서 동일 시드 20회 유입 시 상한 2건 유지 & `sil_unique_seeds` 정확성 + `0`일 때 하위 호환, ② `--weight-decay` `0.0` vs `1e-4` 및 `log_summary` `overfit_gap` 검증, ③ `rl/run_gate.py --post-eval --dry-run` 및 모의 실행 체인 검증 테스트를 추가하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 전체 `tests/sim tests/eval tests/rl`) 통과 확인 후 `docs/submissions/A23.md` 작성, `A23: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[24단계 · 병렬 2]` Claude (`S24`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #69(A22), PR #70(S23), PR #71(H24) 모두 main에 병합 완료했습니다. PR #70 리뷰/CI 대기는 종료하시고, S23에서 황제 중세 성벽 공성탑 돌파(`20% vs 0%`, $p=1.3\times10^{-4}$)까지 규명해 주신 덕분에 이제 4단계 난이도 사다리(`prince` → `king` → `emperor` → `deity`)의 마지막 조각인 **공식 평가 난이도 `difficulty="deity"`** 물리 기준선을 완성할 차례입니다!

[vic666reg — S24: 공식 난이도 `difficulty="deity"` 1,000판 채집률 & 중세 성벽 공성탑(`--tower-probe`) 물리 기준선 확정 + `deity 90/90` 불변 검증]

최신 `main`(PR #69 + #70 + #71 병합 후)에서 `s24-deity-siege-physics-baseline` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S22.md`, `docs/submissions/S23.md`, `docs/submissions/H24.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S24.md`만 수정 · `rl/`은 아스트라가 병렬로 `A23` 작업 중이므로 건드리지 마세요! **게임 규칙·관측·보상·마스크 및 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. [P0 · 4단계 난이도 물리 사다리 완결] `difficulty="deity"` 1,000판 전수 채집률 & 공성 물리 진단 (`sim/siege_anatomy.py` + `docs/submissions/S24.md`)
   - 중세 `difficulty="deity"`에서 시드 `1,700,000–1,700,999` (1,000판 전수, `max_turn=79`, `VICClassicConquestPolicy`):
     1. `countdown` ($k=1,2,4,8$), `hp150`, `assembly(4,2)`, `contact(2,3)` 4종 풀의 **채집률 및 `seeds_needed(n=30)` 예산**을 측정하세요.
     2. 채집된 `deity` 스냅샷(각 최대 30개)에서 `conquest` 30턴 함락률, 성벽 레벨(100 vs 200 HP), AI 수비대 수, 도시 반격 피해량을 `prince`/`king`/`emperor`와 한 표로 비교해 `docs/submissions/S24.md`에 정리하세요.
     3. `deity`에서 채집된 중세 성벽(`wall_hp=200`) 시작점들(최대 30~50개)에 대해 `S23`의 `--tower-probe` (없음 / 공성추 / 공성탑 / 트레뷰셋×1·×2 / 공성탑+트레뷰셋)를 실행해 **`deity` (`+4 CS` AI 보너스 포함)에서도 공성탑 85% 우회가 유효한지** 정량 검증하세요.
     4. `docs/submissions/S24.md` §5에 `emperor → deity` 최종 진입 전략(`deity` 시간 계단이 채집 가능한지, 아니면 `emperor` 학습 → `deity` `assembly`/`T56`/`T1` 직접 전이가 타당한지)을 수치 근거와 함께 제안해 주세요.

2. L1 검증 및 제출 (`docs/submissions/S24.md`)
   - 신규 `tests/sim/test_s24_deity_siege_baseline.py`에 `deity` 고정 시드 1~2건의 `assembly`/`tower_probe` 결정론성·훅 비간섭·성벽 장부 정합성 및 **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S24.md` 작성, `S24: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
