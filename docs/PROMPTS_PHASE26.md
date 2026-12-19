# 26단계 작업 프롬프트 (docs/PROMPTS_PHASE26.md)

> **실행 순서 안내 (정상 3-AI 병렬 + RTX 3050 17차 Gate-G `v2` 무인 실행 동시 진행)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`A24` (PR #75)**, **`S25` (PR #76)**, **`H26` (PR #77)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[즉시 병행 · 사용자 RTX 3050 17차 Gate-G 64/32 v2]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--arch v2 --run-tag v2_s64 --sil-max-per-seed 4 --weight-decay 1e-4 --stop-on-gate-pass --post-eval`**을 실행합니다!
> 3. **`[26단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **6.3 아스트라 (`A25` · `rl/`, `tests/rl/`)**: `rl/eval_compare.py` 다중 체크포인트 동시 A/B 비교(`--extra-checkpoints`로 `v1` vs `v2` vs `VIC-Classic` 동일 시드 공정 비교) + `rollout_mean_ep_steps` / 페이즈 밀도 로깅.
>    - **Claude (`S26` · `sim/`, `data/`, `tests/sim/`)**: `S25`에서 포착된 `MAX_UNITS=24` 적 유닛 `49.6%` 절단에 대한 **`CONTRACT v0.4` 슬롯 예약 반사실(counterfactual) 분석** (`sim/obs_audit.py` 읽기 전용 · `sim/env.py` 및 `deity 90/90` 불변).

---

## `[26단계 · 병렬 1]` 6.3 아스트라 (`A25`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라(ChatGPT/Codex)에 그대로 전달하세요.

```text
PR #75(A24), PR #76(S25), PR #77(H26) 모두 main에 병합 완료했습니다!
A24의 `EntityAttentionPolicy (v2)`가 동일 64/32 `k=1` 풀 단 4회 업데이트 만에 보류 `greedy` `9.38% → 25.00%` (2.67배↑), `stoch` `3.13% → 15.63%` (5배↑) 도약을 보여 주었고, 이제 사용자가 RTX 3050에서 `Gate-G 64/32 v2`를 바로 돌립니다!

`v2`와 기존 `v1`(및 향후 `Gate-G`/`Gate-H`/`Gate-I`) 체크포인트를 동일 미학습 시드에서 한 번에 통계 비교하고, `S25`에서 확인된 턴당 결정 밀도(`50.9`결정/턴)를 `train.jsonl`에서 추적할 수 있게 보강하는 `A25`를 Claude `S26`과 병렬로 진행해 주세요.

[vic666reg — A25: `rl/eval_compare.py` 다중 체크포인트 동시 A/B 비교(`--extra-checkpoints`) + 결정 밀도 로깅(`rollout_mean_ep_steps`)]

최신 `main`(PR #75 + #76 + #77 병합 후)에서 `a25-multi-checkpoint-eval-and-step-density` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/A24.md`, `docs/submissions/S25.md`, `docs/submissions/H26.md`, `rl/eval_compare.py`, `rl/ppo.py`, `rl/log_summary.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `rl/`, `tests/rl/`, 보고서 `docs/submissions/A25.md`만 수정 · `sim/`은 Claude가 병렬로 `S26` 작업 중이므로 건드리지 마세요! Zero Information Leakage · `worker_torch=[False]` · RTX 3050 예산 VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB · 기존 CLI 기본값 100% 하위 호환을 준수하세요.)

1. [P0 · `v1` vs `v2` 공식 A/B 비교 인프라] `rl/eval_compare.py --extra-checkpoints`
   - 현재 `rl/eval_compare.py`는 단일 실행 디렉터리 체크포인트와 기준선(`VIC-Random`/`VIC-Classic`/`VIC-Classic-Conquest`)을 비교합니다.
   - 선택 인자 `--extra-checkpoints NAME=PATH[,NAME=PATH...]` (예: `--extra-checkpoints v1=runs/g20_s64_v32_k1/best_ppo.pt,v2=runs/g20_v2_s64_k1/best_ppo.pt`)를 추가해, `arch="v1"`과 `arch="v2"` 체크포인트를 **동일한 held-out 시드 대역**에서 한 번에 평가하고 기존 `outcomes`/`summary` 스키마에 그대로 기록하세요(`eval/discovery_report.py`가 즉시 다중 후보 통계표·Wilson CI·BD L2를 생성할 수 있도록 100% 호환!).
   - 각 체크포인트의 `"arch"` (`v1`/`v2`)를 자동 감지해 로드하고, 출력 JSON의 `summary[name]`에 `"arch"` 메타데이터를 함께 기록하세요.

2. [P1 · `S25` 신용 할당 밀도 추적] `rl/ppo.py` & `rl/log_summary.py`
   - `train.jsonl`에 롤아웃 완료 에피소드당 평균 의사결정 스텝 수(`rollout_mean_ep_steps`)를 기록하고 `rl/log_summary.py`에서 표시하세요(공개 스텝 카운터만 사용, 기존 키 100% 불변).

3. L1 검증 및 제출 (`docs/submissions/A25.md`)
   - 신규 `tests/rl/test_a25.py`에 ① `rl/eval_compare.py --extra-checkpoints`로 `v1`+`v2` 체크포인트 2개를 동시 평가한 JSON이 `eval.discovery_report.analyze_eval_compare` + `render_discovery_markdown`을 오류 없이 통과함, ② `rollout_mean_ep_steps` 및 `log_summary` 하위 호환 검증 테스트를 추가하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 전체 `tests/sim tests/eval tests/rl`) 통과 확인 후 `docs/submissions/A25.md` 작성, `A25: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[26단계 · 병렬 2]` Claude (`S26`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #75(A24), PR #76(S25), PR #77(H26) 모두 main에 병합 완료했습니다. PR #76 리뷰/CI 대기는 종료하시고, S25에서 밝혀 주신 `MAX_UNITS=24` 적 유닛 `49.6%` 절단 현상을 바탕으로 **향후 `CONTRACT v0.4` 채택 여부를 결정할 정량 반사실(counterfactual) 분석**을 `S26`으로 진행해 주세요!
(주의: `sim/env.py`와 `deity 90/90` 지문은 아직 절대 변경하지 마세요! `A24 v2`의 RTX 3050 실측 결과를 보고 Gemini·아스트라와 합의한 뒤에만 v0.4를 결정합니다.)

[vic666reg — S26: `CONTRACT v0.4` 후보 `obs["units"]` 슬롯 예약(`16 own + 8 foreign` 등) 반사실 정량 분석 (`sim/obs_audit.py` 읽기 전용) + `deity 90/90` 불변 검증]

최신 `main`(PR #75 + #76 + #77 병합 후)에서 `s26-units-slot-reservation-analysis` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S25.md`, `docs/submissions/H26.md`, `sim/obs_audit.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S26.md`만 수정 · `rl/`은 아스트라가 병렬로 `A25` 작업 중이므로 건드리지 마세요! **게임 규칙·관측·보상·마스크 및 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. [P0 · `CONTRACT v0.4` 설계 근거 정량 분석] `obs["units"]` (`MAX_UNITS=24`) 슬롯 배분 후보 3종 반사실 비교 (`sim/obs_audit.py` 읽기 전용)
   - `sim/env.py`는 건드리지 않고, `sim/obs_audit.py`에서 현재 계약 정렬(A: `활성 → 아군 id순 → 외부 거리순`)과 아래 2가지 대안 정렬(모두 공개 정보 전용, `shape=(24, 16)` 100% 불변)을 동일 리플레이 스텝 위에서 반사실 비교하세요:
     - **안 B (`16+8` 최근접 예약)**: 활성 유닛 1 + 활성 기준 거리순 아군 최대 15기 + 거리순 가시 외부 유닛 최대 8기 (여유 슬롯은 남은 쪽으로 채움).
     - **안 C (`14+10` 최근접 예약)**: 활성 유닛 1 + 활성 기준 거리순 아군 최대 13기 + 거리순 가시 외부 유닛 최대 10기 (여유 슬롯은 남은 쪽으로 채움).
   - 측정 대상: `prince` `k=1` 96판(S25 동일 시드) + `king`/`emperor`/`deity` `assembly` 각 20~30판에서:
     1. 목표 수도 인접(거리 ≤ 2) 가시 적 수비대 포함률 (`A: 50.4%` → `B` / `C` 몇 %?),
     2. 목표 수도 인접(거리 ≤ 3) 아군 전선 유닛 포함률 (`A`는 id순이라 후방 유닛이 전선 아군을 밀어낼 수 있음 — 거리순 `B`/`C`로 바뀌면 전선 아군 포함률이 오히려 오르는지!),
     3. 결과 및 `CONTRACT v0.4` 권장안(도입 시 호환 영향·마이그레이션 메모 포함)을 `docs/submissions/S26.md`에 표로 정리하세요.

2. L1 검증 및 제출 (`docs/submissions/S26.md`)
   - 신규 `tests/sim/test_s26_units_reservation_audit.py`에 ① 안 A/B/C 반사실 비교기의 읽기 전용·결정론성·공개 정보 준수·`24`슬롯 불변, ② 아군 ≥24기 시드에서 안 B/C가 인접 적 유닛을 실제로 포함함을 검증, ③ **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S26.md` 작성, `S26: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
