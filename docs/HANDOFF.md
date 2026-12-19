# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [24단계 프롬프트](PROMPTS_PHASE24.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `23단계 완료 (A22 PR #69 · S23 PR #70 · RTX 3050 15차 g20_k2 과적합 재확인)` → `H24 완료 (PR #71)` → `24단계 (A23 ∥ S24 ∥ RTX 3050 Gate-G 64/32 확장)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~22단계** | `H00~H23` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 난이도, `MEDIEVAL_WALLS` 보정, `A19~A21` 균형 SIL+잠재 셰이핑+`run_gate`+`Gate-H`+조기종료, `S20~S22` 시간 계단·왕 $n=100$·황제 진단, 13차 `hp100 25%` 돌파, PR #1~#68 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-13` | 사용자 (RTX 3050) | **15차 실측 (`g20_k2`, 32시드, 35회)**: 균형 SIL `3,635:3,631`, 훈련 `k2 34.7%`·`k1 47.3%`, 보류 `0.1875` 정체 → **32시드 과적합 재확인** (`g20_k4` 보류, RAM `2239.39 MiB`, VRAM `54 MiB`) | 완료 | ⚠️ 확인 필요 (→ `A22` 64/32 확장) |
| **23단계** | `A22` | **6.3 아스트라** | **`--train-size 64 --val-size 32` (`g20_s64_v32_*` 분리, 384 스냅샷) + `--start-from-step` + `Gate-H` 보정(`0.14`/`0.08`) + `emperor` `--preset gate_i`** · `594 passed`, Ruff 0건 (PR #69) | 사용자 수동 병합 대기 | ✅ 통과 |
| **23단계** | `S23` | **Claude** | **`emperor` 중세 성벽(`200 HP`) 공성탑 검증**: 규칙 버그 0건(`146/146` 합법), `conquest` 0% 원인은 `CONSTRUCTION` 미도달, **공성탑 `20%` vs 공성추 `0%` ($p=1.3\times10^{-4}$)** · `595 passed` (PR #70) | 사용자 수동 병합 대기 | ✅ 통과 |
| **23단계-마감** | `H24` | **Gemini** | **`A22+S23+GPU-13` 통합 감사, Gate-G 64/32 확장 즉시 투입 & `export_summary` 진단 가이드, 24단계(`A23 ∥ S24`) 편성 (PR #71)** | PR 검토 대기 | ✅ 통과 |
| **24단계** | `A23` | **6.3 아스트라** | **일반화·과적합 억제(`--sil-max-per-seed`, `--weight-decay`, `log_summary` 일반화 격차) + `rl/run_gate.py --post-eval` (`eval_compare` + `export_summary` + `--strategy-diff` 자동화)** | **PR #69+#70+#71 병합 직후 (병렬)** | ⬜ 미관측 |
| **24단계** | `S24` | **Claude** | **최종 난이도 `difficulty="deity"` 1,000판 전수 채집률(`contact`/`assembly`/`hp150`/`countdown`) & 중세 성벽 `--tower-probe` 물리 기준선 확정 + `deity 90/90` 불변** | **PR #69+#70+#71 병합 직후 (병렬)** | ⬜ 미관측 |
| **실기 GPU** | `GPU-14` | **사용자 (RTX 3050)** | **Gate-G 64/32 확장 풀 무인 실행 (`--train-size 64 --val-size 32 --stop-on-gate-pass`) + `g20_k2` 전략 요약 진단** | **PR #69+#70+#71 병합 직후 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A22` (PR #69)**, **`S23` (PR #70)**, **`H24` (PR #71)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[즉시 병행 · RTX 3050 Gate-G 64/32 확장 실행]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2의 **`g20_k2` 전략 요약 스냅샷 + `rl.run_gate --preset gate_g --train-size 64 --val-size 32 --sil-balance-pools --shaping-coef 0.05 --stop-on-gate-pass`**를 실행합니다!
3. **`[24단계 · 2-AI 병렬 전달]`** [docs/PROMPTS_PHASE24.md](PROMPTS_PHASE24.md)의 **6.3 아스트라 (`A23`)** 와 **Claude (`S24`)** 프롬프트를 동시에 전달합니다.
