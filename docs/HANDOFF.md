# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [23단계 프롬프트](PROMPTS_PHASE23.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `22단계 완료 (A21 PR #66 · S22 PR #67 · RTX 3050 14차 g20_k1 과적합 규명)` → `H23 완료 (PR #68)` → `23단계 (A22 ∥ S23 ∥ RTX 3050 g20_k2 조기종료 이어달리기)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~21단계** | `H00~H22` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 난이도, `MEDIEVAL_WALLS` 보정, `A19` 균형 SIL+잠재 셰이핑+`run_gate`, `S20`/`A20` `Gate-G`, `S21` 왕 해부, 13차 `hp100 25%` 돌파, PR #1~#65 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-12` | 사용자 (RTX 3050) | **14차 실측 (`g20_k1` 누적 50회)**: 훈련 정복 `19.95% → 43.04%` 급등 반면 보류 `0.4375 (iter 30) → 0.125 (iter 50)` 하락 → **32시드 과적합 명확 규명** (`best_ppo.pt` `0.4375` 보존, RAM `2185.59 MiB`, VRAM `54 MiB`) | 완료 | ⚠️ 확인 필요 (32시드 과적합 → `g20_k2` 조기종료 & `A22` 64시드 확장) |
| **22단계** | `A21` | **6.3 아스트라** | **`--preset gate_h` (`king` 7단계, 336 스냅샷) + `--stop-on-gate-pass` (조기 승급 종료) + `rl/export_summary.py` (`--compare-json`/`--strategy-diff` 연동)** · `567 passed`, Ruff 0건 (PR #66) | 사용자 수동 병합 대기 | ✅ 통과 |
| **22단계** | `S22` | **Claude** | **`king` vs `prince` $n=100$ 통계 확정(`contact` $p=6.7\times10^{-5}$, `assembly` $p=3.0\times10^{-4}$) + `emperor` 1,000판 전수 채집률(`1.9%`, `--max-seeds 2100`, 공성탑 0%)** · `567 passed` (PR #67) | 사용자 수동 병합 대기 | ✅ 통과 |
| **22단계-마감** | `H23` | **Gemini** | **`A21+S22+GPU-12` 통합 감사, `g20_k2` 즉시 이어달리기(`--stop-best-fitness`) & `--out --resume` 교정, 23단계(`A22 ∥ S23`) 편성 (PR #68)** | PR 검토 대기 | ✅ 통과 |
| **23단계** | `A22` | **6.3 아스트라** | **`rl/run_gate.py` `--train-size`/`--val-size`(64/32 과적합 해소) + `--start-from-step` + `S22 §5` `Gate-H` 게이트 하향(`14%`/`8%`) + `--preset gate_i` (`emperor`, `--max-seeds 2100`)** | **PR #66+#67+#68 병합 직후 (병렬)** | ⬜ 미관측 |
| **23단계** | `S23` | **Claude** | **`emperor` 중세 성벽(`200 HP`) 공성탑(`SIEGE_TOWER` 85% 우회) 합법 공략 가능성 읽기 전용 물리 검증 (`sim/siege_anatomy.py`) + `deity 90/90` 불변** | **PR #66+#67+#68 병합 직후 (병렬)** | ⬜ 미관측 |
| **실기 GPU** | `GPU-13` | **사용자 (RTX 3050)** | **`runs/g20_k1/best_ppo.pt` (`0.4375`) → `g20_k2` 조기 종료(`--stop-best-fitness 0.50`) 즉시 이어달리기** | **PR #66+#67+#68 병합 직후 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A21` (PR #66)**, **`S22` (PR #67)**, **`H23` (PR #68)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[즉시 병행 · RTX 3050 g20_k2 조기종료 이어달리기]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2의 **`g20_k2` (`--init-weights runs/g20_k1/best_ppo.pt --stop-best-fitness 0.50`)**를 실행합니다!
3. **`[23단계 · 2-AI 병렬 전달]`** [docs/PROMPTS_PHASE23.md](PROMPTS_PHASE23.md)의 **6.3 아스트라 (`A22`)** 와 **Claude (`S23`)** 프롬프트를 동시에 전달합니다.
