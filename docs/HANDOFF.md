# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [22단계 프롬프트](PROMPTS_PHASE22.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `21단계 완료 (A20 PR #63 · S21 PR #64 · RTX 3050 13차 hp100 25% 돌파!)` → `H22 완료 (PR #65)` → `22단계 (A21 ∥ S22 ∥ RTX 3050 Gate-G 무인 실측)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~20단계** | `H00~H21` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 난이도, `MEDIEVAL_WALLS` 보정, `A19` 균형 SIL+잠재 셰이핑+`run_gate`, `S20` 시간 계단·집결 풀, PR #1~#62 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-11` | 사용자 (RTX 3050) | **13차 실측 (Gate-F2 · `rl.run_gate` 무인 첫 검증)**: **`f18_hp100` `60/554` (지속 `28승 46.7%`, `best=0.250` 최초 숙련도 게이트 돌파!)**, `f18_hp125` `24승`/`best=0.125` 안전 중단 (RAM `2220.49 MiB`, VRAM `54 MiB`) | 완료 | ✅ 통과 (`hp100` 돌파 → Gate-G) |
| **21단계** | `A20` | **6.3 아스트라** | **`capture_countdown` & `assembly` `rl/relay.py` CLI + `rl/run_gate.py --preset gate_g`** (6단계 `k1→contact`) · 288 스냅샷 · `542 passed`, Ruff 0건 (PR #63) | 사용자 수동 병합 대기 | ✅ 통과 |
| **21단계** | `S21` | **Claude** | **`difficulty="king"` (`T35` 고대 성벽 ON) 시간 계단(`100/100/97/97%`) & 집결 풀(`33%`) 물리 해부** + `--compare-json`↔`--strategy-diff` 교차 검증 · `541 passed` (PR #64) | 사용자 수동 병합 대기 | ✅ 통과 (`king` vs `prince` $n=100$ → `S22`) |
| **21단계-마감** | `H22` | **Gemini** | **`A20+S21+GPU-11` 통합 감사, Gate-G 즉시 무인 실행 & Gate-H(`king`) 가이드 반영, 22단계(`A21 ∥ S22`) 편성 (PR #65)** | PR 검토 대기 | ✅ 통과 |
| **22단계** | `A21` | **6.3 아스트라** | **`rl/run_gate.py --preset gate_h` (`king`, `S21 §5.1`) + `--stop-on-gate-pass` (후반 drift 방지) + `rl/export_summary.py` (`S20 --compare-json` 연동)** | **PR #63+#64+#65 병합 직후 (병렬)** | ⬜ 미관측 |
| **22단계** | `S22` | **Claude** | **`S21 §5.3 #2` `king` vs `prince` 집결 풀 $n=100$ 통계 확정 + `emperor` (`T62` 중세 성벽 ON) 채집률/예산 선제 진단 + `deity 90/90` 불변** | **PR #63+#64+#65 병합 직후 (병렬)** | ⬜ 미관측 |
| **실기 GPU** | `GPU-12` | **사용자 (RTX 3050)** | **Gate-G 6단계 무인 실행 (`python -m rl.run_gate --preset gate_g --sil-balance-pools --shaping-coef 0.05`)** — $k1 \to k2 \to k4 \to k8 \to \text{assembly} \to \text{contact}$ | **PR #63+#64+#65 병합 직후 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A20` (PR #63)**, **`S21` (PR #64)**, **`H22` (PR #65)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[즉시 병행 · RTX 3050 Gate-G 무인 실행]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2의 **`python -m rl.run_gate --preset gate_g --sil-balance-pools --shaping-coef 0.05`**를 한 줄로 실행합니다!
3. **`[22단계 · 2-AI 병렬 전달]`** [docs/PROMPTS_PHASE22.md](PROMPTS_PHASE22.md)의 **6.3 아스트라 (`A21`)** 와 **Claude (`S22`)** 프롬프트를 동시에 전달합니다.
