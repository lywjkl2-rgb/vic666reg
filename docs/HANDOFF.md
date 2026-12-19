# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [21단계 프롬프트](PROMPTS_PHASE21.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `20단계 완료 (A19 PR #60 · S20 PR #61)` → `H21 완료 (PR #62)` → `21단계 (A20 ∥ S21 ∥ RTX 3050 Gate-F2 무인 실측)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~18단계** | `H00~H19` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 난이도, `6w×2e`, `MEDIEVAL_WALLS` 보정, `A16~A18` 대행 독립 검토 전부 `✅ 통과`, `--strategy-diff`, PR #1~#57 | 완료 | ✅ 통과 |
| **19단계** | `S19` | Claude | `A18` 독립 검토 `✅ 통과` · `hp75→contact` 절벽 물리 정량 해부 (`sim/siege_anatomy.py --cliff`, 1,650 롤아웃) · `505 passed` (PR #58) | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-10` | 사용자 (RTX 3050) | 12차 실측(`f18_hp100`): `A18` RAM `-47.85 MiB`, `hp100 38/504`, 보류 `best=0.125` 안전 중단 + `rl/run_gate.py` 제안 | 완료 | ⚠️ 확인 필요 (→ Gate-F2 / Gate-G) |
| **19단계-마감** | `H20` | Gemini | `S19+GPU-10` 감사, `A18` `✅ 통과` 승격, `tests/eval` 실제 키 정렬, 아스트라 복귀 인수인계서 발행 & 3-AI 분담 복원 (PR #59) | 완료 | ✅ 통과 |
| **20단계** | `A19` | **6.3 아스트라 (복귀)** | **풀별 균형 SIL(`40:0→20:20`) + 폭발/지속 공성·공개 HP 로깅 + 옵트인 잠재 셰이핑(`--shaping-coef`) + 무인 러너(`rl/run_gate.py`)** · `516 passed`, Ruff 0건 (PR #60) | 사용자 수동 병합 대기 | ✅ 통과 |
| **20단계** | `S20` | **Claude** | **역방향 $k$-턴 시간 계단(`play_to_capture_countdown`: 기준선 `100/100/100/97%`) + 집결 풀(`47%`) + `replay_inspector --compare-json`** · `517 passed`, Ruff 0건 (PR #61) | 사용자 수동 병합 대기 | ✅ 통과 |
| **20단계-마감** | `H21` | **Gemini** | **`A19+S20` 통합 감사, `CONTRACT v0.3.5` `turns_before_capture` 반영, Gate-F2 즉시 무인 실측 & Gate-G 편성 (PR #62)** | PR 검토 대기 | ✅ 통과 |
| **21단계** | `A20` | **6.3 아스트라** | **`S20 §5.1` 연동: `rl/relay.py` `--target capture_countdown` / `--min-units`/`--max-dist` CLI + `rl/run_gate.py --preset gate_g`** ($k1\to k8\to\text{assembly}\to\text{contact}$) | **PR #60+#61+#62 병합 직후 (병렬)** | ⬜ 미관측 |
| **21단계** | `S21` | **Claude** | **`difficulty="king"` (`T35` 고대 성벽 ON) 시간 계단($k=1,2,4,8$) & 집결 풀 물리 기준선 해부** + `deity 90/90` 불변 검증 | **PR #60+#61+#62 병합 직후 (병렬)** | ⬜ 미관측 |
| **실기 GPU** | `GPU-11` | **사용자 (RTX 3050)** | **Gate-F2 무인 실측 (`python -m rl.run_gate --preset gate_f --sil-balance-pools --shaping-coef 0.05 --force`)** — 균형 SIL + 잠재 셰이핑 + 무인 러너 실기 검증 | **PR #60+#61+#62 병합 직후 (병렬)** | ⬜ 미관측 |

---

## 2. `AGENTS.md` §5 임시 위임 기록 (**종료 · 원담당 복귀 및 인수 완료**)

- 6.3 아스트라가 `A19` (PR #60)로 복귀하여 `A16~A18` 대행 코드 및 회귀 테스트 인수를 공식 확인했습니다. 현재 정상 3-AI 병렬 분담 체제(`AGENTS.md` §2)로 운영 중입니다.

---

## 3. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A19` (PR #60)**, **`S20` (PR #61)**, **`H21` (PR #62)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[21단계 · 2-AI 병렬 + RTX 3050 즉시 병행]`**:
   - **6.3 아스트라 (`A20`)** & **Claude (`S21`)**: [docs/PROMPTS_PHASE21.md](PROMPTS_PHASE21.md)의 두 프롬프트를 동시에 전달합니다.
   - **사용자 RTX 3050 (`Gate-F2`)**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2의 **`rl/run_gate --preset gate_f --sil-balance-pools --shaping-coef 0.05 --force`**를 한 줄로 무인 실행합니다!
