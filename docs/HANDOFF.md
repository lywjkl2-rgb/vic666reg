# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[39단계 프롬프트](PROMPTS_PHASE39.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `38단계 감사 완료 (A36 PR #116 ✅ · S37 PR #117 ✅ · GPU-26A k8·assembly 최초 돌파!)` → **29차 `GPU-27A` (`contact` 재개) + 39단계(`S38` ∥ `A37`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~37단계** | `H00~H41` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S36`, `A01~A35`, `CONTRACT v0.4`, `GPU-01~GPU-25`, `AGENTS.md` §4.6 게이트, PR #1~#115 병합 완료 (`origin/main` `b805f67`) | 완료 | ✅ 통과 |
| **38단계** | `A36` | **6.3 아스트라** | `--arch v4` (`149,211` 파라미터, CUDA `54 MiB`, `cities`/`units` 분리 집약, 60° 오차 `1.49e-7`) + `--min-stage-updates` + `gate_i` 예산(`4200`/`1000`) 및 동적 간격 (`5ab32ec`, PR #116 · Ready · 혼합 도시 greedy ⚠️ 실기 검증 대상) | **사용자 수동 Merge** | ✅ 통과 |
| **38단계** | `S37` | **Claude** | `k8` 실패 원인 분해(`FailureSplit`·`split_rollout`·`--failure-split`) + `CONTRACT v0.5 (R16+R18)` 통과선 영향표 + `Gate-I` 3줄 동기화 명세 (PR #117 · Ready · `deity 90/90` 불변) | **사용자 수동 Merge** | ✅ 통과 |
| **실기 GPU** | `GPU-26A` | **사용자 (RTX 3050)** | 28차 `a34_r28_v3_lowent` (`--arch v3 --entropy-coef 0.001 --sil-coef 0 --lr 3e-4`): **`k1(0.969)`·`k2(0.906)`·`k4(0.719)`·`k8(0.40625, 50회)`·`assembly(0.3125, 5회)` 사상 최초 돌파!** (`VRAM 56 MiB`, `RAM 2450 MiB`). `contact` `0.15625 (5/32)` 1판 차 미달(원인: `u=1..2 KL=0.031` 충격 → 원거리 `90.2→20.0%`) | 완료 → 29차 `GPU-27A` | ✅ 통과 (`k1~asm`) / ❌ 실패 (`contact`) |
| **38단계-마감** | `H42` | **Gemini** | `A36`(#116) × `S37`(#117) Windows 교차 감사(`125 passed`, `ruff` 0건, `test_s36` 예상 불일치 2건 확인) + `GPU-26A` `tactical_eval`·`va_contact`·엔트로피 해부 + [PROMPTS_PHASE39.md](PROMPTS_PHASE39.md) 발행 | **PR 검토·병합** | ✅ 통과 |
| **실기 GPU (최단 완주)** | `GPU-27A` | **사용자 (RTX 3050)** | `r28_asm`에서 `--start-from-step g20_s128_v32_contact --critic-warmup-updates 3 --lr 5e-5 --lr-max 8e-5 --entropy-coef 0.001 --sil-coef 0.02 --sil-max-adv 0.3`로 KL 충격 없이 `contact` 재개 (`6/32 = 0.1875` 돌파 도전!) | **PR #116·#117·`H42` 병합 직후 즉시 실행** | ⬜ 미관측 |
| **39단계** | `S38` | **Claude** | `S37 §5` 3줄 패치로 `GATE_LADDERS["emperor"]` 예산(`4200`/`1000`) 및 동적 간격(`max(10000, cd, contact)`)을 `A36`과 동기화(`test_s36` 복구 + `n=128` 오프셋 회귀 테스트) | **PR #116·#117·`H42` 병합 후 새 Claude 채팅** | ⬜ 미관측 |
| **39단계** | `A37` | **6.3 아스트라** | `rl/tactical_eval.py`에 `S37` `split_rollout`·`summarize_split` 연결 + `rl/run_gate.py --critic-warmup-updates` 전이 단계(`--start-from-step`·`k2~contact`) 회귀 검증 | **PR #116·#117·`H42` 병합 후 새 Codex 채팅 병렬** | ⬜ 미관측 |
| **실기 GPU (`v4` 대조)** | `GPU-27B` | **사용자 (RTX 3050)** | `A36` `--arch v4 --min-stage-updates 15 --critic-warmup-updates 3 --lr 2e-4 --lr-max 2e-4 --entropy-coef 0.001 --sil-coef 0.02 --sil-max-adv 0.3` 실행 (`v4` vs `v3` 실기 대조) | `GPU-27A` 완료 후 실행 | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - **PR #116** (`A36` · ✅ 통과) · **PR #117** (`S37` · ✅ 통과) · **`H42` PR** (Gemini · ✅ 통과)
   - 병합 후 로컬 `main` 최신화(`git checkout main && git pull origin main`)
   - `CONTRACT v0.4`는 `Gate-G` 완주 후 `Gate-H` 경계까지 동결 유지 (`v0.5` 최소 변경안: `H assembly 0.14→0.12`, `I hp150 0.17→0.15` 대기)
2. **`[RTX 3050 GPU · 29차 GPU-27A (최단 Gate-G 완주!)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-27A`** (`r28_asm` → `contact` 재개) 실행!
3. **`[39단계 병렬 · S38 ∥ A37 → GPU-27B]`**:
   - [docs/PROMPTS_PHASE39.md](PROMPTS_PHASE39.md) 섹션 1(`S38` · 새 Claude)과 섹션 2(`A37` · 새 Codex)를 병렬 착수하고, `GPU-27A` 이후 `GPU-27B` (`--arch v4`)로 대조 검증합니다.
   - `GPU-27A` 또는 `GPU-27B` 완주(`contact ≥ 0.1875`) 즉시 공식 `deity` T1 30시드 A/B 실행 후 `Gate-H (king)` + `CONTRACT v0.5` 심의로 이행합니다.
