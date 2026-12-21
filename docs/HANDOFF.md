# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[40단계 프롬프트](PROMPTS_PHASE40.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `39단계 감사 완료 (A37 PR #119 ✅ · S38 PR #120 ✅ · GPU-27A/B 원인 확정: sil=0.02 · v4._summary)` → **30차 `GPU-28A` (`cw=3 + sil=0`) + 40단계(`A38` ∥ `S39`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~38단계** | `H00~H42` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S37`, `A01~A36`, `CONTRACT v0.4`, `GPU-01~GPU-26A` (`k8·asm` 돌파!), PR #1~#118 병합 완료 (`origin/main` `a09f5d5`) | 완료 | ✅ 통과 |
| **39단계** | `A37` | **6.3 아스트라** | `rl/tactical_eval.py`에 `S37` `split_rollout`·`summarize_split` 연결(`official=false`, 금지 키 0건) + `--critic-warmup-updates` 전이 전달·동결 검증 (`aada73a`, PR #119 · Ready · SHA-256 4종 불변) | **사용자 수동 Merge** | ✅ 통과 |
| **39단계** | `S38` | **Claude** | `GATE_LADDERS["emperor"]` 예산(`4200`/`1000`) 및 동적 간격(`max(10000, cd, contact)`) `A36` 동기화 (`test_s36` 100% 복구, `n=128` 무충돌, PR #120 · Ready · `deity 90/90` 불변) | **사용자 수동 Merge** | ✅ 통과 |
| **실기 GPU** | `GPU-27A/B` | **사용자 (RTX 3050)** | `27A`: `cw=3`으로 `u10` 역대 최고 **`k8 43.8% (14/32)` + 원거리 `88.1%`**, 이후 **`sil=0.02`**로 `contact 0.094→0.000` 붕괴. `27B`: `v4` 분리 `_pool_context` 성공(`행군 ≥9 44.4%`, `pingpong 39.1%`), 단 **`v4._summary` 활성 슬롯 0 제거**로 원거리 `12.6~20.7%` 붕괴(`k8 0.125`) | 완료 → 30차 `GPU-28A` | ❌ 실패 *(원인 확정)* |
| **39단계-마감** | `H43` | **Gemini** | `A37`(#119) × `S38`(#120) Windows 교차 감사(`113 passed`, `ruff` 0건, `test_s36` 복구) + `GPU-27A/B` `A37 split` 3자 해부 + [PROMPTS_PHASE40.md](PROMPTS_PHASE40.md) 발행 | **PR 검토·병합** | ✅ 통과 |
| **실기 GPU (최단 완주)** | `GPU-28A` | **사용자 (RTX 3050)** | **`r29_cnt/best_ppo.pt` (`k8 43.8%`!)** → `--start-from-step g20_s128_v32_contact --critic-warmup-updates 3 --sil-coef 0 --entropy-coef 0.001 --lr 8e-5 --lr-max 1e-4` (`cw=3 + sil=0` 결합!) | **PR #119·#120·`H43` 병합 직후 즉시 실행** | ⬜ 미관측 |
| **40단계** | `A38` | **6.3 아스트라** | **`--arch v5`** (`v3` 활성 슬롯 0 보존 + `v4` 분리 `_pool_context`, 원거리 식별 단위 테스트) + `rl/run_gate.py --handover-weights best|latest` (기본 `best` 불변) | **PR #119·#120·`H43` 병합 후 새 Codex 채팅** | ⬜ 미관측 |
| **40단계** | `S39` | **Claude** | 읽기 전용 `prince contact` (`va_contact` / `tr_contact`) 물리 장벽 및 `S37` 실패 분해 기준표 (`sim/env.py`·`v0.4` 100% 불변) | **PR #119·#120·`H43` 병합 후 새 Claude 채팅 병렬** | ⬜ 미관측 |
| **실기 GPU (`v5` 검증)** | `GPU-28B` | **사용자 (RTX 3050)** | `A38` 병합 후 `--arch v5 --sil-coef 0 --critic-warmup-updates 3 --min-stage-updates 15 --handover-weights latest --entropy-coef 0.001 --lr 2e-4 --lr-max 2e-4` (`Gate-G 128/32`) | **`A38` 병합 직후 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - **PR #119** (`A37` · ✅ 통과) · **PR #120** (`S38` · ✅ 통과) · **`H43` PR** (Gemini · ✅ 통과)
   - 병합 후 로컬 `main` 최신화(`git checkout main && git pull origin main`)
   - `CONTRACT v0.4`는 `Gate-G` 완주 후 `Gate-H` 경계까지 동결 유지
2. **`[RTX 3050 GPU · 30차 GPU-28A (최단 Gate-G 완주!)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-28A`** (`r29_cnt/best_ppo.pt`, `cw=3 + sil=0`) 실행!
3. **`[40단계 병렬 · A38 ∥ S39 → GPU-28B]`**:
   - [docs/PROMPTS_PHASE40.md](PROMPTS_PHASE40.md) 섹션 1(`A38` · 새 Codex)과 섹션 2(`S39` · 새 Claude)를 병렬 착수하고, `A38` 병합 후 `GPU-28B` (`--arch v5 --sil-coef 0`)로 전 구간 검증합니다.
   - `GPU-28A` 또는 `GPU-28B` 완주(`contact ≥ 0.1875`) 즉시 공식 `deity` T1 30시드 A/B 실행 후 `Gate-H (king)` + `CONTRACT v0.5` 심의로 이행합니다.
