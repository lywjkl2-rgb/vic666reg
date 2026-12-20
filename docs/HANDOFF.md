# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[38단계 프롬프트](PROMPTS_PHASE38.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `37단계 감사 완료 (A35 PR #113 ✅ 통과 · S36 PR #114 ✅ 통과 · GPU-25 v3 k1~k4 최속 돌파 / k8 실패 원인 확정)` → **PR #113·#114·#115 병합 + 38단계(`A36` ∥ `S37`) & 28차 `GPU-26` 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~36단계** | `H00~H40` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S35`, `A01~A34`, `CONTRACT v0.4` 확정, `GPU-01~GPU-24`, PR #1~#112 병합 완료 (`origin/main` `d635608`) | 완료 | ✅ 통과 |
| **37단계** | `A35` | **6.3 아스트라** | `rl/tactical_eval.py` (`v3`/`v2` ↔ `S35` 전술 기하·실패 분해 원클릭 브리지, `worker_torch=False`, `forbidden_keys_in` 0건) + 혼합 `v1/v2/v3`·`Gate-H v3 --dry-run` 검증 (`171519f`, PR #113 · Ready · Windows 교차 검증 완주) | **사용자 수동 Merge** | ✅ 통과 |
| **37단계** | `S36` | **Claude** | 읽기 전용 `R18`/`R16` L2 반사실(`R16` 영향 `0` ✅, `R18` prince `k8` `p=0.0079` 🔄 `v0.5` 후보) + `GATE_LADDERS["emperor"]` 등록 및 `Gate-I cd` 수율 `1.03%` 예산 부족 규명 (PR #114 · Ready · `deity 90/90` 불변) | **사용자 수동 Merge** | ✅ 통과 |
| **실기 GPU** | `GPU-25` | **사용자 (RTX 3050)** | 27차 `a34_r27_v3` (`--arch v3`): **`k1 1.000`(5회)·`k2 0.906`(5회)·`k4 0.5625`(5회) 최속 돌파**, 근접·방향 편향 완치(`MOVE_AWAY 0.0%`, `MELEE_ADJ ATK 100%`). 단 **`k8` `best_fit 0.21875`·`pool 0 24/790 (3.04%)`** → ① 초고엔트로피 진입(`maxP 0.258`), ② 40엔티티 혼합 풀링 희석(`dist 4..8 C 32.2%`, `pingpong 47.8%`) 규명 | 완료 → 28차 `GPU-26` | ✅ 통과 (`k1~k4`) / ❌ 실패 (`k8`) |
| **37단계-마감** | `H41` | **Gemini** | `A35`(#113) × `S36`(#114) Windows 교차 감사(`99 passed`, `ruff` 0건) + `GPU-25 v3` `k8` 전술·엔트로피 해부 + `AGENTS.md` §4.6 모델 전환 게이트 선반영(`cfac194`) + [PROMPTS_PHASE38.md](PROMPTS_PHASE38.md) 발행 (PR #115) | **PR #115 검토·병합** | ✅ 통과 |
| **실기 GPU (선택 A)** | `GPU-26A` | **사용자 (RTX 3050)** | **빠른 검증**: `A35` 병합 직후 현 `v3`로 `--entropy-coef 0.001 --sil-coef 0 --lr 3e-4` 단독 실행(엔트로피 기아 해소 효과 확인) | PR #113 병합 직후 선택 실행 | ⬜ 미관측 |
| **38단계** | `A36` | **6.3 아스트라** | `--arch v4` (옵트인 `cities`/`units` 분리 집약 + 60° 등변성 + 다중 디코이 합성 탐색) + `rl/run_gate.py --min-stage-updates` + `gate_i` `emperor` 예산(`cd: max(130n, 4200)`, 비카운트다운 `max(30n, 1000)`) 및 오프셋 충돌 방어 | **PR #113·#114·#115 병합 후 새 Codex 채팅** | ⬜ 미관측 |
| **38단계** | `S37` | **Claude** | `v3` `k8` 실패 25시드 조기 선봉 소모 vs 후속 미합류(`pingpong`) 분해 + `v0.5 (R16+R18)` `Gate-G/H/I` 통과선 영향표 + `GATE_LADDERS["emperor"]` 예산 동기화 명세 (`sim/env.py`·`v0.4` 100% 불변) | **PR #113·#114·#115 병합 후 새 Claude 채팅 병렬** | ⬜ 미관측 |
| **실기 GPU (선택 B)** | `GPU-26B` | **사용자 (RTX 3050)** | **본 돌파(권장)**: `A36` 병합 후 `--arch v4 --min-stage-updates 15 --lr 3e-4 --lr-max 3e-4 --entropy-coef 0.001 --sil-coef 0.02 --sil-max-adv 0.3` (`Gate-G 128/32` 재도전) | **`A36` 병합 직후 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - **PR #113** (`A35` · ✅ 통과) · **PR #114** (`S36` · ✅ 통과) · **PR #115** (`H41` · `AGENTS.md` §4.6 포함 · ✅ 통과)
   - 병합 후 로컬 `main` 최신화(`git checkout main && git pull origin main`)
   - `CONTRACT v0.4`는 동결 유지합니다(`R16`·`R18`은 `v0.5` 후보로 대기).
2. **`[38단계 병렬 · A36 ∥ S37]`**:
   - [docs/PROMPTS_PHASE38.md](PROMPTS_PHASE38.md) 섹션 1(`A36` · 새 Codex 채팅)과 섹션 2(`S37` · 새 Claude 채팅)를 병렬 착수합니다.
3. **`[RTX 3050 GPU · 28차 GPU-26]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후, 빠른 검증(**선택 A `GPU-26A`**, 현 `v3`) 또는 **`A36` 병합 후 본 돌파(선택 B `GPU-26B`, `--arch v4`)** 를 실행합니다.
   - 공식 `deity` A/B는 `k8 0.40` 돌파 전까지 보류하며, 1차 게이트 지표는 `dist 4..8 closer_of_moves ≥ 45%`, `pingpong ≤ 35%`, `k8 pool 0 ≥ 15%`입니다.
