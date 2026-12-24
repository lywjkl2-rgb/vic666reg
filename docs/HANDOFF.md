# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[44단계 프롬프트](PROMPTS_PHASE44.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `43단계 감사 완료 (A41 PR #132 기병합 ✅ · S42 PR #133 CRLF 테스트 1줄 보완 ❌ · GPU-30 PASS 완치 & v5 크리틱 편향 규명)` → **44단계(`A42` `v6` 불변 크리틱 ∥ `S42-fix`) → 33차 `GPU-31` 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~42단계** | `H00~H46` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S41`, `A01~A40`, `CONTRACT v0.4`, `GPU-01~GPU-29B`, PR #1~#131 병합 완료 | 완료 | ✅ 통과 |
| **43단계** | `A41` | **6.3 아스트라** | 옵트인 `--gae-lambda-mode {step,turn}` (`gae()` `lam` 턴 경계 적용, 기본 `step` & SHA-256 4종 불변) + `rl/run_gate.py` `--gae-lambda` 전달 (PR #132 · `a300379`) | 기병합 유지 (`H47` ✅) | ✅ 통과 |
| **43단계** | `S42` | **Claude** | 읽기 전용 `--render-from <json>` (0.17s) + 옵트인 `--v05-wall-strata` (`v0.5×horizon` 성벽 층별 정복률, Fisher $p=1.0$). **단 Windows `:324` CRLF 테스트 1건 실패** (PR #133 · OPEN) | **`S42-fix` 후 재검증·병합** | ❌ 실패 *(테스트 1줄)* |
| **실기 GPU** | `GPU-30` | **사용자 (RTX 3050)** | `v5`, `γ·λ turn`, `sil=0`, `min_upd=15`, `ent=0.001`, `lr=1.5e-4`: **`PASS 53.3%→2.0%` 완치**·`k8 u1..10 p0 15.9%` 회복. 단 **`v5` 공유·활성유닛 편향 크리틱**(`V` 진폭 `0.064→0.226`)으로 `RNG/MOVE` 음수·`FORT` 양수 역전 + `ent=0.001` 조기 잠금 (`k8 0.15625`, `FORT 59.3%`) | 완료 → `A42` → `GPU-31` | ❌ 실패 *(원인 확정)* |
| **43단계-마감** | `H47` | **Gemini** | `A41`(#132) × `S42`(#133) Windows 교차 감사(`89 passed, 1 skipped, 1 failed`) + `GPU-30` `k8` 전술·확률·크리틱 반사실 해부 + [PROMPTS_PHASE44.md](PROMPTS_PHASE44.md) 발행 | **PR 검토·병합** | ✅ 통과 |
| **44단계** | `A42` | **6.3 아스트라** | 옵트인 **`--arch v6` (`InvariantCriticHybridPolicy`)** — 액터 `v5` 동일, 크리틱만 **완전 분리 큐-불변 공개 인코더** + `rollout_v_turn_std`·`rollout_entropy` 로깅 | **새 Codex 채팅 (최우선 `P0`)** | ⬜ 미관측 |
| **44단계** | `S42-fix` | **Claude** | PR #133 `tests/sim/test_s42_render_from_and_wall_strata.py:324` Windows `\r\n → \n` 정규화 1줄 수정 | **PR #133 보완 (경량)** | ⬜ 미관측 |
| **실기 GPU (`Gate-G` 돌파)** | `GPU-31` | **사용자 (RTX 3050)** | `A42` 병합 후 `--arch v6 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 --sil-coef 0 --critic-warmup-updates 3 --entropy-coef 0.002 --min-stage-updates 10 --handover-weights best --lr 1e-4 --lr-max 1.5e-4` | **`A42` 병합 직후 즉시 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[44단계 병렬 · A42 (최우선) ∥ S42-fix (경량)]`**:
   - [docs/PROMPTS_PHASE44.md](PROMPTS_PHASE44.md) 섹션 1(`A42` · 새 Codex)과 섹션 2(`S42-fix` · Claude PR #133)를 병렬 착수합니다.
   - `CONTRACT v0.4`는 `Gate-G` 완주 후 `Gate-H` 경계까지 동결 유지합니다.
2. **`[사용자 수동 Merge]`**:
   - **`H47` PR** (Gemini · ✅ 통과)
   - **PR #133 (`S42-fix`)**: Windows `:324` 재검증 통과 후 병합
   - **`A42` PR**: 감사 통과 후 병합 → `git checkout main && git pull origin main`
3. **`[RTX 3050 GPU · 33차 GPU-31 (A42 병합 직후)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-31`** 실행!
   - 핵심 판정선: `k8` 진입 **`rollout_v_turn_std ≤ 0.015`**, `p0 ≥ 15%`, `k8 ≥ 0.40`, **`원거리 ATK ≥ 85%`**, **`후방 PASS+FORT ≤ 20%`**, **`contact ≥ 0.1875 (6/32)`**.
   - 완주 즉시 공식 `deity` T1 30시드 A/B 실행 후 `Gate-H (king)` + `CONTRACT v0.5` (`contact θ=0.08`, `assembly θ=0.12`, 성벽 층별 정복률 병기만 유지) 일괄 심의로 이행합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist` · 문서 안내만 유지)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 로컬 **`-n 2`** (미설치 시 1코어 폴백). `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz` (`king` 8풀 `2m39s → 0.7s`). 표 문구·요약만 재출력할 때는 `S42` 병합 후 **`--render-from <저장한 --json>`** (0.17s) 우선 사용.
- **P3 (`@pytest.mark.slow` 2단계 L1)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전에만 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` `deity_fp` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시, 70분+ 수집은 분할 또는 표본 상한 지정.
