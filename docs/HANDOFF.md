# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [Kaggle 가이드](KAGGLE_GUIDE.md) · **[45단계 프롬프트](PROMPTS_PHASE45.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `44단계 감사 완료 (A42 PR #135 ✅ · S42-fix PR #133 ✅ · GPU-31 PASS·FORT 동시 완치 & ranged 비대칭 규명)` → **45단계(`A43` `--arch v7` ∥ `S43` `v0.6` 설계) → 34차 `GPU-32` 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~43단계** | `H00~H47` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S42`, `A01~A41`, `CONTRACT v0.4`, `GPU-01~GPU-30`, PR #1~#134 병합 완료 | 완료 | ✅ 통과 |
| **44단계** | `S42-fix` | **Claude** | PR #133 `:324` Windows CRLF 정규화 1줄 수정 (기병합 `4a48867`) | 기병합 유지 (`H48` ✅) | ✅ 통과 |
| **44단계** | `A42` | **6.3 아스트라** | 옵트인 `--arch v6` (큐-불변 독립 크리틱, `params=185,115`) + `rollout_v_turn_std`·`rollout_entropy` 로깅 (PR #135 · `9c06156`) | 기병합 유지 (`H48` ✅) | ✅ 통과 |
| **실기 GPU** | `GPU-31` | **사용자 (RTX 3050)** | `v6`, `γ·λ turn`, `sil=0`, `min_upd=10`, `ent=0.002`, `lr=1e-4`: **`PASS`·`FORT` 동시 완치**(`후방 P+F 2.2~16.2%`, `v_std=0.0111`, `pingpong 33.4%`, `행군 ≥9 [C] 49.9%`). 단 **`self.ranged` 헤드 비대칭**(`MOVE` 컨텍스트만 존재)으로 원거리 `86.2%→2.1%` (`k8 0.2500`) | 완료 → `A43` → `GPU-32` | ❌ 실패 *(원인 확정)* |
| **44단계-마감** | `H48` | **Gemini** | `A42`(#135)·`S42-fix`(#133) Windows 감사(`77 passed, 1 skipped`) + `GPU-31` 해부 + 3대 전략 검토(권장안 A 채택) + [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) + [PROMPTS_PHASE45.md](PROMPTS_PHASE45.md) | **PR 검토·병합** | ✅ 통과 |
| **45단계** | `A43` | **6.3 아스트라** | 옵트인 **`--arch v7` (`SymmetricRangedHybridPolicy`)** — `self.ranged`에 `RANGED_OFFSETS` 18방향 개체 컨텍스트 대칭 부여 (`self.context` 공유) | **새 Codex 채팅 (최우선 `P0`)** | ⬜ 미관측 |
| **45단계** | `S43` | **Claude** | `CONTRACT v0.6` 사전 설계 메모(`docs/submissions/S43.md` 문서 전용: AI 비수도 성벽, 점령 후 계속 진행, 충성도·쾌적도·전쟁피로도) | **새 Claude 채팅 (경량 설계)** | ⬜ 미관측 |
| **실기 GPU (`Gate-G` 돌파)** | `GPU-32` | **사용자 (RTX 3050)** | `A43` 병합 후 `--arch v7 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 --sil-coef 0 --critic-warmup-updates 3 --entropy-coef 0.002 --min-stage-updates 10 --handover-weights best --lr 1e-4 --lr-max 1.5e-4` | **`A43` 병합 직후 즉시 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (권장안 A)

1. **`[45단계 병렬 · A43 (최우선) ∥ S43 (문서 설계)]`**:
   - [docs/PROMPTS_PHASE45.md](PROMPTS_PHASE45.md) 섹션 1(`A43` · 새 Codex)과 섹션 2(`S43` · 새 Claude)를 병렬 착수합니다.
   - `CONTRACT v0.4`는 `Gate-G` 완주 전까지 동결 유지합니다.
2. **`[사용자 수동 Merge]`**: `H48` PR → `A43` PR · `S43` PR (감사 통과 후 병합 → `git checkout main && git pull origin main`)
3. **`[RTX 3050 GPU · 34차 GPU-32 (A43 병합 직후)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-32`** 실행!
   - 핵심 판정선: **`원거리 ATK ≥ 70%`**, **`후방 PASS+FORT ≤ 20%`**, **`k8 ≥ 0.40`**, **`contact ≥ 0.1875 (6/32)`**.
4. **`[Gate-G 완주 직후 전환]`**:
   - [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)로 **200~1,000시드 대규모 검증** 및 장기 학습 이원화
   - `S43` 메모를 바탕으로 **`CONTRACT v0.5/v0.6`** (점령 후 계속 진행 `--continue-after-capital` + AI 비수도 성벽 + 충성도/쾌적도/전쟁피로도) 일괄 심의 착수.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
