# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[50단계 프롬프트](PROMPTS_PHASE50.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `49단계 감사 완료 (A47 PR #150 기병합 ✅ · S47 PR #151 ✅ 병합 권장 · GPU-36 v8/ml2 구성요소 적중 & v7→v8 무손실 등가 실증)` → **50단계(`A48` `v7→v8`+`b1` CLI ∥ `S48` `b2` `peace_treaty`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~48단계** | `H00~H52` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S46`, `A01~A46`, `H51-sync`(#146), `GPU-01~GPU-35`, PR #1~#149 병합 완료 | 완료 | ✅ 통과 |
| **49단계** | `A47` | **6.3 아스트라** | 옵트인 **`--arch v8`**(`+896` params) + **`--logit-mean-l2-coef`** (PR #150 · `5af3d39` 기병합, Windows `80 passed`, SHA-256 4종 불변) | 병합 완료 (`H53` ✅) | ✅ 통과 |
| **49단계** | `S47` | **Claude** | `S45 §5.1` **`b1`** 옵트인(`conquest_edge_fixes` · `rome_capture_effects`, PR #151 · `3c2e44b`, `37 passed` + 처리량 **`-0.02%`**) | **PR #151 즉시 병합 권장** (`H53` ✅) | ✅ 통과 |
| **실기 GPU** | `GPU-36` | **사용자 (RTX 3050)** | `v8` + `ml2=0.01`, `l2=0.0`: **`P+F 0.0~0.1%` 박멸**, **`r38_k8_last` `≥9 [C] 38.0%`, `pp 37.4%`, `RNG 96.1%`**. 단 `ranged_context` 콜드스타트 + `k2 u0` 단락 + `l2=0` 분산 팽창(`R +3.57`)으로 `k8 best 0.219 @ u5` | 완료 → `A48` → `GPU-37` | ❌ 실패 *(구성요소 적중)* |
| **49단계-마감** | `H53` | **Gemini** | `A47`(#150)·`S47`(#151) 감사 + `S47` 처리량 A/B + `GPU-36 k8` 해부 + **`v7→v8` 등가 실증(`0.000e+00`)** + `sync_ckpts` `v0.6` 패스스루 + [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)·[PROMPTS_PHASE50.md](PROMPTS_PHASE50.md) | **PR 검토·병합** | ✅ 통과 |
| **50단계** | `A48` | **6.3 아스트라** | **`v7 → v8` 무손실 워밍업 업그레이드**(`context.0.* → ranged_context.0.*`) + `rl/relay.py` `b1` 2플래그 + `rl/run_gate.py` `v0.6a/b1` 패스스루 | **새 Codex 채팅 (최우선 `P0`)** | ⬜ 미관측 |
| **50단계** | `S48` | **Claude** | `S45 §5.1` **`b2` 옵트인 `peace_treaty`**(`PH_CITY` 92번 재사용, 기본 꺼짐) + `v0.6a + b1` (`prince T120 K=1/K=2`) 200시드 기준선 재측정 | **새 Claude 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[사용자 수동 Merge]`**: `S47` PR #151 → `H53` PR 병합 (`git checkout main && git pull origin main`).
2. **`[50단계 병렬 · A48 (v7→v8 + b1 CLI) ∥ S48 (b2 peace_treaty)]`**:
   - [docs/PROMPTS_PHASE50.md](PROMPTS_PHASE50.md)의 AI별 **단일 복붙 블록**을 각각 새 Codex(`A48`)·새 Claude(`S48`) 채팅창에 1회만 붙여넣어 병렬 착수합니다.
3. **`[선택 병렬 · Kaggle 트랙 A]`**: `A48` 대기 중 [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 A-1**(`v8 + ml2=0.01 + l2=0.0002 + min_upd=20` 풀체인) 및 **셀 A-2**(`v0.6a K=1` 200시드 기준선)를 무료 백그라운드로 병렬 실행 가능.
4. **`[RTX 3050 GPU · 39차 GPU-37 (A48 병합 직후)]`**:
   - `r36_k8_best(v7) → v8` 무손실 업그레이드 + `ml2=0.01` + `l2=0.0002` + `lr 5e-5/1e-4`로 `assembly(min_upd=25) → contact(70)` 돌파 + `eval.sync_ckpts run-and-push` → Kaggle 트랙 B 야간 `v0.6a` 1단계 학습 이행!

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
