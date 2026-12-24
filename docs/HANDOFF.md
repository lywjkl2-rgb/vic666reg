# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [Kaggle 가이드](KAGGLE_GUIDE.md) · **[49단계 프롬프트](PROMPTS_PHASE49.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `48단계 감사 완료 (A46 PR #147 ✅ · S46 PR #148 ✅ · GPU-35 원거리 붕괴 차단 & v8/mean-l2 설계 · Kaggle 200시드 자동 검증 ✅)` → **49단계(`A47` `v8`+`mean-l2` ∥ `S47` `b1` 옵트인) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~47단계** | `H00~H51` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S45`, `A01~A45`, `H51-sync`(#146 기병합 `c33cfd8`), `GPU-01~GPU-34`, PR #1~#146 병합 완료 | 완료 | ✅ 통과 |
| **48단계** | `A46` | **6.3 아스트라** | `v0.6a` 4옵션 공용 CLI 패스스루 + `RelayEnv` `restart_yield_gap=True` (PR #147 · `7451325`, Windows `73 passed`, SHA-256 4종 불변) | **PR #147 수동 병합 권장** (`H52` ✅) | ✅ 통과 |
| **48단계** | `S46` | **Claude** | 3,168판 `v0.6a` 기준선·엣지 3건 빈도 실측(PR #148, 코드 수정 0 · 첫 단계 **`prince · T120 · K=1 · yield_gap`** 확정) | **PR #148 수동 병합 권장** (`H52` ✅) | ✅ 통과 |
| **실기 GPU** | `GPU-35` | **사용자 (RTX 3050)** | `r36_k8_best` 출발 `asm40 → contact`, `logit-l2=0.001`: **`asm 0.3125`**, **110회 원거리 붕괴 차단(`u70 RNG 84.2%`, `pp 33.0%`, 신규 `[0,2]`)**. 단 `v7` 공유 간섭 + `mean(z²)` 마진 수축(`PASS 36.1%`)으로 `contact 0.125` | 완료 → `A47` → `GPU-36` | ❌ 실패 *(k8·asm 돌파)* |
| **Kaggle 200시드** | **`H51-sync`** | **사용자** | `eval.sync_ckpts kaggle-eval` 첫 무인 200시드 T1 완주 (`GPU-34` 릴레이 전용: `0/200`, 생존 `89.0→91.0→93.5%`, `BD 확장·군사·벌목=0.000`) | 상시 자동화 완료 | ✅ 통과 |
| **48단계-마감** | `H52` | **Gemini** | `A46`(#147)·`S46`(#148) Windows 감사 + `GPU-35 contact` 해부 + Kaggle 200시드 기록 + [PROMPTS_PHASE49.md](PROMPTS_PHASE49.md) *(단일 복붙 블록)* | **PR 검토·병합** | ✅ 통과 |
| **49단계** | `A47` | **6.3 아스트라** | 옵트인 **`--arch v8`** (`self.ranged_context` 분리, `+896` params) + **`--logit-mean-l2-coef`** (`mean_legal(z)²`만 억제, 마진 보존) | **새 Codex 채팅 (최우선 `P0`)** | ⬜ 미관측 |
| **49단계** | `S47` | **Claude** | `S45 §5.1` **`b1`** 옵트인 구현 (`conquest_edge_fixes` + `rome_capture_effects`, 모두 기본 꺼짐, `deity 90/90` 불변) | **새 Claude 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[사용자 수동 Merge]`**: `A46` PR #147 → `S46` PR #148 → `H52` PR 병합 (`git checkout main && git pull origin main`).
2. **`[49단계 병렬 · A47 (v8 + mean-logit-l2) ∥ S47 (b1 옵트인)]`**:
   - [docs/PROMPTS_PHASE49.md](PROMPTS_PHASE49.md)의 AI별 **단일 복붙 블록**을 각각 새 Codex(`A47`)·새 Claude(`S47`) 채팅창에 1회만 붙여넣어 병렬 착수합니다.
3. **`[RTX 3050 GPU · 38차 GPU-36 (A47 병합 직후)]`**:
   - `A47` 병합 직후 `--arch v8 --logit-mean-l2-coef 0.01 --eval-at-start` + `eval.sync_ckpts run-and-push`로 `Gate-G contact` 최종 돌파 및 `ckpt-latest` 자동 업로드!
   - 핵심 판정선: **`4..8/≥9 [C] ≥ 45%`**, **`RNG ≥ 80%`**, **`PASS+FORT ≤ 15%`**, **`contact ≥ 0.1875 (6/32)`**.
4. **`[v0.6a 1단계 파일럿]`**: `Gate-G` 완주 후 `S46` 확정 기준선(`prince · T120 · K=1 · yield_gap`, `conquest 38.0%`)으로 이행합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
