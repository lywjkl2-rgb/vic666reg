# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[53단계 프롬프트](PROMPTS_PHASE53.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **`Gate-H` (`king`) 7단계 전 단계 통과! (`h_hp150 15.6%` 교사 추월 ✅)** · `52단계 감사 완료 (A50 #160 · S50 #161 ✅ 병합 승인)` → **53단계(`S51` `b5 war_weariness` + `food=1.0` 교정 ∥ `A51` `--amenities` & `B-3` 브릿지 검증 ∥ Kaggle `I-1 Gate-I` & `B-3 T1→T120`)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~51단계** | `H00~H55` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S49`, `A01~A49`, `50a1b`(`Gate-G` 돌파 `0.219`), PR #1~#159 병합 완료 (`origin/main @ dad8d6c`) | 완료 | ✅ 통과 |
| **클라우드 돌파** | **`H-1` (`Gate-H king`)** | **사용자 (Kaggle 무료)** | **`Gate-H` 7단계 전 통과!** `k1/k2 0.969 · k4 0.875 · k8 0.750 · hp150 0.594 · asm 0.406 · contact 0.094 (@u55)` (`RAM ≤ 1.30 GB`). **`h_hp150` `5/32 (15.6%)` 교사 추월!** | **`import-tar --push`** → **`I-1` (`hp150.pt` 출발)** | **✅ 통과** |
| **클라우드 진단** | `B-2` (`v0.6a+b1 K=1`) | **사용자 (Kaggle 무료)** | `T1→T120` 120회: `yield_gap` 내정 향상(`cum_y +37.6%`, `R -0.194 → -0.084`), 단 `rollout_conquests=0/414` 정복 0% → **`B-3` 브릿지로 대체** | 진단 완료 | ❌ 실패 |
| **52단계** | `A50` | **6.3 아스트라** | `--loyalty` + `--obs-cities-columns {16,20}` CLI + `v3~v8` `16→20` 무손실 0-패딩 확장 (PR #160 OPEN, `MERGEABLE/CLEAN`) | **PR #160 수동 병합 승인** (`H56` ✅) | ✅ 통과 |
| **52단계** | `S50` | **Claude** | 옵트인 `b4 amenities` + 200시드 `K=1` 비교 (`35.5%→35.0%`, PR #161 OPEN, `MERGEABLE/CLEAN`, 격리 통합 `183 passed`, 로컬 `-0.81%`) | **PR #161 수동 병합 승인** (`H56` ✅, `food: 1.0` 교정은 `S51`) | ✅ 통과 |
| **52단계-마감** | `H56` | **Gemini** | `A50`/`S50` 감사 + `H-1` 전술 해부 + `B-2` 원인 진단 + `sync_ckpts` `"kaggle"` 오탐 수정/`--amenities`/`--obs-cities-columns` + `contract_checker` 18열 범위 + [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)·[PROMPTS_PHASE53.md](PROMPTS_PHASE53.md) (`tests/eval` **`77 passed`**) | **PR 검토·병합** | ✅ 통과 |
| **53단계** | `S51` | **Claude** | `S50 §1.1 #1` `food: 1.0` 교정 + `S45 §5.1 b5` 옵트인 `war_weariness`(19열 자국 채움) + `K=1` 200시드 A/B (`b1~b5` 완성) | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **53단계** | `A51` | **6.3 아스트라** | `--amenities` CLI 패스스루 + `B-3` 혼합 브릿지 L1/메모리 프로파일 + `train.jsonl` `eval_reward` 진단 필드 | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |
| **클라우드 2트랙** | `I-1` / `B-3` | **사용자 (Kaggle 무료)** | **트랙 1**: `Gate-I emperor` (`hp150.pt` 출발) · **트랙 2**: `v0.6a+b1 K=1` **50:50 Relay+Fresh 브릿지** (`gamma=0.995`, `steps=1024`) | **`Save & Run All` 2병렬** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[사용자 수동 Merge]`**: `A50` PR #160 → `S50` PR #161 → `H56` PR 병합 (`git checkout main && git pull origin main`).
2. **`[H-1 ckpt-latest 승격 · 1줄]`**: `.venv\Scripts\python.exe -m eval.sync_ckpts import-tar C:\Users\User\Downloads\vic666_kag_h_v8_lr1e4.tar.gz --dest runs\imported_ckpts --push --run-tag kag_h_v8_ml2_l2_lr1e4`
   - *Downloads 정리*: `vic666_kag_v8_lr1e4.tar.gz`·`vic666_v06ab1_k1_s42.tar.gz` **삭제 가능**, `vic666_kag_h_v8_lr1e4.tar.gz`는 위 승격 후 삭제 가능.
3. **`[클라우드 2트랙 병렬 투입]`**: [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 I-1 (`Gate-I emperor`)** · **셀 B-3 (`v0.6a+b1 K=1` 50:50 브릿지)** 를 각각 새 Kaggle 노트북에서 **`Save Version → Save & Run All (Commit)`**.
4. **`[53단계 병렬 · S51 (b5 war_weariness) ∥ A51 (--amenities & B-3)]`**: [docs/PROMPTS_PHASE53.md](PROMPTS_PHASE53.md) 단일 복붙 블록을 새 Claude(`S51`)·새 Codex(`A51`) 채팅창에 전달.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
