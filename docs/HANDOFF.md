# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[52단계 프롬프트](PROMPTS_PHASE52.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **`Gate-G` 사상 최초 돌파! (`50a1b` `contact 0.21875 @u20` ✅)** · `51단계 감사 완료 (A49 #157 · S49 #158 ✅ 병합 승인)` → **52단계(`S50` `b4 amenities` ∥ `A50` `b3 20열` ∥ Kaggle `Gate-H` & `T1→T120`)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~50단계** | `H00~H54` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S48`, `A01~A48`, `H51-sync`(#146), `GPU-01~GPU-37`, PR #1~#156 병합 완료 | 완료 | ✅ 통과 |
| **클라우드 돌파** | **`50a1b` / `50a1a`** | **사용자 (Kaggle 무료)** | **`v8` 처음부터(`ml2=0.01, l2=0.0002, min_upd=20`) `Gate-G` 6단계 최초 완주!** `50a1b`(`lr 1e-4/1.5e-4`): `k8 0.625 · asm 0.594 · contact 0.219 (@u20)` (역대 신기록, `RAM ≤ 1.26 GB`) | **`import-tar --push`** → `Gate-H` / `T1→T120` | **✅ 통과** |
| **51단계** | `A49` | **6.3 아스트라** | `--peace-treaty` CLI 패스스루 + `run_gate` `--eval-interval`/`--seed` + CPU `2T` 최적 확인 + `b3` 20열 메모 12항목 (PR #157 OPEN, `MERGEABLE/CLEAN`, `483 passed`) | **PR #157 수동 병합 승인** (`H55` ✅) | ✅ 통과 |
| **51단계** | `S49` | **Claude** | `defeat_mil`(`35→0` 단서 제거) + `obs_cities_columns=20` 뼈대(`_NOT_STATE_CONFIG`) + 옵트인 `loyalty=False` (PR #158 OPEN, `MERGEABLE/CLEAN`, 격리 통합 `162 passed`, 20열 `-0.88%`) | **PR #158 수동 병합 승인** (`H55` ✅) | ✅ 통과 |
| **51단계-마감** | `H55` | **Gemini** | `A49`(#157)·`S49`(#158) 감사 + `50a1b` 회수/전술 해부 + `contract_checker` 20열 FoW + `sync_ckpts --loyalty` + [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)·[PROMPTS_PHASE52.md](PROMPTS_PHASE52.md) | **PR 검토·병합** | ✅ 통과 |
| **52단계** | `S50` | **Claude** | `S45 §5.1 b4` 옵트인 `amenities`(쾌적도, 18열 채움) + `prince T120 K=1` 200시드 비교 | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **52단계** | `A50` | **6.3 아스트라** | `S49 b3` RL 연동 (`--loyalty` + `--obs-cities-columns {16,20}` + `16→20` 무손실 0-패딩 확장) | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |
| **클라우드 2트랙** | `KAG-H` / `KAG-v06` | **사용자 (Kaggle 무료)** | **트랙 1**: `Gate-H` (`king`) · **트랙 2**: `v0.6a+b1` `T1→T120` `K=1` `yield_gap` 본게임 통합 학습 (`50a1b contact.pt` 출발) | **`Save & Run All` 2병렬** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[사용자 수동 Merge]`**: `A49` PR #157 → `S49` PR #158 → `H55` PR 병합 (`git checkout main && git pull origin main`).
2. **`[50a1b ckpt-latest 승격 · 1줄]`**: `.venv\Scripts\python.exe -m eval.sync_ckpts import-tar C:\Users\User\Downloads\vic666_kag_v8_lr1e4.tar.gz --dest runs\imported_ckpts --push --run-tag kag_v8_ml2_l2_lr1e4`
3. **`[클라우드 2트랙 병렬 투입]`**: [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 H-1 (`Gate-H king`)** · **셀 B-2 (`v0.6a+b1 T1→T120 K=1`)** 를 각각 새 Kaggle 노트북에서 **`Save Version → Save & Run All (Commit)`**.
4. **`[52단계 병렬 · S50 (b4 amenities) ∥ A50 (b3 20열 인코더)]`**: [docs/PROMPTS_PHASE52.md](PROMPTS_PHASE52.md) 단일 복붙 블록을 새 Claude(`S50`)·새 Codex(`A50`) 채팅창에 전달.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
