# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · **[계약서 v0.6](CONTRACT_v0.6.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[54단계 프롬프트](PROMPTS_PHASE54.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **`Gate-I` (`emperor`) 5단계 전원 돌파! (`i1_hp150 37.5% > 교사 31.2%` ✅)** · `53단계 감사 완료 (A51 #163 · S51 #164 ✅ 병합 승인)` → **54단계(`S52` 점령 도시 4배 상한/`T120 k16~k36` ∥ `A52` `--war-weariness`·`rl.relay --jobs` 병렬화 ∥ Kaggle `B-4 T120 k24` 브릿지)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~52단계** | `H00~H56` | 3-AI | `S01~S50`, `A01~A50`, `Gate-G`·`Gate-H` 돌파, PR #1~#162 병합 완료 (`origin/main @ aac6b1c`) | 완료 | ✅ 통과 |
| **클라우드 돌파** | **`I-1` (`Gate-I emperor`)** | **사용자 (Kaggle 무료)** | **5단계 전원 조기 통과(`u20` 이하, `RAM ≤ 1.30 GB`)!** `i1_hp150` **`12/32 (37.5%)`** 교사 추월, `i1_k8` **`pass 0.4~0.9%`** | **`import-tar --push`** → **`B-4` (`k8.pt` 출발)** | **✅ 통과** |
| **클라우드 진단** | `B-3` (`v0.6a+b1 K=1`, 50:50) | **사용자 (Kaggle 무료)** | `fresh` 롤아웃 정복 1건(`iter 3`), 단 `T80`+`k8↔T1` 단절+`h1_hp150` 수동(`67.1%`)으로 검증 `0/32`(`pass 97%`) | `B-4`로 대체 | ❌ 실패 |
| **53단계** | `A51` | **6.3 아스트라** | `--amenities` CLI + `eval_reward` 진단 + 명시 `--max-turns 120` + `B-3` RTX 3050 프로파일 (PR #163 OPEN, `MERGEABLE/CLEAN`) | **PR #163 수동 병합 승인** (`H57` ✅) | ✅ 통과 |
| **53단계** | `S51` | **Claude** | `food=1.0` 교정 + 옵트인 `b5 war_weariness` + 19열 자국 + `K=1` 200시드 (`35.5%→36.5%`, PR #164 OPEN, `MERGEABLE/CLEAN`) | **PR #164 수동 병합 승인** (`H57` ✅, 4배 상한은 `S52`) | ✅ 통과 |
| **53단계-마감** | `H57` | **Gemini** | `A51`/`S51` 격리 통합(`222 passed`, 로컬 `+0.00%`) + `I-1`/`B-3` 진단 + [CONTRACT_v0.6.md](CONTRACT_v0.6.md) + `contract_checker` 19열 범위 + `sync_ckpts` `--war-weariness`/`--max-turns` + [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)·[PROMPTS_PHASE54.md](PROMPTS_PHASE54.md) | **PR 검토·병합** | ✅ 통과 |
| **54단계** | `S52` | **Claude** | `b5` 점령 도시 4배 상한·우선 배분 + `prince`/`emperor` `T120` `k16/k24/k36` 생성률 실측 + L2 체크리스트 | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **54단계** | `A52` | **6.3 아스트라** | `--war-weariness` CLI + `rl/relay.py --jobs N` 병렬 풀 생성 + `eval_compare --max-turns 120` + `tactical_eval` `emperor/deity` + `B-4` 프로파일 | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |
| **클라우드 트랙** | `B-4` (`T120 k24` 브릿지) | **사용자 (Kaggle 무료)** | `v0.6a+b1 K=1`, **`--max-turns 120`**, **`k8.pt` (`pass 0.5%`) 출발**, `k24/k16/k8` 혼합 브릿지 | **`Save & Run All`** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[사용자 수동 Merge]`**: `A51` PR #163 → `S51` PR #164 → `H57` PR 병합 (`git checkout main && git pull origin main`).
2. **`[I-1 ckpt-latest 승격 · 1줄]`**: `.venv\Scripts\python.exe -m eval.sync_ckpts import-tar C:\Users\User\Downloads\vic666_kag_i_v8_lr1e4.tar.gz --dest runs\imported_ckpts --push --run-tag kag_i_v8_ml2_l2_lr1e4`
   - *Downloads 정리*: 위 승격 완료 후 `vic666_kag_i_v8_lr1e4.tar.gz`(풀 재사용 불필요 시)와 `vic666_b3_v06ab1_k1_bridge_s42.tar.gz` **삭제 가능**.
3. **`[54단계 병렬 · S52 ∥ A52]`**: [docs/PROMPTS_PHASE54.md](PROMPTS_PHASE54.md) 단일 복붙 블록을 새 Claude(`S52`)·새 Codex(`A52`) 채팅창에 전달.
4. **`[클라우드 B-4 투입]`**: 위 병합·승격 직후 [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 B-4** 를 새 Kaggle 노트북에서 **`Save Version → Save & Run All (Commit)`**.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
