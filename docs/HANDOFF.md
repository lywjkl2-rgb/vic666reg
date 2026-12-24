# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [Kaggle 가이드](KAGGLE_GUIDE.md) · **[47단계 프롬프트](PROMPTS_PHASE47.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `46단계 감사 완료 (A44 PR #141 ✅ · S44 PR #140 ✅ · GPU-33 logit-l2 드리프트 완치 & k4 단락 인계 규명)` → **36차 `GPU-34`(`r34_k4_best`→`k8` 직행) ∥ 47단계(`A45` ∥ `S45`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~45단계** | `H00~H49` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S43`, `A01~A43`, `CONTRACT v0.4`, `GPU-01~GPU-32`, PR #1~#139 병합 완료 | 완료 | ✅ 통과 |
| **46단계** | `A44` | **6.3 아스트라** | 옵트인 `--logit-l2-coef` · `--eval-at-start` · 읽기 전용 `rollout_logit_*` (PR #141 · `3da438b`, Windows `71 passed, 1 skipped`, SHA-256 4종 불변) | 기병합 유지 (`H50` ✅) | ✅ 통과 |
| **46단계** | `S44` | **Claude** | 옵트인 `v0.6a` 4종 + §2.2 버그 5건 + FoW 파괴 도시 기억 유지 (PR #140 · `e4e7111`, Windows `111 passed`, `deity 90/90` 불변) | **PR #140 수동 병합 권장** (`H50` ✅) | ✅ 통과 |
| **실기 GPU** | `GPU-33` | **사용자 (RTX 3050)** | `v7`, `logit-l2=0.001`, `eval-at-start`, `lr 5e-5/1e-4`: **`MOVE` 폭주 완치**(원거리 `5.1%→76.1%`, `maxR-maxM -0.174→+0.273`, `≥9 [C] 30.9%→41.0%`), 단 **`k4` 단락 인계**(`r35_k2_best==r35_k4_best==r35_k8_best`, `p0 3/733`)로 `best 0.1875 @ u0` | 완료 → `GPU-34` | ❌ 실패 *(원인 확정)* |
| **46단계-마감** | `H50` | **Gemini** | `A44`(#141)·`S44`(#140) Windows 독립 감사 + `GPU-33` 가중치 동일성/전술 해부 + `v0.4` FoW 정책 확정 + [PROMPTS_PHASE47.md](PROMPTS_PHASE47.md) *(단일 복붙 블록)* | **PR 검토·병합** | ✅ 통과 |
| **실기 GPU (`Gate-G` 돌파)** | `GPU-34` | **사용자 (RTX 3050)** | **`r34_k4_best`(원거리 90.0%)**에서 `--start-from-step g20_k8 --logit-l2-coef 0.0005 --eval-at-start --lr 5e-5 --lr-max 1e-4` 직행 | **코드 대기 0 — 즉시 실행** | ⬜ 미관측 |
| **47단계** | `A45` | **6.3 아스트라** | `eval_compare` `--episodes`·`--jobs > 6` + `run_gate` `--workers`/`--envs-per-worker`/`--eval-jobs`/`--no-amp` + `S44 §6.1` `won` 승리 판정 연계 | **새 Codex 채팅 (최우선 `P0`)** | ⬜ 미관측 |
| **47단계** | `S45` | **Claude** | `CONTRACT v0.6b` 사전 설계 메모(`docs/submissions/S45.md` — 충성도·쾌적도·전쟁피로도·평화조약·`cities` 20열 + `S44 §6.4` 잔여 3건 + 트라야누스 출처) | **새 Claude 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[사용자 수동 Merge]`**: `S44` PR #140 → `H50` PR 병합 (`git checkout main && git pull origin main`).
2. **`[RTX 3050 GPU · 36차 GPU-34 (코드 대기 0 — 즉시 실행 가능)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-34`** 실행 (`r34_k4_best` 출발 `k8 → assembly → contact` 직행, `--logit-l2-coef 0.0005`).
   - 핵심 판정선: **`k8` 전 구간 `maxR-maxM ≥ -0.5` · `원거리 ATK ≥ 70%`**, **`k8 ≥ 0.40`**, **`contact ≥ 0.1875 (6/32)`**.
3. **`[47단계 병렬 · A45 (클라우드/Kaggle + won 연계) ∥ S45 (v0.6b 설계 메모)]`**:
   - [docs/PROMPTS_PHASE47.md](PROMPTS_PHASE47.md)의 AI별 **단일 복붙 블록**을 각각 새 Codex(`A45`)·새 Claude(`S45`) 채팅창에 1회만 붙여넣어 병렬 착수합니다.
4. **`[대규모 검증 확대 · Kaggle/고vCPU 클라우드]`**:
   - `A45` 병합 후 [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) 또는 고vCPU 시간제 클라우드에서 **`200~1,000시드`** 재검증으로 32시드 분산을 해소합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
