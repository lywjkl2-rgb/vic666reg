# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [Kaggle 가이드](KAGGLE_GUIDE.md) · **[46단계 프롬프트](PROMPTS_PHASE46.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `45단계 감사 완료 (A43 PR #138 ✅ · S43 PR #137 ✅ · GPU-32 v7 원거리 복원 성공 & MOVE 로짓 드리프트 규명)` → **46단계(`A44` `--logit-l2-coef` ∥ `S44` `v0.6a` 옵트인) → 35차 `GPU-33` 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~44단계** | `H00~H48` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S42-fix`, `A01~A42`, `CONTRACT v0.4`, `GPU-01~GPU-31`, PR #1~#136 병합 완료 | 완료 | ✅ 통과 |
| **45단계** | `S43` | **Claude** | `CONTRACT v0.6` 사전 설계 메모(`docs/submissions/S43.md`, 기병합 `229de87`) | 기병합 유지 (`H49` ✅) | ✅ 통과 |
| **45단계** | `A43` | **6.3 아스트라** | 옵트인 `--arch v7` (`SymmetricRangedHybridPolicy`, `params=193,307`, PR #138 · `52844bf`) | 기병합 유지 (`H49` ✅) | ✅ 통과 |
| **실기 GPU** | `GPU-32` | **사용자 (RTX 3050)** | `v7`, `γ·λ turn`, `sil=0`, `min_upd=10`, `ent=0.002`, `lr=1e-4`: **`r34_k4`가 `va_cd_k8` `43.8%`·`원거리 90.0%` 달성!** 단 `k8` 본 학습 중 **`MOVE` 공통 로짓 드리프트(`-0.390→+5.169`)**로 `maxR-maxM`이 `+0.602→-4.656` 붕괴(`k8 best 0.3125@u5 → 0.0625@u70`) | 완료 → `A44` → `GPU-33` | ❌ 실패 *(원인 확정)* |
| **45단계-마감** | `H49` | **Gemini** | `A43`(#138)·`S43`(#137) Windows 감사(`81 passed, 1 skipped`) + `GPU-32` 로짓/전술 해부 + `S43 §4.3` 5개 결정 확정 + [PROMPTS_PHASE46.md](PROMPTS_PHASE46.md) *(단일 복붙 블록)* | **PR 검토·병합** | ✅ 통과 |
| **46단계** | `A44` | **6.3 아스트라** | 옵트인 **`--logit-l2-coef`** (`MOVE` 공통 오프셋 억제) + **`--eval-at-start`** (`u0` 평가) + 로짓 진단 필드 로깅 | **새 Codex 채팅 (최우선 `P0`)** | ⬜ 미관측 |
| **46단계** | `S44` | **Claude** | `S43` 기반 옵트인 **`v0.6a`** (`ai_noncapital_walls`, `continue_after_capital`, `victory_capitals`, `timeout_reward_mode`) + §2.2 버그 5건 + FoW 점검 | **새 Claude 채팅 (병렬 2)** | ⬜ 미관측 |
| **실기 GPU (`Gate-G` 돌파)** | `GPU-33` | **사용자 (RTX 3050)** | `A44` 병합 후 `--arch v7 --logit-l2-coef 0.001 --eval-at-start --lr 5e-5 --lr-max 1e-4 --entropy-coef 0.002` | **`A44` 병합 직후 즉시 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[46단계 병렬 · A44 (최우선) ∥ S44 (v0.6a 옵트인)]`**:
   - [docs/PROMPTS_PHASE46.md](PROMPTS_PHASE46.md)의 AI별 **단일 복붙 블록**을 각각 새 Codex(`A44`)·새 Claude(`S44`) 채팅창에 1회만 붙여넣어 병렬 착수합니다.
   - `CONTRACT v0.4` 기본값은 `Gate-G` 완주 전까지 동결 유지합니다.
2. **`[사용자 수동 Merge]`**: `H49` PR → `A44` PR · `S44` PR (감사 통과 후 병합 → `git checkout main && git pull origin main`)
3. **`[RTX 3050 GPU · 35차 GPU-33 (A44 병합 직후)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-33`** 실행!
   - 핵심 판정선: **`k8` 전 구간 `M-R ≤ 1.0` · `원거리 ATK ≥ 70%`**, **`후방 PASS+FORT ≤ 20%`**, **`k8 ≥ 0.40`**, **`contact ≥ 0.1875 (6/32)`**.
4. **`[대규모 검증 확대 · Kaggle 병행]`**:
   - `r34_k4`의 `va32 43.8% vs tr32 18.8%` 분산 해소를 위해 완주/최고점 체크포인트는 [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) 또는 로컬로 **`tr/va` 통합 128~256시드+** 재검증합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
