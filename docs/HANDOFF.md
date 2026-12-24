# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [Kaggle 가이드](KAGGLE_GUIDE.md) · **[48단계 프롬프트](PROMPTS_PHASE48.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `47단계 감사 완료 (A45 PR #144 ✅ · S45 PR #143 ✅ · GPU-34 k8·assembly 돌파 & contact 해부 · Kaggle CPU 실측 ✅)` → **37차 `GPU-35`(`r36_k8_best`→`asm40`) ∥ 48단계(`A46` ∥ `S46`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~46단계** | `H00~H50` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S44`, `A01~A44`, `CONTRACT v0.4`·`v0.6a` 옵트인, `GPU-01~GPU-33`, PR #1~#142 병합 완료 | 완료 | ✅ 통과 |
| **47단계** | `A45` | **6.3 아스트라** | `eval_compare --episodes`/`--jobs > 6`, `run_gate --workers`/`--no-amp`, `S44` `won` 판정 통합 (PR #144 · `fc24241`, Windows `82 passed`, SHA-256 4종 불변) | **PR #144 수동 병합 권장** (`H51` ✅) | ✅ 통과 |
| **47단계** | `S45` | **Claude** | `CONTRACT v0.6b` 사전 설계 메모(`docs/submissions/S45.md`, PR #143, 코드 수정 0 · 결정 11건 `H51` 권장안 채택) | **PR #143 수동 병합 권장** (`H51` ✅) | ✅ 통과 |
| **실기 GPU** | `GPU-34` | **사용자 (RTX 3050)** | `r34_k4_best` 출발, `v7`, `logit-l2=0.0005`: **`k8 (0.40625 @ u15)` · `assembly (0.250 @ u5)` 단 25회 동시 돌파!** 단 `contact best 0.125 @ u20`(2판 차; `asm` 조기 종료 + 중후반 `M` 재상승) | 완료 → `GPU-35` | ❌ 실패 *(k8·asm 돌파)* |
| **클라우드 실측** | **Kaggle CPU** | **사용자** | `Xeon 2.20GHz · 4 vCPU · 31 GiB RAM · None`: `col 95.4s, ev 5.7s, avg_sps 643.8, RSS 1,098.1 MiB, ppo_wall 262.8s` — **로컬과 `col+ev` 98.2% 동급!** | **무료 주력 투입** (`A45` 병합 직후) | ✅ 통과 |
| **47단계-마감** | `H51` | **Gemini** | `A45`(#144)·`S45`(#143) Windows 감사 + `GPU-34 contact` 해부 + `S45` 11건 확정 + Kaggle 실측 반영 + [PROMPTS_PHASE48.md](PROMPTS_PHASE48.md) *(단일 복붙 블록)* | **PR 검토·병합** | ✅ 통과 |
| **실기 GPU (`Gate-G` 최종)** | `GPU-35` | **사용자 (RTX 3050)** | **`r36_k8_best`**에서 `--start-from-step g20_assembly --min-stage-updates 40 --logit-l2-coef 0.001 --eval-at-start --lr 5e-5 --lr-max 1e-4` | **코드 대기 0 — 즉시 실행** | ⬜ 미관측 |
| **48단계** | `A46` | **6.3 아스트라** | `S44` `v0.6a` 4옵션 최소 옵트인 CLI 패스스루(`rl/relay.py`·`ppo.py`·`eval_compare.py`) + `restart_yield_gap` 연계 | **새 Codex 채팅 (최우선 `P0`)** | ⬜ 미관측 |
| **48단계** | `S46` | **Claude** | 읽기 전용 `v0.6a` 기준선 실측(`T120`, 비수도 성벽, `victory_capitals=2`, `yield_gap`, `S44 §6.4` 잔여 엣지 3건 빈도) | **새 Claude 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[사용자 수동 Merge]`**: `A45` PR #144 → `S45` PR #143 → `H51` PR 병합 (`git checkout main && git pull origin main`).
2. **`[RTX 3050 GPU · 37차 GPU-35 (코드 대기 0 — 즉시 실행 가능)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-35`** 실행 (`r36_k8_best` 출발 `assembly min_upd=40 → contact`, `--logit-l2-coef 0.001`).
   - 핵심 판정선: **`assembly 4..8/≥9 [C] ≥ 45%`**, **`contact` 전 구간 `RNG ≥ 70%`**, **`contact ≥ 0.1875 (6/32)`**.
3. **`[48단계 병렬 · A46 (v0.6a CLI) ∥ S46 (v0.6a 실측 기준선)]`**:
   - [docs/PROMPTS_PHASE48.md](PROMPTS_PHASE48.md)의 AI별 **단일 복붙 블록**을 각각 새 Codex(`A46`)·새 Claude(`S46`) 채팅창에 1회만 붙여넣어 병렬 착수합니다.
4. **`[대규모 검증 확대 · Kaggle 무료 CPU-only]`**:
   - `A45` 병합 직후 [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)의 **`--episodes 200 --jobs 4`**로 **`200~1,000시드`** 재검증 및 병렬 A/B 스윕을 0원으로 실행합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
