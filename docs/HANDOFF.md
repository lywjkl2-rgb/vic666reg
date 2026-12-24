# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[51단계 프롬프트](PROMPTS_PHASE51.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `50단계 감사 완료 (A48 PR #153 기병합 ✅ · S48 PR #155 ✅ 병합 승인 · GPU-37 절제 실증으로 v7 부호 반전 확정)` → **51단계(`S49` `defeat_mil`+`b3` ∥ `A49` `peace` CLI+클라우드 편의 ∥ Kaggle `v8` 2병렬)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~49단계** | `H00~H53` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S47`, `A01~A47`, `H51-sync`(#146), `GPU-01~GPU-36`, PR #1~#152 병합 완료 | 완료 | ✅ 통과 |
| **50단계** | `A48` | **6.3 아스트라** | `v7→v8` 무손실 워밍업(`diff=0.0`) + `b1` 2플래그 전달 (PR #153 · `4734efb` 기병합, `10+14 passed`, `Gate-F/G/H/I` SHA-256 4종 불변) | 병합 완료 (`H54` ✅) | ✅ 통과 |
| **50단계** | `S48` | **Claude** | 옵트인 `b2` `peace_treaty`(`PH_CITY` 92번 재사용) + `v0.6a+b1` 200시드 기준선(`K=1 38.5% / K=2 4.0%`). PR #155 OPEN (`MERGEABLE/CLEAN`, 격리 통합 `77 passed`) | **PR #155 수동 병합 승인** (`H54` ✅) | ✅ 통과 |
| **실기 GPU** | `GPU-37` | **사용자 (RTX 3050)** | `r36_k8(v7)→v8` (`ml2=0.01, l2=0.0002`): `asm 0.250 (@u25)` ✅ / `contact 0.09375 (@u65)` ❌. **절제 실증으로 `v7` 계보 `pure_ecap_ctx=-0.23 (0%)` 부호 반전 확정** (`v8` 처음부터 `r38_k8l`은 `+1.04, 100%`) | `v7` 워밍업 중단 → Kaggle `v8` 2병렬 | ❌ 실패 *(근본 원인 확정)* |
| **50단계-마감** | `H54` | **Gemini** | `A48`(#153)·`S48`(#155) 감사 + `GPU-37` 절제 실증 + 클라우드 85:15 전환 + `sync_ckpts` (`--peace-treaty`, `import-tar`) + [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)·[PROMPTS_PHASE51.md](PROMPTS_PHASE51.md) | **PR 검토·병합** | ✅ 통과 |
| **51단계** | `S49` | **Claude** | `S48 §3` 1안 `defeat_mil` 소패치(`35/35` 간접 단서 제거) + `S45 §5.1 b3` 옵트인 `obs_cities_columns=20` 뼈대 + `loyalty=False` | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **51단계** | `A49` | **6.3 아스트라** | `rl/relay.py` `--peace-treaty` 패스스루 + 클라우드 CPU용 `rl/run_gate.py` `--eval-interval`/`--seed` + CPU 스레드 점검 + `b3` 20열 확장 메모 | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |
| **클라우드 주력** | `KAG-v8` | **사용자 (Kaggle 무료)** | `v8` 풀체인 `from scratch` (`ml2=0.01, l2=0.0002, min_upd=20`) 2병렬 (`lr 5e-5/1e-4`, `lr 1e-4/1.5e-4`) | **`Save & Run All` 2병렬** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[사용자 수동 Merge]`**: `S48` PR #155 → `H54` PR 병합 (`git checkout main && git pull origin main`).
2. **`[클라우드 주력 · 노트북 부하 0%]`**: [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 A-1a & A-1b**(`v8` 처음부터 2병렬)를 **`Save Version → Save & Run All (Commit)`**으로 투입합니다. *(선택: 셀 A-2 `v0.6a+b1` 200시드 기준선 병렬 투입.)*
3. **`[51단계 병렬 · S49 (defeat_mil + b3) ∥ A49 (peace CLI + 클라우드 편의)]`**:
   - [docs/PROMPTS_PHASE51.md](PROMPTS_PHASE51.md)의 AI별 **단일 복붙 블록**을 각각 새 Claude(`S49`)·새 Codex(`A49`) 채팅창에 1회만 붙여넣어 병렬 착수합니다.
4. **회수**: Kaggle `.tar.gz` 완료 시 `.venv\Scripts\python.exe -m eval.sync_ckpts import-tar <파일> --push` 로 안전 회수·승격합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
