# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[41단계 프롬프트](PROMPTS_PHASE41.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `40단계 감사 완료 (A38 PR #122 ✅ · S39 PR #123 ✅ · GPU-28A k8 53.1% 돌파 & v3 contact 천장 확정)` → **30차 `GPU-28B` (`v5 + sil=0`) + 41단계(`A39` ∥ `S40`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~39단계** | `H00~H43` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S38`, `A01~A37`, `CONTRACT v0.4`, `GPU-01~GPU-27B`, PR #1~#121 병합 완료 (`origin/main` `72312f6`) | 완료 | ✅ 통과 |
| **40단계** | `A38` | **6.3 아스트라** | `--arch v5`(`v3` 활성 슬롯 0 보존 + `v4` 분리 풀링, `149,211` params, `56 MiB`, 원거리 `2.28957` vs `v4 0.03146`) + `rl/run_gate.py --handover-weights {best,latest}` (PR #122 · Ready · SHA-256 4종 불변) | **사용자 수동 Merge** | ✅ 통과 |
| **40단계** | `S39` | **Claude** | 읽기 전용 `prince contact` 물리·실패 분해 기준표 (`성벽 0%`, 분산 접근·만피 100%·지평 부족 `13/32=40.6%` 규명, PR #123 · Ready · `deity 90/90` 불변) | **사용자 수동 Merge** | ✅ 통과 |
| **실기 GPU** | `GPU-28A` | **사용자 (RTX 3050)** | `r29_cnt/best_ppo.pt`, `v3`, `cw=3`, `sil=0`: **`k8` 역대 최고 `53.1% (latest)` / `50.0% (best)`** + 원거리 `82.0~90.3%` 보존. 단 `contact` **`0.125 (4/32, full 2/19)`** — `v3` `행군 ≥9 33.0%`, `front_peak 2.50`, `S37 ①계 96.4%` 천장 확정 | 완료 → `GPU-28B` | ❌ 실패 *(원인 확정)* |
| **40단계-마감** | `H44` | **Gemini** | `A38`(#122) × `S39`(#123) Windows 교차 감사(`125 passed` + `deity 3 passed`, `ruff` 0건) + `GPU-28A` `A37 k8`·`S39 contact` 해부 + [PROMPTS_PHASE41.md](PROMPTS_PHASE41.md) 발행 | **PR 검토·병합** | ✅ 통과 |
| **실기 GPU (`v5` 본 검증)** | `GPU-28B` | **사용자 (RTX 3050)** | `A38` 병합 후 `--arch v5 --sil-coef 0 --critic-warmup-updates 3 --min-stage-updates 15 --handover-weights latest --entropy-coef 0.001 --lr 2e-4 --lr-max 2e-4` (`H44` `--dry-run` `exit 0`) | **PR #122·#123·`H44` 병합 직후 즉시 실행** | ⬜ 미관측 |
| **41단계** | `A39` | **6.3 아스트라** | `rl/tactical_eval.py` 옵트인 `--contact-anatomy` 고속 배치 연동 (`S39` `contact_rollout`·`summarize_contact`·`start_table`, `official=false`, `worker_torch=False`) | **PR #122·#123·`H44` 병합 후 새 Codex 채팅** | ⬜ 미관측 |
| **41단계** | `S40` | **Claude** | 읽기 전용 **`Gate-H (king)` `contact` 기준표** + **`CONTRACT v0.5` 심의용 `horizon` 필터 what-if 영향표** (`sim/env.py`·`v0.4` 100% 불변) | **PR #122·#123·`H44` 병합 후 새 Claude 채팅 병렬** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - **PR #122** (`A38` · ✅ 통과) · **PR #123** (`S39` · ✅ 통과) · **`H44` PR** (Gemini · ✅ 통과)
   - 병합 후 로컬 `main` 최신화(`git checkout main && git pull origin main`)
   - `CONTRACT v0.4`는 `Gate-G` 완주 후 `Gate-H` 경계까지 동결 유지 (`contact` 감사 시 `full(19)/short(13)` 상시 병기)
2. **`[RTX 3050 GPU · 30차 GPU-28B (v5 본 검증)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-28B`** (`--arch v5 --sil-coef 0 --handover-weights latest`) 실행!
   - 핵심 판정선: **`원거리 ATK ≥ 85%`**, **`행군 ≥9 ≥ 42%`**, **`contact front_peak ≥ 4.0`**, **`contact ≥ 0.1875 (6/32)`**, **`full(19) ≥ 4/19`**.
3. **`[41단계 병렬 · A39 ∥ S40]`**:
   - [docs/PROMPTS_PHASE41.md](PROMPTS_PHASE41.md) 섹션 1(`A39` · 새 Codex)과 섹션 2(`S40` · 새 Claude)를 병렬 착수합니다.
   - `GPU-28B` 완주(`contact ≥ 0.1875`) 즉시 공식 `deity` T1 30시드 A/B 실행 후 `Gate-H (king)` + `CONTRACT v0.5` (`R16+R18`, `H assembly 0.14→0.12`, `I hp150 0.17→0.15`, `horizon` 필터) 일괄 심의로 이행합니다.

---

## 3. L1 실행 규칙 변경 (Phase 42~ · Fast-Track `P1~P5`, 2026-12-21)

- **배경**: `S38`/`S39` 기준 `tests/sim tests/eval` 1코어 실행이 **27분 31~36초**(vs `S34~S36 -n 4` **5~8분**), `siege_anatomy` 재실행이 **약 23분** 걸리는 계산 대기 병목을 줄이기 위한 절차 개선 (`CONTRACT v0.4`·규칙·보상·마스크·`state_hash()`·`deity 90/90` 변경 없음 → `AGENTS.md` §4.6 Fast-Track 적용).
- **노트북 실측 근거**: `tests/sim/test_s33_v04_default_bundle.py` (19 passed, 124.58s) 단일 워커 피크 RSS = **`69.2 MiB` (약 0.07 GB)** → `-n 2` ≈ `140~200 MiB` (~5%), `-n 4` ≈ `280~400 MiB` (~10%, RAM 4.0 GB 예산 내). 반면 `tests/rl`은 PyTorch/CUDA 포함(단일 `v5` 프로파일 `1.72 GB`)이라 `-n 4` 비권장.
- **확정 규칙 ([PROMPTS_PHASE42.md](PROMPTS_PHASE42.md) §0 선반영)**:
  - **P1 (`pytest-xdist` · 문서 안내만 유지)**: `tests/sim tests/eval`은 **클라우드 `-n 4`**, **노트북 로컬 `-n 2`**(미설치 시 1코어 폴백). `tests/rl`은 **1코어(직렬) 기본**. 별도 `requirements-dev.txt` 생성이나 `rl/requirements.txt` 수정 없이 문서 안내만 유지 *(사용자 확정)*.
  - **P2 (`--pool-cache`)**: `S41`에서 `sim/siege_anatomy.py --pool-cache <path>` 추가(캐시 유무에 따른 JSON 바이트 동일 L1 검증, 표 수정 시 재사용 필수).
  - **P3 (`@pytest.mark.slow` 2단계 L1)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전에만 전체 1회. `conftest.py`의 `pytest_configure`에 `slow` 마커 등록.
  - **P4 (`deity 90/90` `session` fixture)**: `S41` 선택 권장(`tests/sim/conftest.py`, 26+개 파일 중복 제거; `xdist -n 4` 시 워커당 1회·최대 4회 실행).
  - **P5 (예상 시간·권장 `--jobs`)**: Phase 42부터 모든 본 지시에 1줄 명시, 70분+ 수집은 분할 또는 표본 상한 지정.
