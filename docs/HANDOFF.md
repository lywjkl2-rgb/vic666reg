# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[42단계 프롬프트](PROMPTS_PHASE42.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `41단계 감사 완료 (A39 PR #125 ✅ · S40 PR #127 ✅ · GPU-28B v5 공간 압승 & γ 스텝 할인 악용 확정)` → **42단계(`A40` ∥ `S41`) → 31차 `GPU-29` (`v5 + gamma-mode turn`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~40단계** | `H00~H44-P` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S39`, `A01~A38`, `CONTRACT v0.4`, `GPU-01~GPU-28A`, Fast-Track L1 규칙(`PR #126`), PR #1~#124·#126 병합 완료 (`origin/main` `e9df81f`) | 완료 | ✅ 통과 |
| **41단계** | `A39` | **6.3 아스트라** | `rl/tactical_eval.py` 옵트인 `--contact-anatomy` 고속 배치 연동 (`worker_torch=False`, `official=false`, 6정책×32시드 **3분 14초**, 직렬 대비 3.5배, PR #125 · Ready · SHA-256 4종 불변) | **사용자 수동 Merge** | ✅ 통과 |
| **41단계** | `S40` | **Claude** | 읽기 전용 `Gate-H (king)` `contact` 기준표 (`교사 10.6%`, `ε25 5.2%`, 성벽 48.1%/신축 85.9%) + `CONTRACT v0.5` `horizon` 필터 what-if (PR #127 · Ready · `deity 90/90` 불변) | **사용자 수동 Merge** | ✅ 통과 |
| **실기 GPU** | `GPU-28B` | **사용자 (RTX 3050)** | `v5`, `sil=0`, `cw=3`, `min_upd=15`, `latest`: **공간 추론 압승**(`원거리 97.6~100%`, `≥9 [C] 64.5~66.9%`, `pingpong 31.9%`, `assembly 0.375` 역대 최고, 합집합 `7/32` 승!). 단 **`γ=0.999` 스텝 할인 악용**으로 `PASS+FORT 75.6~86.1%` 폭증(`contact 0.125`) | 완료 → `A40` → `GPU-29` | ❌ 실패 *(원인 확정)* |
| **41단계-마감** | `H45` | **Gemini** | `A39`(#125) × `S40`(#127) Windows 교차 감사(`104 passed` + `deity 3 passed`, `ruff` 0건) + `GPU-28B` `A39`/`A37` 해부 + [PROMPTS_PHASE42.md](PROMPTS_PHASE42.md) 최종 발행 | **PR 검토·병합** | ✅ 통과 |
| **42단계** | `A40` | **6.3 아스트라** | 옵트인 **`--gamma-mode {step,turn}`** (턴 단위 GAE·PBRS·SIL 할인, 기본 `step` 하위 호환 & SHA-256 4종 불변) + `P3` `tests/rl/conftest.py` `slow` 마커 | **PR #125·#127·`H45` 병합 후 새 Codex 채팅** | ⬜ 미관측 |
| **42단계** | `S41` | **Claude** | `P2` `--pool-cache` + `P3`/`P4` `slow` 마커·`deity 90/90` `session` fixture + 읽기 전용 **`v0.5(R16+R18)×horizon` `king` 통과선 표** (`sim/env.py`·`v0.4` 불변) | **PR #125·#127·`H45` 병합 후 새 Claude 채팅 병렬** | ⬜ 미관측 |
| **실기 GPU (`Gate-G` 돌파)** | `GPU-29` | **사용자 (RTX 3050)** | `A40` 병합 후 `--arch v5 --gamma-mode turn --gamma 0.98 --sil-coef 0 --critic-warmup-updates 3 --entropy-coef 0.002 --lr 1e-4 --lr-max 1.5e-4 --handover-weights best` | **`A40` 병합 직후 즉시 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - **PR #125** (`A39` · ✅ 통과) · **PR #127** (`S40` · ✅ 통과) · **`H45` PR** (Gemini · ✅ 통과)
   - 병합 후 로컬 `main` 최신화(`git checkout main && git pull origin main`)
   - `CONTRACT v0.4`는 `Gate-G` 완주 후 `Gate-H` 경계까지 동결 유지
2. **`[42단계 병렬 · A40 ∥ S41]`**:
   - [docs/PROMPTS_PHASE42.md](PROMPTS_PHASE42.md) 섹션 1(`S41` · 새 Claude)과 섹션 2(`A40` · 새 Codex)를 병렬 착수합니다.
   - `P1~P5` L1 실행 규칙(아래 §3)을 적용합니다.
3. **`[RTX 3050 GPU · 31차 GPU-29 (A40 병합 직후)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-29`** (`--arch v5 --gamma-mode turn --gamma 0.98 --sil-coef 0 --handover-weights best`) 실행!
   - 핵심 판정선: **`PASS+FORT ≤ 20%`**, **`원거리 ATK ≥ 90%`**, **`≥9 [C] ≥ 50%`**, **`front_peak ≥ 4.0`**, **`contact ≥ 0.1875 (6/32)`**.
   - 완주 즉시 공식 `deity` T1 30시드 A/B 실행 후 `Gate-H (king)` + `CONTRACT v0.5` (`R16+R18`, `max_turn=59/51`, `S41` 통과선) 일괄 심의로 이행합니다.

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
