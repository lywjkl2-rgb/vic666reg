# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[43단계 프롬프트](PROMPTS_PHASE43.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `42단계 감사 완료 (A40 PR #129 기병합 · S41 PR #130 ✅ · GPU-29B FORTIFY 완치 & gae_lambda 잔존 감쇠 규명)` → **43단계(`A41` ∥ `S42`) → 32차 `GPU-30` (`v5 + γ·λ turn`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~41단계** | `H00~H45` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S40`, `A01~A39`, `CONTRACT v0.4`, `GPU-01~GPU-28B`, Fast-Track L1 규칙(`PR #126`), PR #1~#128 병합 완료 | 완료 | ✅ 통과 |
| **42단계** | `A40` | **6.3 아스트라** | 옵트인 `--gamma-mode {step,turn}` (턴 단위 GAE·PBRS·SIL 할인, 기본 `step` 하위 호환 & SHA-256 4종 불변) + `P3` `slow` 마커 (PR #129 · `784080c`) | 기병합 유지 (`H46` ✅) | ✅ 통과 |
| **42단계** | `S41` | **Claude** | `P2` `--pool-cache` (`2m39s→0.7s`) + `P3/P4` `slow` 마커·`deity_fp` session fixture (`10m31s→8m59s`) + `v0.5×horizon` `king` 통과선 표 (`contact θ=0.08`, `assembly θ=0.12` 채택; PR #130 · Ready) | **사용자 수동 Merge** | ✅ 통과 |
| **실기 GPU** | `GPU-29B` | **사용자 (RTX 3050)** | `v5`, `gamma-mode=turn`, `gamma=0.98`, `sil=0`, `min_upd=0`, `ent=0.002`, `best`: **`FORTIFY 33.3%→0.2%` 완치**·`k1/k2/k4 0.969/0.969/0.844`. 단 **`gae_lambda=0.995` 결정 단위 감쇠** + `k1..k4` 20회 조기 진입(`r31_k4` 원거리 `65%`)·6분할 `argmax` 함정으로 `k8 0.375` 정지(`PASS 53~68%`) | 완료 → `A41` → `GPU-30` | ❌ 실패 *(원인 확정)* |
| **42단계-마감** | `H46` | **Gemini** | `S41`(#130) × `A40`(#129) Windows 교차 감사(`90 passed` + `deity_fp 6 passed`, 0 warnings) + `GPU-29B` `k8` 전술·후방 확률 해부 + [PROMPTS_PHASE43.md](PROMPTS_PHASE43.md) 발행 | **PR 검토·병합** | ✅ 통과 |
| **43단계** | `A41` | **6.3 아스트라** | 옵트인 **`--gae-lambda-mode {step,turn}`** (`gae()` `lam`도 턴 경계 적용, 기본 `step` & SHA-256 4종 불변) + `rl/run_gate.py` `--gae-lambda`/`--gae-lambda-mode` 전달 | **PR #130·`H46` 병합 후 새 Codex 채팅 (최우선 `P0`)** | ⬜ 미관측 |
| **43단계** | `S42` | **Claude** | 읽기 전용 **`--render-from <json>`** (1분 이내 표 재렌더링) + `S41` `king v0.5×horizon` `wall` 층별 정복률 요약 보강 (`--pool-cache` 재사용, `deity 90/90` 불변) | **PR #130·`H46` 병합 후 새 Claude 채팅 (경량 선택)** | ⬜ 미관측 |
| **실기 GPU (`Gate-G` 돌파)** | `GPU-30` | **사용자 (RTX 3050)** | `A41` 병합 후 `--arch v5 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 --sil-coef 0 --critic-warmup-updates 3 --entropy-coef 0.001 --min-stage-updates 15 --handover-weights best --lr 1.5e-4 --lr-max 1.5e-4` | **`A41` 병합 직후 즉시 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - **PR #130** (`S41` · ✅ 통과) · **`H46` PR** (Gemini · ✅ 통과)
   - 병합 후 로컬 `main` 최신화(`git checkout main && git pull origin main`)
   - `CONTRACT v0.4`는 `Gate-G` 완주 후 `Gate-H` 경계까지 동결 유지
2. **`[43단계 병렬 · A41 (최우선) ∥ S42 (경량 선택)]`**:
   - [docs/PROMPTS_PHASE43.md](PROMPTS_PHASE43.md) 섹션 1(`A41` · 새 Codex)과 섹션 2(`S42` · 새 Claude)를 병렬 착수합니다.
   - `P1~P5` L1 실행 규칙(아래 §3)을 적용합니다.
3. **`[RTX 3050 GPU · 32차 GPU-30 (A41 병합 직후)]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1에서 Ollama VRAM 해제 확인 후 **`GPU-30`** 실행!
   - 핵심 판정선: `k8` 진입 `p0 ≥ 15%`, `k8 ≥ 0.40`, `contact` **`PASS+FORT ≤ 20%`**, **`원거리 ATK ≥ 90%`**, **`≥9 [C] ≥ 50%`**, **`front_peak ≥ 4.0`**, **`contact ≥ 0.1875 (6/32)`**.
   - 완주 즉시 공식 `deity` T1 30시드 A/B 실행 후 `Gate-H (king)` + `CONTRACT v0.5` (`R16+R18`, `max_turn=59/51`, `contact θ=0.08` 유지 / `assembly θ=0.12`, `wall` 층 병기) 일괄 심의로 이행합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5` · `S41` 실측 반영)

- **배경**: `S38`/`S39` 기준 `tests/sim tests/eval` 1코어 **27분 31~36초**(`-n 4` **5~8분**), `siege_anatomy` 재실행 **약 23분** 병목 해소 (`CONTRACT v0.4`·규칙·`deity 90/90` 불변 → Fast-Track PR #126 확정, `S41` PR #130 구현).
- **노트북 실측 근거**: `tests/sim` 단일 워커 피크 RSS = **`69.2 MiB`** → `-n 2` ≈ `140~200 MiB`, `-n 4` ≈ `280~400 MiB` (RAM 4.0 GB 예산 내). 반면 `tests/rl`은 PyTorch/CUDA 포함이라 1코어 직렬 기본.
- **확정 규칙**:
  - **P1 (`pytest-xdist` · 문서 안내만 유지)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 로컬 **`-n 2`** (미설치 시 1코어 폴백). `tests/rl` **1코어(직렬) 기본**.
  - **P2 (`--pool-cache`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz` (`S41` 실측: `king` 8풀 수집 **`2m39s → 0.7s`**, 출력 JSON 바이트 동일; `runs/`는 `.gitignore` 대상).
  - **P3 (`@pytest.mark.slow` 2단계 L1)**: 작업 중 `-m "not slow"` + 관련 파일만 (`S41` 실측 `tests/sim`: 616건 **`3m05s~3m41s`**), 제출 직전에만 전체 1회 (`tests/sim`·`tests/rl` `conftest.py` 등록 완료, `PytestUnknownMarkWarning` 0건).
  - **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` `deity_fp` 통합 완료 (`-n 4` 전체 **`10m31s → 8m59s`**, 기대값 불변).
  - **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시, 70분+ 수집은 분할 또는 표본 상한 지정.
