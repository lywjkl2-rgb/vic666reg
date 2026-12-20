# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[37단계 프롬프트](PROMPTS_PHASE37.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `36단계 완료 (A34 PR #110 ✅ 통과 · S35 PR #111 Windows 테스트 1줄 보강 대기 · H40 교차 감사 및 L2 위키 대조 완료)` → **27차 `GPU-25` (`--arch v3`) 즉시 착수 + 37단계(`A35` ∥ `S36`) 진행!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~35단계** | `H00~H39` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S34`, `A01~A33`, `CONTRACT v0.4` 확정, 로컬 LLM(`H36`·`H38`·`H39`), `GPU-01~GPU-24`, PR #1~#109 병합 완료 (`main` `5bd311f`) | 완료 | ✅ 통과 |
| **36단계** | `A34` | **6.3 아스트라** | **`--arch v3` (`SpatialEntityPolicy`: 145K 파라미터, CUDA 54 MiB, 60° 육각 등변성 `<1e-5`, 합성 탐색 `216/216` vs `v2 8/216`) + `--critic-warmup-updates` + `--sil-max-adv`** (`be23d90`, PR #110 · Ready, Windows `test_a34` 16/16 + `default_sha256` 1/1 + 27차 `--dry-run` 통과) | **즉시 병합 → 27차 `GPU-25` 실행** | ✅ 통과 |
| **36단계** | `S35` | **Claude** | `Gate-H (king) assembly` L2 19항목 대조(시뮬레이터 버그 0건 확인, `H40` 위키 대조로 `R6`·`R11` ✅ 확정) + 실패 분해(`2b` 42%·`1b` 30~33%) + 읽기 전용 전술 기하 감사(`TacticalGeometry`, `v2` 결함=`MOVE_AWAY`·`dist 4..8 CLOSER` 교정 · `e09e3e1`, PR #111). **`sim/` 100% 정상**, 단 `test_s35:320` Windows `\r\r\n` 1줄 보강 후 병합 권고 | **1줄 보강 커밋 후 병합** | ⚠️ 확인 필요 |
| **36단계-마감** | `H40` | **Gemini** | `A34`(#110) × `S35`(#111) 합산 Windows 교차 감사(`test_s35:320` CRLF 포착) + `S35 §1.3` Civ 6 GS L2 위키 재확인(`R6`·`R11` ✅, `R16` 🔄, `R18` ⚠️ → `S36` 계측) + [PROMPTS_PHASE37.md](PROMPTS_PHASE37.md) 발행 | **PR 검토·병합 → 27차 `GPU-25` & 37단계 착수** | ✅ 통과 |
| **실기 GPU** | `GPU-25` | **사용자 (RTX 3050)** | **27차 `v3` 본 돌파 (`A34` #110 병합 직후 즉시 실행!)**: `--arch v3 --no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --sil-coef 0.02 --sil-max-adv 0.3` (`k1 → k2 → k4 → k8 → assembly → contact` 일괄 돌파 도전!) | **`A34` PR #110 병합 직후 즉시 실행** | ⬜ 미관측 |
| **37단계** | `A35` | **6.3 아스트라** | `rl/tactical_eval.py` (`v3`/`v2` 체크포인트 ↔ `S35` 전술 기하·실패 분해 원클릭 브리지 CLI) + `v3` vs `v2` 혼합 `rl.eval_compare` 공식 `deity` A/B 검증 + `Gate-H v3` 드라이런 검증 | **`S35` #111 병합 후 새 Codex 채팅 착수** | ⬜ 미관측 |
| **37단계** | `S36` | **Claude** | `sim/siege_anatomy.py` 읽기 전용 `R18(적 영토 회복 10→5)`·`R16(포위 중 성벽 수리)` 반사실 L2 영향 계측 + 읽기 전용 `Gate-I (emperor)` 사전 해부 (`sim/env.py`·`CONTRACT v0.4` 100% 불변) | **`S35` #111 병합 후 새 Claude 채팅 병렬 착수** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - **PR #110** (`A34` · 6.3 아스트라) — ✅ 통과
   - **`H40` PR** (Gemini) — ✅ 통과
   - 병합 후 로컬 `main` 최신화(`git checkout main && git pull origin main`)
2. **`[RTX 3050 GPU · 27차 GPU-25 즉시 착수]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 Step 1~3 순서대로 Ollama VRAM 해제 확인 후 **`a34_r27_v3` (`--arch v3`)** 실행!
3. **`[병렬 · Claude S35 PR #111 1줄 보강 → 37단계 A35 ∥ S36]`**:
   - [docs/PROMPTS_PHASE37.md](PROMPTS_PHASE37.md) 섹션 0으로 PR #111 `test_s35:320` 1줄 보강·병합 후, 섹션 1(`A35` · 새 Codex 채팅)과 섹션 2(`S36` · 새 Claude 채팅)를 병렬 진행합니다.
