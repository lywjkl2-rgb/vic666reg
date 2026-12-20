# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · [35단계 프롬프트](PROMPTS_PHASE35.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `35단계 완료 (A33 PR #106 통과 · S34 PR #107 Windows CRLF 테스트 1줄 보강 대기 · H38 CP949 버그 수정 및 교차 감사 완료)` → **25차 `GPU-23` 본 돌파 (`--no-bootstrap-on-truncation --entropy-coef 0.005`) 즉시 착수!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~34단계** | `H00~H37` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S33`, `A01~A32`, `CONTRACT v0.4` 확정, 로컬 LLM(`H36`), `GPU-01~GPU-22`, PR #1~#105 병합 완료 | 완료 | ✅ 통과 |
| **35단계** | `A33` | **6.3 아스트라** | `rl/rewards.py` PBRS 타임아웃 `terminated` 구분 수정 + `rl/run_gate.py` `--no-bootstrap-on-truncation` + 옵트인 `--entropy-coef` + `rollout_v_mean`/`rollout_v_timeout_end` 계측 (`457ff38`, PR #106 · Ready, **`test_a33` 11/11 통과**, 25차 `--dry-run` 통과) | **즉시 병합 → 25차 `GPU-23` 실행** | ✅ 통과 |
| **35단계** | `S34` | **Claude** | `l2_runner`/`replay_inspector` `v0.4` 옵트인 CLI 개방 + 읽기 전용 **`Gate-H (king)` 사전 해부**(`assembly` 성벽 61~72% 절벽·`k8` θ 0.47·`32 MB` 절단 `0%`·번들 적 수도 절단 `0.0%` 확인 · `6954606`, PR #107). **`sim/` 코드 100% 정상**, 단 `test_s34::_sha()` Windows CRLF 1줄 보강 후 병합 권고 | **1줄 보강 커밋 후 병합** | ⚠️ 확인 필요 |
| **35단계-마감** | `H38` | **Gemini** | `A33`(#106) × `S34`(#107) 합산 교차 감사(Windows CRLF 2건 포착) + **`eval/local_llm_draft.py` Windows CP949 한글 깨짐 버그 수정** (`PYTHONUTF8=1`/`PYTHONIOENCODING=utf-8`, `tests/eval` `60 passed`, `ruff` 0건) | **PR 검토·병합 대기** | ✅ 통과 |
| **실기 GPU** | `GPU-23` | **사용자 (RTX 3050)** | **25차 본 돌파 (`A33` #106 병합 직후 즉시 실행!)**: `--no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --steps 512` + `22차 k8 best_ppo.pt` 승계 (`rollout_v_timeout_end` `+0.44→~0.00` 정상화 및 **`k8 → assembly → contact` 완주 도전!**) | **`A33` PR #106 병합 직후 즉시 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - **PR #106** (`A33` · 6.3 아스트라) — ✅ 통과
   - **`H38` (신규 PR · Gemini)** — ✅ 통과 (`eval/local_llm_draft.py` CP949 수정 + 35단계 감사)
   - 병합 후 로컬 `main` 최신화(`git checkout main && git pull origin main`)
2. **`[RTX 3050 GPU · 25차 GPU-23 즉시 착수]`**:
   - [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 Step 1~3 순서대로 Ollama VRAM 해제 확인 후 **`a33_r25` (`--no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --steps 512`)** 실행!
3. **`[병렬 · Claude S34 PR #107 1줄 보강]`**:
   - `tests/sim/test_s34_v04_cli_and_king_anatomy.py:77`의 `_sha(b)`에 `.replace(b"\r\n", b"\n")` 1줄 추가 후 PR #107 병합 (`GPU-23` 학습을 막지 않으므로 학습과 병렬 진행 가능!).
