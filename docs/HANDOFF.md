# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[35단계 프롬프트](PROMPTS_PHASE35.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `34단계 완료 (A32 PR #102 · S33 PR #103 · H36 PR #104 병합 · CONTRACT v0.4 확정 · 24차 V(s) 실측으로 bootstrap_on_truncation 크리틱 팽창 + PBRS 타임아웃 함정 확정!!)` → `H37 완료` → `35단계 (A33 새 Codex 채팅: --no-bootstrap-on-truncation + PBRS 수정 + --entropy-coef ∥ S34 새 Claude 채팅: v0.4 CLI + Gate-H king 해부 → 25차 GPU-23!)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~33단계** | `H00~H35` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S32`, `A01~A31`, `GPU-01~GPU-21`, PR #1~#101 병합 완료 | 완료 | ✅ 통과 |
| **34단계** | `A32` | **6.3 아스트라** | `SILBuffer` `--sil-eviction episode_uniform` + 4종 타임라인 계측 + `rl/relay.py` `"legacy"` 고정 + `test_a27` `CFG` 보강 (`521c699`, PR #102 병합) | 완료 | ✅ 통과 |
| **34단계** | `S33` | **Claude** | `CONTRACT v0.4` 번들(`nearest_14_10 + cap_reserve_1`) `sim/env.py` 기본값 승격 + 안 B 명시 보관 (`d03bc22`, PR #103 병합) | 완료 | ✅ 통과 |
| **34단계-인프라** | `H36` | **Gemini** | `docs/LOCAL_LLM_GUIDE.md`, loopback 전용 `eval/local_llm_draft.py`, Ollama RTX 3050 실기 세팅 (`195fb20`, PR #104 병합) | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-22` | 사용자 (RTX 3050) | **24차 실측 (`a32_r24`, `episode_uniform`, `32 MB`, `steps=512`, `init=22nd_k8_best`)**: `A32`/`A31` 자체는 정상(`ep_len 64/64`, `min_score 0.464`, `drops 40,973→17`), 그러나 `best=0.250(55회)→0.1875(70회)`, `when_move_only` `FORTIFY 49.4~51.5%`. **`H37` 배치 실측으로 진짜 원인 확정: `bootstrap_on_truncation=True`로 88% 타임아웃 실패 시 `V_to_end=+0.41~+0.45`, `V_loss=+0.42~+0.50` 영구 팽창(타임아웃 무페널티!) + `rewards.py:80` 타임아웃 PBRS 공짜 보너스 함정 + `--init-weights` 엔트로피 `0.020` 리셋!** | 완료 | ❌ 실패 (**근본 원인 확정** → `A33`!) |
| **34단계-마감** | `H37` | **Gemini** | `A32` #102 · `S33` #103 · `H36` #104 통합 감사, **`docs/CONTRACT_v0.4.md` 확정**, 24차 `V(s)`/`sil.bin` 근본 원인 규명, 35단계(`A33` ∥ `S34`) 편성 | PR 검토 대기 | ✅ 통과 |
| **35단계** | `A33` | **6.3 아스트라 (새 Codex 채팅 · 최우선)** | **근본 병목 해결**: ① `rl/rewards.py:80` PBRS 타임아웃(`trunc & ~term`) `final_hp` 수정, ② `rl/run_gate.py` `--no-bootstrap-on-truncation` 전달·`--resume` 검증, ③ 옵트인 `--entropy-coef` (`0.005` 웜스타트 지원), ④ `rollout_v_mean` / `rollout_v_timeout_end` 계측 + 25차 `--dry-run` | **`H37` PR 병합 직후 (새 Codex 채팅)** | ⬜ 미관측 |
| **35단계** | `S34` | **Claude (새 Claude 채팅)** | **`v0.4` CLI 개방 + `Gate-H (king)` 사전 해부**: ① `sim/l2_runner.py`·`sim/replay_inspector.py` 옵트인 `--obs-units-layout`/`--obs-cities-layout`(기본 `"legacy"`), ② 읽기 전용 `Gate-H (king · 고대 성벽 · 공성추)` 릴레이 물리 해부 | **`H37` PR 병합 직후 병렬 (새 Claude 채팅)** | ⬜ 미관측 |
| **실기 GPU** | `GPU-23` | **사용자 (RTX 3050)** | **25차 본 돌파 (`A33` 병합 직후 실행!)**: `--no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --steps 512` + `22차 k8 best_ppo.pt` 승계 (`V_to_end +0.44→~0.00` 정상화 검증 및 **`k8 → assembly → contact` 완주 도전!**) | **`A33` PR 병합 직후 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`H37` PR (Gemini)** 을 검토 후 `main`에 병합합니다.
2. **`[35단계 · 2-AI 새 채팅창 병렬 전달]`** [docs/PROMPTS_PHASE35.md](PROMPTS_PHASE35.md)에서:
   - **섹션 1 · 6.3 아스트라 (`A33`)** → **새 Codex 채팅창** (`--no-bootstrap-on-truncation` + PBRS 타임아웃 버그 수정 + `--entropy-coef` + `V_to_end` 계측 = `k8` `FORTIFY 51.5%` 근본 해소!)
   - **섹션 2 · Claude (`S34`)** → **새 Claude Code 채팅창** (`l2_runner`/`replay_inspector` `v0.4` CLI + `Gate-H (king)` 사전 해부!)
3. **`[RTX 3050 GPU]`**: `bootstrap_on_truncation=True` 크리틱 팽창이 남아 있으므로 본 학습은 잠시 대기하고, **`A33` PR 병합 직후 25차 `GPU-23` (`--no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --steps 512`)** 을 바로 실행합니다! (실행 전 `ollama ps` / `eval.local_llm_draft status`로 VRAM 점유 0 확인)
