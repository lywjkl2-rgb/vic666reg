# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · **[계약서 v0.4](CONTRACT_v0.4.md)** · [로컬 LLM 가이드](LOCAL_LLM_GUIDE.md) · **[36단계 프롬프트](PROMPTS_PHASE36.md)** · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `35단계 병합 완료 (PR #106~#108) · 25차(GPU-23)·26차(GPU-24) 감사 및 v2 공간-행동 병목 확정 (H39)` → **36단계(`A34 --arch v3` ∥ `S35`) 병렬 착수!**

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~35단계** | `H00~H38` | 3-AI | 고대·고전·중세(`T1~T80`), `S01~S34`, `A01~A33`, `CONTRACT v0.4` 확정, 로컬 LLM(`H36`·`H38`), `GPU-01~GPU-24`, PR #1~#108 병합 완료 (`main` `3fcb449`) | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-23` · `GPU-24` | **사용자 (RTX 3050)** | 25차(`a33_r25`, `sil=0.05`: `best 0.3125`, `Vto +0.014`, `FORTIFY 3.5%` 완치, `PASS 34.4%`) · 26차(`a33_r26_nosil`, `sil=0`: `pool 0` **역대 최고 `201/1029 (19.53%, 지속 137승)`**, `RANGED ATK 89.6%`, `PASS 15.3%`, `RAM 2454 MiB`/`VRAM 82 MiB` ✅). 단 `k8` `best 0.21875`로 `0.40` 미달 | 완료 (`H39` 공간 해부 완료) | ❌ 실패 *(근본 원인 확정)* |
| **35단계-마감** | `H39` | **Gemini** | 25차·26차 A/B 및 `va_cd_k8` 32시드 공간 해부(**`v2` `MELEE ADJ ATK_CAP 48~67%` · `dist 4..8 CLOSER 31~35%` · `pingpong 23~32%` 병목 확정**) + 로컬 LLM 제로-인자 자동 탐색 & RTX 3050 정상 기준선 프롬프트 반영 + [PROMPTS_PHASE36.md](PROMPTS_PHASE36.md) 발행 (`tests/eval` `66 passed`) | **PR 검토·병합 → 36단계 착수** | ✅ 통과 |
| **36단계** | `A34` | **6.3 아스트라** | **`rl/models.py` `--arch v3` (`SpatialEntityPolicy`: `17×17` 공간 엔티티 스캐터 + 6방향 가중치 공유 액션 헤드)** + 옵트인 `--critic-warmup-updates` + `--sil-max-adv` (`CONTRACT v0.4` 100% 불변 · 인간 정석 비주입 준수) | **`H39` 병합 후 새 Codex 채팅 즉시 착수** | ⬜ 미관측 |
| **36단계** | `S35` | **Claude** | `sim/siege_anatomy.py` 읽기 전용 전술 기하 감사(`CAPTURE_CAP`/`MELEE_ADJ_CAP`/`MARCH`/`pingpong`) + **`Gate-H (king) assembly` 고대 성벽·공성추 L2 위키 대조** (규칙 100% 불변) | **`H39` 병합 후 새 Claude 채팅 병렬 착수** | ⬜ 미관측 |
| **실기 GPU** | `GPU-25` | **사용자 (RTX 3050)** | **27차 `v3` 본 돌파 (`A34` 병합 직후 실행!)**: `--arch v3 --no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --sil-coef 0.02 --sil-max-adv 0.3` (`k1 → k2 → k4 → k8 → assembly → contact` 완주 도전!) | **`A34` PR 병합 직후 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[즉시 병합 · 사용자 수동 Merge]`**:
   - GitHub에서 **`H39` PR (Gemini)** 을 검토 후 `main`에 병합하고, 로컬 `main`을 최신화(`git checkout main && git pull origin main`)합니다.
2. **`[36단계 · 2-AI 새 채팅창 병렬 실행 · AGENTS.md §4.5]`**:
   - [docs/PROMPTS_PHASE36.md](PROMPTS_PHASE36.md)의 **섹션 1 (`A34` · 새 Codex 채팅창)** 과 **섹션 2 (`S35` · 새 Claude Code 채팅창)** 을 각각 새 채팅에 그대로 붙여 넣어 병렬로 진행합니다.
3. **`[RTX 3050 GPU · 27차 GPU-25]`**:
   - `A34` PR이 검토·병합되면 `ollama ps` / `eval.local_llm_draft status`로 VRAM 점유 0을 확인한 뒤 [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`a34_r27_v3` (`--arch v3`)** 를 실행합니다.
