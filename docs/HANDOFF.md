# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [34단계 프롬프트](PROMPTS_PHASE34.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `33단계 완료 (S32 PR #98 완료 · A31 PR #100 통과 · 23차 sil.bin 바이트 해부로 SIL min-heap 꼬리 절단 버그 확정!!)` → `H35 완료` → `34단계 (A32 새 Codex 채팅: SIL 에피소드 균등 보존 + relay 고정 ∥ S33 새 Claude 채팅: v0.4 기본값 승격 2단계 완료 → 24차 k8 본 돌파!)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~32단계** | `H00~H34` | 3-AI | 고대·고전·중세(`T1~T80`), `A19~A30` (`v2`+`nearest_14_10`+`cap_reserve_1`+`SIL 16 MB`+셰이핑 가드+`--steps`), `S20~S31`, `GPU-20` 22차(`k1 0.781 · k2 0.719 · k4 0.469 · k8 0.3125`), PR #1~#97·#99 | 완료 | ✅ 통과 |
| **32단계-마감** | `S32` | **Claude (새 채팅)** | **읽기 전용 `assembly`(22턴)·`contact`(30턴) 사전 해부 + `v0.4` 승격 마이그레이션 영향 감사**: `assembly` 16 MB 충분, `contact` 32 MB 권고, `assembly→contact` 절벽(`ε50 30.9→16.4%`), 모의 기본값 전환 정확히 93건(지문 60건=헬퍼 4곳) · **`800 passed, 1 skipped`, Ruff 0건** (PR #98 · Ready) | **사용자 수동 병합 대기** | ✅ 통과 |
| **33단계** | `A31` | **6.3 아스트라 (새 채팅)** | **`v0.4` 안전 승격 1단계(`with_layout`/`with_layouts` `"legacy"` 명시 전달 → `legacy_agent_pinned=True`) + `SIL PENDING_BYTES 16→32 MB` (`12×900` 드롭 0건)** · **`802 passed`, Ruff/포맷 0건, Mock RAM `1.68 GB`/VRAM `80 MiB`/`worker_torch=False`**, Gate-F~I SHA-256 불변 (PR #100 · Ready) | **사용자 수동 병합 대기** | ✅ 통과 |
| **실기 GPU** | `GPU-21` | 사용자 (RTX 3050) | **23차 실측 (`v2_s128_n14_cap_a30_1024`, `--steps 1024`, `PENDING_BYTES 16 MB`)**: `best=0.250(35회)→0.094(70회)`, `sil_pending_dropped_steps=40,973`, `sil_loss 0.37→0.81(max 0.899)`. **`H35` `sil.bin` 바이트 해부로 결정적 원인 확정: `SILBuffer`가 전이 단위 min-score 힙이라 `16 MB`로 늘려도 완료 직후 앞 300+스텝을 전부 폐기하고 마지막 `19~33`스텝(`PASS 22% + FORTIFY 15%`!)만 남김 → 정책이 `FORTIFY 33% + PASS 14%`로 수동화!** | 완료 | ❌ 실패 (**근본 원인 확정** → `A32`!) |
| **33단계-마감** | `H35` | **Gemini** | **`S32` PR #98 + `A31` PR #100 통합 감사(병합 시 `test_s32` 1건 예상 반전 사전 고지!), 23차 `sil.bin` 바이트 해부 & `22nd/23rd` 행동 분포 규명, 34단계(`A32` ∥ `S33`) 편성** | PR 검토 대기 | ✅ 통과 |
| **34단계** | `A32` | **6.3 아스트라 (새 Codex 채팅 · 최우선)** | **근본 병목 해결**: ① **`SILBuffer` 옵트인 에피소드 균등/최신 보존(`--sil-eviction {score,episode_uniform}`)** + `sil_ep_len_median/max`·`sil_min_score`·`sil_pass_frac` 로깅, ② **`rl/relay.py env_config` `"legacy"` 명시 고정**, ③ `run_gate.py --sil-eviction` 전달 + 24차 `--steps 512` 드라이런 검증 | **PR #98+#100+H35 병합 직후 (새 Codex 채팅)** | ⬜ 미관측 |
| **34단계** | `S33` | **Claude (새 Claude 채팅)** | **`v0.4` 기본값 승격 2단계**: ① PR #98×#100 병합으로 반전된 `test_s32::test_v04_config_probe` `legacy_agent_pinned=True` 갱신, ② `tests/sim` 지문 헬퍼 4곳·비교 env 9곳·감사 env 14곳 + `l2_runner`/`replay_inspector`/`benchmark` `"legacy"` 명시, ③ `sim/env.py` 기본값 2곳을 **`("nearest_14_10", "cap_reserve_1")`(안 B 항상 명시 보관)**로 승격 + 신규 기본 지문 3종 고정 | **PR #98+#100+H35 병합 직후 병렬 (새 Claude 채팅)** | ⬜ 미관측 |
| **실기 GPU** | `GPU-22` | **사용자 (RTX 3050)** | **24차 본 돌파 (`A32` 병합 직후 실행!)**: `--sil-eviction episode_uniform --steps 512` + `PENDING_BYTES 32 MB` + `22차 k8 best_ppo.pt`(`11/32=34.4%`!) 승계로 **`k8 → assembly → contact` 완주 도전!** | **`A32` PR 병합 직후 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 충돌 없는 3건을 검토 후 `main`에 병합합니다:
   - **PR #98** (`S32` · Claude)
   - **PR #100** (`A31` · 6.3 아스트라)
   - **`H35` (신규 PR · Gemini)**
   - *(사전 고지)* PR #98과 PR #100을 모두 병합하면 **`test_s32::test_v04_config_probe_reports_todays_behaviour` 1건만 의도대로 반전(`False → True`)** 하며, **`S33` 첫 항목에서 즉시 갱신**됩니다!
2. **`[34단계 · 2-AI 새 채팅창 병렬 전달]`** [docs/PROMPTS_PHASE34.md](PROMPTS_PHASE34.md)에서:
   - **섹션 1 · 6.3 아스트라 (`A32`)** → **새 Codex 채팅창** (`SILBuffer` min-heap 꼬리 절단 버그 수정 = `k8+` 돌파의 핵심 열쇠!)
   - **섹션 2 · Claude (`S33`)** → **새 Claude Code 채팅창** (`v0.4` 번들 기본값 승격 2단계 완료!)
3. **`[RTX 3050 GPU]`**: `SILBuffer` 꼬리 절단 버그가 남아 있으므로 **본 학습(70회)은 잠시 대기**하고, **`A32` PR 병합 직후 24차(`--sil-eviction episode_uniform --steps 512`)** 를 바로 실행합니다!
