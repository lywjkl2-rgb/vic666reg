# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [30단계 프롬프트](PROMPTS_PHASE30.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `29단계 완료 (S29 PR #88 · A28 PR #89 · RTX 3050 20차 Gate-G k1 0.531 + k2 0.625 역사적 돌파 · k4 지속 공성 474승!)` → `H31 완료` → `30단계 (RTX 3050 21차 128/32 + --lr-max Gate-G 완주 ∥ S30 새 Claude 채팅 ∥ A29 새 Codex 채팅)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~28단계** | `H00~H30` | 3-AI | 고대·고전·중세(`T1~T80`), `A19~A27` (`v2`+`obs_units_layout`+`--eval-policy`), `S20~S28` (시간 계단+`nearest_14_10`+결정 밀도), `H29~H30` (새 채팅 규칙+`greedy 40.6%` 규명), PR #1~#87 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-18` | 사용자 (RTX 3050) | **20차 실측 (`g20_s64_v32_*_v2_s64_n14_g`, `nearest_14_10` + `greedy`)**: **`k1` 25회 돌파(`best=0.531`, 훈련 `64.3%`, `sil_unique=61/64`) → `k2` 5회 즉시 돌파(`best=0.625`!) → `k4` 지속 공성(≥4턴) `474승` (52.7%!)**, RAM `2191 MiB`, VRAM `82 MiB`, `worker_torch=false`. 단 `k4` 1회차 `lr=1e-4` KL 충격(`kbf=0.02`) + 64시드 과적합(`train 49.7%` vs `val 37.5%`)으로 `0.45` 미달 | 완료 | ✅ 통과 (`k1·k2`) / ❌ 실패 (`k4` → 21차 `128/32`+`--lr-max`) |
| **29단계** | `S29` | **Claude (새 채팅)** | **`obs["cities"]` 주요 AI 수도 행 예약 반사실 감사(164,457결정, 안 A 100% 바이트 일치)**: 안 B(`cap_reserve_1`) 자국 도시 손실 0건, 후반 `89.2~98.6%→99.9~100%`, `deity contact` 후방 `73.4%→100%`, `v0.4` 번들 예상 지문 3종 · `715 passed, 1 skipped`, Ruff 0건 (PR #88) | 사용자 수동 병합 대기 | ✅ 통과 (`cap_reserve_1` 옵트인 채택) |
| **29단계** | `A28` | **6.3 아스트라 (새 채팅)** | **`--lr-max` 상한 제어 + `run_gate.py --lr`/`--lr-max`/`gate_g --init-weights` 개방 + 공개 관측 기반 `rollout_frontline_unit_ratio` 로깅** · `711 passed`, Ruff 0건 (PR #89 · **Draft 해제 후 병합**) | 사용자 수동 병합 대기 | ✅ 통과 |
| **29단계-마감** | `H31` | **Gemini** | **`S29+A28+GPU-18` 통합 감사, `k4` 64시드 과적합·1회차 KL 충격 규명, `CONTRACT v0.3.5` `S29` 반영, 30단계(`GPU-19 128/32 Gate-G` ∥ `S30` ∥ `A29`) 편성** | PR 검토 대기 | ✅ 통과 |
| **실기 GPU** | `GPU-19` | **사용자 (RTX 3050)** | **21차 실측: `--train-size 128 --val-size 32 --lr 3e-5 --lr-max 5e-5 --init-weights ...k2.../best_ppo.pt --eval-policy greedy`로 `k4 → k8 → assembly → contact` `Gate-G` 자동 완주!** | **PR #88+#89+H31 병합 직후 (병렬)** | ⬜ 미관측 |
| **30단계** | `S30` | **Claude (새 채팅)** | **`S29` 안 B 채택 — `sim/env.py` 옵트인 `config["obs_cities_layout"] = "legacy" \| "cap_reserve_1"` 구현** (기본 `"legacy"`·스냅샷 풀·`deity 90/90` 100% 불변) | **PR #88+#89+H31 병합 직후 (병렬 · 새 Claude 채팅)** | ⬜ 미관측 |
| **30단계** | `A29` | **6.3 아스트라 (새 채팅)** | **`S30` 병렬 `--obs-cities-layout {legacy,cap_reserve_1}` CLI·체크포인트 자동 복원 연동 + `run_gate.py --sil-coef` 오버라이드 추가(`k4+` 과적합 억제 도구)** | **PR #88+#89+H31 병합 직후 (병렬 · 새 Codex 채팅)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`S29` (PR #88)**, **`A28` (PR #89 — 초안(Draft)이므로 `Ready for review` 클릭 후 병합)**, **`H31` (신규 PR)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[즉시 병행 · RTX 3050 21차 128/32 + --lr-max Gate-G 완주]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--dry-run` 확인 → `rl.run_gate --preset gate_g --train-size 128 --val-size 32 ... --lr 3e-5 --lr-max 5e-5 ...`** 를 실행합니다!
3. **`[30단계 · 2-AI 모두 새 채팅창으로 병렬 전달]`** [docs/PROMPTS_PHASE30.md](PROMPTS_PHASE30.md)의 **Claude (`S30` · 새 채팅)** 와 **6.3 아스트라 (`A29` · 새 채팅)** 프롬프트(인수인계 포함)를 각각 새 채팅창에 복사·전달합니다.
