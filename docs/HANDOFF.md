# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [27단계 프롬프트](PROMPTS_PHASE27.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `26단계 완료 (A25 PR #78 · S26 PR #79 · RTX 3050 17차 v2 과적합 완전 해소!)` → `H27 완료 (PR #80)` → `27단계 (S27 nearest_14_10 ∥ A26 --updates·레이아웃 연동 ∥ RTX 3050 18차 v2 70회 연장)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~25단계** | `H00~H26` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 물리 사다리 완결, `A19~A24` 균형 SIL+셰이핑+`run_gate`+`EntityAttention v2`, `S20~S25` 시간 계단·관측 감사, PR #1~#77 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-15` | 사용자 (RTX 3050) | **17차 실측 (`g20_s64_v32_k1_v2_s64`, 35회)**: 훈련 `20.62%` (1.60배↑), 보류 **`0.3125` (하락 0%)**, **`overfit_gap = -0.106`** · `sil_unique_seeds = 49/64` · `kl = 0.994` · VRAM `82 MiB` → **과적합·붕괴 완전 해소!** | 완료 | ⚠️ 확인 필요 (35회 미수렴 → 70회 연장) |
| **26단계** | `A25` | **6.3 아스트라** | **`rl/eval_compare.py --extra-checkpoints` (`v1` vs `v2` 동시 A/B) + `rollout_mean_ep_steps` / `rollout_unit_phase_ratio` 로깅** · `653 passed`, Ruff 0건 (PR #78) | 사용자 수동 병합 대기 | ✅ 통과 |
| **26단계** | `S26` | **Claude** | **`obs["units"]` 슬롯 예약 반사실 분석 (`14+10`: `prince k=1` `48.3%→100%`, `deity` `28.6%→96.4%`, 무중단 옵트인 마이그레이션 설계)** · `658 passed` (PR #79) | 사용자 수동 병합 대기 | ✅ 통과 (`nearest_14_10` 옵트인 채택) |
| **26단계-마감** | `H27` | **Gemini** | **`A25+S26+GPU-15` 통합 감사, `--run-tag` 가이드 경로 오기 정정, 18차 `v2` 70회 연장 & 27단계(`S27 ∥ A26`) 편성 (PR #80)** | PR 검토 대기 | ✅ 통과 |
| **27단계** | `S27` | **Claude** | **`sim/env.py` 옵트인 `config["obs_units_layout"] = "legacy" \| "nearest_14_10"` 구현** (기본 `"legacy"`, `deity 90/90` 100% 불변, 스냅샷 풀 호환) | **PR #78+#79+#80 병합 직후 (병렬)** | ⬜ 미관측 |
| **27단계** | `A26` | **6.3 아스트라** | **`rl/run_gate.py --updates <int>` 오버라이드 + `--obs-units-layout {legacy,nearest_14_10}` CLI·체크포인트 자동 로드 연동** | **PR #78+#79+#80 병합 직후 (병렬)** | ⬜ 미관측 |
| **실기 GPU** | `GPU-16` | **사용자 (RTX 3050)** | **18차 실측: `g20_s64_v32_k1_v2_s64` +35회 연장(총 70회, `--stop-best-fitness 0.50`) → 통과 시 `Gate-G` 자동 이어달리기!** | **PR #78+#79+#80 병합 직후 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A25` (PR #78)**, **`S26` (PR #79)**, **`H27` (PR #80)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[즉시 병행 · RTX 3050 18차 v2 70회 연장]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--out runs/g20_s64_v32_k1_v2_s64 --resume --updates 35 --stop-best-fitness 0.50`** → `rl.run_gate` 이어달리기를 실행합니다!
3. **`[27단계 · 2-AI 병렬 전달]`** [docs/PROMPTS_PHASE27.md](PROMPTS_PHASE27.md)의 **Claude (`S27`)** 와 **6.3 아스트라 (`A26`)** 프롬프트를 동시에 전달합니다.
