# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [26단계 프롬프트](PROMPTS_PHASE26.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `25단계 완료 (A24 PR #75 EntityAttention v2 2.67배↑ · S25 PR #76 관측 감사)` → `H26 완료 (PR #77)` → `26단계 (A25 ∥ S26 ∥ RTX 3050 Gate-G 64/32 v2)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~24단계** | `H00~H25` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 물리 사다리 완결(`prince`~`deity`), `A19~A23` 균형 SIL+셰이핑+`run_gate`+`Gate-F~I`+시드 상한+`--post-eval`, PR #1~#74 | 완료 | ✅ 통과 |
| **25단계** | `A24` | **6.3 아스트라** | **`EntityAttentionPolicy` (`--arch v2`, `1.90M`)**: 4회 스모크에서 보류 `greedy` **`9.38% → 25.00%` (2.67배↑)**, `stoch` `3.13% → 15.63%` (5배↑), `--run-tag` 분리 · `639 passed` (PR #75) | 사용자 수동 병합 대기 | ✅ 통과 |
| **25단계** | `S25` | **Claude** | **`k=1` 96판 관측 감사 (`sim/obs_audit.py`)**: 점령 스텝 `96/96 (100%)` 완전성 확인, `MAX_UNITS=24` 적 유닛 `49.6%` 절단(계약 v0.4 후보) & 50.9결정/턴 포착 · `641 passed` (PR #76) | 사용자 수동 병합 대기 | ✅ 통과 (`v0.4` 후보 → `S26` 분석) |
| **25단계-마감** | `H26` | **Gemini** | **`A24+S25` 통합 감사, RTX 3050 Gate-G 64/32 `v2` 즉시 실행 개시 & 26단계(`A25 ∥ S26`) 편성 (PR #77)** | PR 검토 대기 | ✅ 통과 |
| **26단계** | `A25` | **6.3 아스트라** | **`rl/eval_compare.py` 다중 체크포인트 A/B 비교(`--extra-checkpoints` `v1` vs `v2`) + `rollout_mean_ep_steps` / 페이즈 밀도 로깅** | **PR #75+#76+#77 병합 직후 (병렬)** | ⬜ 미관측 |
| **26단계** | `S26` | **Claude** | **`CONTRACT v0.4` `obs["units"]` 슬롯 예약 반사실 분석** (`16 own + 8 foreign` 등, 4개 난이도 읽기 전용 · `sim/env.py` 및 `deity 90/90` 불변) | **PR #75+#76+#77 병합 직후 (병렬)** | ⬜ 미관측 |
| **실기 GPU** | `GPU-15` | **사용자 (RTX 3050)** | **17차 실측: Gate-G 64/32 + `EntityAttention v2` (`--arch v2 --run-tag v2_s64 --sil-max-per-seed 4 --weight-decay 1e-4 --stop-on-gate-pass --post-eval`)** | **PR #75+#76+#77 병합 직후 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A24` (PR #75)**, **`S25` (PR #76)**, **`H26` (PR #77)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[즉시 병행 · RTX 3050 17차 Gate-G 64/32 v2]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--arch v2 --run-tag v2_s64` 무인 실행**을 시작합니다!
3. **`[26단계 · 2-AI 병렬 전달]`** [docs/PROMPTS_PHASE26.md](PROMPTS_PHASE26.md)의 **6.3 아스트라 (`A25`)** 와 **Claude (`S26`)** 프롬프트를 동시에 전달합니다.
