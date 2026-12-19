# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [28단계 프롬프트](PROMPTS_PHASE28.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `27단계 완료 (A26 PR #81 · S27 PR #82 · RTX 3050 18차 v2 70회 best=0.375 / val 62.5% 적 절단 실증)` → `H28 완료` → `28단계 (RTX 3050 19차 nearest_14_10 70회 공정 A/B ∥ S28 ∥ A27)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~26단계** | `H00~H27` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 물리 사다리 완결, `A19~A25` 균형 SIL+셰이핑+`run_gate`+`EntityAttention v2`+다중 A/B, `S20~S26` 시간 계단·`obs["units"]` 반사실 감사, PR #1~#80 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-16` | 사용자 (RTX 3050) | **18차 실측 (`g20_s64_v32_k1_v2_s64`, 누적 70회 · `legacy`)**: 훈련 `1,052/3,886` (`27.07%`, 후반 36~70회 `33.10%` · 70회 단일 `45.0%`), 보류 **`best = 0.375` (`12/32`, 65·70회 하락 0%)**, `overfit_gap = -0.104`, `sil_unique_seeds = 56/64`, `kl = 0.997`, RAM `2286.48 MiB`, VRAM `82.00 MiB` — **H28 진단 결과 `val_k1` 62.5%(`20/32`)가 시작부터 적 절단(`own >= 24` 50.0%)!** | 완료 | ❌ 실패 (`best 0.375 < 0.50` · `nearest_14_10` 공정 대조군 완성) |
| **27단계** | `A26` | **6.3 아스트라** | **`rl/run_gate.py --updates <int>` 총목표 오버라이드 + `--obs-units-layout {legacy,nearest_14_10}` CLI·체크포인트 자동 복원·혼합 평가** · `671 passed, 1 skipped`, Ruff 0건 (PR #81) | 사용자 수동 병합 대기 | ✅ 통과 (S27 실기 연동은 `A27` 확인) |
| **27단계** | `S27` | **Claude** | **`sim/env.py` 옵트인 `config["obs_units_layout"] = "legacy" \| "nearest_14_10"` 구현** (`legacy` 바이트 불변, `nearest_14_10` S26 C안 968스텝 바이트 일치, 스냅샷 풀 호환, `deity 90/90` 불변) · `677 passed, 1 skipped`, Ruff 0건 (PR #82) | 사용자 수동 병합 대기 | ✅ 통과 |
| **27단계-마감** | `H28` | **Gemini** | **`A26+S27+GPU-16` 통합 감사, `CONTRACT v0.3.5` 옵트인 `obs_units_layout` 부록 반영, 18차 `val_k1` 62.5% 적 절단 실증, 28단계(`GPU-17 nearest_14_10 70회 A/B` ∥ `S28` ∥ `A27`) 편성** | PR 검토 대기 | ✅ 통과 |
| **실기 GPU** | `GPU-17` | **사용자 (RTX 3050)** | **19차 실측: 동일 64/32 풀에서 `--run-tag v2_s64_n14 --updates 70 --obs-units-layout nearest_14_10` 공정 A/B → `0.50` 돌파 시 `Gate-G` 완주 + `nearest` vs `legacy` 동일 시드 A/B 비교!** | **PR #81+#82+H28 병합 직후 (병렬)** | ⬜ 미관측 |
| **28단계** | `S28` | **Claude** | **`nearest_14_10` 실전 풀(`Gate-G`/`Gate-H`/`emperor`/`deity`) 후방 vs 전선 결정 밀도 감사 + 후반 `obs["cities"]` 적 수도 포함률 점검 + `v0.4` 기본값 승격 사전 체크리스트** (`legacy` 기본값·`deity 90/90` 불변) | **PR #81+#82+H28 병합 직후 (병렬)** | ⬜ 미관측 |
| **28단계** | `A27` | **6.3 아스트라** | **`S27+A26` 실제 `Civ6EraEnv` E2E 통합 테스트 (`SubprocVecEnv`·`eval_compare`·`export_summary`·`contact_eval`) + `run_gate.py --eval-policy` / `contact_eval.py --greedy` 격차 진단 도구 정비** | **PR #81+#82+H28 병합 직후 (병렬 · 새 Codex 채팅)** | ⬜ 미관측 |
| **운영 규칙** | `H29` | **Gemini** | **`AGENTS.md` §4.5 신설: 1과제 = 1새 채팅 원칙(Codex 토큰 절감) 및 프롬프트 생성 시 인수인계 프롬프트 블록 동봉 의무화 + `PROMPTS_PHASE28.md` `A27` 즉시 반영** | PR 검토 대기 | ✅ 통과 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A26` (PR #81)**, **`S27` (PR #82)**, **`H28` (신규 PR)** 세 PR을 최종 검토 후 `main`에 병합합니다 (파일 소유권 100% 분리 · 충돌 0건 · 순서 무관).
2. **`[즉시 병행 · RTX 3050 19차 nearest_14_10 70회 공정 A/B & Gate-G 돌파]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--dry-run` 확인 → `rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64_n14 --updates 70 --obs-units-layout nearest_14_10 ...`**를 실행합니다!
3. **`[28단계 · 2-AI 병렬 전달]`** [docs/PROMPTS_PHASE28.md](PROMPTS_PHASE28.md)의 **Claude (`S28`)** 와 **6.3 아스트라 (`A27`)** 프롬프트를 동시에 전달합니다.
