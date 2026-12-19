# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [29단계 프롬프트](PROMPTS_PHASE29.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `28단계 완료 (S28 PR #84 · A27 PR #86 · RTX 3050 19차 nearest_14_10 latest.pt greedy 40.6% 압승 규명!)` → `H30 완료` → `29단계 (RTX 3050 20차 greedy 승계 Gate-G 돌파 ∥ S29 새 Claude 채팅 ∥ A28 새 Codex 채팅)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~27단계** | `H00~H29` | 3-AI | 고대·고전·중세(`T1~T80`), `A19~A26` (`v2`+`--updates`+`obs_units_layout`), `S20~S27` (시간 계단+옵트인 `nearest_14_10`), `H29` (1과제=1새 채팅 규칙), PR #1~#83·#85 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-17` | 사용자 (RTX 3050) | **19차 실측 (`g20_s64_v32_k1_v2_s64_n14`, 70회 · `nearest_14_10`)**: 훈련 36~70회 **`36.91%` (70회 `53.4%`)** · `sil_unique = 58/64` · RAM `2280 MiB` · VRAM `82 MiB`. 로그 `stochastic best = 0.3125`였으나 **`H30` CUDA 재측정 결과 70회 `latest.pt` `greedy = 13/32 (40.6%!)` · `own>=24` `8/16 (50.0%!)`로 18차 `legacy` (`28.1%`) 대비 `+12.5%p` 압승 확인!** | 완료 | ❌ 실패 (`stochastic` 노이즈 오판 → 20차 `greedy` 전환) |
| **28단계** | `S28` | **Claude** | **`nearest_14_10` 전선/후방 결정 밀도 감사(4턴 85~138결정·`PH_UNIT 92~95%` 구조 증명) + 후반 `obs["cities"]` 원거리 절단(1.4~10.8%, 6칸 이내 0%) + `v0.4` 예상 지문 3종** · `693 passed, 1 skipped`, Ruff 0건 (PR #84) | 사용자 수동 병합 대기 | ✅ 통과 |
| **28단계** | `A27` | **6.3 아스트라** | **`S27+A26` 실제 `Civ6EraEnv` E2E 통합 테스트 + `run_gate.py --eval-policy` + `contact_eval.py --eval-policy both` (짝지은 95% CI)** · `693 passed, 1 skipped`, Ruff 0건 (PR #86) | 사용자 수동 병합 대기 | ✅ 통과 |
| **28단계-마감** | `H30` | **Gemini** | **`S28+A27+GPU-17` 통합 감사, 19차 `latest.pt greedy 40.6%` 압승·`stochastic` 노이즈 오판 실증, `AGENTS.md` §4.5 Claude+Codex 1과제=1새 채팅 확대, `CONTRACT v0.3.5` 보강, 29단계 편성** | PR 검토 대기 | ✅ 통과 |
| **실기 GPU** | `GPU-18` | **사용자 (RTX 3050)** | **20차 실측: `19차 latest.pt` (`greedy 40.6%`) 승계 + `--lr 5e-5 --eval-policy greedy`로 `k1 0.50` 돌파 → `Gate-G` (`k2→contact` + `--post-eval`) 자동 완주!** | **PR #84+#86+H30 병합 직후 (병렬)** | ⬜ 미관측 |
| **29단계** | `S29` | **Claude (새 채팅)** | **`S28 §5.3` 채택 — `obs["cities"]` (`MAX_CITIES=8`) 주요 AI 수도 1~2행 예약 반사실 감사 (`prince~deity` 후반·`contact` 후방 결정 정량 비교, 기본 `"legacy"` 및 `deity 90/90` 불변)** | **PR #84+#86+H30 병합 직후 (병렬 · 새 Claude 채팅)** | ⬜ 미관측 |
| **29단계** | `A28` | **6.3 아스트라 (새 채팅)** | **19차 `lr 1.36e-4` 스파이크 근치(`--lr-max` 상한 옵션 + `run_gate.py --lr`/`--lr-max` & `gate_g --init-weights` 허용) + 공개 관측 기반 `rollout_frontline_unit_ratio` 로깅 (`S28 §5.1`)** | **PR #84+#86+H30 병합 직후 (병렬 · 새 Codex 채팅)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`S28` (PR #84)**, **`A27` (PR #86)**, **`H30` (신규 PR)** 세 PR을 최종 검토 후 `main`에 병합합니다 (파일 소유권 100% 분리 · 충돌 0건 · 순서 무관).
2. **`[즉시 병행 · RTX 3050 20차 greedy 승계 Gate-G 돌파]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1 명령(`A27 contact_eval` → `19차 latest.pt` 승계 `greedy` +35회 → `rl.run_gate --eval-policy greedy`)을 실행합니다!
3. **`[29단계 · 2-AI 모두 새 채팅창으로 병렬 전달]`** [docs/PROMPTS_PHASE29.md](PROMPTS_PHASE29.md)의 **Claude (`S29` · 새 채팅)** 와 **6.3 아스트라 (`A28` · 새 채팅)** 프롬프트(인수인계 포함)를 각각 새 채팅창에 복사·전달합니다.
