# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [31단계 프롬프트](PROMPTS_PHASE31.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `30단계 완료 (S30 PR #91 · A29 PR #92 · RTX 3050 21차 Gate-G k1 0.594 → k2 0.625 → k4 0.531 3단계 연속 돌파!)` → `H32 완료` → `31단계 (RTX 3050 22차 v0.4 번들 A/B ∥ S31 새 Claude 채팅 ∥ A30 새 Codex 채팅)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~29단계** | `H00~H31` | 3-AI | 고대·고전·중세(`T1~T80`), `A19~A28` (`v2`+`nearest_14_10`+`--eval-policy`+`--lr-max`+전선 로그), `S20~S29` (시간 계단+`nearest_14_10`+`cap_reserve_1` 반사실), `H28~H31` (새 채팅 규칙+20차 `k1·k2` 돌파 분석), PR #1~#90 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-19` | 사용자 (RTX 3050) | **21차 실측 (`g20_s128_v32_*_v2_s128_n14_g`, `128/32` + `--lr 3e-5 --lr-max 5e-5` + `greedy`)**: **역사적 3단계 연속 돌파!! `k1` 5회(`0.594`) → `k2` 5회(`0.625`) → `k4` 50회 통과(`best=0.531`, `overfit_gap=-0.140` 과적합 완전 해소!, `sil_unique=110/128`, 지속 공성 `215승`)!** RAM `2486 MiB`, VRAM `82 MiB`, `worker_torch=false`. 단 `k8` `best=0.250(30회)→0.156(70회) < 0.40` | 완료 | ✅ 통과 (`k1·k2·k4`) / ❌ 실패 (`k8` → `H32` 4대 원인 규명) |
| **30단계** | `S30` | **Claude (새 채팅)** | **`sim/env.py` 옵트인 `config["obs_cities_layout"] = "legacy" \| "cap_reserve_1"` 구현**: 기본 `"legacy"`·스냅샷·`state_hash()`·`deity 90/90` 3종 바이트 불변, `1,700,021` 1,770결정 안 B 100% 일치, `v0.4` 번들 지문 3종 `S29` 예상값 정확 일치 · `746 passed, 1 skipped`, Ruff 0건 (PR #91) | 사용자 수동 병합 대기 | ✅ 통과 |
| **30단계** | `A29` | **6.3 아스트라 (새 채팅)** | **`--obs-cities-layout {legacy,cap_reserve_1}` CLI·체크포인트 자동 복원·혼합 평가/재생/진화 연동 + `run_gate.py --sil-coef` 오버라이드** (Gate-F~I 기본 드라이런 SHA-256 불변) · `738 passed`, Ruff/포맷 0건, Mock RAM `1.49 GB`/VRAM `50 MB`/`worker_torch=[False]` (PR #92 · Ready) | 사용자 수동 병합 대기 | ✅ 통과 |
| **30단계-마감** | `H32` | **Gemini** | **`S30+A29+GPU-19` 통합 감사, `k8` 정체 4대 구조적 원인(`rl/sil.py PENDING_BYTES` ~155스텝 앞부분 조용한 절단·`known_capital_hp==None` 셰이핑 노이즈·초기 HP 194 절벽·`sil_loss 0.56~0.62`) 규명, `CONTRACT v0.3.5` `S30` 확정 반영, 31단계 편성** | PR 검토 대기 | ✅ 통과 |
| **실기 GPU** | `GPU-20` | **사용자 (RTX 3050)** | **22차 실측: `S30+A29` `v0.4` 번들(`nearest_14_10 + cap_reserve_1`) + `--sil-coef 0.05` + `21차 k4 best_ppo.pt` 승계 `Gate-G` 128/32 실기 A/B (`runs/` 128/32 풀 6개 즉시 `SKIP` 재사용!)** | **PR #91+#92+H32 병합 직후 (병렬)** | ⬜ 미관측 |
| **31단계** | `S31` | **Claude (새 채팅)** | **읽기 전용 `k8` 실패 공성 해부(`hp_drop_med=0` 원인 분해) & `k6` 징검다리 반사실 타당성 + `v0.4` 번들(`nearest_14_10 + cap_reserve_1`) `VIC-Classic`/`Conquest` 30시드 동등성 감사** | **PR #91+#92+H32 병합 직후 (병렬 · 새 Claude 채팅)** | ⬜ 미관측 |
| **31단계** | `A30` | **6.3 아스트라 (새 채팅)** | **`k8+` 핵심 병목 수정: ① `rl/sil.py PENDING_BYTES` 상향(`4→16 MB`) + `sil_pending_dropped_steps` 로깅, ② `rl/rewards.py` `known_capital_hp==None` 가짜 셰이핑 차단, ③ `S30+A29` 실제 `Civ6EraEnv` 통합 E2E·T1 재생 검증, ④ `run_gate.py --steps` 선택 오버라이드** | **PR #91+#92+H32 병합 직후 (병렬 · 새 Codex 채팅)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`S30` (PR #91)**, **`A29` (PR #92)**, **`H32` (신규 PR)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[즉시 병행 · RTX 3050 22차 S30+A29 번들 실기 A/B]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--dry-run` 확인 → `rl.run_gate ... --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --sil-coef 0.05 ...`** 를 실행합니다!
3. **`[31단계 · 2-AI 모두 새 채팅창으로 병렬 전달]`** [docs/PROMPTS_PHASE31.md](PROMPTS_PHASE31.md)의 **Claude (`S31` · 새 채팅)** 와 **6.3 아스트라 (`A30` · 새 채팅)** 프롬프트(인수인계 포함)를 각각 새 채팅창에 복사·전달합니다.
