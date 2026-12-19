# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [25단계 프롬프트](PROMPTS_PHASE25.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `24단계 완료 (A23 PR #72 · S24 PR #73 · RTX 3050 16차 rl/models.py 평균 풀링 병목 규명!)` → `H25 완료 (PR #74)` → `25단계 (A24 EntityAttention v2 ∥ S25 k=1 관측 가시성 감사)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~23단계** | `H00~H24` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 난이도, `MEDIEVAL_WALLS` 보정, `A19~A22` 균형 SIL+셰이핑+`run_gate`+`Gate-F~I`+64/32, `S20~S23` 시간 계단·왕 $n=100$·황제 공성탑, PR #1~#71 | 완료 | ✅ 통과 |
| **실기 GPU** | `GPU-14` | 사용자 (RTX 3050) | **16차 실측 (`g20_s64_v32_k1`, 64/32, 35회)**: 64/32 풀 6종 `✅ 통과`, RAM `2274.18 MiB` · VRAM `54 MiB`, 단 `k=1` 훈련 `12.9%` · 보류 `0.21875` 정체 → **`rl/models.py` `SetEncoder` 단순 평균 풀링 병목 규명!** | 완료 | ❌ 실패 (아키텍처 병목 규명 → `A24 v2`) |
| **24단계** | `A23` | **6.3 아스트라** | **`--sil-max-per-seed` + `--weight-decay` + `sil_unique_seeds`/`overfit_gap` + `rl/run_gate.py --post-eval`** · `620 passed`, Ruff 0건, RSS `0.957 GB` (PR #72) | 사용자 수동 병합 대기 | ✅ 통과 |
| **24단계** | `S24` | **Claude** | **4단계 사다리 완결: `deity` 1,000판 채집률(`countdown 0.2%`, `assembly 17.5%`) & 공성탑 `15.4% vs 0%` ($p=1.3\times10^{-3}$)** · `622 passed` (PR #73) | 사용자 수동 병합 대기 | ✅ 통과 |
| **24단계-마감** | `H25` | **Gemini** | **`A23+S24+GPU-14` 통합 감사, `rl/models.py` 평균 풀링 병목 규명, 25단계(`A24 EntityAttention v2 ∥ S25 k=1 관측 감사`) 편성 (PR #74)** | PR 검토 대기 | ✅ 통과 |
| **25단계** | `A24` | **6.3 아스트라** | **`EntityAttentionPolicy` (`--arch v2`)**: 활성 엔티티 쿼리(`units[:,0]`/`cities[:,0]`) + Multi-Head Attention + Max/Mean 풀링 + `local_map` 3×3 스킵 (`v1` 하위 호환) | **PR #72+#73+#74 병합 직후 (병렬)** | ⬜ 미관측 |
| **25단계** | `S25` | **Claude** | **`k=1` 관측 가시성·절단 정밀 감사** (`obs["cities"]` 8개·`obs["units"]` 24개 상한에서 목표 적 수도/활성 유닛 누락 여부 정량 검증) + `deity 90/90` 불변 | **PR #72+#73+#74 병합 직후 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A23` (PR #72)**, **`S24` (PR #73)**, **`H25` (PR #74)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
2. **`[25단계 · 2-AI 병렬 전달]`** [docs/PROMPTS_PHASE25.md](PROMPTS_PHASE25.md)의 **6.3 아스트라 (`A24`)** 와 **Claude (`S25`)** 프롬프트를 동시에 전달합니다.
3. **`[GPU 대기 권장]`** `v1` 평균 풀링 병목이 규명되었으므로 추가 GPU 학습은 잠시 멈추고, **`A24` (`--arch v2`) 병합 직후** 이미 생성된 `runs/g20_s64_v32_*` 64/32 풀 위에서 **`--arch v2 --sil-max-per-seed 4 --weight-decay 1e-4 --post-eval`**로 Gate-G를 바로 돌파합니다!
