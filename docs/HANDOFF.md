# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.3](CONTRACT_v0.3.md) · [14단계 프롬프트](PROMPTS_PHASE14.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `13단계 완료 (S13 PR #40 · A13 PR #39 · RTX 3050 Gate-1 완료)` → `H14 완료 (PR #41)` → `14단계 병렬 (S14 ∥ A14)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~12단계** | `H00~H13` | 3-AI | 고대·고전·중세(`T1~T80`), 3차 가속, L2 러너, 4단계 난이도 사다리, 트랙 A/B/C 완주 (`VIC-Diversity` `29/30`, 커버리지 `8/64`), PR #1~#38 | 완료 | ✅ 통과 |
| **13단계** | `S13` | Claude | **역방향 커리큘럼 `play_to_siege_contact(..., max_known_hp=...)`** (무작위 `+1.0` **`0% → 35.3%` 돌파!**) · **`sim.siege_anatomy` 60시드 사다리(22→8→1→1, 최초 신 정복 시드 39)** · `deity` 90/90 지문 불변 · 399테스트 (PR #40) | 병렬 1 (병합 준비 완료) | ✅ 통과 |
| **13단계** | `A13` | 6.3 아스트라 | **범용 자기 모방 학습(SIL, Mock 8회차 +18.5%p, RSS +21.8 MB)** · **`Archive` 동률 타이브레이크** · `siege_contact` 로더 · `S12` 4단계 실환경 전이 · 127테스트 (PR #39) | 병렬 2 (병합 준비 완료) | ✅ 통과 (`--max-known-hp` → `A14`) |
| **실기 GPU** | `GPU-5` | 사용자 (RTX 3050) | **Gate-1 (`a12_rtx_prince`, 204.8k)**: VRAM `54.0 MiB`, RAM `1.95 GiB`, `kl_batch_fraction 0.9656`, **`captured_ai_capitals 0/0`** → Step 2 생략 확정(GPU 3~4시간 절약) | 완료 | ✅ 통과 (정복 ⬜ 미관측) |
| **13단계-마감** | `H14` | Gemini | **`S13+A13+Gate-1` 통합 감사, `S13 §7` 4건 & `CONTRACT v0.3.3` (`max_known_hp` 역방향 사다리) 확정, RTX 3050 고속화 가이드, 14단계 병렬 프롬프트 (PR #41)** | 선행 (완료 · PR 검토 대기) | ✅ 통과 |
| **14단계** | `S14` | Claude | **단일 패스 사다리 생성기(`play_to_siege_ladder`)** + `king` `max_known_hp` 진단 + **Windows 무컴파일러 안전 `sim/` 핫루프 가속** | **병렬 1 (PR #39+#40+#41 병합 직후)** | ⬜ 대기 |
| **14단계** | `A14` | 6.3 아스트라 | **`rl/relay.py --max-known-hp` 연동 + 최초 실환경 백지 RL 수도 정복(`+1.0`) & SIL 돌파 실증** + **`torch.inference_mode()` & `--envs-per-worker` Sub-batching 고속화** | **병렬 2 (PR #39+#40+#41 병합 직후)** | ⬜ 대기 |

---

## 2. 다음 실행 순서 (병렬 유지!)

1. **`[선행 · 지금 사용자 진행]`** 열려 있는 **`A13` (PR #39)**, **`S13` (PR #40)**, **`H14` (PR #41)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 순서 무관).
2. **`[14단계 · 병렬 · 세 PR 병합 직후 동시 전달]`** [docs/PROMPTS_PHASE14.md](PROMPTS_PHASE14.md)의 **Claude (`S14`)** 와 **6.3 아스트라 (`A14`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**합니다.
3. **`[후속 · 사용자 RTX 3050 실기 돌파]`** `a12_rtx_prince` Step 2는 실행하지 말고, `S14 + A14` 병합 완료 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md)의 **`max_known_hp=25 → 50` + SIL + `--workers 6 --envs-per-worker 2` + `--jobs 6`** 고속 파이프라인으로 바로 실기 정복 돌파(Gate-A → Gate-B)를 시작합니다.
