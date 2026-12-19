# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [16단계 프롬프트](PROMPTS_PHASE16.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `15단계 완료 (A15 PR #46 · S15 PR #47 · RTX 3050 Gate-A 103회 돌파 & Gate-B 6w×2e 통과)` → `H16 완료 (PR #48)` → `16단계 병렬 (S16 ∥ A16 ∥ RTX 3050 Gate-C)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~14단계** | `H00~H15` | 3-AI | 고대·고전·중세(`T1~T80`), 4단계 난이도, 최초 실환경 `+1.0` 돌파(`A14`), `6w×2e` 가속, `play_to_siege_ladder`, PR #1~#45 | 완료 | ✅ 통과 |
| **15단계** | `A15` | 6.3 아스트라 | **`--relay-max-turns 10` 완료 에피소드 3.05배(`38→116판`) · `HP25 PPO+SIL 46.88%` · `HP50 29.17%`** · `--eval-relay-pool` · `--ladder-hp` CLI · 140테스트 (PR #46) | 병렬 1 (병합 준비 완료) | ✅ 통과 |
| **15단계** | `S15` | Claude | **비중복 HP 구간(`min_known_hp`)** · `king (0,25]` `19.7%` · **`S07` 신 공성 불가=유지비 탐침 버그 규명(집중 편성 `20/20` 함락)** · **중세 성벽 `300→200` 오기 포착** · `deity 90/90` 불변 · 444테스트 (PR #47) | 병렬 2 (병합 준비 완료) | ✅ 통과 |
| **실기 GPU** | `GPU-6` | 사용자 (RTX 3050) | **Gate-A 103회 정복 돌파(`hp25` 63 + `hp50` 40 · `sil_buf 3,091/2,728`)** + **Gate-B Windows `6w×2e` `607~657 steps/s` (RAM `2.29 GB`, VRAM `54 MiB`)** · `hp50→contact` 절벽(`0`회) 포착 | 완료 | ✅ 통과 (절벽 → Gate-C/`A16`) |
| **15단계-마감** | `H16` | Gemini | **`S15+A15+Gate-A/B` 통합 감사, Civ 6 GS 위키 검증(`MEDIEVAL_WALLS` `300→200`, `225→220`), `CONTRACT v0.3.5`, Gate-C 가이드, 16단계 프롬프트 (PR #48)** | 선행 (완료 · PR 검토 대기) | ✅ 통과 |
| **16단계** | `S16` | Claude | **`CONTRACT v0.3.5` `MEDIEVAL_WALLS` (`wall_hp 300→200`, 비용 `225→220`) 보정** + `ancient/classical` 불변 + `medieval` 지문 재기준화 + 60시드 사다리 재측정 | **병렬 1 (PR #46+#47+#48 병합 직후)** | ⬜ 대기 |
| **16단계** | `A16` | 6.3 아스트라 | **다중 풀 혼합(`--relay-pool-weights`)으로 `hp50→contact` 절벽(파국적 망각) 해소** + `S15` 비중복 HP 구간(`--min-known-hp`/`--ladder-bands`) + `king` `--max-seeds` 탐색 | **병렬 2 (PR #46+#47+#48 병합 직후)** | ⬜ 대기 |

---

## 2. 다음 실행 순서 (병렬 유지!)

1. **`[선행 · 지금 사용자 진행]`** 열려 있는 **`A15` (PR #46)**, **`S15` (PR #47)**, **`H16` (PR #48)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 순서 무관).
2. **`[16단계 · 병렬 · 세 PR 병합 직후 동시 전달]`** [docs/PROMPTS_PHASE16.md](PROMPTS_PHASE16.md)의 **Claude (`S16`)** 와 **6.3 아스트라 (`A16`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**합니다.
3. **`[병행 · 사용자 RTX 3050 Gate-C]`** PR #46·#47·#48 병합 후 노트북에서 `git pull origin main`을 실행하고, [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §3 **Gate-C (`runs/rtx13_hp50/latest.pt` → `hp75 → hp100 → hp150 → contact`, `--relay-max-turns` + `--eval-relay-pool`)**를 단계별 `rollout_conquests > 0` 게이트로 바로 진행하실 수 있습니다 (`rtx_t1` `eval_compare`는 생략).
