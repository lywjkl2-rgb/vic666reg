# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2](CONTRACT_v0.2.md) · [3단계 프롬프트](PROMPTS_PHASE3.md) · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `2단계 전량 병합 완료` → `3단계-0 (H03) 완료` → `3단계-1 (S03 + A03) 병렬 착수 대기`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0단계** | `H00` | Gemini | 저장소 뼈대, `README.md` 로드맵, `AGENTS.md`, `ARCHITECTURE.md`, `CONTRACT_v0.1.md`, 1단계 프롬프트 (PR #1) | 선행 (완료) | ✅ 통과 |
| **1단계** | `H01` | Gemini | `vic666idle` 자산 이식: L2 보정기, `VIC-Classic`, 계약 감사기, A/B 통계 검증기 (PR #2) | 병렬 (완료) | ✅ 통과 |
| **1단계** | `A01` | 6.3 아스트라 | Action-Masked PPO(`VIC-Zero`), 1.18M 경량 Entity 모델, MAP-Elites 8×8 아카이브 (PR #3) | 병렬 (완료) | ✅ 통과 |
| **1단계** | `S01` | Claude | 고대 시대(`T1~T30`) MVP 시뮬레이터, 1,033 steps/s, `data/*.json`, L1 45테스트 (PR #4) | 병렬 (완료) | ✅ 통과 |
| **2단계-A** | `H02` | Gemini | 3-AI 통합 감사, `VIC-Classic` 수정, `CONTRACT_v0.1.1`, L2 보정 리포트 & 2단계 프롬프트 (PR #5) | 선행 (완료) | ✅ 통과 |
| **2단계-B** | `S02` | Claude | P0/P1 규칙 보정 5건(벌목 진행도 식, 유레카 40%, 공식 도시 방어력, 신 난이도 압박, 시대 순간), 81테스트 (PR #6) | 순차 (완료) | ✅ 통과 |
| **2단계-C** | `A02` | 6.3 아스트라 | `evaluate()` 0.0 결함 수정, `--env sim` CLI, `S02` 첫 백지 학습 & MAP-Elites 5/64, 85테스트 (PR #7) | 순차 (완료) | ✅ 통과 |
| **3단계-0** | `H03` | Gemini | **`CONTRACT_v0.2.md` 확정(`T1~T55` 고전·정복전·슬롯 `92..95`)**, `VIC-Classic` AI 전쟁 방어 보강, `contract_checker` v0.2 지원, Windows RTX 3050 가이드, 3단계 병렬 프롬프트 (PR #8) | 선행 (완료 · PR 검토 대기) | ✅ 통과 |
| **3단계-1** | `S03` | Claude | `CONTRACT_v0.2` 기반 고대+고전(`T1~T55`) 확장, 로마 군단병·목욕탕, `92..95` 슬롯, 고대→고전 시대 전환, AI 수도 점령 `+1.0` 승리 | **병렬 (PR #8 병합 직후 동시 전달)** | ⬜ 대기 |
| **3단계-1** | `A03` | 6.3 아스트라 | `CONTRACT_v0.2` 정복 커리큘럼, GAE `terminated`/`truncated` 분리, 무도시 붕괴 해소, `--init-weights` 전이 학습, MAP-Elites 고도화 | **병렬 (PR #8 병합 직후 동시 전달)** | ⬜ 대기 |
| **3단계-2** | `H04` | Gemini | `S03` + `A03` `v0.2` 통합 감사 + `T1~T55` 정복전 A/B 통계 검증 리포트 | 순차 (`S03+A03` 병합 후) | ⬜ 대기 |

---

## 2. 다음 실행 순서 (선후행 의존성)

1. **`[선행 · 지금 사용자 진행]`** `H03` PR #8을 `main`에 병합합니다.
2. **`[3단계-1 · 병렬 · PR #8 병합 직후 동시 전달]`** [docs/PROMPTS_PHASE3.md](PROMPTS_PHASE3.md)의 **Claude (`S03`)**와 **6.3 아스트라 (`A03`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**합니다.
   - **병렬 가능 이유**: `CONTRACT_v0.2.md`가 기존 관측 텐서 `shape`/`dtype`과 `Discrete(96)`을 유지하면서 슬롯 `92..95` 및 `stage="classical"` 규격을 확정했고, 전담 디렉터리(`sim/`·`data/` vs `rl/`)가 분리되어 충돌이 없습니다.
3. **`[선택 · 사용자 노트북 GPU 실측]`** [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md)를 따라 Windows CMD에서 RTX 3050 GPU 1차 실측을 언제든 병행할 수 있습니다(결과가 없어도 `S03`/`A03` 진행을 막지 않음).
