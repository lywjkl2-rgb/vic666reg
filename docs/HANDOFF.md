# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [아스트라 복귀 인수인계서](ASTRA_RETURN_HANDOFF.md) · [33단계 프롬프트](PROMPTS_PHASE33.md) · [로컬 GPU 장기 학습 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: `32단계 (A30 PR #97 통과 · S32 원격 초안 완료/테스트 진행 중)` → `H34 완료` → `33단계 (RTX 3050 23차 A30 --steps 1024 k8→assembly→contact 본 돌파 ∥ A31 새 Codex 채팅 ∥ S32 PR 마무리)`

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~31단계** | `H00~H33` | 3-AI | 고대·고전·중세(`T1~T80`), `A19~A29`, `S20~S31`, `GPU-20` 22차(`k1 0.781 · k2 0.719 · k4 0.469(10회) · k8 0.3125`), PR #1~#96 (`#95` 중복 Close) | 완료 | ✅ 통과 |
| **32단계** | `A30` | **6.3 아스트라 (새 채팅)** | **`SIL PENDING_BYTES 4→16 MB` (`12×450=5,400`스텝 전부 보존) + `sil_pending_dropped_steps` 로깅 + `rl/rewards.py` `None` 가드 + `S30+A29` 실제 `Civ6EraEnv` 통합(T50 `20/34→34/34`, T1 재생 `60/60`) + `run_gate --steps`** · `795 passed`, Ruff/포맷 0건, Mock RAM `2.04 GB`/VRAM `80 MiB`/`worker_torch=False` (PR #97 · Ready) | **사용자 수동 병합 대기** | ✅ 통과 |
| **32단계** | `S32` | **Claude (새 채팅)** | **읽기 전용 `assembly`(22턴)·`contact`(30턴) 사전 해부 + `v0.4` 기본값 승격 마이그레이션 영향 감사**: 브랜치 `s32-assembly-contact-anatomy-and-v04-migration-audit`(`d3168fa`) 푸시 완료. 핵심 중간 결론: `assembly`는 16 MB로 충분, **`contact`는 16 MB 부족(32 MB 권고)**, `assembly→contact` 절벽(`ε50 30.9→16.4%`), **`with_layouts` 키 `pop`으로 `legacy_agent_pinned=False` 확인**. 현재 전체 테스트 + 모의 기본값 전환 시험 종료 대기 | Claude 기존 채팅 마무리 후 PR 생성 | ⚠️ 확인 필요 (테스트·PR 마감 대기) |
| **32단계-마감** | `H34` | **Gemini** | **`A30` PR #97 감사 + `S32` 초안 결론 반영 + 23차 `--steps 1024` 실행 가이드 갱신 + 33단계(`A31` ∥ `GPU-21` ∥ `S32` 마감) 편성** | PR 검토 대기 | ✅ 통과 |
| **실기 GPU** | `GPU-21` | **사용자 (RTX 3050)** | **23차 본 돌파 (`A30` PR #97 병합 직후 즉시 실행!)**: `PENDING_BYTES 16 MB` + `shaping None 가드` + `--steps 1024` + `v0.4` 번들 + `--sil-coef 0.05` + `22차 k4 best_ppo.pt` 승계로 **`k8 → assembly → contact` `Gate-G` 완주 도전!** | **PR #97+H34 병합 직후** | ⬜ 미관측 |
| **33단계** | `A31` | **6.3 아스트라 (새 Codex 채팅)** | **`S32` 2대 선행 권고 반영**: ① **`contact` 장기 보존용 `PENDING_BYTES 16→32 MB` 상향**(RAM +16 MB, 총 4 GB의 0.8%) + 드롭 계측 확인, ② **`v0.4` 안전 승격 1단계 — `rl/obs_layout.py` `with_layout`/`with_layouts`에서 `"legacy"` 명시 전달**(`legacy_agent_pinned=True` 달성, 현행 기본값 `"legacy"` 환경과 100% 하위 호환) | **PR #97+H34 병합 직후 병렬 (새 Codex 채팅)** | ⬜ 미관측 |
| **33단계** | `S32` 마무리 | **Claude (기존 채팅)** | 실행 중인 전체 스위트·모의 전환 시험 종료 즉시 `docs/submissions/S32.md` §5.2 갱신 → `S32: ...` PR 생성 (**Merge 금지**) | 진행 중 | ⚠️ 확인 필요 |

---

## 2. 다음 실행 순서

1. **`[선행 · 사용자 수동 병합]`** GitHub에서 **`A30` (PR #97)** 과 **`H34` (신규 PR)** 을 검토 후 `main`에 병합합니다(충돌 0건).
2. **`[즉시 병행 · RTX 3050 23차 k8→assembly→contact 본 돌파]`** `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 `copy /B` + `--dry-run` 확인 → **`--steps 1024` 본 실행**을 바로 시작합니다!
3. **`[33단계 · 6.3 아스트라 A31 새 Codex 채팅]`** [docs/PROMPTS_PHASE33.md](PROMPTS_PHASE33.md)의 **`A31`** 프롬프트를 새 Codex 채팅창에 전달합니다. **Claude**는 기존 `S32` 채팅의 테스트 완료·PR 생성을 기다려 병합합니다.
