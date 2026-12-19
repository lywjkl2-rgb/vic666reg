# 19단계 작업 프롬프트 (docs/PROMPTS_PHASE19.md)

> **실행 순서 안내 (`AGENTS.md` §5 임시 위임 운영 — 6.3 아스트라 2026-12-23 05:00 KST까지 휴식)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`S18` (PR #55)**, **`A18` (PR #56 · Gemini 임시 대행)**, **`H19` (PR #57)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 병합 순서 무관).
> 2. **`[19단계 · Claude S19 ∥ 사용자 RTX 3050 Gate-F 병행]`**:
>    - **Claude (`S19`)**: 아래 프롬프트를 Claude Code에 그대로 전달하세요. `AGENTS.md` §5에 따라 **Gemini가 대행한 `A18` (PR #56)의 제3 AI 독립 검토**를 수행하고, Gate-E에서 포착된 **`hp75(21.7%) → hp150(0.8%) → contact(0.0%)` 절벽의 물리적 원인(`+20 HP/턴` 회복 장벽, 거리/유닛 수, 포위 성립률)**을 `sim/siege_anatomy.py`로 정량 해부합니다.
>    - **6.3 아스트라 (`A*`)**: 2026-12-23 05:00 KST 한도 회복 후 `A19`로 원담당 복귀 예정 (`S19` 물리 근거 + 풀별 균형 SIL 버퍼 / 비편향 셰이핑 검토 + `S18 §1.3 Q2/Q3` 인계).
>    - **사용자 RTX 3050 (`Gate-F` · 병행 진행!)**: PR #55·#56·#57 병합 후 노트북에서 `git pull origin main`을 실행하고, [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2 **Gate-F (25 HP 미세 계단 `f18_hp100 → f18_hp125 → f18_hp150` + 직전 단계 `20%` 혼합 + 숙련도 게이트 `pool_conq["0"] ≥ 25` & `best ≥ 0.25`)**를 실행합니다!

---

## `[19단계 · PR #55 + #56 + #57 병합 직후 전달]` Claude (`S19`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #55(S18), PR #56(A18), PR #57(H19) 모두 main에 병합 완료했습니다. PR #55 리뷰/CI 대기는 종료하시고, 아래 S19 작업으로 바로 이어가 주세요.
(참고: S18의 A17 독립 검토로 A17은 `✅ 통과`로 승격되었고, S18 §1.3 Q1에서 지적해 주신 메인 프로세스 `loaded_pools` RAM 상주 문제는 Gemini가 AGENTS.md §5 임시 대행으로 A18 PR #56에 즉시 수정해 함께 병합했으며, S18 §5 #1 `eval/discovery_report.py --strategy-diff`와 Gate-E 감사·Gate-F 가이드도 H19 PR #57에 반영했습니다.)

[vic666reg — S19: A18 메모리 패치 독립 검토(AGENTS.md §5) + `hp75 → hp100 → hp125 → hp150 → contact` 절벽 물리 정량 해부(읽기 전용)]

최신 `main`(PR #55 + #56 + #57 병합 후)에서 `s19-a18-review-and-hp-cliff-physics` 브랜치를 만들고 `docs/submissions/A18.md`와 `docs/submissions/H19.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 수정은 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S19.md`만 수정 · `rl/`은 읽기 전용 검토만 수행 · **게임 규칙과 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. [P0 · `AGENTS.md` §5 독립 검토] Gemini 임시 대행 `A18` (PR #56, 3파일 소규모 패치) 리뷰 (읽기 전용)
   - 대상 파일: `rl/ppo.py` (`_inspect_relay_pools`), `tests/rl/test_a18.py`.
   - `loaded_pools`가 훈련 시작 전 메인 프로세스에서 확실히 해제되는지, `eval_relay_pool` `hold`·`overlap`·`pool_modes`·`pool_versions` 동작에 회귀가 없는지, `pytest tests/sim tests/eval tests/rl` 전체가 통과하는지 확인하고 `docs/submissions/S19.md` §1에 판정(`✅ 통과` / `⚠️ 확인 필요` / `❌ 실패`)을 기록해 주세요.

2. [P0 · 핵심 과학 진단] `hp75 → hp100 → hp125 → hp150 → contact` 절벽 물리 정량 해부 (`sim/siege_anatomy.py` + `docs/submissions/S19.md`)
   - **배경**: RTX 3050 Gate-E (`e17_contact`, 40회 = 245.8k 전이)에서 `A17` 풀별 분리 집계 결과, 같은 정책이 **`hp75`에서는 `21/97 (21.7%)` 정복**하지만 **`hp150`은 `1/128 (0.8%)`**, **`contact (200 HP)`는 `0/237 (0.0%)`**으로 급락했습니다.
   - 12/23 복귀 예정인 6.3 아스트라(`A19`)와 RTX 3050 Gate-F에 정확한 물리 근거를 제공하기 위해, 중세 `prince`에서 아래 5개 스냅샷 지점(**`hp75`, `hp100`, `hp125`, `hp150`, `contact`** — 각 20~30스냅샷, 학습 시드 `1,400,000+`, `max_turn=79`)을 `sim/siege_anatomy.py`로 정밀 해부하세요(규칙 미변경 · 읽기 전용):
     1. **스냅샷 시작 시점 물리 상태**: 각 지점의 평균/중앙값 적 수도 잔여 HP, 거리 ≤ 3 내 플레이어 전투 유닛 수, 인접(거리 1) 근접 유닛 수, 포위(`under_siege`) 성립 비율, AI 방어 유닛 수.
     2. **정책별 잔여 턴·함락률**: 각 지점에서 ① `VICRandomPolicy` (10회 반복), ② `VICClassicConquestPolicy` (고정 기준선)를 30턴 이내로 돌렸을 때의 **함락률, 함락까지 중앙값 턴 수, 턴당 순수 도시 HP 감소량 vs 도시 자동 회복(`+20 HP/턴`) 상쇄량**을 측정하세요.
     3. **임계점 판정**: `hp75 → hp100 → hp125 → hp150 → contact` 중 **어느 구간에서 도시 `+20 HP/턴` 회복 장벽 또는 거리/유닛 수 부족 때문에 무작위·단순 공성 정책이 급격히 0%로 떨어지는지** 정량적으로 밝히고, `A19` (6.3 아스트라 복귀 과제)에 가장 효과적인 커리큘럼/관측/진단 설계를 제안해 주세요.

3. L1 검증 (`docs/submissions/S19.md`)
   - 신규 `tests/sim/test_s19_hp_cliff_diagnostics.py`에 추가한 진단 헬퍼(있을 경우)의 읽기 전용·결정론성·공개 정보 준수 및 **`deity 90/90` 지문(`ancient`/`classical`/`medieval 8df6b35e20d7fa73cd062995`) 불변** 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `S19: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
