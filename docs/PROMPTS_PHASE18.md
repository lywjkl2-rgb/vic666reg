# 18단계 작업 프롬프트 (docs/PROMPTS_PHASE18.md)

> **실행 순서 안내 (`AGENTS.md` §5 임시 위임 운영 — 6.3 아스트라 2026-12-23 05:00 KST까지 휴식)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`S17` (PR #52)**, **`A17` (PR #53 · Gemini 임시 대행)**, **`H18` (PR #54)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[18단계 · Claude 단독 + 사용자 RTX 3050 Gate-E 병행]`**:
>    - **Claude (`S18`)**: 아래 프롬프트를 전달하세요. `AGENTS.md` §5에 따라 **Gemini가 대행한 `A17` (PR #53)의 제3 AI 독립 검토**를 수행하고, 전략 발굴(Phase 5) 및 `vic666idle` L2/L3 연결을 위한 **`sim/replay_inspector.py` 다중 정책 전략 카드 비교기(`compare_summary_cards`) + `v0.3.5` 30시드 기준선 + L2 중세 종단간 검증**을 수행합니다.
>    - **6.3 아스트라 (`A*`)**: 2026-12-23 05:00 KST 한도 회복 전까지 대기.
>    - **사용자 RTX 3050 (Gate-E · 병행 진행!)**: PR #52·#53·#54 병합 후 노트북에서 `git pull origin main`을 실행하고, [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2 **Gate-E (`runs/d16_hp150/best_ppo.pt` → `contact 50% + hp150 30% + hp75 20%`, `--relay-max-turns 30`, `--updates 40`)**를 실행하세요! `A17` 덕분에 이제 `contact ("0")` 자체 정복 수가 분리 집계됩니다!

---

## `[18단계 · PR #52 + #53 + #54 병합 직후 전달]` Claude (`S18`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #52는 main에 병합 완료했습니다. PR #52 리뷰/CI 대기는 종료하시고, Gemini의 H18 통합 감사에 따라 아래 S18 작업으로 바로 이어가 주세요.
(S17의 정밀한 A16 독립 검토 덕분에 A16은 공식 `✅ 통과`로 승격되었고, S17 §1.4의 R1/R2/R4/R5/R6/R7 개선 제안과 혼합 풀별 정복 귀속 로깅을 Gemini가 AGENTS.md §5 임시 대행으로 A17 PR #53에 반영해 함께 병합했습니다!)

[vic666reg — S18: A17 임시 대행 코드 독립 검토(AGENTS.md §5) + 전략 카드 비교기(`compare_summary_cards`) + `v0.3.5` 30시드 기준선 & 중세 L2 종단간 검증]

최신 `main`(PR #52 + #53 + #54 병합 후)에서 `s18-a17-review-and-strategy-diff` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` (`v0.3.5`)와 `docs/submissions/H18.md`·`docs/submissions/A17.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 수정은 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S18.md`만 수정 · `rl/` 코드는 직접 수정하지 말고 1번 항목의 독립 검토 의견으로만 보고해 주세요! 게임 규칙과 `deity 90/90` 지문은 절대 변경하지 마세요.)

1. [P0 · `AGENTS.md` §5 독립 검토] Gemini 임시 대행 `A17` (PR #53) 코드 리뷰 (읽기 전용)
   - 대상 파일: `rl/relay.py`, `rl/vec_env.py`, `rl/ppo.py`, `tests/rl/test_a17.py` + `pytest tests/sim tests/eval tests/rl` 전체 실행.
   - 점검 항목:
     1. `RelayEnv`의 `active_pool_idx` / `info["relay_pool_idx"]` 부착이 단일 풀·다중 풀·`relay_ratio < 1` (`"fresh"`)·`relay_cutoff` 조기 절단·`validation=True` 모든 경로에서 누락/오귀속 없이 정확한지, 난수 소비 순서에 영향이 없는지.
     2. `S17 §1.4`의 R1(겹치는 `--ladder-bands` 차단), R2(`none:none` 차단), R4(다중 풀 검증 차단), R5(`relay_pool_modes`), R6(`bool` `max_seeds` 차단), R7(`relay_pool_contract_versions` — `S17` 병합 후 `"0.3.5"` 및 `"legacy"`가 실제로 기록되는지!)이 올바르게 동작하는지.
   - `docs/submissions/S18.md` §1에 검토 판정(`✅ 통과` / `⚠️ 확인 필요` / `❌ 실패`)을 기록해 주세요.

2. [P0 · 전략 발굴 도구 고도화] 다중 정책 전략 카드 비교기 (`sim/replay_inspector.py`)
   - **배경**: Gate-D/E에서 `hp150`·`contact` 돌파가 진행됨에 따라, 앞으로 발굴될 RL 정책(`VIC-Zero` / `VIC-Diversity`)이 인간 정석(`VIC-Classic`, `VIC-Classic-Conquest`)과 **구체적으로 어떤 오프닝·도시 타이밍·선전포고·유닛 비율·벌목 패턴에서 다른지** 한눈에 비교하는 읽기 전용 도구가 필요합니다.
   - `sim/replay_inspector.py`에 아래 순수 읽기 전용 함수를 추가하세요(관측·규칙·난수 0% 영향, 공개 정보 전용, 금지 키 0건):
     - `compare_summary_cards(baseline: dict, candidate: dict, *, baseline_name="baseline", candidate_name="candidate") -> dict`: 두 `summarize_traces()` 요약 사이의 주요 지표 차이(`win_rate`, `survival_rate`, `capital_capture_rate`, `mean_cities`, `city2_turn_mean`, `first_war_turn_mean`, `chops_per_game`, `legions_per_game`, `trebuchets_per_game`, `bd_mean` 및 L2 거리, 기술/빌드 오프닝 일치 여부)를 구조화된 dict로 반환.
     - `format_comparison_card(diff: dict) -> str`: 사람이 바로 읽을 수 있는 Markdown 비교표 출력(향후 `vic666idle` L3 브리핑 및 `eval/discovery_report.py`에 그대로 삽입 가능한 형식).
     - CLI 지원: `python -m sim.replay_inspector --stage medieval --difficulty deity --compare classic,conquest --seeds 0:10` 형태로 두 정책의 비교 카드를 출력할 수 있게 확장(기존 단일 `--policy` CLI 100% 하위 호환).

3. `v0.3.5` 30시드 중세 기준선 & `vic666idle` 중세 L2 종단간 호환 점검 (`docs/submissions/S18.md`)
   - `stage="medieval"`, `seeds 0..29` (30시드 — 공식 평가 규모와 동일!)에서 `prince` 및 `deity`의 `classic` vs `conquest` 비교 카드를 `compare_summary_cards`로 산출해 `docs/submissions/S18.md`에 기록하세요.
   - `sim/l2_runner.py` + `bridge/l2_calibrator.py`를 연결해(읽기 전용 호출), 합성 중세 `T1~T80` 요약 JSON으로 L2 오차 리포트가 `v0.3.5`에서 금지 키 0건·오류 0건으로 끝까지 생성되는지 스모크 검증하세요.

4. L1 검증 (`docs/submissions/S18.md`)
   - 신규 `tests/sim/test_s18_strategy_diff.py`에 `compare_summary_cards` 수치/L2 정확성, 금지 키 0건, 결정론성, `--compare` CLI, 중세 합성 L2 종단간 검증, 그리고 **`deity 90/90` 지문(`ancient`/`classical`/`medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `S18: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
