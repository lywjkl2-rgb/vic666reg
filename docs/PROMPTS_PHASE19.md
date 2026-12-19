# 19단계 작업 프롬프트 (docs/PROMPTS_PHASE19.md)

> **실행 순서 안내 (`AGENTS.md` §5 임시 위임 운영 — 6.3 아스트라 2026-12-23 05:00 KST까지 휴식)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`S18` (PR #55)**, **`A18` (PR #56 · Gemini 임시 대행)**, **`H19` (PR #57)** 세 PR을 검토 후 `main`에 병합합니다 (충돌 0건, 병합 순서 무관).
> 2. **`[19단계 · Claude S19 ∥ 사용자 RTX 3050 Gate-F 병행]`**:
>    - **Claude (`S19`)**: 아래 프롬프트를 Claude Code에 그대로 전달하세요. `AGENTS.md` §5에 따라 **Gemini가 대행한 `A18` (PR #56)의 제3 AI 독립 검토**를 수행하고, Gate-F 실측에서 발굴될 RL 정책을 인간 정석(`classic`/`conquest`)과 바로 비교할 수 있도록 **`sim/replay_inspector.py` 정책-어댑터/요약 내보내기 보강 + `H19` `--strategy-diff` 종단간 연동 검증 + 중세 `T56` 공성 리플레이 스냅샷 회귀 테스트**를 완료합니다.
>    - **6.3 아스트라 (`A*`)**: 2026-12-23 05:00 KST 한도 회복 후 `A19`로 원담당 복귀 예정 (`S18 §1.3 Q2/Q3` 인계).
>    - **사용자 RTX 3050 (`Gate-F` · 병행 진행!)**: PR #55·#56·#57 병합 후 노트북에서 `git pull origin main`을 실행하고, [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §3 **Gate-F (`A18` RAM 절감 적용 + `e17_contact` → `T56` 혼합 → `prince T1` 승계 → `eval_compare` + `eval.discovery_report --strategy-diff`)**를 실행합니다!

---

## `[19단계 · PR #55 + #56 + #57 병합 직후 전달]` Claude (`S19`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #55(S18), PR #56(A18 Gemini 대행), PR #57(H19) 모두 main에 병합 완료했습니다.
S18의 정밀한 독립 검토 덕분에 A17은 공식 `✅ 통과`로 승격되었고, S18 §1.3 Q1(loaded_pools 메인 프로세스 RAM 상주 해제)은 Gemini가 AGENTS.md §5 임시 대행으로 A18(PR #56)에 즉시 반영했으며, S18 §5 #1(`eval/discovery_report.py --strategy-diff BASE.json CAND.json`)도 H19(PR #57)에 반영했습니다.

이제 19단계 `S19` (병행: 사용자 RTX 3050 Gate-F) 작업을 진행해 주세요.

[vic666reg — S19: A18 임시 대행 코드 독립 검토(AGENTS.md §5) + Gate-F 전략 비교 파이프라인 보강 & `v0.3.5` 공성/릴레이 회귀 검증]

최신 `main`(PR #55 + #56 + #57 병합 후)에서 `s19-a18-review-and-gate-f-tools` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/H19.md`, `docs/submissions/A18.md`, `docs/LOCAL_RTX3050_GUIDE.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S19.md`만 수정 · `rl/`, `eval/`, `bridge/`, `docs/CONTRACT_v*.md`는 직접 수정하지 말고 필요 시 `S19.md` §5 변경 제안으로 남겨 주세요! 게임 규칙·관측·난수 및 `deity 90/90` 지문은 절대 변경하지 마세요.)

1. [P0 · `AGENTS.md` §5 독립 검토] Gemini 임시 대행 `A18` (PR #56) 코드 리뷰 (읽기 전용)
   - 대상 파일: `rl/ppo.py`, `tests/rl/test_a18.py`, `docs/submissions/A18.md` + `pytest tests/sim tests/eval tests/rl` 전체 실행.
   - 점검 항목:
     1. `_inspect_relay_pools()` 분리 후 훈련 `SnapshotPool` 객체가 반환 즉시 메인 프로세스에서 회수(`weakref.ref` + `gc.collect()`)되면서, `relay_pool_modes`, `relay_pool_contract_versions`, `eval_relay_pool` 시드 중복 경고가 단일 풀·다중 풀·`eval_relay_pool=None`·`legacy` 혼재 풀 모든 경로에서 A17과 100% 동일한지.
     2. 워커 프로세스 생성·난수 시드·`train.jsonl` 출력·`worker_torch=[False]`에 부작용이나 회귀가 없는지.
     3. Windows/Linux 환경에서 실제 다중 대형 풀(예: 3풀 합계 100+ 스냅샷) 기준 메인 프로세스 피크/상주 RAM이 의도대로 줄어드는지 확인.
   - `docs/submissions/S19.md` §1에 검토 판정(`✅ 통과` / `⚠️ 확인 필요` / `❌ 실패`)을 기록해 주세요.

2. [P0 · Gate-F 전략 발굴 연동] `sim/replay_inspector.py` ↔ `H19 --strategy-diff` 종단간 호환 & 트레이스 요약 확장 (읽기 전용)
   - **배경**: 사용자가 RTX 3050에서 Gate-F(`e17_contact → T56 → prince T1` 및 향후 `deity`)를 완주하면, 학습된 RL 정책의 트레이스 요약 JSON(`summarize_traces`)을 `classic`/`conquest` 기준선 요약 JSON과 바로 `eval.discovery_report --strategy-diff BASE.json CAND.json`에 넣어 비교하게 됩니다.
   - 점검 및 보강 항목(관측·규칙·난수 0% 영향, 공개 정보 전용, 금지 키 0건):
     1. `sim/replay_inspector.py`에 `--seeds 0:30 --json summary.json`으로 저장한 `classic`/`conquest` 요약 JSON 2개를 `eval.discovery_report --strategy-diff`에 직접 넘겼을 때, `build_strategy_diff_markdown()`이 **실제 `sim.replay_inspector.compare_summary_cards` + `format_comparison_card` 경로로 위임**되어 오류·금지 키 없이 Markdown 리포트에 삽입되는지 종단간 L1 테스트로 검증하세요.
     2. `sim/replay_inspector.py`에 정책명/설명 라벨 지정용 `--policy-label` (또는 `summarize_traces` 요약 JSON 파일 2개를 직접 비교하는 `--compare-json BASE.json CAND.json`) 읽기 전용 CLI를 추가하세요. 이렇게 하면 `rl/` 쪽에서 저장한 RL 정책 요약 JSON을 시뮬레이터 재실행 없이 즉시 `classic.json` / `conquest.json`과 비교 카드로 출력할 수 있습니다(기존 `--policy`, `--seeds`, `--compare BASE,CAND` CLI 100% 하위 호환).

3. [P1 · Gate-F 중세 릴레이(`T56`) 스냅샷 & `v0.3.5` 계약 정합성 검증]
   - Gate-F에서는 `era=2` (`T56` 전후) 스냅샷 풀과 기존 `contact`/`hp150` 풀을 혼합해 학습합니다.
   - `sim/` 측에서 `stage="medieval"`, `difficulty="prince"` 및 `"deity"`의 `era=2` 시점 스냅샷을 `export_snapshot()` → `load_snapshot()` 왕복 복원했을 때:
     1. `contract_version == "0.3.5"` 태그가 유지되고 `state_hash()`가 복원 전후 100% 일치하는지,
     2. 복원 직후 `classic`/`conquest` 정책으로 끝까지 진행했을 때 스냅샷을 거치지 않은 연속 실행과 궤적·결과·최종 `state_hash()`가 100% 결정론 일치하는지 L1 테스트로 고정하세요.

4. L1 검증 및 제출 (`docs/submissions/S19.md`)
   - 신규 `tests/sim/test_s19_gate_f_tools.py`에 위 2~3번 항목과 **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 포함하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 및 `ruff check` 클린 확인 후 `docs/submissions/S19.md` 작성, `S19: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
