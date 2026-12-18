# 10단계 작업 안내 및 선택적 병렬 프롬프트 (docs/PROMPTS_PHASE10.md)

> **실행 순서 안내 (장기 GPU 학습 최우선 + `S10` ∥ `A10` 병렬 가능!)**:
> 1. **`[1단계 · 선행 · 지금 사용자 진행]`**: 열려 있는 **`A09` (PR #27)**, **`S09` (PR #28)**, **`H10` (PR #29)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 순서 무관).
> 2. **`[2단계 · 최우선 · 사용자 RTX 3050 장기 학습 개시]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md)의 **트랙 A (고전 512k 스텝)** 장기 학습을 바로 시작합니다(`S08+S09` ~2.3배 가속 + `A09` 평가 `-41.5%` 단축 적용!).
> 3. **`[3단계 · 선택 · GPU 학습과 병렬 진행 가능]`**: 장기 GPU 학습이 돌아가는 동안 아래 **Claude (`S10`)** 와 **6.3 아스트라 (`A10`)** 프롬프트를 **동시에 전달**해 최종 마무리 기능을 병렬로 챙길 수 있습니다(전담 디렉터리 분리, 충돌 0건).

---

## `[10단계 · 병렬 1 · PR #27 + #28 + #29 병합 후 전달]` Claude (`S10`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #28은 main에 병합 완료했습니다. PR #28 리뷰/CI 대기는 종료하시고, Gemini의 H10 통합 감사 및 S09 §8 제안을 반영해 아래 S10 마무리 작업으로 이어가 주세요.

[vic666reg — S10: 시야 버전 스킵 3차 가속(2,000+ steps/s) & vic666idle L2 실기 대조 러너]

최신 `main`(PR #27 + #28 + #29 병합 후)에서 `s10-vision-skip-and-l2-runner` 브랜치를 만들고, `docs/submissions/H10.md`와 `docs/submissions/S09.md §8`을 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S10.md`만 수정)

1. `S09 §8.5` 시야 버전 스킵 3차 가속 (순수 Python + NumPy, 비트 동일성 100% 유지)
   - 시야 입력(유닛 위치·도시·영토·마을·거점)에 경량 버전 카운터를 두어 변경이 없으면 `refresh_vision` 전체를 건너뛰고, AI 이동 핫스팟(`_random_step` → `move_kind`)을 추가 경량화하세요.
   - 외부 테스트가 배열을 직접 수정할 경우 `reindex()` 또는 안전한 폴백으로 캐시 불일치가 나지 않게 방어하세요.
   - **고대 40/40, 고전 30/30, 중세 20/20 지문 100% 바이트 일치**를 증명하고, 같은 컨테이너 ABBA 교차 측정 + `valgrind` 명령어 수 비율로 향상률을 보고하세요.

2. `vic666idle` L2 실기 대조용 시뮬레이터 재생 러너 (`sim/l2_runner.py`)
   - 추후 사용자가 `vic666idle` 실기 요약 로그를 가져올 때, 동일 시드/설정에서 시뮬레이터의 턴별 `l2_turn_summary` 궤적을 1줄 CLI로 추출해 `bridge/l2_calibrator.py`에 바로 넘길 수 있는 유틸리티(`python -m sim.l2_runner --stage classical --policy classic --seed 0 --out runs/sim_l2.json`)를 구현하세요(금지 키 0건 보장).

3. L1 검증 (`docs/submissions/S10.md`)
   - 신규 `tests/sim/test_s10_vision_and_l2.py` 추가 + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `S10: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[10단계 · 병렬 2 · PR #27 + #28 + #29 병합 후 전달]` 6.3 아스트라 (`A10`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #27(A09), PR #28(S09), PR #29(H10)을 main에 병합 완료했습니다. S09의 다중 시드 전략 요약기를 평가 파이프라인에 통합하고 장기 학습 분석을 편하게 만들기 위해 아래 A10 마무리 작업을 진행해 주세요.

[vic666reg — A10: 다중 시드 전략 카드 자동 연동 · 장기 학습 로그 요약기 · MAP-Elites 8×8 분석]

최신 `main`(PR #27 + #28 + #29 병합 후)에서 `a10-multiseed-card-and-log-summary` 브랜치를 만들고, `sim/replay_inspector.py`(`summarize_traces`, `format_multi_seed_card`)와 `docs/submissions/H10.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A10.md`만 수정)

1. `S09 §8.1` 반영: `rl/eval_compare.py --strategy-card-out` 다중 시드 요약 카드 업그레이드
   - 현재 단일 시드 1판만 기록하는 `--strategy-card-out`을 **`sim/replay_inspector.py`의 `summarize_traces` + `format_multi_seed_card`** 기반으로 업그레이드하세요(옵션 `--card-seeds`, 기본 `8`판 또는 평가 시드 상위 N판 집계 — 20줄 이내 카드 생성, `eval/discovery_report.py --strategy-card`에 바로 삽입 가능).
   - 기존 단일 시드(`--card-seeds 1`) 동작과 호환을 유지하고, 실제 행동열과 `behavior_descriptor` 일치를 테스트로 검증하세요.

2. 장기 학습 로그 요약 CLI (`rl/log_summary.py`) — 사용자 RTX 3050 결과 보고 자동화
   - 사용자가 200회 장기 학습을 끝낸 뒤 `python -m rl.log_summary runs/a09_rtx_mix/train.jsonl` 한 줄만 실행하면:
     - `evaluated: true` 행만 정확히 필터링해(이전 버전에서 키가 없으면 `true` 취급) 최고 `fitness` 회차, 최종 `fitness`, `survival_rate`, `zero_city_rate`, `legions_trained`, `captured_ai_capitals`, `kl_batch_fraction` 평균, `worker_torch`, 피크 `rss_bytes`, 피크 `cuda_peak_reserved`를 한눈에 복사 가능한 Markdown 표로 출력해 주는 유틸을 구현하세요.

3. L1 검증 (`docs/submissions/A10.md`)
   - 신규 `tests/rl/test_a10.py`에 다중 시드 전략 카드 생성·`discovery_report` 연동·`rl/log_summary.py`(`evaluated: false` 및 구버전 JSONL 호환) 단위 테스트를 추가하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인 후 `A10: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
