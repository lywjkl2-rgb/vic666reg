# 9단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE9.md)

> **실행 순서 안내 (병렬 가능!)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A08` (PR #24)**, **`S08` (PR #25)**, **`H09` (PR #26)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[9단계 · 병렬 · PR #24 + #25 + #26 병합 직후 동시 전달]`**: 아래 **Claude (`S09`)** 와 **6.3 아스트라 (`A09`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - Claude (`S09`)는 `sim/`·`tests/sim/`에서 **규칙 무변경(고대 40/40·고전 30/30·중세 20/20 바이트 동일성 100%)**으로 `end_turn`·관측 패치 2차 가속(`2,000+ steps/s` 목표)과 다중 시드 전략 요약기(`summarize_traces`)를 구현합니다.
>      - 6.3 아스트라 (`A09`)는 `rl/`·`tests/rl/`에서 **RTX 3050 512k 실기에서 확인된 3대 핵심 과제**(`--relay-ratio` 혼합 리셋으로 `T1` 정착 망각 방지, `--eval-interval` + 결정론 병렬 평가로 200회 학습 시간 수 배 단축, MAP-Elites `actor` 변이 안정화 + `sim/replay_inspector.py` 전략 카드 자동 연동)를 구현합니다.
>      - 전담 디렉터리가 완전히 분리되어 충돌 0건입니다.
> 3. **`[다음 본격 GPU 실행 타이밍]`**: `S09` + `A09` 병합 후(`--eval-interval 5 --eval-jobs 4 --relay-ratio 0.75` + `S08`/`S09` 시뮬레이터 가속이 모두 결합된 상태)에 다음 RTX 3050 200회 장기 학습을 돌리시면 기존 대비 **4~6배 빠르게** 실행하실 수 있습니다!

---

## `[9단계 · 병렬 1 · PR #24 + #25 + #26 병합 직후 전달]` Claude (`S09`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #25는 main에 병합 완료했습니다. PR #25 리뷰/CI 대기는 종료하시고, Gemini의 H09 통합 감사 및 S08 §8 제안을 반영해 아래 S09 작업으로 바로 이어가 주세요.

[vic666reg — S09: 시뮬레이터 2차 핫루프 가속(2,000+ steps/s 목표, 비트 동일성 유지) & 다중 시드 전략 요약기]

최신 `main`(PR #24 + #25 + #26 병합 후)에서 `s09-perf2-and-trace-summary` 브랜치를 만들고, `docs/submissions/H09.md`와 `docs/submissions/S08.md §8`을 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S09.md`만 수정)

1. [핵심 목표 1] `S08 §8.4` 2차 핫루프 최적화 (순수 Python + NumPy, 외부 컴파일러 의존성 없음)
   - `S08`에서 남은 2대 병목 — ① `end_turn` AI 후보 행동 평가, ② 관측 로컬 17×17 패치 생성(`_build_obs`) — 을 프로파일링해 추가 최적화하세요(같은 컨테이너에서 `main` 대비 상대 향상률 측정, 목표: 고전/중세 `>= 2,000 steps/s` 또는 `S08` 대비 유의미한 추가 가속).
   - **절대 조건 (비트 동일성 100% 유지)**: 최적화 전 `main` 지문(**고대 40/40, 고전 30/30, 중세 20/20**)이 최적화 후에도 매 스텝 관측 8키 바이트·행동·보상·`state_hash()`·지표·BD 모두 **100% 일치**해야 합니다! (단, `H09`에서 수정된 `VICClassicConquestPolicy`가 아닌 기존 `VIC-Random`·`VIC-Classic` 지문 기준 유지)

2. [핵심 목표 2] `sim/replay_inspector.py` 다중 시드 전략 요약기 (`summarize_traces`)
   - 단일 시드 카드(`format_strategy_card`)에 더해, N개 시드(예: 10~30판)의 `record_episode_trace` 목록을 집계해 "이 AI의 평균 전략 성향"을 한 페이지로 요약하는 함수를 추가하세요:
     - `summarize_traces(traces: Sequence[dict]) -> dict`: 평균/중앙값 2·3도시 건설 턴, 첫 선전포고 턴 분포, 최다 상위 5개 초반 빌드/기술 순서, 평균 벌목/군단병/트레뷰셋/공성탑 수, 생존·정복률, 금지 키 0건 보장.
     - `format_multi_seed_card(summary: dict) -> str`: `eval/discovery_report.py --strategy-card`에 바로 삽입할 수 있는 간결한 Markdown 요약 카드 반환.
     - CLI 확장: `python -m sim.replay_inspector --stage classical --policy conquest --seeds 0:10` (범위 지정 시 다중 시드 요약 카드 출력).

3. L1 검증 & 동일 컨테이너 상대 속도 벤치마크 (`docs/submissions/S09.md`)
   - 신규 `tests/sim/test_s09_perf2_and_summary.py` 추가 + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인.
   - `S08 §8.5` 제안대로 **같은 컨테이너에서 `main(S08)` vs `S09`를 교차 측정**해 고대/고전/중세 100판 상대 향상률(`%`)과 `steps/s`·RSS를 보고하고, `S09: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[9단계 · 병렬 2 · PR #24 + #25 + #26 병합 직후 전달]` 6.3 아스트라 (`A09`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #24(A08), PR #25(S08), PR #26(H09)을 main에 병합 완료했습니다. 사용자 RTX 3050 512,000스텝 실기 완주 보고와 A08 결과를 통합 반영해 아래 A09 작업을 진행해 주세요.

[vic666reg — A09: RTX 3050 실기 3대 병목 해결(--relay-ratio 혼합 리셋 · --eval-interval/병렬 평가 · MAP-Elites 안정화 & 전략 카드 연동)]

최신 `main`(PR #24 + #25 + #26 병합 후)에서 `a09-mixed-relay-and-fast-eval` 브랜치를 만들고, `docs/submissions/H09.md`와 `sim/replay_inspector.py`, `eval/discovery_report.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A09.md`만 수정)

1. [P0 · RTX 3050 실기 핵심 발견 1] **`--relay-ratio` 혼합 리셋 커리큘럼 (`rl/ppo.py`, `rl/vec_env.py`)**
   - RTX 3050 200회 릴레이(`a05_rtx_relay`)에서 Iter 101(`progress=1.0`) 이후 보조 보상이 꺼지자 `T31`만 보던 정책이 `T1` 개척자 정착을 망각(`zero_city_rate 87.5%`)했고, `A08` 32k×3시드에서도 순수 릴레이 우위가 상쇄됐습니다.
   - `--relay-pool` 지정 시 **`--relay-ratio` (float in `[0, 1]`, 기본 `1.0` 하위 호환, 권장 `0.75`)** 옵션을 추가해, 워커가 각 에피소드 초기화 시 `relay_ratio` 확률로 릴레이 스냅샷(`T31`/`T56`)을 복원하고 `1 - relay_ratio` 확률로 fresh `T1` 시드에서 시작하도록 구현하세요.
   - 학습 중 `train.jsonl`에 `relay_ratio`와 `best_ppo.pt` 갱신 시점을 명확히 남기고, 짧은 고전 실환경 비교(`relay_ratio=1.0` vs `0.75`)에서 `T1` 평가 `zero_city_rate` 방어 효과를 검증하세요.

2. [P0 · RTX 3050 실기 핵심 발견 2] **로컬 200회 학습 시간 단축: `--eval-interval` + 결정론 병렬 `--eval-jobs` (`rl/ppo.py`)**
   - 사용자 실기에서 200회 실행이 수십 분 걸린 주병목은 GPU가 아니라 매 회차 CPU 1코어로 8판(`1,600판`)을 돌리는 `evaluate()`였습니다.
   - **`--eval-interval` (int >= 1, 기본 `1` 하위 호환, 장기 학습 권장 `5` 또는 `10`)**: `iteration % eval_interval == 0` 또는 마지막 `updates` 회차에만 전체 검증·아카이브 삽입·체크포인트 판정을 수행하고, 생략 회차는 `train.jsonl`에 `evaluated: false`로 기록하세요.
   - **`--eval-jobs` (int >= 1, 기본 `1`)**: `eval_jobs > 1`일 때 시드별 독립 결정론성을 100% 보존(시드별 고정 RNG)하면서 병렬 평가할 수 있도록 구현하고, `--eval-jobs 1`과 `--eval-jobs 2`의 평가 점수가 동일함을 단위 테스트로 증명하세요.

3. [P1] MAP-Elites `actor` 변이 별도 시드 안정화 & `sim/replay_inspector.py` 전략 카드 자동 연동
   - `A08`에서 `actor` 변이가 훈련 셀 `9/64 → 별도 8시드 5/64`로 줄어든 분산을 줄이기 위해, `rl/evolve.py`에 `--eval-seeds` 오버라이드(예: 4~8시드 재평가) 옵션을 추가해 별도 시드 유지율을 확인하세요.
   - `rl/eval_compare.py`에 선택 옵션 **`--strategy-card-out <path.md>`**를 추가해, 최고 학습 후보(`VIC-Zero` 또는 `VIC-Diversity`)에 대해 `sim/replay_inspector.py`의 `record_episode_trace` + `format_strategy_card`를 호출하고 `eval/discovery_report.py --strategy-card`로 바로 이어지는 End-to-End 파이프라인을 검증하세요.

4. L1 검증 & 최신 RTX 3050 초고속 200회 실행 명령 (`docs/submissions/A09.md`)
   - 신규 `tests/rl/test_a09.py` 추가 + `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인.
   - `--relay-ratio 0.75 --eval-interval 5 --eval-jobs 4 --lr 1e-4 --lr-schedule adaptive --amp --workers 4`와 `--init-weights .../best_ppo.pt`를 조합한 최신 RTX 3050 장기 학습 명령어 및 예상 속도 향상(벽시계 시간 단축률)을 `docs/submissions/A09.md`에 수록하고 `A09: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
