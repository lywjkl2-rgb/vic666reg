# 8단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE8.md)

> **실행 순서 안내 (병렬 가능!)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A07` (PR #21)**, **`S07` (PR #22)**, **`H08` (PR #23)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[8단계 · 병렬 · PR #21 + #22 + #23 병합 직후 동시 전달]`**: 아래 **Claude (`S08`)** 와 **6.3 아스트라 (`A08`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - Claude (`S08`)는 `sim/`·`tests/sim/`에서 **규칙을 전혀 바꾸지 않고(고대 40/40·고전 30/30·중세 20/20 바이트 동일성 유지)** 핫루프 처리 속도를 최적화하고 읽기 전용 전략 카드 추출기(`sim/replay_inspector.py`)를 추가합니다.
>      - 6.3 아스트라 (`A08`)는 `rl/`·`tests/rl/`에서 `A07`의 적응형 LR(`92~95%` KL 처리율)을 활용한 **32,768스텝 × 3-시드 정식 고전 릴레이 재현성 검증**과 **MAP-Elites 커버리지 확장(`rl/evolve.py`)**을 수행합니다.
>      - 전담 디렉터리와 인터페이스 계약이 완전히 분리되어 충돌 없이 동시 진행할 수 있습니다.
> 3. **`[병행 · 사용자 RTX 3050 완료 결과]`**: Iter 190/200에 도달한 고전 200회 학습이 끝나면 언제든 공유해 주세요. `H08`에서 추가한 `python -m eval.discovery_report`로 즉시 통계·전략 편차를 분석해 드리겠습니다.

---

## `[8단계 · 병렬 1 · PR #21 + #22 + #23 병합 직후 전달]` Claude (`S08`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #22는 main에 병합 완료했습니다. PR #22 리뷰/CI 대기는 종료하시고, Gemini의 H08 통합 감사 및 S07 §6 확정 사항에 따라 아래 S08 작업으로 바로 이어가 주세요.

[vic666reg — S08: 시뮬레이터 핫루프 속도 최적화(비트 동일성 유지) & 전략 리플레이 해석기(sim/replay_inspector.py)]

최신 `main`(PR #21 + #22 + #23 병합 후)에서 `s08-perf-and-replay-inspector` 브랜치를 만들고, `docs/CONTRACT_v0.3.md`(v0.3.2)와 `docs/submissions/H08.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S08.md`만 수정)

1. [핵심 목표 1] `sim/` 처리 속도 프로파일링 및 최적화 (RTX 3050 200회 장기 학습 시간 단축)
   - `S07` 기준 중세 `1,073 steps/s` (고전 `~1,174 steps/s`)를 cProfile/프로파일러로 병목 함수(`_build_obs`, `_compute_mask`, `_is_besieged`, AI 이동/탐색 등)를 계측하고 순수 Python + NumPy 최적화(캐싱·벡터화·불필요한 deepcopy/배열 할당 제거 등, 외부 컴파일러 의존성 없이 로컬 Windows/Linux 100% 호환)로 처리 속도를 최대한 끌어올리세요(목표: 고전/중세 `>= 1,600~2,000 steps/s`).
   - **절대 조건 (비트 동일성 100% 유지)**: 최적화 전 `main`에서 기록한 지문 — **고대 40/40, 고전 30/30, 중세 20/20**의 매 스텝 관측 8키 바이트·행동·보상·`state_hash()`·지표·BD가 최적화 후에도 **100% 바이트 단위 일치**해야 합니다!

2. [핵심 목표 2] 읽기 전용 전략 카드 리플레이 해석기 (`sim/replay_inspector.py`)
   - 파격 전략 후보(`VIC-Zero` / `VIC-Diversity` / `VIC-Classic` 등)가 특정 시드에서 **구체적으로 어떤 빌드·기술·선전포고·유닛·벌목 순서를 밟았는지** 사람이 읽고 검증할 수 있도록 읽기 전용 리플레이 추출기를 구현하세요(시뮬레이터 규칙·관측에는 일절 영향 없음, 공개 정보·플레이어 행동 로그만 기록).
   - 제공 API 및 CLI:
     - `record_episode_trace(env, policy_fn, seed) -> dict`: 플레이어 생산 완성 순서(`build_order`), 기술/사회제도 완료 순서(`tech_order`, `civic_order`), 첫 2·3도시 건설 턴, 첫 전쟁 선포 턴, 벌목 횟수, 생산/업그레이드 유닛 집계, 종료 결과(`won`/`survived`/`ended_turn`/`behavior_descriptor`) 추출.
     - `format_strategy_card(trace) -> str`: 사람이 한눈에 비교할 수 있는 간결한 Markdown 전략 카드 문자열 반환.
     - CLI: `python -m sim.replay_inspector --stage classical --policy classic --seed 0` (기본 내장 `random`/`classic`/`conquest` 지원).

3. L1 검증 & 전후 속도 벤치마크 (`docs/submissions/S08.md`)
   - 신규 `tests/sim/test_s08_perf_and_inspector.py`에 `record_episode_trace` 결정론성, 전략 카드 포맷, 금지 키(비공개 AI 정보) 미노출 검증을 추가하세요.
   - 같은 컨테이너에서 최적화 전(`main`) vs 최적화 후(`S08`)의 고대/고전/중세 100판 벤치마크(`steps/s`, 향상률 `%`, `peak RSS`)를 나란히 비교 표로 보고하고, `pytest tests/sim tests/eval tests/rl` 전체 통과를 확인한 뒤 `S08: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[8단계 · 병렬 2 · PR #21 + #22 + #23 병합 직후 전달]` 6.3 아스트라 (`A08`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #21(A07), PR #22(S07), PR #23(H08)을 main에 병합 완료했습니다. A07에서 달성한 92~95% KL 미니배치 처리율을 기반으로, 아래 A08 작업을 진행해 주세요.

[vic666reg — A08: 32k×3시드 정식 릴레이 재현성 검증 · MAP-Elites 커버리지 확장 · H08 발굴 리포터 연동]

최신 `main`(PR #21 + #22 + #23 병합 후)에서 `a08-multiseed-and-mapelites` 브랜치를 만들고, `docs/submissions/H08.md`, `docs/submissions/A07.md`, `eval/discovery_report.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A08.md`만 수정)

1. [P0 · 과학적 재현성] `A07` 제안 `32,768`스텝 × 3-시드 정식 고전 릴레이 비교 (`stage="classical"`)
   - `A07`에서는 `12,288`스텝 단축 예산이라 시드별 분산이 컸습니다. 이번에는 **3개 독립 학습 시드(`42, 43, 44`)**, **비중복 T1 훈련 시드**, **`--lr 1e-4 --lr-schedule adaptive --target-kl 0.02`** 조건으로 `T1` 전용(A) vs `T31` 다양화 풀(`classic,conquest,random`, 36개) 릴레이 + `T1` 전이(B)를 동일 총 스텝 예산(가능한 최대 CPU 예산, 목표 각 군 `24,576~32,768`스텝)으로 비교하세요.
   - 미학습 시드 30판(`240000..240029`)에서 3시드 평균 및 시드별 쌍별 부트스트랩 95% CI, KL 처리율, 행동 편차(`bd_l2_vs_classic`)를 보고하고, `python -m eval.discovery_report` 출력까지 검증하세요.

2. [핵심 연구 과제] MAP-Elites (`rl/evolve.py`, `rl/map_elites.py`) 전략 다양성(커버리지) 돌파
   - 현재 MAP-Elites 아카이브 커버리지가 `3~6/64`(5~9%)에 머물러 있습니다. 인간 정석 편향을 넣지 않으면서 다양한 행동 특성 셀(확장 vs 군사 투자 비중)을 탐색할 수 있도록:
     - `rl/evolve.py`에 **`--mutation-std`**(기본 `0.15`, 다중 스케일 변이 `[0.1, 0.25, 0.4]` 선택 가능)와 **`--rounds`**, 그리고 **전 레이어 경량 가중치 섭동(`actor` 편향뿐 아니라 마지막 은닉층/액터 가중치 선택 변이)** 옵션을 추가하세요.
     - 고전 또는 고대 실환경에서 기존 변이 대비 커버리지(`x/64`)와 `qd_score` 변화를 정량 비교해 `A08.md`에 보고하세요.

3. `S07` 보정 중세 실환경(`stage="medieval"`, `v0.3.2` 공식 포위·지원 스택 반영) 스모크 & L1 검증 (`docs/submissions/A08.md`)
   - `S07` 병합본에서 `python -m rl.relay --stage medieval --target-era 2 --policies classic,conquest,random`으로 `T56` 풀 생성 → `rl.ppo` (`--lr 1e-4 --lr-schedule adaptive`) 4회 업데이트 스모크를 돌려 `worker_torch=False`, `kl_batch_fraction`, `rss_bytes`를 확인하세요.
   - `eval/discovery_report.py`가 `rl/eval_compare.py`의 최신 출력 JSON과 100% 호환됨을 통합 테스트(`tests/rl/test_a08.py`)로 검증하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인 후 `A08: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
