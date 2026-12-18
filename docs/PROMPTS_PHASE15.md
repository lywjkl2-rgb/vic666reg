# 15단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE15.md)

> **실행 순서 안내 (병렬 가능! · 현재 진행 중인 RTX 3050 Gate-A는 그대로 완주!)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A14` (PR #43)**, **`S14` (PR #44)**, **`H15` (PR #45)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
>    - *(참고: 노트북에서 돌고 있는 **Gate-A (`rtx13_hp25 → rtx13_hp50`)**는 절대 중단하지 말고 끝까지 완주하세요! 끝나면 `runs/rtx13_hp50/latest.pt`를 그대로 승계할 수 있습니다.)*
> 2. **`[15단계 · 병렬 · PR #43 + #44 + #45 병합 직후 동시 전달]`**: 아래 **Claude (`S15`)** 와 **6.3 아스트라 (`A15`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - **Claude (`S15`)**는 `sim/`·`tests/sim/`에서 `A14`가 제안한 **비중복 공개 HP 구간(`min_known_hp`)** 지원 + `king hp25` 대규모 시드 생성률 검증 + **규칙 변경 없는(90/90 지문 불변) 황제·신 중세 공성 메커닉 격차 정량 감사**(약탈·진급·측면 보너스 등 부재 영향 분석)를 수행합니다.
>      - **6.3 아스트라 (`A15`)**는 `rl/`·`tests/rl/`에서 `A14`의 핵심 병목 2종(**`--relay-max-turns` 릴레이 에피소드 턴 상한으로 공성 밀도 5~10배 증폭** + **`--eval-relay-pool` 접촉 구간 전용 `best_ppo.pt` 선발**)과 `S14`의 **`play_to_siege_ladder` 2.7배 고속 풀 생성 CLI**를 구현하고, `hp25 → hp50 → contact` 전이에서의 정복률 상승 및 SIL 효과를 재검증합니다.
>      - 전담 디렉터리가 완전히 분리되어 충돌 0건입니다.
> 3. **`[병행 · 사용자 RTX 3050]`**: 현재 진행 중인 Gate-A가 완료되면 결과(`rl.log_summary` + `rollout_conquests` + `rss_bytes` / `cuda_peak_reserved`)를 공유해 주세요!

---

## `[15단계 · 병렬 1 · PR #43 + #44 + #45 병합 직후 전달]` Claude (`S15`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #44는 main에 병합 완료했습니다. PR #44 리뷰/CI 대기는 종료하시고, Gemini의 H15 통합 감사 및 CONTRACT v0.3.4 확정에 따라 아래 S15 작업으로 바로 이어가 주세요.
(S14 §6의 3건 제안 — `king hp25` 커리큘럼 편입, `play_to_siege_ladder`의 `rl/relay.py` 연동, 시뮬레이터 단일 스레드 순수 Python/Cython 최적화 트랙 종료 — 모두 H15에서 공식 확정 반영되었습니다!)

[vic666reg — S15: 비중복 공개 HP 구간(`min_known_hp`) 지원 + `king hp25` 생성률 진단 + 신(Deity) 중세 공성 메커닉 격차 정량 감사]

최신 `main`(PR #43 + #44 + #45 병합 후)에서 `s15-disjoint-hp-bands-and-deity-siege-audit` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5.4(`v0.3.4`)와 `docs/submissions/H15.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S15.md`만 수정 · **이번 PR에서 게임 규칙과 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. 비중복 공개 HP 구간 지원 (`sim/snapshot_pool.py`)
   - **배경**: `A14`에서 `max_known_hp=50` 풀이 `hp <= 25` 상태도 중복 포함해 `HP50` 순수 전이 성능 측정이 흐려졌습니다(`A14.md` 개선 제안).
   - `siege_contact()`와 `play_to_siege_contact()`에 선택 공개 하한 **`min_known_hp: float | None = None`**을 추가하세요 (`min_known_hp < known_hp <= max_known_hp`, 기본값 `None` 100% 하위 호환, 공개 기억 `known_cities[cid]["hp"]`만 참조 — 숨은 상태 미열람).
   - `play_to_siege_ladder()`에서도 선택적으로 `(min_hp, max_hp)` 튜플 구간 또는 기존 단일 상한(`None, 100, 50, 25`)을 모두 받을 수 있게 확장하세요(기존 기본 인자 호출 시 결과 100% 바이트 동일).
   - **정량 측정**:
     - 중세 `prince`에서 비중복 3개 구간 **`(0, 25]`**, **`(25, 50]`**, **`(50, 100]`**의 풀 생성률(시도 시드 수) 및 `VIC-Random` `+1.0` 승률(각 20스냅샷 × 10회)을 측정해 보고하세요.
     - 중세 `king`에서 400시드(`max_turn=79`) 기준으로 **`king (0, 25]`** 스냅샷을 안정적으로 24~32개 확보할 수 있는지(성공 수·소요 시간·`VIC-Random +1.0` 승률) 측정해 보고하세요.

2. 신(Deity) & 황제(Emperor) 중세 공성 메커닉 격차 정량 감사 (`sim/siege_anatomy.py` + `docs/submissions/S15.md`)
   - **배경**: `S07` 이후 T65 중세 성벽 신 수도는 10기 이상 공성군으로도 `0/20` 함락이었고, `S13` 60시드에서 `emperor`·`deity` 고정 정책 정복은 각 `1/60`에 머물렀습니다. 본격적인 `T1 → king → emperor → deity` RL 전이에 앞서, 현재 `sim/` 규칙이 **실제 문명 6 Gathering Storm 대비 플레이어 공격군을 인위적으로 과도하게 불리하게 만들고 있는지**를 규칙 수정 없이 진단해야 합니다.
   - `sim/siege_anatomy.py`를 활용해 60시드 `emperor` / `deity` 실패 판들의 핵심 병목(AI 야전군 수·도시 포격 손실·성벽 내구도·공격군 소진 턴)을 집계하세요.
   - 또한 **T60~T65 신(Deity) 수도 공성 탐침(20시드)**으로 현재 규칙에서 어떤 현실적 편성(예: 공성탑 + 무장병/기사 + 트레뷰셋 + 석궁병)이 함락 가능한지 측정하고, 실제 문명 6에 존재하지만 현재 `sim/`에 없는 3대 공성 메커닉(**① 약탈(Pillage) HP 회복·골드, ② 유닛 진급(Promotion) +50 HP 회복 및 전투력 보너스, ③ 측면/지원(Flanking/Support) 전투력 보너스**) 중 어느 항목이 T65 신 공성 균형에 가장 큰 영향을 미치는지 근거와 함께 `docs/submissions/S15.md` §6에 제안해 주세요.
   - **주의**: 이번 `S15`에서는 규칙을 변경하지 말고 **읽기 전용 진단 및 정량 근거 보고**만 수행합니다(`CONTRACT v0.4` 채택 여부는 Gemini `H16`에서 결정).

3. L1 검증 (`docs/submissions/S15.md`)
   - 신규 `tests/sim/test_s15_bands_and_audit.py`에 `min_known_hp` 경계값(`min < hp <= max`), 공개 정보 전용 검증, `play_to_siege_ladder` 기존/구간 모드 100% 호환, `deity 90/90` 지문 불변 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `S15: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[15단계 · 병렬 2 · PR #43 + #44 + #45 병합 직후 전달]` 6.3 아스트라 (`A15`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #43(A14), PR #44(S14), PR #45(H15)를 main에 병합 완료했습니다!
축하합니다 — `A14`에서 드디어 `vic666reg` 최초의 백지 RL 실환경 수도 정복(`+1.0`) 돌파(HP25 33.3% → 41.7%)와 1.64배 수집 고속화(`6w × 2e`, RSS 0.841 GB)를 달성했습니다!
`A14.md`를 감사하면서 `HP25 → HP50 → contact → T1` 전이 효율을 5~10배 끌어올릴 핵심 병목 2가지(① 공성 실패 판이 `T80`까지 400~600스텝을 낭비해 16k 스텝당 에피소드가 21판뿐인 문제, ② 릴레이 학습 중 내장 검증이 `T1` 기준이라 `best_ppo.pt`가 공성 실력을 반영하지 못하는 문제)를 포착했습니다. 아래 A15 작업으로 이를 해결해 주세요!

[vic666reg — A15: 릴레이 에피소드 턴 상한(`--relay-max-turns`) · 접촉 구간 체크포인트 선발(`--eval-relay-pool`) · `play_to_siege_ladder` CLI 연동 · 고밀도 SIL 돌파 검증]

최신 `main`(PR #43 + #44 + #45 병합 후)에서 `a15-dense-relay-and-ladder-cli` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5.4(`v0.3.4`)와 `docs/submissions/H15.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A15.md`만 수정)

1. [P0 · 학습 전용 릴레이 턴 상한 `--relay-max-turns <int>` (`rl/vec_env.py`, `rl/ppo.py`)]
   - **배경**: `S13` 실측상 `hp25`/`hp50` 승리 판은 중앙값 35~41스텝(3~5턴) 안에 끝나지만, 실패 판이 `T80`까지 500스텝을 끌어 공성 경험 밀도가 1/10로 떨어집니다.
   - `rl/vec_env.py`와 `rl/ppo.py`에 선택 옵션 **`--relay-max-turns <int>`** (기본 `None` = 기존과 100% 동일, `--relay-pool` 없이 지정 시 `ValueError`)을 추가하세요:
     - 릴레이 스냅샷에서 복원된 에피소드가 시작 턴으로부터 `K`턴을 경과해 아직 미종료이면 `truncated=True`, `reward=0.0`으로 즉시 종료·리셋합니다(**보상 편향 0%, 순수 sparse `+1/0/-1` 유지!**).
     - GAE 부트스트랩(`final_values`), `completed_episodes`, `rollout_conquests`, `train.jsonl`의 `relay_max_turns` 기록, `--resume` 일관성 검증을 정확히 처리하세요.
     - 공식 held-out 평가(`rl/eval_compare.py`, `eval/discovery_report.py`)에는 절대 적용하지 않습니다(`T1`~`T80` 불변).

2. [P0 · 접촉/릴레이 구간 체크포인트 선발 `--eval-relay-pool <path>` (`rl/ppo.py`)]
   - **배경**: `hp25`/`hp50`/`contact` 학습 중 `T1` 8시드 검증만 돌리면 공성 승률 향상을 `best_ppo.pt`가 잡지 못해 `latest.pt`에 의존해야 했습니다.
   - `rl/ppo.py`에 선택 옵션 **`--eval-relay-pool <path>`** (기본 `None` = 기존 `T1` 검증 100% 유지)을 추가하세요:
     - 지정 시 학습 중 주기적 검증이 해당 보류 접촉 풀(`SnapshotPool.load(..., difficulty=difficulty)`, 훈련 풀과 시드 겹침 없음을 권장/로그 출력)에서 에피소드를 시작해 평균 sparse 점수(수도 정복률 반영!)로 `best_ppo.pt`를 선발합니다.
     - `--relay-max-turns`가 함께 지정되면 검증 에피소드도 동일 턴 상한으로 빠르게 측정하되, `train.jsonl`에 `eval_relay_pool`과 `official=false` 성격을 명확히 기록하세요.

3. [P0 · `S14` `play_to_siege_ladder` 단일 패스 고속 풀 생성 CLI (`rl/relay.py`)]
   - `S14 §6.2` 확정에 따라 `rl/relay.py`에 **`--ladder-hp 25,50,100,none --output-prefix runs/rtx_prince`** (또는 동등한 단일 패스 다중 풀 출력 옵션)을 추가해, `sim.snapshot_pool.play_to_siege_ladder(..., max_turn=HORIZONS[stage]-1)` 1회 주행으로 여러 임계값 JSONL 풀을 동시 생성(약 2.7배 단축!)하도록 구현하세요(기존 단일 `--output` + `--max-known-hp` CLI 100% 하위 호환).

4. [P0 · 고밀도 공성 학습 실증 (`--relay-max-turns 10` + SIL vs PPO)]
   - `stage="medieval"`, `difficulty="prince"`, `--workers 6 --envs-per-worker 2`로 `hp25` (및 `hp50` 전이)에서 **`--relay-max-turns 10`** 적용 시:
     - 동일 스텝 예산(예: 24,576~36,864전이) 대비 완료 에피소드 수 증가 배수(예: 25판 → 120+판),
     - `PPO` vs `PPO+SIL (--sil-coef 0.1)`의 보류 `hp25` / `hp50` 점령률 변화(`rl.contact_eval` 95% CI 포함, 가능하면 다중 시드 2~3개 비교),
     - `hp25 → hp50` 전이 후 보류 `hp50` 점령률이 `A14`의 `18.75%`에서 얼마나 개선되는지 `docs/submissions/A15.md`에 수치로 보고하세요!

5. L1 검증 & RTX 3050 최종 명령 (`docs/submissions/A15.md`)
   - 신규 `tests/rl/test_a15.py`에 `--relay-max-turns` 조기 절단·GAE 부트스트랩·재개·오류 차단, `--eval-relay-pool` 기반 `best_ppo.pt` 선발, `play_to_siege_ladder` 단일 패스 풀 생성·검증 테스트를 추가하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인 후, 사용자 RTX 3050(Windows CMD)용 **`--ladder-hp` + `--relay-max-turns` + `--eval-relay-pool` + `king hp25` 포함** 최신 실행 명령을 `docs/submissions/A15.md`에 수록해 `A15: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
