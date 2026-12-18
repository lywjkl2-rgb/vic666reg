# 11단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE11.md)

> **실행 순서 안내 (병렬 가능! + 사용자 트랙 B/C GPU 실행과 동시 진행 가능)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`S10` (PR #30)**, **`A10` (PR #31)**, **`H11` (PR #32)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[11단계 · 병렬 · PR #30 + #31 + #32 병합 직후 동시 전달]`**: 아래 **Claude (`S11`)** 와 **6.3 아스트라 (`A11`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - Claude (`S11`)는 `sim/`·`data/`·`tests/sim/`에 `CONTRACT v0.3.2 §5`의 **문명 6 공식 난이도 커리큘럼(`config["difficulty"]`: `"prince" | "emperor" | "deity"`, 기본 `"deity"` 100% 하위 호환)**을 구현해 백지 RL이 왕자 난이도부터 순수 `+1.0` 정복 경험을 학습할 수 있는 기반을 마련합니다.
>      - 6.3 아스트라 (`A11`)는 `rl/`·`tests/rl/`에서 **사용자 UX 요청(`python -m rl.watch`, `"iteration"` 1번 키 복원, `--compact-log`)**과 **반편향 수성 탈출 보상(`conquest_draw_penalty`: 만료 `-0.25`)**, 그리고 **`--difficulty` CLI 연동**을 구현합니다.
>      - 전담 디렉터리가 완전히 분리되어 충돌 0건입니다.
> 3. **`[병행 · 사용자 RTX 3050 트랙 B & C]`**: 현재 진행 중인 중세 `a09_rtx_med_full`과 트랙 C(`rl.evolve`)는 그대로 완주하신 뒤, `A10`의 `python -m rl.log_summary`로 결과를 공유해 주세요!

---

## `[11단계 · 병렬 1 · PR #30 + #31 + #32 병합 직후 전달]` Claude (`S11`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #30은 main에 병합 완료했습니다. PR #30 리뷰/CI 대기는 종료하시고, Gemini의 H11 통합 감사 및 CONTRACT v0.3.2 §5 확정에 따라 아래 S11 작업으로 바로 이어가 주세요.

[vic666reg — S11: 문명 6 공식 난이도 커리큘럼(prince/emperor/deity) 구현 — 0/30 정복 장벽 돌파 기반]

최신 `main`(PR #30 + #31 + #32 병합 후)에서 `s11-difficulty-curriculum` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5와 `docs/submissions/H11.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S11.md`만 수정)

1. `CONTRACT v0.3.2 §5.3` 공식 난이도 커리큘럼 (`config["difficulty"]` ∈ `{"prince", "emperor", "deity"}`, 기본 `"deity"`)
   - **하위 호환성 절대 조건**: `difficulty`를 생략하거나 `"deity"`로 실행 시 기존 `main` 대비 **고대 40/40, 고전 30/30, 중세 20/20 지문이 100% 바이트 단위 일치**해야 합니다!
   - `data/game_constants.json`에 공개 Civilopedia/위키 출처와 함께 `difficulties` 테이블을 정의하세요:
     - `"prince"` (왕자): AI 시작 개척자 `1`, 전사 `1`, 건설자 `0`, 생산/골드 `×1.0`, 과학/문화/신앙 `×1.0`, AI 전투력 보너스 `+0`, 도시국가 시작 성벽 `False`, AI 무료 중세 업그레이드/무료 성벽 비활성(또는 크게 완화, `calibration_targets` 기록).
     - `"emperor"` (황제): AI 시작 개척자 `2`, 전사 `3`, 건설자 `1`, 생산/골드 `×1.4`, 과학/문화/신앙 `×1.16`, AI 전투력 보너스 `+2`, 도시국가 시작 성벽 `False`.
     - `"deity"` (신 · 기본값): 기존 수치 100% 동일.
   - `sim/env.py`, `sim/world.py`, `sim/benchmark.py`, `sim/snapshot_pool.py`, `sim/replay_inspector.py`, `sim/l2_runner.py`에 `--difficulty` / `config["difficulty"]`를 일관되게 연결하고, **스냅샷 저장·복원 시 `difficulty` 불일치를 `ValueError`로 차단**하세요(`obs` 8키 `shape`/`dtype` 및 `Discrete(96)` 100% 무변경).

2. L1 검증 & 난이도별 정복 가능성 측정 (`docs/submissions/S11.md`)
   - 신규 `tests/sim/test_s11_difficulty_curriculum.py`에 `prince`/`emperor`/`deity` 시작 유닛·산출 배율·전투력 보너스·도시국가 성벽·스냅샷 난이도 불일치 거부·`deity` 기본값 결정론성 테스트를 추가하세요.
   - `deity` 지문 **40/40 · 30/30 · 20/20 바이트 일치** + `pytest tests/sim tests/eval tests/rl` 전체 통과를 확인하세요.
   - `stage="classical"` 및 `stage="medieval"`에서 `prince` / `emperor` / `deity` 각 30시드씩 `VIC-Random`, `VIC-Classic`, `VICClassicConquestPolicy`의 생존율·적 도시 점령·**수도 정복률**을 측정해 왕자 난이도에서 정복 `+1.0` 신호가 실제로 열리는지 `docs/submissions/S11.md`에 보고하고, `S11: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[11단계 · 병렬 2 · PR #30 + #31 + #32 병합 직후 전달]` 6.3 아스트라 (`A11`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #31(A10), PR #30(S10), PR #32(H11)을 main에 병합 완료했습니다. 사용자 RTX 3050 트랙 A(512k 스텝) 완주 보고에서 도출된 UX 개선 요청과 0/30 수성 국소 최적점 탈출 과제를 반영해 아래 A11 작업을 진행해 주세요.

[vic666reg — A11: 실시간 진행률 모니터(rl.watch)·콘솔 가독성 개선 · 비편향 수성 탈출 보상(conquest_draw_penalty) · --difficulty 커리큘럼 CLI]

최신 `main`(PR #30 + #31 + #32 병합 후)에서 `a11-watch-ux-and-conquest-breakthrough` 브랜치를 만들고, `docs/submissions/H11.md`와 `docs/CONTRACT_v0.3.md` §5를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A11.md`만 수정)

1. [P0 · 사용자 RTX 3050 실기 UX 개선 요청 2건]
   - (1) **콘솔 가독성 개선 (`rl/ppo.py`)**:
     - `train.jsonl` 및 콘솔 JSON 행에서 **`"iteration"`을 다시 맨 앞(첫 번째 키)으로 복원**하세요.
     - **`--compact-log`** 플래그(기본 `False` 하위 호환)를 추가해, 활성화 시 `train.jsonl`에는 기존 전체 JSON을 그대로 기록하되 콘솔 stdout에는 한눈에 보이는 1줄 요약(`iter 47/150 (31.3%) | best=0.000 | surv=1.00 | conq=0.00 | lr=1.0e-4 | kl_stop=16% | RAM=1.94GB | VRAM=54MiB`)만 출력하도록 구현하세요.
   - (2) **실시간 모니터링 서브커맨드 (`rl/watch.py`)**:
     - `python -m rl.watch <run_dir_or_jsonl> --total <N> --interval 10 [--once]` CLI를 구현하세요(Windows CMD / Linux 모두 호환).
     - `train.jsonl` 마지막 줄과 마지막 `evaluated: true` 행을 읽어 시각·진행률(`iter/total (%)`)·최근/최고 `fitness`·`survival_rate`·`conquest_rate`·`kl_stop_rate`·`RAM`·`VRAM`을 출력하며, `--once` 지정 시 1회 출력 후 즉시 종료(테스트 및 스냅샷 조회용).

2. [P0 · 반편향 수성 탈출 보상 + `--difficulty` 커리큘럼 CLI]
   - **원인**: 트랙 A(512k)에서 `VIC-Zero`가 `30/30 (100%)` 생존과 `L2=0.624`를 달성했으나, `timeout = 0.0` vs `defeat = -1.0` 구조 때문에 안전한 수성(`0.0`)이 국소 최적점이 되어 수도 정복이 `0/30`에 머물렀습니다.
   - **`rl/rewards.py`에 `--mode conquest_draw_penalty` 추가 (100% 반편향 — 유닛/건물/빌드 피처 일절 금지!)**:
     - 순수 종료 결과만 사용: 주요 AI 수도 점령 **`+1.0`**, 플레이어 패배 **`-1.0`**, `T55`/`T80` 시간 만료 **`-0.25`** (어닐링 버전 또는 고정 `-0.25` 명확화; **단, 공식 held-out 평가 `rl/eval_compare.py`와 `evaluate()`는 반드시 기존 순수 `sparse` `+1/0/-1`을 그대로 유지!**).
   - **`--difficulty {prince,emperor,deity}` CLI 지원 (`rl/ppo.py`, `rl/relay.py`, `rl/eval_compare.py`, `rl/mock_env.py`)**:
     - 기본값 `"deity"` 100% 하위 호환. `config["difficulty"]`를 환경에 전달하고, `train.jsonl`에 `"difficulty"`를 기록하며, `rl/mock_env.py`가 `difficulty` 설정을 수용하도록 준비하세요(S11 병합 즉시 실환경 왕자→황제→신 전이 학습 가능!).
   - 클라우드 CPU에서 `stage="classical"` 동일 시드 짧은 통제 비교(`stage3_conquest_anneal` vs `conquest_draw_penalty`)를 돌려 선전포고율·적 도시 점령·생존율·행동 편차 변화를 `A11.md`에 보고하세요.

3. L1 검증 (`docs/submissions/A11.md`)
   - 신규 `tests/rl/test_a11.py`에 `"iteration"` 첫 키 위치, `--compact-log` 콘솔 vs `train.jsonl` 완전성, `rl/watch.py --once` 출력, `conquest_draw_penalty` 보상 경계(+1/-1/-0.25) 및 순수 평가 불변, `--difficulty` 전달·재개 검증을 추가하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인 후, 사용자 RTX 3050에서 **왕자(`prince`) → 황제(`emperor`) → 신(`deity`) 난이도 커리큘럼 + `--compact-log` + `rl.watch`**를 실행하는 명령을 `docs/submissions/A11.md`에 수록해 `A11: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
