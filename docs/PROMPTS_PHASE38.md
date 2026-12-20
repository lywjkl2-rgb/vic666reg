# 38단계 작업 프롬프트 (docs/PROMPTS_PHASE38.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **PR #113 (`A35` · ✅ 통과)**, **PR #114 (`S36` · ✅ 통과)**, **PR #115 (`H41` · `AGENTS.md` §4.6 포함)** 을 `main`에 병합합니다. (`CONTRACT v0.4` 동결 유지, `R16+R18`은 `v0.5` 후보 대기)
> 2. **`[선택 A · 즉시 실행 가능]`**: `A35` 병합 직후 현 `v3`로 **28차 `GPU-26A` (`a34_r28_v3_lowent`, `--entropy-coef 0.001 --sil-coef 0 --lr 3e-4`)** 를 실행해 엔트로피 기아 해소 단독 효과를 선확인할 수 있습니다([LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1).
> 3. **`[38단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**: `PR #113`·`#114`·`#115` 병합 직후 아래 **섹션 1 (`A36` · 새 Codex 채팅창)** 과 **섹션 2 (`S37` · 새 Claude Code 채팅창)** 을 병렬 착수합니다.
> 4. **`[선택 B · 본 돌파 권장]`**: `A36` 병합 후 **28차 `GPU-26B` (`--arch v4 --min-stage-updates 15`)** 로 `Gate-G 128/32` 재도전합니다.

---

## `[38단계 · 병렬 1]` 6.3 아스트라 (`A36`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A36]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A36`** 1건만 수행한다.
  - 기준 `main`: `PR #113 (A35)`, `PR #114 (S36)`, `PR #115 (H41)` 병합 후 최신 `main`
  - 작업 브랜치: `a36-v4-split-entity-agg-min-updates-and-gate-i-budget` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A36.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S37` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB; `v4` 파라미터 ≤ 300K, CUDA reserved ≤ 80 MiB)
  - 모든 신규 기능은 옵트인! 기존 `v1`/`v2`/`v3` 체크포인트 하위 호환, `Gate-F/G/H` 기본 드라이런 SHA-256 3종 100% 불변! (`gate_i`만 예산·오프셋 보강으로 SHA-256 갱신을 명시)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `GPU-25` (`a34_r27_v3`, `--arch v3`)는 `k1(1.000)·k2(0.906)·k4(0.5625)`를 각 5회만에 통과하고 근접/포격/점령/방향 편향을 완치(`MOVE_AWAY 0.0%`, `MELEE_ADJ ATK 100%`, `a1..a6 15~19%`)했으나, `k8`에서 `best_fit 0.21875`·`pool 0 24/790 (3.04%)`로 미달함.
  - `H41` 실측으로 두 근본 원인 확정: ① 조기 통과에 따른 초고엔트로피 진입(`v3_k4 maxP=0.258`, `H=1.672`), ② `rl/models.py` `SpatialEntityPolicy`가 `cities+units` 40개를 단일 `mean`/`amax`로 합산해 적 수도(1개) 접근 신호가 39개에 희석(`dist 4..8 closer_of_moves 32.2%`, `pingpong 47.8%`).
  - `S36`(#114)으로 `rl/run_gate.py:gate_i`의 `emperor cd` 수율이 `1.03%`(예산 `2,240`시드 중 `23/32`만 수집 → `RuntimeError` 위험)임이 확인되었고, `H41`에서 `run_gate.py:272` 오프셋(`i * 10000`)의 `n=128` 충돌 위험도 발견됨.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H41.md`, `docs/submissions/A34.md`, `docs/submissions/S36.md`
  - `rl/models.py`, `rl/run_gate.py` (`gate_i`·`countdown_gate`), `rl/ppo.py` (`--arch` 및 `build_policy` 연결부)
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed)
  - `docs/submissions/A36.md` 작성 후 `A36: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A36: `--arch v4` 분리 엔티티 집약 + `--min-stage-updates` + `Gate-I` 예산·오프셋 보강]

1. [P0 · `--arch v4` 옵트인 공간-엔티티 분리 집약 (`rl/models.py`, `rl/ppo.py`)]
   - 기존 `v3` (`SpatialEntityPolicy`)는 그대로 보존하고 신규 `--arch v4`를 추가하세요.
   - 방향별 `context` 풀링에서 `cities`와 `units`를 **분리 집약**하세요(공개 관측 기반 `city`/`unit` 분리 `mean+peak` 또는 경량 멀티헤드 어텐션 — 인간 정석/목표 수도 하드코딩 금지, 모든 도시·유닛 대칭 처리!).
   - 불변성·예산 조건: 60° 육각 회전 등변성(`< 1e-5`) 및 크리틱 불변성, 파라미터 `≤ 300,000`, CUDA `reserved ≤ 80 MiB` (RTX 3050 기준), `v1/v2/v3` 체크포인트 로드 하위 호환.
   - **다중 디코이(Multi-Decoy) CPU 합성 탐색 테스트**: 방해 엔티티 39개 + 목표 1개(거리 4~8)가 섞인 합성 과제에서 `v4`가 `v3`의 신호 희석을 해소함을 정량 입증하세요.

2. [P0 · `rl/run_gate.py` 옵트인 `--min-stage-updates` (기본 `0` 불변)]
   - `k1/k2/k4`가 초고엔트로피(`maxP ≈ 0.25`)로 조기 통과하는 현상을 막기 위해 `--min-stage-updates <int>` 옵션을 추가하세요(기본 `0` → 기존 동작 및 SHA-256 100% 불변).
   - 지정 시 `completed_updates >= min_stage_updates` 충족 전에는 `--stop-best-fitness` 조기 종료를 유예합니다(예: `15`~`20`회). 단위 테스트 및 `--dry-run` 검증을 포함하세요.

3. [P0 · `rl/run_gate.py:gate_i` (`emperor`) 예산 상향 및 오프셋 충돌 방어]
   - `S36` 권고대로 `emperor` 예산을 `cd_budget = max(130 * n, 4200)`, 비카운트다운 `contact_budget = max(30 * n, 1000)`으로 상향하세요.
   - `countdown_gate`의 풀 간 시드 오프셋(`i * 10000`)이 `n=128`(`cd_budget = 16,640`)에서 다음 풀 시작 시드와 충돌하지 않도록 안전하게 방어(동적 간격 또는 최소 상한 검증)하세요.
   - **주의**: `Gate-F/G/H` 기본 드라이런 SHA-256 3종은 100% 불변이어야 하며, `gate_i` 변경 사유와 새 SHA-256을 `docs/submissions/A36.md` 및 회귀 테스트에 명시하세요(`S37`에서 `GATE_LADDERS["emperor"]`와 동기화 예정).

4. [L1 검증 및 제출 (`docs/submissions/A36.md`)]
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed).
   - 신규 `tests/rl/test_a36_v4_min_updates_and_gate_i.py`로 ① `v4` 60° 등변성·파라미터/메모리 예산·다중 디코이 합성 탐색, ② `--min-stage-updates` 유예/기본 불변, ③ `gate_i` 예산·`n=128` 오프셋 무충돌 및 `Gate-F/G/H` SHA-256 불변을 검증하세요.
   - `A36` 병합 후 바로 실행할 28차 `GPU-26B` 명령(`--arch v4 --min-stage-updates 15 --lr 3e-4 --lr-max 3e-4 --entropy-coef 0.001 --sil-coef 0.02 --sil-max-adv 0.3`) `--dry-run` 확인 결과를 `docs/submissions/A36.md`에 수록해 `A36: ...` Ready PR을 열어 주세요.
```

---

## `[38단계 · 병렬 2]` Claude (`S37`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S37]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S37`** 1건만 수행한다.
  - 기준 `main`: `PR #113 (A35)`, `PR #114 (S36)`, `PR #115 (H41)` 병합 후 최신 `main`
  - 작업 브랜치: `s37-v3-k8-failure-split-and-v05-threshold-table` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S37.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A36` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **`sim/env.py`·`sim/world.py`·`sim/rules.py`·`data/`·규칙·보상·마스크·`state_hash()`·`deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 100% 불변!**
  - Windows CRLF 안전성 필수: 바이트 해시 테스트 시 `lf = b.replace(b"\r\n", b"\n"); assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))` 패턴 준수!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `H41`에서 `GPU-25` (`v3` `k8_best`, 32시드)를 `A35 rl.tactical_eval`로 해부한 결과 `MELEE_ADJ ATK 100.0%`·`MOVE_AWAY 0.0%`·원거리 `100.0%`·`a1..a6 15~19%`로 근접·방향 편향은 완치됐으나, 실패 25시드에서 `dist 4..8 closer_of_moves 32.2%`·`pingpong 47.8%`가 확인됨.
  - `S36`(#114) L2 반사실 결과 `R16`(포위 중 성벽 수리 차단)은 영향 0(✅ 통과), `R18`(적 영토 회복 `10→5`)은 `prince k8` 교사 `95.8→83.2%`(`p=0.0079`), `king assembly` 여유 `1.00×→0.89×`로 확정됨(`H41` 판정: `v0.4` 동결 유지, `v0.5` 일괄 반영 후보).
  - 병렬 `A36`이 `rl/run_gate.py:gate_i` 예산을 `cd: max(130n, 4200)`, 비카운트다운 `max(30n, 1000)` 및 오프셋 방어로 갱신 예정이므로 동기화 기준 정리가 필요함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H41.md`, `docs/submissions/S35.md`, `docs/submissions/S36.md`
  - `sim/siege_anatomy.py` (`GATE_LADDERS["emperor"]`, `TacticalGeometry`, `L2RuleHooks`)
- 완료·제출 규칙:
  - `ruff check` (수정·신규 파일 0건) + `pytest -q tests/sim tests/eval` 100% 통과(0 failed, Windows CRLF 안전)
  - `docs/submissions/S37.md` 작성 후 `S37: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — S37: `v3` `k8` 실패 25시드 원인 기여 분해 + `v0.5 (R16+R18)` 통과선 영향표 + `Gate-I` 예산 동기화 준비]

1. [P1 · 읽기 전용 `k8` 실패 원인 기여 분해 (`sim/siege_anatomy.py`)]
   - `MELEE_ADJ ATK 100%`로 인한 **① 조기 선봉 소모**(`n` 소진·유닛 손실 타이밍·지원/공성추 단독 노출) vs `dist 4..8` **② 후속 미합류/진동**(`pingpong`, 목표 3칸 내 근접 동시 도달 실패, 턴 초과)을 동일 32시드 시작점(`k8`)에서 읽기 전용으로 분해·집계하는 보조 지표를 추가하세요(기존 `tactical_rollout` 출력 하위 호환 유지!).
   - `conquest` vs `eps25` vs `eps50` vs `random` 기준선으로 위 두 메커니즘의 기준 분포를 `docs/submissions/S37.md`에 보고해, `A36` (`--arch v4`) 완료 후 `v3` vs `v4` 비교 시 실패 감소 원인을 즉시 판별할 수 있게 하세요.

2. [P1 · `CONTRACT v0.5 (R16+R18)` 전환 시 `Gate-G/H/I` 통과선 영향표 (읽기 전용)]
   - `S36`의 `L2RuleHooks` (`none` vs `l2_v05_bundle`)를 사용해 `Gate-G (prince)` 주요 단계(`k4`, `k8`, `assembly`), `Gate-H (king)` 주요 단계(`k8`, `assembly`, `contact`), `Gate-I (emperor)` 주요 단계(`k8`, `hp150`)의 교사·`eps25` 정복률 및 여유비 $h_s = \text{win}_s / \theta_s$ 변화를 한 표로 정리하세요.
   - 현 통과선을 유지할 때 병목이 선 아래(`h_s < 1.0`)로 내려가는 단계를 정확히 짚고 `v0.5` 개정 시 권장 통과선(또는 현행 유지 가능 여부)을 `docs/submissions/S37.md`에 제안하세요.

3. [P2 · `GATE_LADDERS["emperor"]` 예산 동기화 준비 (주의: `A36` 병렬 중!)]
   - **중요**: 현재 `A36`이 병렬로 `rl/run_gate.py`를 수정하므로, `S37` 브랜치의 `test_emperor_ladder_matches_rl_run_gate_gate_i`가 깨지지 않도록 **`GATE_LADDERS["emperor"]` 상수 값은 기존 `main`과 동일하게 유지**하고, `A36` 병합 직후 즉시 반영할 3줄 동기화 패치 명세(예상 `cd: max(130n, 4200)`, 비카운트다운 `max(30n, 1000)`, 오프셋)만 `docs/submissions/S37.md` §변경 제안에 수록하세요.

4. [L1 검증 및 제출 (`docs/submissions/S37.md`)]
   - 신규 `tests/sim/test_s37_k8_failure_split_and_v05_table.py`로 ① 실패 분해 합산·무누수·하위 호환, ② `v0.5` 영향표 산술 및 훅 해제 후 `state_hash()` 불변, ③ `deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 불변, ④ Windows CRLF 안전한 바이트 해시를 검증하고 `S37: ...` Ready PR을 열어 주세요.
```
