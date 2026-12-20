# 37단계 작업 프롬프트 (docs/PROMPTS_PHASE37.md)

> **실행 순서 안내**:
> 1. **`[선행 1 · 사용자 수동 병합]`**: GitHub에서 **PR #110 (`A34` · ✅ 통과)** 과 **`H40` PR (Gemini · ✅ 통과)** 을 먼저 `main`에 병합합니다.
> 2. **`[선행 2 · RTX 3050 GPU · 27차 GPU-25 즉시 착수!]`**: `A34` 병합 직후 로컬 `main`을 pull하고 `ollama ps` VRAM 0을 확인한 뒤 [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`a34_r27_v3` (`--arch v3`, `k1 → k2 → k4 → k8 → assembly → contact`)** 를 실행합니다!
> 3. **`[선행 3 · Claude S35 PR #111 Windows 테스트 1줄 보강]`**: 기존 `S35` PR #111에 `tests/sim/test_s35_king_walls_l2_and_tactical_geometry.py:320` CRLF 1줄 보강 커밋 후 병합합니다(아래 섹션 0 참고 · `GPU-25`와 병렬 진행 가능!).
> 4. **`[37단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**: `S35` PR #111 병합 직후 아래 **섹션 1 (`A35` · 새 Codex 채팅창)** 과 **섹션 2 (`S36` · 새 Claude Code 채팅창)** 을 병렬로 착수합니다.

---

## `[선행 1줄 보강]` Claude `S35` PR #111 (`test_tactical_cli_smoke` Windows CRLF)

```text
[S35 PR #111 Windows 테스트 1줄 보강 요청]
- `H40` Windows `.venv` 교차 감사에서 `sim/siege_anatomy.py`는 100% 통과(`deity 90/90` 지문 포함 15/16 통과, `ruff` 0건)했으나,
  `tests/sim/test_s35_king_walls_l2_and_tactical_geometry.py:320` 1건만 Windows에서 실패했습니다:
  `assert _sha(out.read_bytes()) == _sha(out.read_bytes().replace(b"\n", b"\r\n"))`
  (Windows에서 `out.write_text`가 이미 `\r\n`을 기록하므로 `.replace(b"\n", b"\r\n")`이 `\r\r\n`을 만들어 `_sha` 후에도 여분 `\r`이 남음)
- 기존 `s35-king-walls-l2-audit-and-tactical-geometry` 브랜치에 아래 1줄로 보강 커밋·푸시해 주세요:
  ```python
  lf = out.read_bytes().replace(b"\r\n", b"\n")
  assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))  # CRLF-safe digest
  ```
- 보강 확인 즉시 PR #111을 병합하고 37단계 `S36`으로 넘어갑니다!
```

---

## `[37단계 · 병렬 1]` 6.3 아스트라 (`A35`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A35]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A35`** 1건만 수행한다.
  - 기준 `main`: `PR #110 (A34)`, `PR #111 (S35)`, `H40` PR 병합 후 최신 `main`
  - 작업 브랜치: `a35-tactical-eval-bridge-and-v3-ab-readiness` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A35.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S36` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 (`S35`의 전술 기하 지표는 평가·진단 출력 전용이며 학습 관측·보상·마스크에 절대 넣지 않음!)
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 모든 신규 CLI·기능은 옵트인! 기존 `rl/ppo.py`·`rl/run_gate.py`·`rl/eval_compare.py` 기본 동작 및 Gate-F~I 기본 드라이런 SHA-256 4종 100% 불변!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #110 (A34)`의 `--arch v3` (`SpatialEntityPolicy`, 145K 파라미터, CUDA 54 MiB, 60° 회전 등변성 `<1e-5`, 합성 탐색 216/216)가 통과해 현재 27차 `GPU-25` (`a34_r27_v3`, `Gate-G 128/32`) 실행 단계에 진입함.
  - `PR #111 (S35)`가 `sim/siege_anatomy.py`에 읽기 전용 `run_tactical_geometry(..., extra={name: factory})`와 `run_assembly_failures`를 추가했고, `v2` 핵심 결함 1차 진단 지표를 `melee_adj.MOVE_AWAY` (교사 0%, 목표 ≤ ε25 6~8%)와 `march_by_dist["4..8"].closer_of_moves` (교사 50~60%, 목표 ≥ ε50 46~49%)로 확정함.
  - `GPU-25` 완료 직후 ① `v3` vs `v2` vs `conquest` 전술 기하 1:1 비교, ② 공식 `deity` T1 30시드 `v3` vs `v2` vs `legacy` 혼합 A/B (`rl.eval_compare`), ③ `Gate-H (king)` `v3` 진입을 원클릭으로 실행할 수 있어야 함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/A34.md`, `docs/submissions/S35.md`, `docs/submissions/H40.md`
  - `rl/ppo.py`, `rl/eval_compare.py`, `rl/contact_eval.py`, `sim/siege_anatomy.py` (읽기 전용 확인)
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed)
  - `docs/submissions/A35.md` 작성 후 `A35: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A35: `rl/tactical_eval.py` (`v3`/`v2` ↔ `S35` 전술 기하·실패 분해 원클릭 브리지) + 혼합 아키텍처 `eval_compare` & `Gate-H v3` 검증]

1. [P0 · `rl/tactical_eval.py` (신규 읽기 전용 진단 브리지 CLI)]
   - `sim/siege_anatomy.py`의 `collect_gate_pool` (또는 기존 저장 풀 `--pool-file runs/...jsonl`), `run_tactical_geometry`, `format_tactics_table`, `run_assembly_failures`, `format_failure_table`을 그대로 호출해 임의 PPO 체크포인트(`--checkpoints name1=path1.pt,name2=path2.pt`)를 기준선(`--baselines conquest,eps25,random`)과 동일 시작점·동일 정의로 비교하는 CLI를 구현하세요.
   - **필수 동작**:
     - 체크포인트 메타데이터에서 `arch` (`v1`/`v2`/`v3`), `obs_units_layout`, `obs_cities_layout`을 자동 복원해 `policy_fn(obs) -> int` (`--eval-policy greedy|stochastic`, `--device auto|cpu|cuda`)로 감싸되, 체크포인트의 레이아웃과 풀 평가 env 레이아웃이 일치하도록 안전하게 연결(체크포인트별로 자신의 `obs_units_layout`/`obs_cities_layout` 적용!).
     - `--pool-file runs/g20_s128_v32_va_cd_k8.jsonl` 같은 기존 저장 JSONL 풀을 바로 읽을 수 있도록 지원해, 매번 풀을 다시 수집하지 않고 수십 초 안에 `va_cd_k8` 32시드를 평가할 수 있게 하세요(풀 파일 미지정 시 `collect_gate_pool` 사용).
     - `--difficulty prince|king`, `--stage k8|assembly|contact|...`, `--assembly-failures` (king `assembly` 실패 원인 `2b`/`1b`/`4` 분해 옵션), `--json <out.json>` 출력 지원(금지 키 검사는 기존 `sim.replay_inspector.forbidden_keys_in` 기준 0건, Markdown 표에 `melee_adj.MOVE_AWAY`와 `dist 4..8 closer_of_moves` 핵심 지표가 바로 보이게 출력!).
     - 단위 테스트: 소형 임시 `v2`·`v3` 체크포인트 2개를 동일 2시드 풀에서 동시에 비교하고 JSON/Markdown 출력·`state_hash` 불변·레이아웃 복원을 검증하세요.

2. [P0 · 혼합 아키텍처(`v1`/`v2`/`v3`) `rl/eval_compare.py` · `rl/contact_eval.py` 호환성 점검 및 회귀 테스트]
   - `rl/eval_compare.py --extra-checkpoints v3_bundle=...,v2_bundle=...,legacy=...` 및 `rl/contact_eval.py`가 서로 다른 `arch`(`v2`와 `v3`)와 서로 다른 레이아웃(`legacy`와 `v0.4` 번들)을 가진 체크포인트를 **한 번의 A/B 실행에서** 오류 없이 비교·리포트하는지 점검하고, 누락된 부분이 있으면 최소 수정으로 보강하세요.
   - `tests/rl/test_a35_tactical_eval_and_v3_ab.py`에 `v2` + `v3` 혼합 체크포인트 `eval_compare` + `eval.discovery_report` 연동 테스트와 `Gate-H (king)` `--arch v3` `--dry-run` 검증을 추가하세요.

3. [L1 검증 및 제출 (`docs/submissions/A35.md`)]
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed), Gate-F~I 기본 드라이런 SHA-256 4종 불변 확인.
   - `GPU-25` 완료 직후 바로 실행할 수 있는 **1줄 전술 기하 비교 명령(`rl.tactical_eval` `v3` vs `25차 v2` vs `conquest`)** 과 **공식 `deity` T1 A/B 명령(`rl.eval_compare`)** 을 `docs/submissions/A35.md`에 수록해 `A35: ...` Ready PR을 열어 주세요.
```

---

## `[37단계 · 병렬 2]` Claude (`S36`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S36]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S36`** 1건만 수행한다.
  - 기준 `main`: `PR #110 (A34)`, `PR #111 (S35)`, `H40` PR 병합 후 최신 `main`
  - 작업 브랜치: `s36-l2-heal-whatif-and-emperor-gate-i-anatomy` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S36.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A35` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **`sim/env.py`·`sim/world.py`·`sim/rules.py`·`data/`·규칙·보상·마스크·`state_hash()`·`deity 90/90` legacy 60건 및 `v0.4` 기본 번들 3종 지문 100% 불변!** (읽기 전용 반사실 탐침만 `sim/siege_anatomy.py`에 추가, 실제 롤아웃으로 절대 누수 금지!)
  - Windows CRLF 안전성 필수: 바이트 해시 테스트 시 `lf = b.replace(b"\r\n", b"\n"); assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))` 패턴 준수!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `S35`(#111) + `H40` 공개 위키 대조로 `R6`(공성추 고대 성벽만)·`R11`(고대 성벽 +3 전투력)이 Civ 6 GS와 일치함(✅ 통과)을 확정해 `Gate-H (king)` 진입 전 시뮬레이터 버그 0건을 확인함.
  - 다만 위키 대조에서 2건의 실제 차이(`R18` 적 영토 회복: 시뮬레이터 `10` vs Civ 6 `+5`, `R16` 포위 중 성벽 수리: 시뮬레이터 허용 vs Civ 6 불가)가 확정되어, `S35 §7` 권고대로 추후 `CONTRACT v0.5` 일괄 보정 여부를 판단할 **읽기 전용 반사실 영향 계측**이 필요함.
  - 또한 `Gate-G (prince)` (`A34 v3` GPU-25 진행 중) → `Gate-H (king)` (`S34`/`S35` 해부 완료) 다음 관문인 **`Gate-I (emperor)`** 를 미리 해부해 두면 상위 난이도 전환 시 시행착오를 줄일 수 있음.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/S34.md`, `docs/submissions/S35.md`, `docs/submissions/H40.md`
  - `sim/siege_anatomy.py`, `rl/run_gate.py` (`gate_i` 정의만 읽기 전용 확인)
- 완료·제출 규칙:
  - `ruff check` (수정·신규 파일 0건) + `pytest -q tests/sim tests/eval` 100% 통과(0 failed, Windows CRLF 안전)
  - `docs/submissions/S36.md` 작성 후 `S36: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — S36: 읽기 전용 `R18`/`R16` L2 반사실 민감도 계측 + 읽기 전용 `Gate-I (emperor)` 사전 해부 (`sim/siege_anatomy.py`)]

1. [P1 · `R18` (적 영토 회복 `10 → 5`) · `R16` (포위 중 성벽 수리 차단) 읽기 전용 반사실 민감도 계측]
   - `sim/siege_anatomy.py`의 탐침 전용 반사실(`what_if`) 체계에 `enemy_heal_5` (`R18`), `no_siege_wall_repair` (`R16`), `l2_v05_bundle` (`R18 + R16`)을 추가하세요(**실제 세계·롤아웃에는 0 누수, 훅 해제 후 `state_hash()` 100% 불변 테스트 고정!**).
   - 동일 시작점에서 ① `prince k8`, ② `king assembly`, ③ `deity T1~T80` (30시드 `conquest`·`classic`)에 대해 `none` vs `enemy_heal_5` vs `no_siege_wall_repair` vs `l2_v05_bundle`의 정복률·생존률·유닛 손실·Fisher `p`를 정량 측정해, 향후 `CONTRACT v0.5` 일괄 L2 보정 시 기대 변화폭과 난이도 영향을 `docs/submissions/S36.md`에 보고하세요.

2. [P1 · 읽기 전용 `Gate-I (emperor)` 사전 해부 (`sim/siege_anatomy.py` `GATE_LADDERS["emperor"]` 확장)]
   - `rl/run_gate.py:gate_i()` 정의(`i22`, 시드 tr `6,100,000` / va `6,200,000`, 5단계 `k1 4 0.50` · `k2 6 0.50` · `k4 10 0.50` · `k8 16 0.37` · `hp150 18 0.17`, 풀 예산 `cd: max(70n, 2100)`, `contact: max(25n, 800)`)를 `GATE_LADDERS["emperor"]`에 등록하고, 테스트로 `rl/run_gate.py` 정의와 일치함을 고정하세요.
   - `emperor` 전 단계(`k1`, `k2`, `k4`, `k8`, `hp150`, 및 검증용 `assembly`·`contact`)에 대해 `S34`와 동일한 항목을 읽기 전용으로 계측하세요:
     - 풀 수집 수율(예산 충분성), 고대/중세 성벽 잔존율, 공성추·공성탑·투석기 보유/3칸 동반율,
     - `conquest` / `eps25` / `eps50` / `random` 정복률 및 통과선 여유 $h_s = \text{win}_s / \theta_s$, `king` 대비 절벽 위치(`Fisher p`),
     - `SIL PENDING_BYTES 32 MB` 앞부분 절단율 및 `v0.4` 번들(`nearest_14_10 + cap_reserve_1`) 적 수비·적 수도 절단 감소율.

3. [L1 검증 및 제출 (`docs/submissions/S36.md`)]
   - 신규 `tests/sim/test_s36_l2_whatif_and_emperor_gate_i.py`로 ① `R18`/`R16` 반사실 훅 무누수 및 `state_hash()` 불변, ② `GATE_LADDERS["emperor"] == run_gate.gate_i` 일치, ③ `deity 90/90` 지문(legacy 60건 + `v0.4` 기본 번들 3종) 100% 불변, ④ Windows CRLF 안전한 바이트 해시를 검증하고 `S36: ...` Ready PR을 열어 주세요.
```
