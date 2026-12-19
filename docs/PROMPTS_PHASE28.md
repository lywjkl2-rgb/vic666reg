# 28단계 작업 프롬프트 (docs/PROMPTS_PHASE28.md)

> **실행 순서 안내 (`A26` + `S27` + `H28` 병합 후 RTX 3050 19차 `nearest_14_10` 공정 A/B와 2-AI 병렬 진행)**:
> 1. **`[선행 · 병합 완료]`**: **`A26` (PR #81)**, **`S27` (PR #82)**, **`H28` (PR #83)** 세 PR은 `main`에 병합 완료했습니다 (`890c5aa`).
> 2. **`[운영 규칙 변경 · H29]`**: `AGENTS.md` §4.5에 따라 **6.3 아스트라(`A*`, Codex)는 과제 1건 = 새 채팅창 1개**로 진행하며, 아래 `A27` 블록은 **인수인계 프롬프트 + 본 지시**를 함께 포함합니다.
> 2. **`[즉시 병행 · 사용자 RTX 3050 19차 nearest_14_10 70회 공정 A/B & Gate-G 돌파]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--dry-run` 확인 → `rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64_n14 --updates 70 --obs-units-layout nearest_14_10 ...`**를 실행합니다!
> 3. **`[28단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **Claude (`S28` · `sim/`, `data/`, `tests/sim/`)**: `nearest_14_10` 실전 풀(`Gate-G`/`Gate-H`/`emperor`/`deity`) 후방 vs 전선 유닛 결정 밀도 감사(`S26 §3.3`) + `emperor`/`deity` 후반 `obs["cities"]` 적 수도 포함률 점검 + `v0.4` 기본값 승격 사전 체크리스트(`legacy` 기본값 및 `deity 90/90` 지문 100% 불변).
>    - **6.3 아스트라 (`A27` · `rl/`, `tests/rl/`)**: `S27 + A26` 실제 `Civ6EraEnv` E2E 통합 테스트(`SubprocVecEnv` `worker_torch=[False]`, 실제 14+10 행 검증, 혼합 `eval_compare`/`export_summary`/`contact_eval`) + `rl/run_gate.py --eval-policy` / `rl/contact_eval.py --greedy` 격차 진단 도구 정비.

---

## `[28단계 · 병렬 1]` Claude (`S28`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #81(A26), PR #82(S27), H28 PR 모두 main에 병합 완료했습니다!
요청해 주신 `obs_units_layout` 옵트인 규격과 `v0.4` 승격 조건은 `docs/CONTRACT_v0.3.md` (`v0.3.5` 부록)에 공식 반영했습니다.
그리고 RTX 3050 18차(`v2` `legacy` 70회) 실측 결과, 과적합 0(`overfit_gap = -0.104`, `best = 0.375`, 하락 0%)에도 `0.50`을 넘지 못한 핵심 원인이 **`val_k1` 32시드 중 `62.5% (20/32)`가 시작 시점부터 적 유닛이 절단(`own >= 24`가 `50.0%`)되는 `legacy` 한계**임이 실증되었습니다(`obs["cities"]`는 `val_k1`에서 `32/32 = 100%` 적 수도 포함 확인).
사용자는 지금 S27+A26으로 동일 64/32 풀에서 **`nearest_14_10` 70회 공정 A/B(`v2_s64_n14`)**를 돌리고 있습니다!

그와 병행해, 추후 `Gate-H(king) → Gate-I(emperor) → deity` 확장과 `CONTRACT v0.4` 기본값 승격 판단을 뒷받침할 읽기 전용 정밀 감사 과제 `S28`을 진행해 주세요!

[vic666reg — S28: `nearest_14_10` 전선/후방 결정 밀도 감사 · 고난이도 `obs["cities"]` 점검 · `v0.4` 승격 사전 체크리스트 (기본값 `"legacy"` 및 `deity 90/90` 100% 불변)]

최신 `main`(PR #81 + #82 + H28 병합 후)에서 `s28-nearest-density-and-cities-audit` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S27.md`, `docs/submissions/H28.md`, `sim/env.py`, `sim/obs_audit.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S28.md`만 수정 · `rl/`은 아스트라가 병렬로 `A27` 작업 중이므로 건드리지 마세요! **이 과제에서는 `sim/env.py` 기본값 `"legacy"`, 게임 규칙, 관측 바이트, 보상, 마스크, `deity 90/90` 지문을 단 1비트도 바꾸지 마세요!**)

1. [P0 · 18차 `rollout_mean_ep_steps = 106.5` / `unit_phase_ratio = 94.1%` 원인 분해]
   - `sim/obs_audit.py`에 읽기 전용 진단 함수를 확장하여 `prince` (`k=1`, `assembly`), `king` (`assembly`), `emperor` (`assembly`), `deity` (`assembly`) 표본에서 `nearest_14_10` 기준:
     - 전체 결정 중 `PH_UNIT` 비율과, 그중 **전선 유닛(목표 적 수도 거리 ≤ 3 또는 가시 적 거리 ≤ 2)** vs **후방/비전투 유닛(목표·적 거리 > 6)** 결정 비율을 정량 분해하세요.
     - `S26 §3.3`에서 지적한 "후방 스텝에서 전선 아군 포함률 하락"이 실제 행동 공간(예: 후방 유닛이 전선으로 이동할 때 필요한 정보가 `obs["cities"]` 적 수도 좌표로 충분한지)에 어떤 영향을 주는지 사실 기반으로 정리하세요.

2. [P0 · 고난이도 후반 `obs["cities"]` (`MAX_CITIES=8`) 절단 여부 점검]
   - `H28`에서 `prince val_k1`은 아군 도시 `1~3`개로 `obs["cities"]` 적 수도 포함률이 `32/32 (100%)`였습니다.
   - 같은 방식으로 `king`, `emperor`, `deity` 후반(`T50~T80` / `assembly` / `contact`)에서 `obs["cities"]`가 아군 도시 + 근접 도시국가로 8슬롯이 차서 **목표 적 AI 수도가 잘리는 빈도**를 실측하세요. (0%면 "현행 `MAX_CITIES=8` 충분"으로 종결, 유의미한 절단이 있으면 수치와 원인만 보고하고 규칙/관측은 수정하지 마세요.)

3. [P1 · `CONTRACT v0.4` 기본값 승격 사전 체크리스트 (읽기 전용)]
   - RTX 3050 19차 A/B(`nearest_14_10` vs `legacy`)가 승리할 경우 `v0.4` 기본값 승격 여부를 즉시 결정할 수 있도록:
     - `obs_units_layout="nearest_14_10"`일 때 `deity 90/90` (`ancient 40` / `classical 30` / `medieval 20`) 3종 예상 지문(SHA256 앞 24자)과 `VIC-Classic` / `VIC-Classic-Conquest` 성적 변화 여부를 읽기 전용으로 계측해 `S28.md`에 기록하세요. (코드 기본값은 반드시 `"legacy"` 그대로 유지!)

4. L1 검증 및 제출 (`docs/submissions/S28.md`)
   - 신규 `tests/sim/test_s28_density_and_cities_audit.py`에 감사 함수 결정론성·공개 정보 준수·`deity 90/90` 기본 `"legacy"` 지문 불변 테스트를 추가하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S28.md` 작성, `S28: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[28단계 · 병렬 2]` 6.3 아스트라 (`A27`) 프롬프트 (새 Codex 채팅 전용 · 인수인계 포함)

> 아래 블록 전체를 복사해 **새 Codex 채팅창**에 그대로 전달하세요. (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개 원칙 적용)

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A27]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`)** 담당이다. 이번 새 채팅에서는 과제 **`A27`** 1건만 수행한다.
  - 기준 `main`: `890c5aa` (PR #81 `A26`, PR #82 `S27`, PR #83 `H28` 병합 완료)
  - 작업 브랜치: `a27-s27-e2e-and-eval-policy` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A27.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S28` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 기존 CLI 기본값·체크포인트·구형 로그 100% 하위 호환
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #81 (A26)`: `rl/run_gate.py --updates <int>` 단계별 총목표 관리 및 `--obs-units-layout {legacy,nearest_14_10}` CLI·체크포인트 자동 복원 구현 (`671 passed`, S27 병합 전이라 Mock 검증까지만 완료).
  - `PR #82 (S27)`: `sim/env.py`에 옵트인 `config["obs_units_layout"] = "legacy" | "nearest_14_10"` 구현 (`legacy` 기본값·스냅샷 풀 100% 호환·`deity 90/90` 불변).
  - `RTX 3050 18차 (v2 legacy 70회)`: 훈련 `27.07%` (후반 `33.10%`), 보류 `best=0.375` (`overfit_gap=-0.104`, 하락 0%, VRAM `82 MiB`). `H28` 진단 결과 `val_k1` 32시드 중 `62.5%`가 `legacy` 적 절단(`own>=24` 50%), 단일 시드 `greedy=0.281` vs `stochastic=0.312~0.375`.
  - 현재 사용자는 동일 64/32 풀에서 `nearest_14_10` 70회 공정 A/B(`v2_s64_n14`)를 별도 실행 중.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/CONTRACT_v0.3.md` (`v0.3.5` + `obs_units_layout` 부록)
  - `docs/submissions/A26.md`, `docs/submissions/S27.md`, `docs/submissions/H28.md`
  - `rl/run_gate.py`, `rl/contact_eval.py`, `rl/eval_compare.py`, `rl/export_summary.py`, `rl/ppo.py`, `rl/obs_layout.py`
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인
  - `docs/submissions/A27.md` 작성 후 `A27: ...` 제목으로 `main` 대상 PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A27: `S27+A26` 실제 `Civ6EraEnv` E2E 통합 검증 + `run_gate.py --eval-policy` / `contact_eval.py --eval-policy` 진단 정비]

1. [P0 · `A26 §3` 후속] `S27 + A26` 실제 `Civ6EraEnv` E2E 통합 테스트 (`tests/rl/test_a27_s27_integration.py`)
   - Mock이 아닌 **실제 `Civ6EraEnv` (`--env sim`)** 로 다음 경로를 종단 검증하세요:
     1. `SubprocVecEnv` 워커(`worker_torch=[False]`)가 `obs_units_layout="nearest_14_10"`을 전달받아, 아군 ≥ 24기 스냅샷(예: 시드 `1,400,006` 점령 직전 상태 또는 `k=1` 스냅샷)에서 실제로 `legacy`와 다른 `nearest_14_10` 관측(`obs["units"]`에 외부 유닛 포함)을 반환하는지 확인.
     2. `rl.ppo` (`--env sim --arch v2 --obs-units-layout nearest_14_10`, 소규모 1~2회) 학습 → 체크포인트 저장 → `--resume` 재개(불일치 차단 포함)까지 실제 시뮬레이터로 통과 확인.
     3. 혼합 레이아웃(`nearest_14_10` 체크포인트 + `legacy` 구형 체크포인트)을 `rl.eval_compare` + `rl.export_summary` + `rl.contact_eval`로 실제 `Civ6EraEnv`에서 실행하고, `eval.discovery_report` 호환성 및 `forbidden_keys == 0`을 확인.

2. [P1 · 18차 `greedy 0.281` vs `stochastic 0.375` 격차 진단 정비]
   - `rl/run_gate.py`에 선택 옵션 **`--eval-policy {stochastic,greedy}`** (기본값 `None` → 미지정 시 기존 동작·드라이런 100% 불변!)을 추가해, 필요 시 보류 검증 정책을 지정할 수 있게 하세요.
   - `rl/contact_eval.py`에 **`--eval-policy {stochastic,greedy,both}`** (기본값 `"stochastic"` → 기존 동작 100% 하위 호환!)을 추가해, 기존 `val_k1`/`assembly`/`contact` 풀에서 단일 체크포인트의 `stochastic` vs `greedy` 정복률 격차와 `obs_units_layout`을 한 번에 비교할 수 있게 하세요. (반복 평가 `--repeats`와 함께 분산도 깔끔히 비교 가능)

3. L1 검증 및 제출 (`docs/submissions/A27.md`)
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (및 가능하면 `tests/sim` 포함 전체) 통과 확인.
   - 19차 `nearest_14_10` vs 18차 `legacy` 체크포인트를 `val_k1` 풀에서 `greedy`/`stochastic` 동시 비교하는 Windows CMD 1줄 명령을 `docs/submissions/A27.md`에 수록해 주세요 (`--dry-run` 또는 실제 CLI 파서 검증 필수).
   - `A27: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
