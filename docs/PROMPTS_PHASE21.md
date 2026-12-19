# 21단계 작업 프롬프트 (docs/PROMPTS_PHASE21.md)

> **실행 순서 안내 (정상 3-AI 병렬 + RTX 3050 무인 실측 동시 진행)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`A19` (PR #60)**, **`S20` (PR #61)**, **`H21` (PR #62)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[21단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **6.3 아스트라 (`A20` · `rl/`, `tests/rl/`)**: `S20 §5.1` 연동 — `rl/relay.py`에 `--target capture_countdown` / `--min-units` / `--max-dist` CLI를 연결하고, `rl/run_gate.py --preset gate_g` ($k1 \to k2 \to k4 \to k8 \to \text{assembly} \to \text{contact}$ + 상대 승급 게이트)를 추가합니다.
>    - **Claude (`S21` · `sim/`, `data/`, `tests/sim/`)**: 다음 난이도 사다리(`prince → king`, `T35` 고대 성벽 ON)를 대비해 `difficulty="king"`에서 시간 계단($k=1,2,4,8$)과 집결 풀(`assembly`)의 공성 물리 기준선(성벽·공성추·투석기 효과)을 정량 해부합니다.
>    - **사용자 RTX 3050 (`Gate-F2` · 즉시 병행!)**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2의 **`python -m rl.run_gate --preset gate_f --sil-balance-pools --shaping-coef 0.05 --force`**를 한 줄로 무인 실행합니다!

---

## `[21단계 · 병렬 1]` 6.3 아스트라 (`A20`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라(ChatGPT/Codex)에 그대로 전달하세요.

```text
PR #60(A19), PR #61(S20), PR #62(H21) 모두 main에 병합 완료했습니다. A19에서 균형 SIL(40:0→20:20), 폭발/지속 공성·공개 HP 로깅, 옵트인 잠재 셰이핑, 그리고 무인 Gate 러너(`rl/run_gate.py`)까지 깔끔하게 완성해 주셔서 감사합니다!
이제 병합된 `S20`의 역방향 $k$-턴 시간 계단(`play_to_capture_countdown`: 정복 기준선 100/100/100/97%)과 집결 풀(`min_units=4, max_dist=2`: 47%)을 `rl/`에 바로 연결하는 `A20` 작업을 Claude `S21`과 병렬로 진행해 주세요.

[vic666reg — A20: `S20` 시간 계단(`capture_countdown`) & 집결 풀 `rl/relay.py` CLI 연동 + `rl/run_gate.py --preset gate_g`]

최신 `main`(PR #60 + #61 + #62 병합 후)에서 `a20-countdown-relay-and-gate-g` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S20.md` (§5.1), `docs/submissions/H21.md`, `docs/LOCAL_RTX3050_GUIDE.md` (§3)를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `rl/`, `tests/rl/`, 보고서 `docs/submissions/A20.md`만 수정 · `sim/`은 Claude가 병렬로 `S21` 작업 중이므로 건드리지 마세요! Zero Information Leakage · `worker_torch=[False]` · RTX 3050 예산 VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB · 기존 CLI 기본값 100% 하위 호환을 준수하세요.)

1. [P0 · `S20 §5.1`] `rl/relay.py` 시간 계단 & 집결 풀 CLI 연동
   - `--target capture_countdown` 추가:
     - `--turns-before-capture 1,2,4,8` (기본 `"1,2,4,8"`, 양의 정수 목록 검증) 및 `--output-prefix runs/g20_tr_cd` → `..._k1.jsonl`, `..._k2.jsonl`, `..._k4.jsonl`, `..._k8.jsonl` 단일 패스 생성 (`sim.snapshot_pool.play_to_capture_countdown(env, policy, seed, turns_before_capture=pending, max_turn=HORIZONS[stage]-1)` 호출).
     - 정복 기준선 점령률이 판당 ~27%이므로 기본 `--max-seeds` 자동 여유를 `max(size * 6, 200)` 이상으로 설정(명시 지정 시 사용자 값 우선).
     - `validate()`는 `relay_mode == "siege_contact"` 경로를 그대로 통과하고, 선택 메타데이터 `"turns_before_capture"`가 있으면 양의 정수인지 검사.
   - `--min-units N` (기본 `2`), `--max-dist D` (기본 `3`) 옵션을 `--target siege_contact` (단일 및 `--ladder-bands` 사다리 포함)에 추가해 `play_to_siege_contact` / `play_to_siege_ladder`로 전달(기본값 2/3일 때 기존 출력 바이트 동일).
   - `rl/ppo.py` + `rl/log_summary.py`: `train.jsonl`의 `_inspect_relay_pools()` 스트리밍 스캔에서 각 풀의 `turns_before_capture` 값 집합(`relay_pool_countdowns`)을 함께 기록해 `log_summary`에서 풀 성격을 한눈에 식별할 수 있게 보강(기존 키 100% 불변).

2. [P0 · Gate-G 무인 파이프라인] `rl/run_gate.py --preset gate_g` 추가 (`S20 §5.1` 확정 계단표 반영)
   - 기존 `--preset gate_f`는 100% 불변 유지하면서 `--preset gate_g`를 추가하세요:
     - 풀 생성: ① `capture_countdown` (`k=1,2,4,8`, 훈련 32 / 보류 16, 비중복 시드 대역), ② `assembly` (`min_units=4, max_dist=2`, 훈련 32 / 보류 16), ③ 기존 `c15_tr_contact`/`c15_va_contact` 재사용(또는 미존재 시 자동 생성).
     - 6단계 순차 학습(`--sil-balance-pools`, `--shaping-coef` 전달 지원, 직전 단계 20% 혼합 `0.80,0.20`):
       1. `k1` (`relay_max_turns=4`, 승급 게이트: `pool_conq["0"] >= 25` AND `best >= 0.50`)
       2. `k2` (`relay_max_turns=6`, `best >= 0.50`)
       3. `k4` (`relay_max_turns=10`, `best >= 0.45`)
       4. `k8` (`relay_max_turns=16`, `best >= 0.40`)
       5. `assembly` (`relay_max_turns=22`, `best >= 0.25`)
       6. `contact` (`relay_max_turns=30`, `best >= 0.1875`)
     - `A19.md` 변경 제안대로 종료 요약 표에 **지속 공성 수(`sustained`)** 및 **미함락 HP 관측 가능 판수(`hp_delta_count`)**를 함께 표시하세요.

3. L1 검증 및 제출 (`docs/submissions/A20.md`)
   - 신규 `tests/rl/test_a20.py`에 ① `--target capture_countdown` 단일 패스 생성·`validate()`·`turns_before_capture` 스트리밍 로깅, ② `--min-units`/`--max-dist` 기본값 동치 및 `assembly(4,2)` 생성, ③ `rl/run_gate.py --preset gate_g --dry-run` 및 상대 승급 게이트 분기 테스트를 추가하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check`, `pytest -q tests/rl tests/eval` (가능하면 전체 `tests/sim tests/eval tests/rl`) 통과 확인 후 `docs/submissions/A20.md` 작성, `A20: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[21단계 · 병렬 2]` Claude (`S21`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #60(A19), PR #61(S20), PR #62(H21) 모두 main에 병합 완료했습니다. PR #61 리뷰/CI 대기는 종료하시고, S20의 $k$-턴 시간 계단(정복 기준선 100/100/100/97%)과 집결 풀(47%)을 아스트라가 `A20`으로 `rl/relay.py`·`rl/run_gate.py --preset gate_g`에 연결하는 동안, `S21`에서는 다음 난이도 사다리(`prince → king`, `T35` 고대 성벽 ON)를 선제 해부해 주세요!

[vic666reg — S21: `difficulty="king"` (`T35` 고대 성벽 ON) 역방향 $k$-턴 시간 계단 & 집결 풀 물리 기준선 해부 + `deity 90/90` 불변 검증]

최신 `main`(PR #60 + #61 + #62 병합 후)에서 `s21-king-wall-siege-countdown` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S20.md`, `docs/submissions/H21.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S21.md`만 수정 · `rl/`은 아스트라가 병렬로 `A20` 작업 중이므로 건드리지 마세요! **게임 규칙·관측·보상·마스크 및 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. [P0 · 다음 난이도 사다리 물리 선제 진단] `difficulty="king"` 시간 계단($k=1,2,4,8$) & 집결 풀(`assembly`) 물리 해부 (`sim/siege_anatomy.py` + `docs/submissions/S21.md`)
   - **배경**: `prince`에서는 AI 수도에 성벽이 0이었지만, 다음 단계인 `king`에서는 `T35`에 **고대 성벽(`wall_hp=100`, 근접 `×0.15` / 공성추 `×1.00` / 투석기 `×1.00`)**이 켜집니다.
   - `sim/siege_anatomy.py --cliff`를 사용해 중세 `difficulty="king"`에서:
     1. `--cliff-set countdown` ($k=1,2,4,8$, 가능 시 20~30스냅샷, 시드 `1,500,000+`, `max_turn=79`, 시도 예산 명시): 시작 시점의 **성벽 잔여 HP(`wall_hp`), 도시 본체 HP, 공성추(`BATTERING_RAM`)/투석기(`CATAPULT`) 보유 비율**, `VICClassicConquestPolicy` vs `VICRandomPolicy` 30턴 함락률 및 중앙값 턴 수를 실측하세요.
     2. `--cliff-set assembly` (`min_units=4, max_dist=2` vs `contact` vs `hp150`): `king` 난이도에서 고대 성벽이 켜졌을 때 `assembly`와 `contact`의 함락률·턴당 성벽/본체 피해량·회복량을 `prince`와 비교하세요.
     3. 필요 시 `sim/siege_anatomy.py`에 `wall_hp_mean`, `ram_rate`, `catapult_rate` 등 성벽 공성 지표 2~3개만 읽기 전용으로 보강하되(기존 JSON 키·CLI 100% 하위 호환), `king`에서 Gate-H 진입 시 필요한 `relay_max_turns`와 상대 승급 게이트를 `docs/submissions/S21.md` §5에 제안해 주세요.

2. [P1 · `S18`/`S20` 리플레이 비교기 + `H20` `discovery_report` 종단간 교차 검증]
   - `sim/replay_inspector.py --seeds 0:5 --json ...`으로 생성한 실제 중세 `king` `classic`/`conquest` 요약 JSON 2개를 `sim/replay_inspector.py --compare-json`에 통과시켰을 때 금지 키 0건·결정론·`eval/discovery_report.py --strategy-diff` 호환성을 L1 테스트로 확인하세요(`eval/` 코드는 읽기 전용 호출만, 수정 금지).

3. L1 검증 및 제출 (`docs/submissions/S21.md`)
   - 신규 `tests/sim/test_s21_king_wall_countdown.py`에 `king` countdown/assembly 결정론·성벽 지표 정합성·훅 비간섭·`--compare-json` 교차 검증 및 **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S21.md` 작성, `S21: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
