# 23단계 작업 프롬프트 (docs/PROMPTS_PHASE23.md)

> **실행 순서 안내 (정상 3-AI 병렬 + RTX 3050 `g20_k2` 즉시 이어달리기)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`A21` (PR #66)**, **`S22` (PR #67)**, **`H23` (PR #68)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[즉시 병행 · 사용자 RTX 3050 g20_k2 조기종료 이어달리기]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2의 **`g20_k2` (`--init-weights runs/g20_k1/best_ppo.pt --stop-best-fitness 0.50`)**를 실행합니다!
> 3. **`[23단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **6.3 아스트라 (`A22` · `rl/`, `tests/rl/`)**: 14차 실측에서 규명된 **32시드 과적합 해소(`--train-size` 64+ / `--val-size` 32)** + **`--start-from-step`** + `S22 §5` **`Gate-H` 게이트 보정(`14%`/`8%`)** + **`--preset gate_i` (`emperor`, `--max-seeds 2100`)** 구현.
>    - **Claude (`S23` · `sim/`, `data/`, `tests/sim/`)**: `S22`에서 `VIC-Classic-Conquest`가 `emperor` 공성탑 보유율 **`0%`**임을 확인 → `sim/`의 `SIEGE_TOWER` 호위·성벽 우회(`85%` 본체 직접 피해)가 `emperor` `MEDIEVAL_WALLS (200 HP)`에서 정상 함락 가능한지 읽기 전용 진단(`sim/siege_anatomy.py`)으로 검증 + `deity 90/90` 지문 불변 검증.

---

## `[23단계 · 병렬 1]` 6.3 아스트라 (`A22`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라(ChatGPT/Codex)에 그대로 전달하세요.

```text
PR #66(A21), PR #67(S22), PR #68(H23) 모두 main에 병합 완료했습니다! A21의 `gate_h`, `--stop-on-gate-pass`, `rl/export_summary.py` 모두 깔끔하게 통과했습니다.
한편 RTX 3050 14차 실측(`g20_k1` 50회)에서 아주 중요한 발견이 나왔습니다: 32시드 훈련 풀에서 35→50회 연장 시 훈련 정복률은 `19.95% → 43.04%`로 2배 이상 뛰었지만 보류 16시드는 `0.4375 (iter 30) → 0.125 (iter 50)`로 하락해 **32시드 훈련 과적합**이 명확히 확인되었습니다.
또한 `S22`에서 `king` $n=100$ 확정(`assembly 28%`, `contact 15%`) 및 `emperor` 1,000판 전수 채집률(`1.9%`, `--max-seeds 2100`)이 나왔습니다.

이 두 결과를 `rl/run_gate.py`에 즉시 반영하는 `A22`를 Claude `S23`과 병렬로 진행해 주세요.

[vic666reg — A22: `rl/run_gate.py` 64/32 풀 크기 확장(`--train-size`/`--val-size`) + `--start-from-step` + `S22` `Gate-H` 게이트 보정 & `emperor` `--preset gate_i`]

최신 `main`(PR #66 + #67 + #68 병합 후)에서 `a22-pool-scaling-and-gate-i` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S22.md` (§5), `docs/submissions/H23.md`, `docs/LOCAL_RTX3050_GUIDE.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `rl/`, `tests/rl/`, 보고서 `docs/submissions/A22.md`만 수정 · `sim/`은 Claude가 병렬로 `S23` 작업 중이므로 건드리지 마세요! Zero Information Leakage · `worker_torch=[False]` · RTX 3050 예산 VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB · 기존 CLI 기본값 100% 하위 호환을 준수하세요.)

1. [P0 · 14차 실측 32시드 과적합 해소] `rl/run_gate.py` 풀 크기 확장 & 중간 단계 재개 옵션
   - `--train-size <int>` (기본 `32` → 기존 프리셋 100% 하위 호환; 예: `64` 지정 시 모든 훈련 풀 생성 `--size` 및 `max_seeds` 자동 비례 확장) 및 `--val-size <int>` (기본 `16`; 예: `32` 지정 시 보류 풀 `--size` 및 `--eval-seeds` 자동 일치) 옵션을 추가하세요.
     - 풀 크기 변경 시 기존 32/16 풀 파일과 충돌하지 않도록, 기본값(32/16)이 아닐 때는 파일/출력 접두사에 크기 태그(예: `g20_s64_...`)를 자동 부여하거나 `--run-tag <str>`으로 분리해 기존 `runs/g20_*` 자산을 안전하게 보존하세요.
   - `--start-from-step <step_name>` 옵션을 추가하세요(예: `--preset gate_g --start-from-step g20_k2` → 이전 스텝을 게이트 재판정 없이 건너뛰고 직전 스텝의 `best_ppo.pt` 존재를 검증한 뒤 지정 스텝부터 자동 실행; 미존재 시 명확한 `ValueError`).

2. [P0 · `S22 §5`] `Gate-H` (`king`) 게이트 하향 보정 + `emperor` `--preset gate_i` 추가
   - **`gate_h` (`king`) 보정 (`S22 §5` $n=100$ 확정 반영)**:
     - `assembly` 승급 하한 `0.17 → 0.14`, `contact` 승급 하한 `0.13 → 0.08`로 보정(나머지 5단계 및 창 불변).
   - **`--preset gate_i` (`difficulty="emperor"`, `S22 §5` 확정 반영)**:
     - 풀 생성(`difficulty="emperor"`, 시드 대역 `6100000+` / 보류 `6200000+`):
       - `capture_countdown` (`k=1,2,4,8`, `S22` 실측 1.9% 기준 `--max-seeds` 기본 `max(size * 70, 2100)` 반영)
       - `siege_contact` `hp150` (`--max-known-hp 150`, `--max-seeds max(size * 25, 800)`)
       - `assembly` (`min_units=4, max_dist=2`) 및 `contact` (`min_units=2, max_dist=3`)는 **보류 평가 전용 풀(`va`만 생성)**로 구성(`S22`: 기준선 `0~3%`라 승급 게이트 부적합).
     - 5단계 순차 학습(`--sil-balance-pools`, `--shaping-coef`, `--stop-on-gate-pass`, `--init-weights`로 `Gate-H` 승계 지원):
       - `k1`(창 4, `best >= 0.50`, `pool_conq["0"] >= 25`) → `k2`(창 6, `0.50`) → `k4`(창 10, `0.50`) → `k8`(창 16, `0.37`) → `hp150`(창 18, `0.17`).

3. L1 검증 및 제출 (`docs/submissions/A22.md`)
   - 신규 `tests/rl/test_a22.py`에 ① `--train-size 64 --val-size 32` 크기/태그 분리 및 기본값(32/16) 하위 호환, ② `--start-from-step` 정상 승계 및 누락 체크포인트 거부, ③ `gate_h` 보정값(`0.14`/`0.08`) 확인, ④ `--preset gate_i --dry-run` (`--max-seeds 2100`, 5단계 게이트 분기) 테스트를 추가하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 전체 `tests/sim tests/eval tests/rl`) 통과 확인 후 `docs/submissions/A22.md` 작성, `A22: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[23단계 · 병렬 2]` Claude (`S23`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #66(A21), PR #67(S22), PR #68(H23) 모두 main에 병합 완료했습니다. PR #67 리뷰/CI 대기는 종료하시고, S22에서 밝혀 주신 아주 흥미로운 발견 — `emperor` 중세 성벽(`200 HP`)에서 `VIC-Classic-Conquest`의 **공성탑(`SIEGE_TOWER`) 보유율이 `0%`**이고 `assembly` `3%` · `contact` `0%`인 현상 — 을 검증하는 `S23`을 아스트라 `A22`와 병렬로 진행해 주세요!

[vic666reg — S23: `emperor` 중세 성벽(`200 HP`) 공성탑(`SIEGE_TOWER` 85% 우회) 합법 공략 가능성 읽기 전용 진단 + `deity 90/90` 불변 검증]

최신 `main`(PR #66 + #67 + #68 병합 후)에서 `s23-siege-tower-emperor-reachability` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5` §2.1 공성탑·지원 호위 규칙), `docs/submissions/S22.md`, `docs/submissions/H23.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S23.md`만 수정 · `rl/`은 아스트라가 병렬로 `A22` 작업 중이므로 건드리지 마세요! **규칙·관측·마스크에 실제 버그가 없는 한 게임 규칙과 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. [P0 · 중세 성벽 공략 가능성 물리 진단] `emperor` `MEDIEVAL_WALLS (200 HP)` 시드에서 공성탑(`SIEGE_TOWER`) 합법 행동 도달성 & 피해 효율 해부 (`sim/siege_anatomy.py` + `docs/submissions/S23.md`)
   - **목적**: `VIC-Classic-Conquest`가 `SIEGE_TOWER`를 안 뽑는 것이 단순히 인간 휴리스틱의 한계(→ **RL이 파격 전략으로 돌파할 황금 기회!**)인지, 아니면 `sim/` 규칙·행동 마스크·생산 슬롯 승급(`CONSTRUCTION` → `slot 9` `SIEGE_TOWER`)·지원 호위 이동에 숨은 병목이 있는지 정량적으로 분리합니다.
   - 읽기 전용 진단으로 아래 3가지를 확인하세요(규칙 미변경):
     1. `emperor` 중세 시드(`S22` 고정 시드 `1,600,034` 포함 10~20개 `assembly`/`contact` 시드)에서 `CONSTRUCTION` 기술 완료 시 `slot 9 (action 39)` `SIEGE_TOWER` 생산 마스크가 합법(`True`)으로 열리는지, 그리고 지원 레이어 동반 배치(호위 이동)로 적 수도 인접 타일에 도달할 수 있는지 확인.
     2. `MEDIEVAL_WALLS (wall_hp=200)`가 서 있는 `emperor` 스냅샷(예: `1,600,034` 등)에서 **읽기 전용 비교 실험(진단 스크립트 내 임시 시뮬레이션, 규칙·정책 미변경)**: ① 기존 근접+공성추(무효 `×0.15`), ② 공성탑 인접 동반 근접(`85%` 본체 직접 피해), ③ 트레뷰셋(`TREBUCHET` 사거리 2 `×1.00`) 각각의 턴당 도시 본체/성벽 피해량과 `+20 HP/턴` 회복 돌파(함락 소요 턴)를 정량 비교하세요.
     3. 만약 `SIEGE_TOWER` 생산/호위/피해 경로에서 `CONTRACT v0.3.5` §2.1과 어긋나는 실제 버그가 발견되면 정확히 보고하고(수정 시 `🔄 의도된 변경` 명시), 버그가 없다면 **"인간 정석 기준선(`conquest`)의 공성탑 0% 맹점 = RL(`VIC-Zero`/`VIC-Diversity`)의 공식 파격 전략 발굴 타겟"**으로 `docs/submissions/S23.md`에 수치와 함께 결론지어 주세요.

2. L1 검증 및 제출 (`docs/submissions/S23.md`)
   - 신규 `tests/sim/test_s23_siege_tower_emperor.py`에 ① `emperor` `CONSTRUCTION` 완료 후 `SIEGE_TOWER` 합법 마스크 개방, ② `MEDIEVAL_WALLS (200 HP)` 대상 `BATTERING_RAM`(`×0.15`) vs `SIEGE_TOWER`(`85%` 본체 직접 관통 + `city.hp <= 0` 성벽 잔존 함락) vs `TREBUCHET`(`×1.00`) 정량 검증, ③ 호위 동반 배치 생존성, ④ **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S23.md` 작성, `S23: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
