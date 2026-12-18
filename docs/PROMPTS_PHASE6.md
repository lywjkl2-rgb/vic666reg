# 6단계 AI별 작업 프롬프트 (docs/PROMPTS_PHASE6.md)

> **⚠️ 실행 순서 안내 (`S06` 선행 → `A06` 후행 / 단, 사용자 RTX 3050 고전 GPU 학습은 `S06`과 병렬 가능!)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A05` (PR #15)**, **`S05` (PR #16)**, **`H06` (PR #17)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 순서 무관).
> 2. **`[6단계-A · 선행 · PR #15+#16+#17 병합 직후]`**: 아래 **Claude (`S06`)** 프롬프트를 먼저 전달합니다.
>    - **선행 이유**: `S05` 공성 탐침에서 `T60` 중세 수도 점령률이 `0/20`으로 확인되었으므로, `S06`가 `CONTRACT v0.3.1` 중세 공성 밸런스(공성탑 85% 도시 HP 직접 피해 + `slot 2` 투석기/트레뷰셋 + AI 중세 성벽 `T62` 완만화)를 먼저 반영해야 `A06`가 정상적인 중세 실환경에서 학습할 수 있습니다.
> 3. **`[6단계-A와 병렬 가능 · 선택 · 사용자 로컬 RTX 3050]`**: `S06`이 진행되는 동안 `stage="classical"`은 이미 완결되었고 `A05`의 CUDA 수정 + 워커 RAM 58% 절감이 병합되므로, [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md)의 **`T31` 릴레이 200회 고전 정복 학습(`--target-kl 0.02`)**을 바로 실행해 Windows RAM 절감과 최초 정복 돌파를 병행할 수 있습니다.
> 4. **`[6단계-B · 후행 · Claude S06 PR 병합 완료 후]`**: `S06` PR이 `main`에 병합된 뒤 아래 **6.3 아스트라 (`A06`)** 프롬프트를 전달하세요.

---

## `[6단계-A · 선행 · PR #15 + #16 + #17 병합 직후 전달]` Claude (`S06`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #16은 main에 병합 완료했습니다. PR #16 리뷰/CI 대기는 종료하시고, Gemini의 H06 통합 감사 및 CONTRACT v0.3.1 중세 공성 밸런스 확정에 따라 아래 S06 작업으로 바로 이어가 주세요.

[vic666reg — S06: CONTRACT v0.3.1 중세 공성 밸런스 보정(공성탑 관통 · 투석기/트레뷰셋 · AI T62 완만화)]

최신 `main`(PR #15 + #16 + #17 병합 후)에서 `s06-medieval-siege-v031` 브랜치를 만들고, `docs/CONTRACT_v0.3.md`(v0.3.1)와 `docs/submissions/H06.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S06.md`만 수정)

1. `CONTRACT v0.3.1` 중세 공성 3중 보정 (`stage="medieval"` 전용 — 고대 40/40 및 고전 30/30 하위 호환 100% 유지)
   - (1) **공성탑(`SIEGE_TOWER`) 문명 6 GS 공식 성벽 관통 (`sim/world.py`, `data/game_constants.json`)**:
     `ANCIENT_WALLS` 또는 `MEDIEVAL_WALLS` 보유 도시(`wall_hp > 0`)에 인접(거리 1)한 아군 `SIEGE_TOWER`가 있을 때, 근접 공격은 성벽을 우회하여 **피해의 85%를 도시 본체 HP(`city.hp`)에 직접 가하고 15%를 `wall_hp`에 가하도록** 구현하세요 (`city.hp <= 0` 도달 시 성벽 잔여 여부와 무관하게 점령 가능).
   - (2) **공성 원거리 유닛 `CATAPULT` → `TREBUCHET` (`slot 2`, `action 32`, `data/production_catalog.json` + `sim/world.py`)**:
     `stage="medieval"`에서만 `slot 2 (SLINGER)`가 `ENGINEERING` 완료 시 **`CATAPULT`**(방어 CS 23 / 포격 CS 35, 사거리 2, 표준 120 / 온라인 60, `bombard=true`), `MACHINERY` 완료 시 **`TREBUCHET`**(방어 CS 35 / 포격 CS 45, 사거리 2, 표준 200 / 온라인 100, `bombard=true`)로 자동 승급되도록 구현하세요.
     - `CATAPULT → TREBUCHET` 업그레이드(`action 95`, 온라인 `85G`) 추가.
     - `bombard=true` 원거리 공격은 `wall_hp > 0` 도시 상대로 **성벽에 `×1.00` 정상 피해**(일반 원거리 `×0.50` 대신)를 가하고 근접 반격을 받지 않습니다.
   - (3) **Deity AI 중세 강화 완만화 (`data/game_constants.json` + `sim/world.py`)**:
     - AI 수도 `MEDIEVAL_WALLS` 보강 시작 턴을 `T56` → **`T62`**로 조정.
     - AI 무료 중세 유닛 업그레이드를 턴당 2기 → **2턴당 최대 1기**(`turn >= 56 and turn % 2 == 0`)로 완화 (`calibration_targets` 유지).
   - (4) **`T55` 고전→중세 MVP 시대 판정 임계값 보정 (`data/game_constants.json`)**:
     - `era.medieval_transition`을 `dark_delta = 3`, `golden_delta = 8`로 조정 (`calibration_targets` 유지).

2. L1 검증 & 중세 공성 탐침 재측정 (`docs/submissions/S06.md`)
   - 신규 `tests/sim/test_s06_siege_v031.py`에 공성탑 85% 도시 HP 관통·성벽 잔존 상태 점령, 투석기/트레뷰셋 승급·업그레이드(85G)·성벽 100% 포격, AI T62 중세 성벽/2턴당 1기 업그레이드, T55 3/8 경계, T56 스냅샷 결정론성(투석기/트레뷰셋 포함) 단위 테스트를 추가하세요.
   - 고대 40/40, 고전 30/30 하위 호환성 지문 일치 + `pytest tests/sim tests/eval tests/rl` 전체 통과를 확인하세요.
   - **중세 공성 탐침 재실행 (`T60` 및 `T65` Deity 수도, 20시드)**:
     ① 무장병 6기 + 공성탑 1기, ② 트레뷰셋 3기 + 무장병 3기, ③ 무장병 6기(지원 없음)의 점령 성공률과 소요 턴을 측정해 `T60~T65` 중세 수도 점령이 현실적으로 가능해졌음을 수치로 확인하세요.
   - `stage="medieval"` 100판 A/B에서 갱신된 `T55` 시대 분포와 `steps/s`·RSS를 `docs/submissions/S06.md`에 보고하고, `S06: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[6단계-B · 후행 · Claude S06 PR 병합 완료 후 전달]` 6.3 아스트라 (`A06`) 프롬프트

> ⚠️ **반드시 Claude의 `S06` PR이 `main`에 병합된 뒤** 아래 블록 전체를 복사해 6.3 아스트라에게 전달하세요.

```text
PR #15(A05)와 Claude의 S06 PR을 main에 병합 완료했습니다. 사용자 RTX 3050 2차(`--amp`) 실측에서 관측된 하이퍼파라미터 이슈와 S06 중세 실환경 연동을 반영해 아래 A06 작업을 진행해 주세요.

[vic666reg — A06: S06 중세 실환경(T1~T80 & T56 릴레이) 연동 · 실기 KL/롤백 튜닝 · T1 vs T31 통제 비교]

최신 `main`(A05 PR #15 + S05 PR #16 + H06 PR #17 + S06 PR 병합 완료)에서 `a06-medieval-sim-and-tuning` 브랜치를 만들고, `docs/CONTRACT_v0.3.md`(v0.3.1), `docs/submissions/H06.md`, `docs/submissions/S06.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A06.md`만 수정)

1. RTX 3050 2차(`a03_ancient`, `--amp`) 실측 이슈 반영 (`rl/ppo.py`)
   - 사용자 실기 50회 실측에서 `--target-kl 0.01`이 **50/50(100%) 조기 중단**을, `--max-score-drop 0.05`가 **30/50(60%) 롤백**을 유발해 `mean_cities`가 `1.0`에 보수 고착됐습니다(반면 MAP-Elites `qd_score`는 +42% 향상).
   - `--target-kl` 완화(기본 권장 `0.02`, CLI 유지)와 `--max-score-drop` 동작 점검(예: 연속 N회 하락 또는 `eval_seeds` 확대 시 안정성 확인), 그리고 `train.jsonl`에 조기 중단 비율·미니배치 진행률(`kl_batches_completed`) 로깅을 보강해 주세요.

2. 보정된 `S06` 중세 실환경(`stage="medieval"`, `T1~T80` + `T56` 릴레이) 첫 실환경 검증
   - `python -m rl.relay --stage medieval --target-era 2`로 `T56` 중세 스냅샷 풀(학습 시드 `1200000+` 대역)을 생성하고, 실제 `Civ6EraEnv({"stage": "medieval"})`에서 `T56` 릴레이 PPO 학습 + `T1~T80` 전이 학습 + `rl/eval_compare.py --stage medieval` 파이프라인이 오류 없이 끝까지 동작함을 실측으로 검증하세요(`worker_torch=False`, `rss_bytes`, `buffer_bytes`, `rollout_metrics` 기록).

3. `A05` 제안 후속 실험: 동일 스텝 예산 `T1` 전용 vs `T31` 릴레이 통제 비교 (`stage="classical"`)
   - `A05.md`에서 제안한 대로, 동일한 총 스텝 예산(예: `32,768`스텝)과 `--target-kl 0.02` 조건에서
     (A) `T1` 전용 학습 vs (B) `T31` 릴레이 + `T1` 전이 학습을 동일 시드(`240000..240029`, 30판)에서 비교하고 `VIC-Random` / `VIC-Classic` / `VIC-Classic-Conquest` 대비 생존율·적 도시 점령·수도 정복률·95% 부트스트랩 CI를 보고하세요.

4. L1 검증 & 로컬 RTX 3050 중세/고전 통합 명령어 (`docs/submissions/A06.md`)
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과를 확인하세요.
   - 사용자 로컬 RTX 3050(4GB)에서 **중세 `T56` 릴레이 → `T1~T80` 장기 학습**을 실행할 최신 명령어(`--target-kl 0.02 --amp --workers 4`)를 `docs/submissions/A06.md`에 수록하고, `A06: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
