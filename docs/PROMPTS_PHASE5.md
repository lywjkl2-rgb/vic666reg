# 5단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE5.md)

> **실행 순서 안내 (병렬 가능!)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A04` (PR #13)** 과 **`H05` (PR #14)** 두 개를 모두 `main`에 병합합니다 (파일 충돌 없음 확인 완료).
> 2. **`[5단계 · 병렬 · PR #13 + #14 병합 직후 동시 전달]`**: 아래 **Claude (`S05`)**와 **6.3 아스트라 (`A05`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - Claude (`S05`)는 `docs/CONTRACT_v0.3.md`에 따라 `sim/`·`data/`·`tests/sim/`에 **중세 시대(`stage="medieval"`, `T1~T80`) 및 `T56` 릴레이 스냅샷**을 추가합니다.
>      - 6.3 아스트라 (`A05`)는 이미 병합된 `S04`(`stage="classical"` + `sim/snapshot_pool.py`) 위에서 `rl/`·`tests/rl/`의 **RTX 3050 실기 CUDA 버그 수정 + Windows 워커 RAM 최적화 + `T31` 시대 릴레이 커리큘럼(`--relay-pool`)으로 고전 정복 돌파**를 진행합니다.
>      - 두 작업은 전담 디렉터리와 기준 시뮬레이터 계약이 완전히 분리되어 충돌 없이 동시 진행할 수 있습니다.

---

## `[5단계 · 병렬 1 · PR #13 + #14 병합 직후 전달]` Claude (`S05`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #12는 main에 병합 완료했습니다. PR #12 리뷰/CI 대기는 종료하시고, Gemini의 H05 통합 감사 및 CONTRACT v0.3 확정에 따라 아래 S05 작업으로 바로 이어가 주세요.

[vic666reg — S05: CONTRACT v0.3 Stage 4 중세 시대(T1~T80) 확장 & T56 릴레이 스냅샷]

최신 `main`(A04 PR #13 및 H05 PR #14 병합 후)에서 `s05-medieval-era-v03` 브랜치를 만들고, `docs/CONTRACT_v0.3.md`와 `docs/submissions/H05.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S05.md`만 수정)

1. `CONTRACT v0.3` 중세 시대(`stage="medieval"`, `max_turns=80`) 구현
   - **텐서·행동 공간 무변경**: `obs` 8키 `shape`/`dtype`과 `Discrete(96)`은 기존 `v0.1`/`v0.2`와 100% 동일하게 유지.
   - **하위 호환성 엄수**: `stage="ancient"`(40판 지문) 및 `stage="classical"`(기존 S03/S04 테스트) 동작이 바이트 단위로 변하지 않도록 `stage == "medieval"`(또는 `World.medieval`) 분기로 격리.
   - **중세 기술 티어-2 슬롯 승급 (`data/techs.json` + `sim/rules.py` + `sim/world.py`)**:
     선행 고전 기술 완료 시 슬롯 `11 (STIRRUPS)`, `12 (APPRENTICESHIP, 모든 광산 생산 +1)`, `14 (MACHINERY)`, `15 (CASTLES)`가 자동 승급되도록 구현. `tech_civic[26..30]`은 계약 §2.3대로 `0.0 / 0.25 / 0.5 / 0.75 / 1.0`으로 인코딩.
   - **중세 생산 슬롯 승급 & 업그레이드 (`data/production_catalog.json` + `sim/world.py`)**:
     - `slot 1 (31)`: `MAN_AT_ARMS` (CS 45, 온라인 80, 철 10, 부족 시 `WARRIOR` 폴백), `LEGION → MAN_AT_ARMS` (`55G` + 철 10)
     - `slot 6 (36)`: `CROSSBOWMAN` (원거리 CS 40 / 방어 CS 30, 온라인 90), `ARCHER → CROSSBOWMAN` (`125G`)
     - `slot 8 (38)`: `KNIGHT` (CS 50, 이동 4, 온라인 110, 철 10, 부족 시 `HEAVY_CHARIOT` 폴백), `HEAVY_CHARIOT → KNIGHT` (`160G` + 철 10)
     - `slot 9 (39)`: `SIEGE_TOWER` (`CONSTRUCTION`, 온라인 50)
     - `slot 13 (43)`: `MEDIEVAL_WALLS` (`CASTLES`, 고대 성벽 보유 도시 한정, `wall_hp +200` 최대 300, CS `+3` 추가, 온라인 112.5)
   - **중세 성벽 vs 공성추/공성탑 규칙**:
     - `MEDIEVAL_WALLS` (`wall_level == 2`)에는 공성추(`BATTERING_RAM`)가 무효(근접 ×0.15 유지), **`SIEGE_TOWER` 인접 시에만 근접 100%** 적용.
   - **`T55 → T56` 중세 시대 전환 & Deity AI 중세 강화**:
     - `global[26] = 2.0` (중세), `T55` 종료 시 고전 구간 시대 점수 증분으로 중세 황금/평범/암흑 판정(`dark_delta < 6`, `golden_delta >= 14`, `calibration_targets` 기록).
     - `T56` 이후 Deity AI 수도 `MEDIEVAL_WALLS` 보강 및 AI 유닛 중세 티어업(`calibration_targets` 기록).

2. `sim/snapshot_pool.py` 중세 릴레이 확장
   - `play_to_era_relay(env, policy, seed, target_era=1)`에 `target_era=2` (`T56` 중세 시작 스냅샷) 지원을 추가하고, `T56` 스냅샷 저장/복원 후 300스텝 결정론성(`state_hash()` 100% 일치)을 검증하세요.

3. L1 검증, 공성 탐침 & 벤치마크 (`docs/submissions/S05.md`)
   - 신규 `tests/sim/test_s05_medieval_v03.py` 추가 및 `pytest tests/sim tests/eval tests/rl` 전체 통과 확인.
   - `verify_env_contract(lambda: Civ6EraEnv({"stage": "medieval"}), contract_version="0.3", max_steps=2500)` 통과 확인.
   - `stage="medieval"` 100판 벤치마크(`steps/s`, `peak RSS`, `VIC-Random` / `VIC-Classic` / `VICClassicConquestPolicy` 비교) 및 중세 성벽 공성 탐침(공성추 vs 공성탑) 결과를 `docs/submissions/S05.md`에 보고하세요.
   - 커밋/PR 제목은 `S05: ...`로 시작해 `main` 대상 PR을 열어 주세요.
```

---

## `[5단계 · 병렬 2 · PR #13 + #14 병합 직후 전달]` 6.3 아스트라 (`A05`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #13(A04)을 main에 병합 완료했습니다. 사용자 로컬 RTX 3050 Laptop 4GB 실기 첫 GPU 실측 결과와 H05 통합 감사를 반영해 아래 A05 작업으로 바로 이어가 주세요.

[vic666reg — A05: 실기 CUDA 버그 수정 · Windows 워커 RAM 절감 · T31 시대 릴레이 정복 커리큘럼]

최신 `main`(A04 PR #13 및 H05 PR #14 병합 후)에서 `a05-cuda-fix-era-relay` 브랜치를 만들고, `docs/CONTRACT_v0.3.md`, `docs/submissions/H05.md`, `docs/LOCAL_RTX3050_GUIDE.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A05.md`만 수정)

1. [P0 · 실기 GPU 핫픽스] RTX 3050 실측에서 발견된 2가지 실기 이슈 해결
   - (1) **CUDA 장치 인덱스 버그 수정 (`rl/ppo.py`, `rl/evolve.py`)**:
     실제 GPU에서 `PPO("cuda")` 호출 시 `torch.cuda.set_per_process_memory_fraction(..., self.device)`가 `ValueError: Expected a torch.device with a specified index or an integer, but got:cuda`를 발생시켰습니다.
     `PPO.__init__`에서 `self.device.type == "cuda" and self.device.index is None`이면 `torch.device("cuda", torch.cuda.current_device())`로 정규화하고, CUDA 없는 CPU 환경에서도 모킹(monkeypatch)으로 정규화 동작을 검증하는 단위 테스트를 추가하세요.
   - (2) **Windows `spawn` 워커 RAM 절감 검토 (`rl/vec_env.py`, `rl/ppo.py`)**:
     사용자 Windows 11 실측에서 GPU VRAM은 `54.0 MiB`로 압도적 여유가 있었으나, Windows `spawn` 워커 4개가 `rl/ppo.py`를 재임포트하면서 각각 PyTorch를 로드해 CPU RSS가 `3.11 GB`(4.0 GB 한도 내 안전, 단 6~8워커 불가)를 점유했습니다.
     `SubprocVecEnv` 워커 진입점/모듈 구조를 점검해 워커 프로세스가 `torch`를 불필요하게 임포트하지 않도록 경량화할 수 있다면 적용하고, 변경 전/후 RSS 측정치(Linux 기준 및 Windows 예상 효과)를 `A05.md`에 보고하세요.

2. [핵심 연구 과제] `T31` 시대 릴레이 커리큘럼 (`--relay-pool`)으로 고전 정복 0% 돌파 시도
   - `A04`에서 `T1`부터 24,576스텝(~40판) 학습 시 정복 승리 `0/300`이었으며, 스텝의 ~60%가 고대 시대에 소모됐습니다.
   - `S04`에서 병합된 `sim/snapshot_pool.py`(`SnapshotPool`, `play_to_era_relay`, `env.load_snapshot`)를 연동해 `rl/ppo.py`와 `rl/vec_env.py`에 **`--relay-pool <path.jsonl>`** 옵션을 추가하세요(워커 reset 시 풀에서 `T31` 스냅샷을 샘플링해 즉시 고전 시대 `T31~T55`를 시작).
   - **원칙 준수**: 공식 held-out 평가(`rl/eval_compare.py`)는 **반드시 `T1` 시작 미학습 시드**와 **순수 `sparse` 점수(`+1.0 / 0.0 / -1.0`)**로만 평가하세요(인간 정석 보상 금지).
   - **실험 구성**:
     - (a) `T31` 릴레이 스냅샷 풀(예: `VICClassicPolicy` + `VICRandomPolicy` 혼합 32~64개 `T31` 상태, 학습 시드 `1000000+` 대역에서만 생성해 평가 시드 `220000+`와 완전 격리!)로 `T31~T55` 집중 학습 (`stage3_conquest_anneal` vs `sparse`).
     - (b) 릴레이 학습 가중치를 `--init-weights`로 `T1~T55` 전체 에피소드에 파인튜닝.
     - (c) `rl/eval_compare.py`에 `VICClassicConquestPolicy` 비교군(선택적 플래그 또는 기본 포함)을 추가해 `VIC-Random` / `VIC-Classic` / `VIC-Classic-Conquest` / `VIC-Zero` / `VIC-Diversity` 30시드 A/B 비교표를 보고하세요.

3. `CONTRACT v0.3` (`stage="medieval"`) 사전 호환 준비 & L1 검증 (`docs/submissions/A05.md`)
   - `rl/ppo.py` / `rl/eval_compare.py`의 `--stage` 선택지에 `medieval` (`max_turns=80`, 기본 `--steps 512`)과 `rl/mock_env.py` v0.3 호환을 준비해, `S05` 병합 직후 즉시 연동되게 하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check` 통과 확인 후, 사용자 로컬 RTX 3050에서 **`--relay-pool` 생성 → 고전 정복 200회 장기 학습**을 실행할 최신 명령어를 `docs/submissions/A05.md`에 수록하세요.
   - 커밋/PR 제목은 `A05: ...`로 시작해 `main` 대상 PR을 열어 주세요.
```
