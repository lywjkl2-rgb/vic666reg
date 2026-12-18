# 14단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE14.md)

> **실행 순서 안내 (병렬 가능! · `a12_rtx_prince` Step 2는 실행하지 않음)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A13` (PR #39)**, **`S13` (PR #40)**, **`H14` (PR #41)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[14단계 · 병렬 · PR #39 + #40 + #41 병합 직후 동시 전달]`**: 아래 **Claude (`S14`)** 와 **6.3 아스트라 (`A14`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - **6.3 아스트라 (`A14`)**는 이미 병합된 `S13`의 `play_to_siege_contact(..., max_known_hp=...)`를 `rl/relay.py`에 연결(`--max-known-hp`)하여 **`vic666reg` 최초의 백지 RL 실환경 수도 정복(`+1.0`) 돌파 + SIL 증폭**을 실증하고, 동시에 사용자 RTX 3050 고속화 제안(`torch.inference_mode()`, `--envs-per-worker` 다중 환경 Sub-batching, `--rollout-device` 벤치마크)을 `rl/`에 구현합니다.
>      - **Claude (`S14`)**는 `sim/`·`tests/sim/`에서 단일 패스로 `None/100/50/25` 4개 역방향 커리큘럼 풀을 동시 추출하는 `play_to_siege_ladder()`(생성 속도 4배 단축 + 궤적 일관성 보장)와 **Windows 무컴파일러 안전 `sim/` 핫루프 가속 타당성 구현/벤치마크**를 독립 수행합니다.
>      - 전담 디렉터리가 완전히 분리되어 충돌 0건입니다.
> 3. **`[후속 · 사용자 RTX 3050 실기 돌파]`**: **`a12_rtx_prince` Step 2는 건너뛰고**, `S14 + A14` 병합 완료 직후 **`max_known_hp=25 → 50` + SIL + `--workers 6 --envs-per-worker 2` + `--jobs 6`** 고속 파이프라인으로 RTX 3050 실기 정복 돌파(Gate-A → Gate-B)를 시작합니다!

---

## `[14단계 · 병렬 1 · PR #39 + #40 + #41 병합 직후 전달]` Claude (`S14`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #40은 main에 병합 완료했습니다. PR #40 리뷰/CI 대기는 종료하시고, Gemini의 H14 통합 감사 및 CONTRACT v0.3.3 확정에 따라 아래 S14 작업으로 바로 이어가 주세요.

[vic666reg — S14: 단일 패스 역방향 커리큘럼 사다리 생성기(`play_to_siege_ladder`) + Windows 안전 `sim/` 핫루프 가속]

최신 `main`(PR #39 + #40 + #41 병합 후)에서 `s14-ladder-and-hotloop-speedup` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5.4(`v0.3.3`)와 `docs/submissions/H14.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S14.md`만 수정)

1. 단일 패스 다중 임계값 생성기 (`sim/snapshot_pool.py`)
   - **배경**: `S13 §7.1` 제안대로 `CONTRACT v0.3.3`에 `max_known_hp` 단계식 역방향 커리큘럼(`25 → 50 → 100 → None`)이 확정되었습니다. 현재는 임계값마다 `T1`부터 다시 시뮬레이션해야 합니다.
   - `sim/snapshot_pool.py`에 `play_to_siege_ladder(env, policy, seed, *, thresholds=(None, 100, 50, 25), min_units=2, max_dist=3, max_turn=None)`을 추가하세요:
     - 한 시드를 `T1`부터 **단 1회** 합법 주행하면서, `thresholds`의 각 `max_known_hp` 조건이 처음 충족되는 첫 결정 시점의 스냅샷을 `{threshold: snap}` dict로 반환합니다(미도달 임계값은 미포함 또는 `None`).
     - 각 스냅샷은 기존 `play_to_siege_contact(..., max_known_hp=t)` 호출 결과와 **매 스텝 `state_hash()` 및 JSON 직렬화가 100% 바이트 동일**해야 합니다.
     - 공개 정보(`known_cities`, 전쟁 여부, 아군 전투 유닛 위치)만 사용하며, 기존 `play_to_siege_contact` 시그니처·동작을 100% 유지합니다.
   - 추가로 `king` 난이도에서 `max_known_hp=25` / `50` / `100` 풀 생성률(200시드당 성공 수) 및 `VIC-Random` `+1.0` 성공률을 짧게 측정해 `king` 단계에도 `siege_contact`가 유용한지 보고해 주세요.

2. 사용자 RTX 3050 학습 시간 단축 요청 — Windows 무컴파일러 안전 `sim/` 핫루프 가속
   - **배경**: RTX 3050 실기 학습에서 전체 시간의 80~90%가 순수 Python 시뮬레이터(`sim/`) CPU 스텝 연산에 묶여 있습니다.
   - **필수 제약**:
     - 사용자 노트북(Windows 11)에 C/C++ 컴파일러(MSVC)가 없을 수 있으므로 **순수 Python 폴백이 항상 기본으로 무오류 동작**해야 하며, `Numba`처럼 워커당 큰 RAM/JIT 지연을 유발하는 무거운 런타임 의존성은 추가하지 마세요.
     - **`deity` 90/90 지문(고대 40 · 고전 30 · 중세 20) 및 기존 전체 테스트 100% 바이트 불변**을 반드시 유지하세요.
   - **작업**:
     - (A) `sim/world.py`, `sim/env.py`, `sim/hexgrid.py`의 남은 최상위 핫루프를 프로파일링해, 순수 Python/NumPy 수준에서 구조적 최적화(예: 반복 할당 제거, 관측/마스크/AI 턴 벡터화 또는 `__slots__`·로컬 바인딩·사전 계산 테이블)로 얻을 수 있는 추가 가속을 적용하세요.
     - (B) 만약 순수 Python/NumPy만으로 `+15%` 미만이라면, 선택적(optional) 경량 C/Cython 가속 모듈의 적용 가능 범위·예상 배수·Windows 배포 리스크를 정량 프로파일과 함께 `docs/submissions/S14.md`에 보고하고, **컴파일러 없이 바로 작동하는 순수 Python 개선분만 안전하게 커밋**하세요(또는 자동 폴백이 완벽히 검증된 선택적 가속만 포함).
   - `main` 대비 **동일 컨테이너 교차 측정(ABBA)**으로 `ancient`/`classical`/`medieval` 100판 벤치마크 `steps/s` 및 `valgrind` 명령어 수 비율, 피크 RSS를 보고하세요.

3. L1 검증 (`docs/submissions/S14.md`)
   - 신규 `tests/sim/test_s14_ladder_and_speed.py`에 `play_to_siege_ladder`의 단일 호출 대비 바이트 동일성, 단조 턴 순서(`turn(None) <= turn(100) <= turn(50) <= turn(25)`), 공개 정보 전용 검증, `deity` 90/90 지문 불변 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `S14: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[14단계 · 병렬 2 · PR #39 + #40 + #41 병합 직후 전달]` 6.3 아스트라 (`A14`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #39(A13), PR #40(S13), PR #41(H14)을 main에 병합 완료했습니다!
`S13`에서 엄청난 발견이 나왔습니다: 기본 전선 접촉 스냅샷은 점령까지 중앙값 480결정 거리라 무작위 `+1.0`이 `0/300`이었지만, 공개 정보인 기억된 수도 HP 상한 `max_known_hp=25` / `50`을 걸면 무작위 정책도 **`35.3%` (`106/300`) / `19.7%` (`59/300`)** 확률로 `+1.0` 수도 점령에 도달합니다!
이제 `S13`의 `max_known_hp`와 `A13`의 SIL을 직접 연결해 **`vic666reg` 최초의 백지 RL 실환경 수도 정복(`+1.0`) 돌파**를 실증하고, 사용자 RTX 3050 고속화 제안을 구현하는 A14 작업을 진행해 주세요.

[vic666reg — A14: `rl/relay.py --max-known-hp` 연동 · 최초 실환경 백지 RL 수도 정복 + SIL 돌파 검증 · RTX 3050 Sub-batching 고속화]

최신 `main`(PR #39 + #40 + #41 병합 후)에서 `a14-hp-curriculum-breakthrough-and-speedup` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5.4(`v0.3.3`)와 `docs/submissions/H14.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A14.md`만 수정)

1. [P0 · `rl/relay.py` `--max-known-hp` 지원 + 실환경 최초 백지 RL 수도 정복(`+1.0`) 돌파 실증]
   - `rl/relay.py`에 `--max-known-hp <float>` (기본 `None`) 옵션을 추가해 `play_to_siege_contact(..., max_known_hp=max_known_hp, max_turn=HORIZONS[stage] - 1)`로 전달하세요.
   - `S13 §7.4` (`CONTRACT v0.3.3`)에 따라 풀 생성 출력 로그에 **생성 정책, `max_known_hp`, 시드 범위, 성공 스냅샷 수, 턴 범위(min~max)**를 함께 출력하고, `SnapshotPool.load(path, difficulty=difficulty, relay_mode=...)`와 `check_env()` 검증을 유지하세요.
   - **핵심 실환경 돌파 실험 (CPU 실환경 `Civ6EraEnv`, `stage="medieval"`, `difficulty="prince"`)**:
     - `play_to_siege_contact(..., max_known_hp=25)` (및/또는 `50`) 왕자 풀(예: 24~32개, 학습 시드 `1,400,000+`)을 생성한 뒤, **`--mode sparse` + `--sil-coef 0.0` (기존 PPO) vs `--sil-coef 0.1` (PPO+SIL)**을 동일 학습 시드·스텝 예산으로 실환경 학습하세요!
     - **`rollout_conquests` (최초 백지 RL 실환경 `+1.0` 수도 점령!), `sil_best_return`, `sil_loss`, 및 동일 접촉 풀/보류 시드에서의 점령률 향상**을 수치로 측정해 `docs/submissions/A14.md`에 보고하세요.
     - 이어서 `hp25` 학습 가중치를 `--init-weights`로 넘겨 `hp50` (또는 기본 접촉/`T56`)으로 전이했을 때 정복 능력이 유지·전이되는지 스모크 검증해 주세요.

2. [P0 · 사용자 RTX 3050 장기 학습 단축 구현 (`rl/ppo.py`, `rl/vec_env.py`)]
   - **배경**: RTX 3050 실기에서 VRAM은 `54~74 MiB`(2.5 GB의 3%), RAM은 `~2.0 GB`(4.0 GB의 50%)로 여유가 크지만, 매 스텝 소형 배치(4개) IPC + CPU↔GPU 왕복이 전체 시간의 병목입니다.
   - 아래 고속화를 100% 하위 호환으로 구현하세요:
     1. `rl/ppo.py`: `@inference` 데코레이터의 `torch.no_grad()`를 **`torch.inference_mode()`**로 전환.
     2. `rl/vec_env.py` & `rl/ppo.py`: **워커당 다중 환경 Sub-batching (`--envs-per-worker`, 기본 `1` 100% 하위 호환, 권장 `2`)** 구현 — 워커 프로세스 수를 늘리지 않고 각 워커가 `E`개의 `Civ6EraEnv`를 내부 루프로 스텝·배치 반환하여 IPC 횟수를 `1/E`로 줄이고 추론 배치 크기를 `workers × E` (예: `6 × 2 = 12`)로 키웁니다. (총 롤아웃 전이 수 `steps × workers × envs_per_worker`, 시드 할당·`next_env_seed`·`--resume` 결정론성 유지 + `train.jsonl`에 `envs_per_worker` 기록 + `worker_torch` 미로드 유지!)
     3. `rl/ppo.py`: **`--rollout-device {auto,cpu,cuda}`** (기본 `auto` — 기존 동작 유지 또는 CPU vs CUDA 소형 배치 추론 속도 비교 결과에 따라 선택 가능)을 구현하고, `collect()` 단계에서 `batch=4` vs `batch=12`의 처리량(`steps/s`) 및 피크 RSS 변화를 실측 보고하세요.
   - 메모리 예산: `--workers 6 --envs-per-worker 2 --steps 512` 조건에서 롤아웃 버퍼 크기 및 실측 RSS가 RTX 3050 예산(`RAM ≤ 4.0 GB`, `VRAM ≤ 2.5 GB`) 이내임을 검증·보고하세요.

3. L1 검증 & RTX 3050 최종 실행 명령 (`docs/submissions/A14.md`)
   - 신규 `tests/rl/test_a14.py`에 `--max-known-hp` 릴레이 생성·검증, `envs_per_worker=2` 롤아웃·버퍼·GAE·`--resume`·시드 비중복 테스트, `torch.inference_mode()`/`--rollout-device` 테스트, `S13` `max_known_hp=25` 실환경 SIL 학습 스모크 테스트를 추가하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인 후, 사용자 RTX 3050(Windows CMD 기준!)에서 **`hp25 → hp50 → contact → T56 → T1 → king → emperor → deity`** 전체 사다리를 **`--workers 6 --envs-per-worker 2 --eval-jobs 4 --jobs 6`**으로 실행하는 최적 명령을 `docs/submissions/A14.md`에 수록해 `A14: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
