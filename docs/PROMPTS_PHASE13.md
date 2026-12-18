# 13단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE13.md)

> **실행 순서 안내 (병렬 가능! + 사용자 Gate-1 왕자 파일럿과 동시 진행 가능)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A12` (PR #36)**, **`S12` (PR #37)**, **`H13` (PR #38)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[13단계 · 병렬 · PR #36 + #37 + #38 병합 직후 동시 전달]`**: 아래 **Claude (`S13`)** 와 **6.3 아스트라 (`A13`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - Claude (`S13`)는 `sim/`·`tests/sim/`에 `CONTRACT v0.3.2 §5.4`의 **역방향 커리큘럼 `siege_contact` 스냅샷 생성기(`play_to_siege_contact`)**, `sim.siege_anatomy` CLI, 그리고 **60시드 중세 4단계 사다리 통계 검증**을 구현합니다.
>      - 6.3 아스트라 (`A13`)는 `rl/`·`tests/rl/`에서 **범용 자기 모방 학습(SIL, `--sil-coef`)**, **`Archive` 동률 타이브레이크 보강**(트랙 C 교훈 반영), **`CONTRACT §5.4` `relay_mode="siege_contact"` 릴레이 로더 지원**, 그리고 **`S12` 실환경 `king` 연동 + Mock/실환경 SIL 정복 증폭 검증**을 구현합니다.
>      - 전담 디렉터리가 완전히 분리되어 있고 `siege_contact` 스냅샷 스키마가 `CONTRACT v0.3.2 §5.4`에 고정되어 충돌 0건입니다.
> 3. **`[병행 · 사용자 RTX 3050 Gate-1 파일럿]`**: PR #36·#37·#38 병합 후 `git pull origin main`을 실행하고, [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §3의 **중세 왕자 100회 파일럿(`a12_rtx_prince`, 약 1~1.5시간)**을 먼저 돌려 RTX 3050의 204.8k 스텝 예산만으로 왕자 정복이 열리는지 확인해 볼 수 있습니다!

---

## `[13단계 · 병렬 1 · PR #36 + #37 + #38 병합 직후 전달]` Claude (`S13`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #37은 main에 병합 완료했습니다. PR #37 리뷰/CI 대기는 종료하시고, Gemini의 H13 통합 감사 및 CONTRACT v0.3.2 §5.4 확정에 따라 아래 S13 작업으로 바로 이어가 주세요.

[vic666reg — S13: 역방향 커리큘럼 `siege_contact` 스냅샷 생성기 + `sim.siege_anatomy` CLI + 60시드 사다리 통계 검증]

최신 `main`(PR #36 + #37 + #38 병합 후)에서 `s13-siege-contact-curriculum` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5.3~§5.4와 `docs/submissions/H13.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S13.md`만 수정)

1. `CONTRACT v0.3.2 §5.4` 역방향 커리큘럼 스냅샷 생성기 (`sim/snapshot_pool.py`)
   - **배경**: `A12`에서 왕자 `T56` 풀로 학습한 백지 PPO가 선전포고를 20~21/30판 수행하고도 37판 내내 `+1.0` 수도 점령을 단 한 번도 경험하지 못해 양의 가치 기울기가 발생하지 않았습니다. 보상 함수에 인간 정석을 넣지 않고, 목표(`+1.0`)에 가까운 **실제 도달 가능 전선 접촉 스냅샷**에서 시작하는 역방향 커리큘럼을 구축합니다.
   - `sim/snapshot_pool.py`에 `play_to_siege_contact(env, policy, seed, *, min_units=2, max_dist=3, max_turn=None)`을 추가하세요:
     - 학습 시드(`1,000,000+`)에서 `T1`부터 `policy`로 합법 진행하며 **플레이어가 주요 AI 문명과 전쟁 중이고, 플레이어 군사 유닛 `>= min_units`기가 플레이어가 이미 알고 있는(`known_cities`) 해당 적 AI 수도의 헥스 거리 `<= max_dist` 이내에 있는 첫 턴**의 도달 가능 스냅샷을 반환합니다(도달 전 종료 시 `None`).
     - 반환 스냅샷 dict는 기존 `seed`, `config`, `turn`, `state` 형식을 100% 유지하되, 최상위 키 `"relay_mode": "siege_contact"`를 포함합니다(기존 `play_to_era_relay` 스냅샷과 100% 하위 호환).
     - `SnapshotPool.add()` / `load()` / `check_env()`가 `relay_mode`를 보존·호환하도록 하고, `siege_contact` 스냅샷 복원 후 100스텝 결정론적 재현성(`state_hash()` 일치)을 검증하세요.
     - **핵심 sanity 검증**: 생성된 `prince` 중세 `siege_contact` 스냅샷 20~30개에서 **`VICRandomPolicy` 또는 단순 확률 탐색 정책**을 돌렸을 때 `+1.0` 수도 점령이 실제로 발생하는지(성공률 및 평균 잔여 스텝) 측정해 보고하세요! (이 수치가 `> 0%`면 백지 PPO가 시작 직후부터 `+1.0` 신호를 확실히 받는다는 직접 증명입니다.)

2. `sim/siege_anatomy.py` CLI 보강 + 60시드 중세 4단계 사다리 통계 검증 (`S12 §7.4`)
   - `python -m sim.siege_anatomy --stage medieval --difficulty prince --policy conquest --seeds 0:10` 형태의 읽기 전용 개발자 진단 CLI를 정리하고, Zero Information Leakage(훅 부착 시 매 스텝 지문 바이트 불변)를 유지하세요.
   - `stage="medieval"`에서 `prince` / `king` / `emperor` / `deity` 각 **60시드(`0..59`)** `VICClassicConquestPolicy` 수도 정복률·평균 보상·인접 난이도 Fisher 정확 검정 p-value를 측정해 `docs/submissions/S13.md`에 보고하세요.

3. L1 검증 (`docs/submissions/S13.md`)
   - 신규 `tests/sim/test_s13_siege_contact.py`에 `play_to_siege_contact` 조건 검증(전쟁 중 · 공개 알려진 적 수도 · 거리/유닛 수 · 치팅 없음), 스냅샷 저장/복원 100스텝 결정론성, `relay_mode` 직렬화, `deity` **90/90 지문 불변** 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `S13: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[13단계 · 병렬 2 · PR #36 + #37 + #38 병합 직후 전달]` 6.3 아스트라 (`A13`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #36(A12), PR #37(S12), PR #38(H13)을 main에 병합 완료했습니다.
트랙 C(`rl.evolve` 24라운드)에서 RTX 3050 MAP-Elites 커버리지가 `2/64 → 8/64 (12.5%)`로 4배 확장되고 `VIC-Diversity (stochastic)` 군단병 생산이 `0.233`/판(7배 도약)을 기록했습니다! 이제 `A12`의 왕자 `0/37` 탐색 장벽을 순수 RL 기법(자기 모방 학습 SIL + `CONTRACT §5.4` 역방향 커리큘럼 `siege_contact` 연동)으로 돌파하는 A13 작업을 진행해 주세요.

[vic666reg — A13: 범용 자기 모방 학습(SIL) · `siege_contact` 역방향 커리큘럼 연동 · `Archive` 동률 타이브레이크 · S12 왕 실환경 검증]

최신 `main`(PR #36 + #37 + #38 병합 후)에서 `a13-sil-and-reverse-curriculum` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5.3~§5.4와 `docs/submissions/H13.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A13.md`만 수정)

1. [P0 · `Archive` 동률 타이브레이크 보강 (`rl/map_elites.py`, `rl/evolve.py`)]
   - **배경**: 트랙 C에서 `VIC-Diversity (greedy)`가 기존 `29/30` 엘리트 대신 같은 `fitness = 0.0`의 새 변이로 교체되어 `28/30`으로 1판 하락했습니다.
   - `Archive` 셀 갱신 및 `archive.best()` 선택 시 주 점수(`fitness`)가 동률일 때 `tie_score` (`aux_score` 또는 `eval_tie`)로 결정론적 타이브레이크를 수행하세요(기존 `archive.json` 로드 100% 하위 호환).

2. [P0 · 범용 자기 모방 학습(SIL: Self-Imitation Learning, Oh et al. ICML 2018) 구현 (`rl/ppo.py`, `rl/sil.py`)]
   - **절대 원칙**: 게임 규칙·유닛·건물 피처를 일절 쓰지 않는 100% 범용 RL 알고리즘으로 구현하세요.
   - `--sil-coef <float>` (기본 `0.0` 하위 호환, 권장 `0.1`), `--sil-capacity <int>` (기본 `8192` 전이 이하, RAM 증가 **≤ 25 MB** 보장), `--sil-updates <int>` (기본 `2`):
     - 롤아웃 중 완료된 에피소드(또는 양의 수익 에피소드)의 `(obs, action, return)`을 우선순위/상위 수익 경량 버퍼에 저장하고, PPO 업데이트 직후 $A_+ = \max(0, R - V_\theta(s))$에 대해 SIL 정책 손실 $-\log \pi_\theta(a|s)\, A_+$와 가치 손실 $\frac{1}{2} A_+^2$를 마스킹된 행동 공간 위에서 업데이트합니다.
     - `train.jsonl`에 `sil_buffer_size`, `sil_best_return`, `sil_loss`를 기록하고, RTX 3050 메모리 예산(RAM ≤ 4.0 GB, VRAM ≤ 2.5 GB)을 준수하세요.

3. [P0 · `CONTRACT §5.4` `siege_contact` 역방향 커리큘럼 로더 + `S12` 왕 실환경 통합 검증]
   - `rl/relay.py`에 `--target {era,siege_contact}` 옵션을 추가하세요:
     - `validate()`가 `"relay_mode": "siege_contact"` 스냅샷 풀을 수용(`seed >= 1_000_000`, `1 <= turn < max_turns`, `stage`·`difficulty` 엄격 일치 유지; 기존 `"era"` 풀은 기존 고정 턴 검사 유지).
     - `--target siege_contact` 생성 시 `sim.snapshot_pool`에 `play_to_siege_contact`가 존재하면 즉시 호출하고(S13 병합 즉시 동작!), 아직 없는 경우 명확한 `RuntimeError` 안내 + `tests/rl/test_a13.py`에서 `siege_contact` 형식 JSONL 풀로 로더·학습·재개 전체 경로를 검증하세요.
   - **병합된 `S12` 실환경 `king` 검증**:
     - `Civ6EraEnv`에서 `prince → king → emperor → deity` 4단계 실환경 스모크 전이 + `eval/discovery_report.py --require-official`이 `king` 평가 JSON을 거부하고 `deity`만 승인하는지 검증하세요.
   - **SIL 효과 통제 검증**:
     - Mock 희소 승리 환경(또는 `S12` 실환경 왕자 `T56` 풀)에서 `--sil-coef 0.0` vs `--sil-coef 0.1`을 동일 시드로 비교해, 드문 `+1.0` 궤적 발생 시 SIL이 정복률/수렴 속도를 실제로 끌어올리는지 `docs/submissions/A13.md`에 수치로 보고하세요.

4. L1 검증 (`docs/submissions/A13.md`)
   - 신규 `tests/rl/test_a13.py`에 `Archive` 동률 타이브레이크, SIL 버퍼 용량/메모리 상한 및 양의 이점($R > V$) 업데이트·NaN 방지, `relay_mode="siege_contact"` 풀 검증·학습, `S12` 실환경 `king` 전이 테스트를 추가하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인 후, 사용자 RTX 3050에서 **`S13` `siege_contact` 풀 + `--sil-coef 0.1` + 4단계 사다리(`prince → king → emperor → deity`)**를 실행하는 최종 명령을 `docs/submissions/A13.md`에 수록해 `A13: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
