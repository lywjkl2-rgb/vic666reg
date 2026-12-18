# 12단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE12.md)

> **실행 순서 안내 (병렬 가능! + 사용자 트랙 C 완료 및 `git pull`과 병행 가능)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A11` (PR #33)**, **`S11` (PR #34)**, **`H12` (PR #35)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[12단계 · 병렬 · PR #33 + #34 + #35 병합 직후 동시 전달]`**: 아래 **Claude (`S12`)** 와 **6.3 아스트라 (`A12`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - Claude (`S12`)는 `sim/`·`data/`·`tests/sim/`에 `CONTRACT v0.3.2 §5.3`의 공식 **`king` (왕) 난이도**(`prince → king → emperor → deity` 4단계 사다리 완성)와 왕자/왕/황제 공성 해부 진단을 구현합니다.
>      - 6.3 아스트라 (`A12`)는 `rl/`·`tests/rl/`에서 이미 병합된 **`S11` 실환경 중세 왕자(`difficulty="prince"`)에서 RL 최초 수도 정복(`> 0/30`) 돌파 실험**을 실행하고, `"king"` CLI 지원 및 `SnapshotPool.load(difficulty=...)` 연동을 완료합니다.
>      - 전담 디렉터리가 완전히 분리되어 충돌 0건입니다.
> 3. **`[병행 · 사용자 RTX 3050]`**: 현재 진행 중인 트랙 C(`rl.evolve`)가 끝나면 `git pull origin main`을 실행해 `rl.log_summary`와 `rl.watch`를 활성화하고, 이어서 `docs/LOCAL_RTX3050_GUIDE.md` §4의 중세 왕자 정복 커리큘럼을 시작하시면 됩니다!

---

## `[12단계 · 병렬 1 · PR #33 + #34 + #35 병합 직후 전달]` Claude (`S12`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #34는 main에 병합 완료했습니다. PR #34 리뷰/CI 대기는 종료하시고, Gemini의 H12 통합 감사 및 CONTRACT v0.3.2 §5.3 확정에 따라 아래 S12 작업으로 바로 이어가 주세요.

[vic666reg — S12: 문명 6 공식 king(왕) 난이도 추가 (4단계 사다리 완성) + 왕자/왕/황제 공성 해부 진단]

최신 `main`(PR #33 + #34 + #35 병합 후)에서 `s12-king-difficulty-and-siege-anatomy` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5.3과 `docs/submissions/H12.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S12.md`만 수정)

1. `CONTRACT v0.3.2 §5.3` 공식 **`king` (왕)** 난이도 추가 (`prince → king → emperor → deity`)
   - H12에서 인공 옵션(`emperor_nowalls`) 대신 문명 6 공식 **`king`** 난이도를 채택했습니다.
   - **하위 호환성 절대 조건**: `deity` 지문 **고대 40/40 · 고전 30/30 · 중세 20/20 바이트 단위 일치** 유지, 기존 `prince`·`emperor` 동작 100% 불변!
   - `data/game_constants.json` `difficulty.KING` 정의 (Civilopedia/Civ Wiki 공개 출처 명시):
     - AI 시작 개척자 `1`, 전사 `2`, 건설자 `0`
     - 생산/골드 `×1.2`, 과학/문화/신앙 `×1.08`, 전투력 보너스 `+1`, 도시국가 시작 성벽 `False`
     - 시뮬레이터 추상 스위치(`calibration_targets` 기록): **`ai_classical_walls = True`** (`T35` 고대 성벽 ON — 공성추/투석기 공성 학습 단계), **`ai_medieval_walls = False`**, **`ai_free_medieval_upgrades = False`**.
   - `sim/rules.py`, `sim/env.py`, `sim/world.py`, `sim/snapshot_pool.py`, `sim/benchmark.py`, `sim/replay_inspector.py`, `sim/l2_runner.py`에 `"king"`/`"KING"` 일관 연동 및 스냅샷 난이도 불일치 `ValueError` 확인.

2. 4단계 단조성 검증 & 공성 해부 리포트 (`docs/submissions/S12.md`)
   - 신규 `tests/sim/test_s12_king_difficulty.py`에 `KING` 시작 유닛·배율·전투력·고전 성벽 ON/중세 성벽 OFF·스냅샷 거부·`DEITY` 90/90 결정론성 테스트 추가 (`pytest tests/sim tests/eval tests/rl` 전체 통과 확인).
   - `stage="classical"` 및 `stage="medieval"` `difficulty="king"` 각 30시드(`0..29`)에서 `VIC-Random`, `VIC-Classic`, `VICClassicConquestPolicy`의 생존율·적 도시 점령·수도 정복률·평균 보상을 측정해 `prince ≥ king ≥ emperor ≥ deity` 4단계 사다리 단조성을 검증하세요.
   - `sim/replay_inspector.py` 등 읽기 전용 진단으로 `VICClassicConquestPolicy`가 **왕자에서 수도를 점령한 대표 시드(예: 중세 3, 6, 8, 16, 29)** vs **`king`/`emperor`에서 점령이 막힌 동일 시드**의 기술·생산 유닛(군단병/공성추/트레뷰셋/공성탑)·성벽 피해·손실 원인을 표로 해부해 `docs/submissions/S12.md`에 수록하고 `S12: ...` 제목으로 `main` 대상 PR을 열어 주세요(규칙·마스크 편향 주입 금지).
```

---

## `[12단계 · 병렬 2 · PR #33 + #34 + #35 병합 직후 전달]` 6.3 아스트라 (`A12`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #33(A11), PR #34(S11), PR #35(H12)을 main에 병합 완료했습니다.
사용자 RTX 3050 트랙 B(중세 716.8k)에서 `VIC-Diversity (greedy)`가 중세 신 난이도 `29/30 (96.7%, L2=0.402)`로 `VIC-Classic` (`28/30`)을 처음 추월했고, `S11`에서 **중세 왕자(`difficulty="prince"`)**의 정복 `+1.0` 신호(`9/30 = 30%, +0.200`)가 실제로 열렸습니다! 이제 병합된 `S11` 왕자 실환경 위에서 **백지 RL 최초 수도 정복(`> 0/30`) 돌파**를 검증하는 A12 작업을 진행해 주세요.

[vic666reg — A12: S11 실환경 왕자(prince) 최초 RL 수도 정복 돌파 실험 + king CLI & SnapshotPool 연동]

최신 `main`(PR #33 + #34 + #35 병합 후)에서 `a12-prince-conquest-breakthrough` 브랜치를 만들고, `docs/submissions/H12.md`, `docs/submissions/S11.md`, `docs/CONTRACT_v0.3.md` §5.3을 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A12.md`만 수정)

1. [P0 · `king` 4단계 커리큘럼 CLI + `S11 §6.3` `SnapshotPool` 정식 연동]
   - `DIFFICULTIES = ("prince", "king", "emperor", "deity")`로 확장 (`rl/relay.py`, `rl/ppo.py`, `rl/eval_compare.py`, `rl/evolve.py`, `rl/mock_env.py`; 기본값 `"deity"` 100% 하위 호환).
   - `S11` 환경에 아직 `"king"`이 없더라도(S12와 병렬 개발 중) `rl/mock_env.py`에서 4단계 전이(`prince → king → emperor → deity`)를 테스트하고, 실환경에서 미지원 난이도는 명확한 `ValueError`로 안내하세요(S12 병합 즉시 무수정 동작).
   - `S11 §6.3` 요청대로 `rl/relay.py` `load_pool()`에서 `SnapshotPool.load(path, difficulty=...)`를 호출하고 `RelayEnv` 초기화 시 `pool.check_env(env)`로 난이도·단계 무결성을 이중 검증하세요.
   - `rl/rewards.py`의 `conquest_draw_penalty`에서 시간 만료 페널티 크기를 CLI로 조절할 수 있도록 `--draw-penalty` (기본 `-0.25`, 범위 `[-0.9, 0.0]`) 옵션을 추가하세요(인간 정석 피처 0건 유지 · 공식 평가 `sparse` `+1/0/-1` 불변).

2. [P0 · `S11` 실환경 중세 왕자(`difficulty="prince"`) 최초 수도 정복 돌파 실험]
   - `S11`에서 정복 신호가 가장 강한 **`stage="medieval"`, `difficulty="prince"`** 실환경에서:
     - (a) `python -m rl.relay --stage medieval --difficulty prince --target-era 2 --policies classic,conquest,random --size 32 --seed-start 1300000`으로 **왕자 T56 스냅샷 풀**을 생성하세요(다양한 왕자 중세 전선에서 시작해 백지 PPO가 초반 탐색만으로 `+1.0` 수도 점령을 직접 경험하도록 함 — 인간 정석 보상 주입 없이 환경 시작 분포만 활용!).
     - (b) 같은 왕자 풀(`--relay-ratio 0.75`) 위에서 `stage3_conquest_anneal` vs `conquest_draw_penalty` (`--draw-penalty -0.25` 및 선택적으로 `-0.5`)를 통제 비교 학습(예: 각 16~20회 = 32k~40k 스텝)하여, **롤아웃 및 미학습 30시드(`difficulty="prince"`, 진단용)에서 RL 최초 수도 정복(`conquests > 0`)이 돌파되는지** 실측하세요!
     - (c) 왕자에서 확보한 `best_ppo.pt`를 **`difficulty="deity"`** 공식 held-out 30시드(`seed-start 260000`)에도 평가해 `eval/discovery_report.py --require-official` 파이프라인이 끝까지 통과하는지 확인하세요(왕자 평가 JSON은 `--require-official`에서 차단되는지도 확인).

3. L1 검증 & RTX 3050 4단계 장기 학습 명령 (`docs/submissions/A12.md`)
   - 신규 `tests/rl/test_a12.py`에 `king` 4단계 Mock 전이, `SnapshotPool.load(..., difficulty=...)` & `check_env()` 거부, `--draw-penalty` 경계 및 공식 평가 불변, `S11` 실환경 `prince` `rl.relay` → `rl.ppo --compact-log` → `rl.watch --once` → `rl.log_summary` → `rl.eval_compare` 통합 스모크 테스트를 추가하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인 후, 사용자 RTX 3050용 **4단계 커리큘럼(`prince → king → emperor → deity`) + `--compact-log` + `rl.watch` + `rl.log_summary`** 실행 명령을 `docs/submissions/A12.md`에 수록해 `A12: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
