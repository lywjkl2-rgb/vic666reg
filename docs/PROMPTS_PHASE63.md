# 63단계 작업 프롬프트 (docs/PROMPTS_PHASE63.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용)**:
> 1. **`[선행 자동 완료 — 역사적 더블 돌파!!]`**: `A60`(#192)·`S60`(#193)·`H68`이 모두 `main`에 자동 병합되었습니다. **`B-11` (`b11_t1`)이 128시드 순수 `T1→T120`에서 `34/128 (26.6%, 피트니스 +0.1875, 생존 92.2%)` 대기록**을 달성해 **`VIC-Classic`을 $p=0.0004$로 압승**하고 **인간 정복 교사(`+0.2500`)와 통계적 동급($p=0.451$!)** 에 올라섰습니다(AI 선포전 승수는 교사의 **2.3배**인 `34 vs 15`!). 동시에 **`B-11b` (`b11b_t1`)도 풀규칙 `prince b1~b5 + 18u+20c`에서 사상 최초로 `18/128 (14.1%, +0.1016, 생존 96.1%)`으로 `VIC-Classic`을 $p=0.0016$로 압승**했습니다! 현재 Kaggle에서 **`B-12` (`b11_t1` 연장 + `A60` `pw1` 혼합으로 교사 역전 도전!) ∥ `B-12b` (`b11_t1` → 풀규칙 `b1~b5 + 18u+20c` + `dp -0.40`)** 이 가동 중입니다.
> 2. **`[63단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S61` · 새 Claude Code 채팅창 · 병렬 1)**: **`B-11` (`34/128 = 26.6%`) 자생 파격 전략 정밀 해부 + `king T120` 5% 진입 관문 제로샷 검증**(`S59 §4` 기준) + `b11_t1`의 `prince b1~b5` 전이 진단(읽기 전용, 규칙·보상·마스크·`data/` 변경 0건).
>    - **섹션 2 (`A61` · 새 Codex 채팅창 · 병렬 2)**: `S60 §3.2` 최우선 권고 반영 — `rl/relay.py --target pre_war_countdown`에 **`k=0` (개전 당일 평화 시작, 수확률 3배 `30.5%`!)** 지원 추가 + **`king T120` 릴레이·Gate 지원(`--preset gate_t120_king` 또는 `--difficulty king` 호환 검증)** 완성.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 일괄 `intake` → 감사 → 일괄 `ship`으로 **`B-13` (교사 역전 최종 검증 또는 `king T120` 정복 돌파!)** 까지 한 번에 처리합니다.

---

## 0. Phase 42+ 공통 L1 실행 규칙 (`P1~P5`)

| # | 규칙 | 적용 대상 | 내용 |
|---|---|---|---|
| **P1** | `pytest-xdist` 병렬 기본값 | `tests/sim` / `tests/rl` | **`tests/sim tests/eval`**: 클라우드 `-n 4`, 노트북 로컬 `-n 2` *(미설치 시 1코어 폴백)*. **`tests/rl`**: **1코어(직렬) 기본**. |
| **P2** | `--pool-cache` / `--render-from` | `S*` (`sim/`) | `--pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 `--render-from <json>`. |
| **P3** | 2단계 L1 (`@pytest.mark.slow`) | `S*` · `A*` 공통 | 작업 중 `-m "not slow"` + 관련 파일만, **제출 직전에만 전체 1회**. |
| **P4** | `deity 90/90` 공용 `session` fixture | `S*` (`tests/sim`) | `tests/sim/deity_fp.py` `deity_fp` 사용. |
| **P5** | 예상 시간·권장 `--jobs` 명시 | `PROMPTS` 공통 | 모든 본 지시에 1줄 명시. |

---

## `[63단계 · 병렬 1 · B-11 (34/128) 파격 전략 해부 + king 5% 진입 관문 검증 (읽기 전용)]` Claude (`S61`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S61`** (`B-11` `34/128` 대기록 자생 전략 해부 + `king T120` 5% 진입 관문 검증 + `b11_t1` `prince b1~b5` 제로샷 전이 진단 — **완전 읽기 전용 분석 보고서**) 1건만 수행한다.
   - 기준 `main`: `A60`(#192)·`S60`(#193)·`H68` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s61-b11-strategy-discovery-and-king-gate`
   - 전담 경로(수정 허용): `docs/submissions/S61.md` (필요 시 `sim/t1_anatomy.py`·`tests/sim/` 최소 읽기 전용 보강만 허용; 규칙 파일 절대 무수정)
   - 수정 금지: `sim/env.py`, `sim/world.py`, `data/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **시뮬레이터 규칙·관측·보상·`action_mask`·`data/` 변경 0건** (`git diff origin/main -- sim/env.py sim/world.py data/` 비어 있음 필수!).
   - 공개 정보(FoW) 엄수 · 재현 가능 SHA-256 표기 (`ckpt-b11`에서 `b11_t1.pt`·`b11b_t1.pt` pull: `python -m eval.sync_ckpts pull --release-tag ckpt-b11 --dest runs/synced_ckpts`).
3. 직전 맥락 요약:
   - `B-11` (`b11_t1`, `dp -0.40 + A59 + relay 30→0%`)이 128시드 순수 `T1→T120`에서 **`34/128 (26.6%, +0.1875, 생존 92.2%)`** 로 폭발해 **`VIC-Classic`을 $p=0.0004$로 압승**하고 교사(`+0.2500`)와 통계적 동급($p=0.451$)에 도달함(`aWarW = 34` vs 교사 `15`!). `B-11b` (`b11b_t1`)도 풀규칙 `b1~b5 + 18u+20c`에서 `18/128 (14.1%, +0.1016, 생존 96.1%)`로 `VIC-Classic`을 $p=0.0016$ 압승!
   - `S59 §4`에서 제안한 **`king` 진입 관문("`king b1` 64판 승률 ≥ 5%")** 을 `b11_t1`이 통과하는지, 그리고 도대체 `b11_t1`이 어떤 자생 전략 변화로 `b9_t1 (15승)` → `b11_t1 (34승)`으로 2.3배 점프했는지 해부해야 `B-13` (`king T120` vs `emperor` vs L3 전략 브리핑)을 확정할 수 있음.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S59.md`, `docs/submissions/S60.md`, `docs/submissions/H68.md`
   - `sim/t1_anatomy.py`, `eval/sync_ckpts.py`
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` (위반 0건), 규칙 파일 무변경 확인
   - 기존 `tests/sim/test_s60_prewar_diag.py` (또는 수정 시 관련 테스트) 통과 확인
   - `docs/submissions/S61.md` 작성 후 `S61: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S61 읽기 전용 진단 및 전략 해부 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: `sim/t1_anatomy.py --jobs 4` (로컬 `--jobs 2`), 총 3개 64시드 실행 약 5~7분.
1. [P0 · `B-11` (`b11_t1`, 34/128) 자생 전략 진화 해부 (`prince b1`, 64시드 `200000..200063`)]
   - `sim/t1_anatomy.py` (`S60` `pre_war` 포함!)로 `b9_t1` vs `b11_t1` vs `VICClassicConquestPolicy`를 같은 64시드에서 나란히 비교해 다음을 규명하세요:
     - ① 왜 `b11_t1`의 `aWarW`가 `15 → 34`로 2배 이상 폭증했나? (더 빠른 조우/도시 발견으로 AI 선포 유발이 늘어난 것인가, 전선 병력 집결 `0.84 → 4.81`이 결전 승률을 올린 것인가, 초반 빌드/정찰/업그레이드/도시 수가 달라졌는가?)
     - ② `b11_t1`에서 부활한 `declare_war_rate 4.7%`와 `P(action 93)` (`declare_war_prob_when_legal_mean`, `declare_war_prob_when_ready_mean`)이 `b9_t1` (`0.0058 / 0.0050`) 대비 어떻게 변했나?
     - ③ 인간 정석(`VIC-Classic` / `VIC-Classic-Conquest`)과 비교한 **`B-11` 자생 파격 전략 요약 카드**(실제 문명 6 규칙상 버그 악용이 없는지 L2 건전성 체크 포함!).
2. [P0 · `b11_t1`의 `king T120` 5% 진입 관문 검증 + `prince b1~b5` 제로샷 전이 (`64시드 200000..200063`)]
   - `b11_t1`을 **`king b1`** 64판 및 **`prince b1~b5`** 64판에 넣어 측정하고:
     - `king b1` 64판 승률이 `S59 §4`의 **5% 관문**을 넘는지 판정 (`✅ 통과` / `❌ 실패` + 성벽 있는 수도/비수도 공격 횟수·패배 원인),
     - `prince b1~b5`에서 `b11_t1` (16열) vs `b11b_t1` (`18u+20c`) 64판 비교 (충성도 상실·전쟁 피로·승률),
     - **`B-13` 진입 우선순위 권고** (`king T120` 직행 vs `king` 전용 `k48` 릴레이 경유 vs `prince b1~b5` 심화).
```

---

## `[63단계 · 병렬 2 · pre_war_countdown k=0 (수확률 3배!) + king T120 Gate/릴레이 대비]` 6.3 아스트라 (`A61`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·릴레이 커리큘럼)** 담당이다. 이번 새 채팅에서는 과제 **`A61`** (`S60 §3.2` 최우선 권고인 `pre_war_countdown` `k=0` 개전 당일 스냅샷 지원 + `king T120` 릴레이/Gate 안전 기본값 정비) 1건만 수행한다.
   - 기준 `main`: `A60`(#192)·`S60`(#193)·`H68` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a61-prewar-k0-and-king-t120-ready`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A61.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - 공개 정보(FoW) 엄수 · 인간 정석 비주입(행동 미저장, 순수 평화 상태 스냅샷만 저장) · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB).
   - **100% 하위 호환**: 기존 `--turns-before-war` 기본값(`"1,4,8"`)·기존 `pw1`/`pw4`/`k*` 스냅샷·**7종 드라이런 SHA-256 (`F/G/H/I`, `T120 b1`, `T120 b1~b5`, `A55 T1`)이 1바이트도 바뀌지 않아야 함**.
   - Ubuntu/Windows CI (`tests/rl`) 100% 통과.
3. 직전 맥락 요약:
   - `B-11` (`b11_t1`)이 128시드 `34/128 (26.6%, +0.1875)` 대기록을 달성했고, `B-11b` (`b11b_t1`)도 풀규칙 `b1~b5`에서 `18/128 (14.1%, +0.1016)`로 `VIC-Classic`을 $p=0.0016$ 압승함!
   - `S60 §3.2`가 `A60`의 `pre_war_countdown`을 512시드 스캔한 결과, 교사가 적 도시를 본 바로 그 턴에 개전하는 경우가 절반을 넘어 **`k=0` (개전하는 턴의 시작: 여전히 `global[24]==0.0` 평화 상태 + 적 도시 이미 시야/기억에 존재!)** 을 허용하면 수확률이 **`prince 10.2% → 30.5%` (3배!), `king 4.7% → 10.2%` (2.2배!)** 로 뛰고 행동 `93`까지의 거리가 0턴으로 단축됨을 규명함!
   - 또한 `S60 §3.1`에서 `king T120 b1` `capture_countdown` (`k16..k48`) 128개 수확에 권장 `--max-seeds 3200` (`k48` 수확률 `6.8%`)이 필요하다고 측정됨.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S60.md` (§3), `docs/submissions/A60.md`, `docs/submissions/H68.md`
   - `rl/relay.py`, `rl/ppo.py`, `rl/run_gate.py`, `tests/rl/test_a60_prewar_countdown.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a61_prewar_k0_and_king.py tests/rl/test_a60_prewar_countdown.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A61.md` 작성 후 `A61: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A61 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 25~45초, `pytest -q -m "not slow" tests/rl` 직렬 약 5~7분.
1. [P0 · `rl/relay.py` · `rl/ppo.py` · `rl/run_gate.py`: `pre_war_countdown` `k=0` 지원 (`S60 §3.2` 최우선 권고)]
   - `pre_war_countdown`에서 `--turns-before-war`에 **`0` (`pw0`, 개전하는 턴의 시작 시점 — `global[24] == 0.0` 평화 상태 + 알려진 외국 주요 도시 ≥ 1인 경우, 또는 해당 턴 첫 도시 결정 직전에 평화 + 적 도시 기억이 충족되는 경우!)** 을 허용하세요(`capture_countdown`은 기존대로 `k >= 1` 엄수!).
   - **주의 (FoW & 시점 정밀도)**: `S60 §3.2`의 30.5% 수확률은 교사가 그 턴 도중(유닛 이동 뒤) 적 도시를 보고 같은 턴 `PH_CITY`에 선전포고하는 경우도 포함할 수 있으니, **`turn` 시작 스냅샷(`T_war - 0`)에서 `global[24] == 0.0`이고 이미 알려진 외국 도시가 있거나(턴 시작 시), 또는 선택 옵션 `--pre-war-any-city` 없이 기본 동작으로 `k=0`이 실제 몇 % 수확되는지 실측**해 `A61.md`에 정확히 기록하세요! (만약 턴 시작에 적 도시가 아직 없으면 `k=0` 시점에 `PH_CITY` 직전 스냅샷 대신 턴 시작 평화 조건으로 수확률을 비교해 가장 깨끗하고 부작용 없는 쪽을 선택하되, 복원된 스냅샷은 반드시 `global[24] == 0.0` 평화 상태 + 행동 미저장이어야 합니다!)
   - `rl/relay.py` `validate()`, `rl/ppo.py` `_inspect_relay_pools()`, `rl/run_gate.py` `--t1-pre-war-k 0`이 모두 `turns_before_war == 0`을 정상 수용·검증하도록 연결하세요.
2. [P0 · `rl/run_gate.py`: `king` 난이도 `gate_t120` 릴레이 `--max-seeds` 자동 보정 (`S60 §3.1` 반영)]
   - `gate_t120`에서 `--difficulty king` (또는 `emperor`/`deity`) 실행 시 `capture_countdown` `max_seeds` 기본값이 `S60 §3.1` 권장치(예: `size=128`일 때 `>= 3200`, 즉 `max(3840, size * 30)` 수준) 이상이 되도록 확인·보강하세요(기존 `prince` 드라이런 CLI 문자열과 7종 SHA-256 100% 불변!).
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a61_prewar_k0_and_king.py`)]
   - ① 실제 `Civ6EraEnv` (`prince b1 T120`)에서 `--target pre_war_countdown --turns-before-war 0,1 --size 2 --jobs 2` 생성·`pw0` 복원 시 `global[24] == 0.0` 확인 + `--jobs 1` vs `2` 바이트 결정론성 검증,
   - ② `pw0` 풀을 `rl/ppo.py` (`--mode conquest_draw_penalty --eval-score-mode draw_penalty --save-best-conquest`)에서 1업데이트 학습·재개 스모크 (`worker_torch=[False]`) + `rl/run_gate.py --t1-pre-war-k 0 --dry-run` 확인,
   - ③ `capture_countdown`의 `k=0` 거부 유지 + **기존 7종 드라이런 SHA-256 100% 불변** 확인.
```
