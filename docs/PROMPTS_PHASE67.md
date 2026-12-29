# 67단계 작업 프롬프트 (docs/PROMPTS_PHASE67.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용 · `H73`)**:
> 1. **`[선행 자동 완료 — B-16b prince+성벽 신기록(10.9%, +0.0781, 성벽 파괴 4승) & S64 "후방 9칸+ 정지 습관" 근본 규명!!]`**:
>    - **`B-16b` (`b16b_conq`, `ckpt-b16`)**가 `prince + --ai-capital-walls` 64시드에서 **`7/64 (10.9%, 생존 96.9%, 피트니스 +0.0781 > 교사 +0.0469, pWarW=4)`** 신기록을 세우고 **`walls_broken_games=5 / walls_broken_wins=4` (80% 전환!)**를 달성했습니다!
>    - **`B-16`** (`king` 128시드)에서는 `b15b_k20`이 **`9/128 (7.0%, 생존 96.1%, 피트니스 +0.0312 > 교사 -0.0312)`**로 `king` 최강 자리를 지켰습니다(`b16_conq`는 `T1` 60→95% 과속 전환으로 `2/128` 퇴화 → `B-17b`에서 `relay 0.65→0.30`으로 교정).
>    - **`S64`(#206) 핵심 돌파 발견**: 투석기가 전선에 못 가는 이유는 투석기나 관측의 문제가 아니라 **전군 공통 "후방 9칸+ 요새화 정지 습관" (같은 거리에서 투석기 88.5% = 전사 89.0% 대기!)** 때문임이 입증되었고, 충성도 이탈 수도 승리도 L2 `✅ 통과` 확정되었습니다.
>    - **PR #205 (`A64` `--require-walled-target` + `tactical_eval` 성벽 승률) · PR #206 (`S64`)** 자동 병합 완료 → 현재 Kaggle에서 **`B-17` (`prince+성벽` 최초 `--require-walled-target` 2단계) ∥ `B-17b` (`king` `--require-walled-target` `k16/k24` + 장거리 `k36/k48` 2단계)** 가동 중!
> 2. **`[67단계 · 2-AI 새 채팅창 병렬 전달 (100% 상호 무충돌 설계, S64 §4 권고 1·2순위 동시 착수)]`**:
>    - **섹션 1 (`A65` · 새 Codex 채팅창 · 병렬 1)**: `S64 §4` 1순위 — **`rl/relay.py` (+ `rl/run_gate.py`)에 공개 "먼 출발(후방 9칸+)" 필터(`--min-rear-unit-dist`, `--min-rear-unit-frac`)** 추가 (병종·보상·마스크 무변경, 오직 공개 알려진 적 수도와 자국 전투 유닛 거리만 검사!).
>    - **섹션 2 (`S65` · 새 Claude Code 채팅창 · 병렬 2)**: `S64 §4` 2순위 — **`sim/t1_anatomy.py`에 거리 구간별 "접근 가능한데 대기한 비율"과 병종별 최소 도달 거리 정식 탑재(완전 읽기 전용)** + `b16b_conq` vs `b15b_k20` 64시드 기준선 실측.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 `intake` 1회 → 감사 → `ship --merge-pr` 1회로 총 2회 승인만으로 전체 마감합니다.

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

## `[67단계 · 병렬 1 · 공개 "먼 출발(후방 9칸+)" 릴레이 필터 (--min-rear-unit-dist / --min-rear-unit-frac)]` 6.3 아스트라 (`A65`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·릴레이 커리큘럼)** 담당이다. 이번 새 채팅에서는 과제 **`A65`** (`S64 §4` 1순위 권고인 공개 **"먼 출발(후방 9칸+)" 릴레이 필터** `--min-rear-unit-dist` / `--min-rear-unit-frac`을 `rl/relay.py`와 `rl/run_gate.py`에 구현하고, `k24`/`k36`/`k48` 수확률을 실측) 1건만 수행한다.
   - 기준 `main`: `A64`(#205)·`S64`(#206)·`H73` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a65-rear-march-relay-filter`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A65.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **공개 정보(FoW) & Anti-Bias 엄수**:
     - 거리는 **오직 출발 스냅샷의 공개 기억 `known_cities`에 등록된 목표 적 수도 좌표**와 **플레이어 본인의 생존 전투 유닛(정찰병·민간인 제외)** 간 헥스 거리(`sim.hexgrid.dist`)만 사용. 안개 속 미발견 도시 좌표 절대 조회 금지!
     - **특정 병종(투석기 등) 필터링 금지** (`S64 §3.3` 입증: 투석기만이 아니라 전사도 9칸+에서 똑같이 89% 정지!).
     - 교사 행동·로짓·승패 저장 금지, 보상·행동 마스크 변경 0건.
   - **100% 하위 호환**: 기본값은 `None`(꺼짐)이며, 미지정 시 기존 풀·체크포인트·**A56 고정 SHA-256 7종 및 A61/A62/A63/A64 드라이런 출력이 1바이트도 바뀌지 않아야 함**.
   - `worker_torch=[False]`, RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB), Ubuntu/Windows CI 100% 통과.
3. 직전 맥락 요약:
   - `A64`(#205) 병합 완료(`--require-walled-target` + `tactical_eval` 성벽 승률 분리 보고).
   - `S64`(#206)가 `b15b_k20`의 투석기 미도달 원인이 병종이나 관측이 아니라 **전군 공통 "9칸 이상 후방 요새화 정지 습관(투석기 88.5% = 전사 89.0%)"** 임을 입증함! 짧은 릴레이(`k8~k24`)가 이미 전선에 도착한 군대에서만 시작하기 때문.
   - 현재 Kaggle에서 `B-17` (`prince+성벽` `--require-walled-target`) ∥ `B-17b` (`king` `--require-walled-target` + `k36/k48`)가 가동 중이며, `B-18`에서 `--require-walled-target --min-rear-unit-dist 9` 조합을 투입할 예정임.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S64.md` (§3·§4 필독), `docs/submissions/A64.md`, `docs/submissions/H73.md`
   - `rl/relay.py`, `rl/run_gate.py`, `tests/rl/test_a64_walled_target_relay.py`, `sim/hexgrid.py` (`dist` 확인용, 수정 금지)
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a65_rear_march_relay.py tests/rl/test_a64_walled_target_relay.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A65.md` 작성 후 `A65: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A65 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 30~50초, 수확률 실측 256시드 약 3~5분, `pytest -q -m "not slow" tests/rl` 직렬 약 5~7분.
1. [P0 · `rl/relay.py` (+ `rl/run_gate.py`): 공개 "먼 출발" 필터 (`--min-rear-unit-dist`, `--min-rear-unit-frac`)]
   - `rl/relay.py` (`capture_countdown`, `siege_contact`, `pre_war_countdown` 대상, 기본 꺼짐)에 아래 두 옵트인 플래그를 추가하세요:
     - `--min-rear-unit-dist <양의 정수>` (예: `9`): 목표 적 수도(공개 `known_cities`에 등록된 좌표 기준! 미발견이면 탈락)로부터 해당 거리 이상 떨어진 플레이어 전투 유닛(민간인·정찰병 제외)의 비율이 `--min-rear-unit-frac` (기본 `0.5`, 범위 `(0, 1]`) 이상이고 전투 유닛이 최소 1기 이상인 스냅샷만 수확합니다.
     - `--require-walled-target`와 자유롭게 동시 조합 가능해야 합니다! (예: `--turns-before-capture 36 --require-walled-target --min-rear-unit-dist 9 --min-rear-unit-frac 0.5`)
     - `--min-rear-unit-frac` 단독 지정(`--min-rear-unit-dist` 미지정) 또는 유효 범위 밖 입력은 `ValueError` / parser error로 거부하세요.
   - `rl/run_gate.py` `gate_t120`에도 `--min-rear-unit-dist` / `--min-rear-unit-frac` 패스스루(활성화 시 경로 접미사 분리, 미지정 시 기존 모든 드라이런 출력 100% 바이트 불변!)를 연결하세요.
2. [P0 · 실제 수확률 실측 (`A65.md` 보고 — `B-18` `--max-seeds` 예산 산정 근거)]
   - 실제 `Civ6EraEnv`에서 `prince b1 --ai-capital-walls` 및 `king b1` 각 256시드(`4700000..4700255`)에 대해 **`k24` / `k36` / `k48`** 에서:
     - ① `--min-rear-unit-dist 9 --min-rear-unit-frac 0.5` 단독 수확률,
     - ② `--require-walled-target` + `--min-rear-unit-dist 9 --min-rear-unit-frac 0.5` 동시 수확률을 실측해 표로 보고하고 `B-18` 권장 `k`·`--max-seeds` 예산을 제시하세요.
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a65_rear_march_relay.py`)]
   - ① 실제 `Civ6EraEnv`에서 `--min-rear-unit-dist 9` 수확 → 복원 시 모든 스냅샷이 공개 `known_cities` 목표 수도 기준 거리 조건을 만족함을 검증 + `--jobs 1` vs `2` 바이트 결정론성 + `rl.ppo` 1업데이트 학습(`worker_torch=[False]`) 통과 확인.
   - ② `--require-walled-target`와의 동시 조합 및 잘못된 인자 거부 확인.
   - ③ **기존 A56 고정 SHA-256 7종 + A61/A62/A63/A64 드라이런 출력 100% 바이트 불변** 회귀 검증.
```

---

## `[67단계 · 병렬 2 · sim/t1_anatomy.py 거리별 행군 대기율 & 병종별 도달 거리 정식 탑재 (읽기 전용)]` Claude (`S65`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S65`** (`S64 §4` 2순위 권고인 **`sim/t1_anatomy.py`에 거리 구간별 "접근 가능한데 대기한 비율"과 병종별 최소 도달 거리 지표를 공식 읽기 전용으로 탑재**하고, `b16b_conq` vs `b15b_k20` 기준선을 실측) 1건만 수행한다.
   - 기준 `main`: `A64`(#205)·`S64`(#206)·`H73` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s65-t1-anatomy-march-wait-metrics`
   - 전담 경로(수정 허용): `sim/t1_anatomy.py`, `tests/sim/test_s65_march_anatomy.py`, `docs/submissions/S65.md`
   - 수정 금지: `sim/env.py`, `sim/world.py`, `data/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **시뮬레이터 규칙·관측·보상·`action_mask`·`data/` 변경 0건** (`git diff origin/main -- sim/env.py sim/world.py data/` 비어 있음 필수!).
   - **`sim/t1_anatomy.py` 완전 읽기 전용 불변성**: `state_hash()` 무변경 검증, `torch` 미임포트 유지, 공개 정보만 집계(좌표/문명 ID 미저장), 기존 `--render-from` 구버전 JSON 하위 호환(`—` 표시로 크래시 없음!).
3. 직전 맥락 요약:
   - `S64`(#206)가 `b15b_k20`의 성벽 공성 병목이 병종 문제가 아니라 **전군 공통 "후방 9칸+ 접근 가능 시 대기(요새화) 습관(3~4칸 39% / 5~8칸 36% / 9~15칸 54% / 16칸+ 59%)"** 임을 입증함!
   - `B-16b` (`b16b_conq`, `ckpt-b16`, SHA-256 `c661a7822f...`)가 `prince + ai_capital_walls`에서 `7/64 (10.9%, +0.0781, walls_broken_wins=4)` 신기록을 세웠고, 현재 `B-17`·`B-17b`가 순수 성벽(`A64`) + 장거리 `k36/k48`로 가동 중임.
   - 앞으로 Kaggle `B-17`/`B-18` 결과를 `sim/t1_anatomy.py` 1회 실행만으로 "9~15칸 대기율이 54% → ≤30%로 줄었는지" 자동 판정할 수 있도록 정식 지표화가 필요함.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S62.md`, `docs/submissions/S64.md` (§3·§4 필독), `docs/submissions/H73.md`
   - `sim/t1_anatomy.py`, `tests/sim/test_s62_capital_walls_and_siege_anatomy.py`, `eval/sync_ckpts.py`
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` · `ruff format --check sim/t1_anatomy.py tests/sim/test_s65_march_anatomy.py` (위반 0건)
   - `git diff origin/main -- sim/env.py sim/world.py data/` 비어 있음 확인
   - 작업 중(반복): `python -m pytest -q -n 2 -m "not slow" tests/sim/test_s65_march_anatomy.py tests/sim/test_s62_capital_walls_and_siege_anatomy.py tests/sim/test_s58_t1_anatomy.py`
   - 제출 직전(1회): `python -m pytest -q -n 2 -m "not slow" tests/sim` (0 failed)
   - `docs/submissions/S65.md` 작성 후 `S65: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S65 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 20~35초, `b16b_conq`/`b15b_k20` 64시드 실측 약 3~5분, `pytest -q -n 2 -m "not slow" tests/sim` 약 2분.
1. [P0 · `sim/t1_anatomy.py`: 거리별 행군 대기율 & 병종별 도달 거리 지표 정식 탑재 (`S64 §4` 2순위)]
   - `T1Collector` / JSON `summary.march` / Markdown 표에 아래 읽기 전용 지표를 추가하세요:
     - ① **거리 구간별 "접근 가능한데 대기(요새화/`PASS`)한 비율"**: 전쟁 중이고 상대 수도를 공개 기억(`known_cities`)으로 알고 있는 단위 결정 중, 합법 이동 중 상대 수도까지의 거리를 줄이는 이동이 1개 이상 존재할 때 대기(`FORTIFY`/`PASS`)를 고른 비율을 4개 거리 구간(`3..4`, `5..8`, `9..15`, `16+`칸)별로 집계 (전체 전투 유닛 기준 + `WARRIOR` / `CATAPULT` 구분 포함!).
     - ② **병종별 최소 도달 거리 & 미이동 비율**: 전쟁을 겪은 `WARRIOR`, `CATAPULT`(트레뷰셋 포함 가능 시 별도/병기), `BATTERING_RAM`/`SIEGE_TOWER`에 대해 전쟁 상대 수도까지 도달한 최소 거리 구간(`≤2`, `3..4`, `5..8`, `9+`칸) 분포 및 "한 번도 이동하지 않은 비율(`never_moved_rate`)".
   - 기존 JSON 키와 값은 바이트 동일하게 유지(새 키 `march`만 추가)하고, 구버전 JSON(`march` 키 없음)에 대한 `--render-from` 하위 호환 및 `state_hash()` 불변성을 보장하세요.
2. [P1 · 단위·불변성 테스트 (`tests/sim/test_s65_march_anatomy.py`) + 기준선 실측 (`S65.md`)]
   - ① `state_hash()` 무변경, `S64 §3.3` 수치 재현 정합성 검증, 구버전 JSON `--render-from` 호환성 테스트.
   - ② `S65.md`에 `b16b_conq.pt` (`ckpt-b16`) vs `b15b_k20.pt` (`ckpt-b15`) vs `VICClassicConquestPolicy`의 **`prince + ai_capital_walls` (64시드)** 및 **`king b1` (64시드)** 행군 대기율·도달 거리 표를 기록해 `B-17`/`B-18` 비교 기준선을 확정하세요.
```
