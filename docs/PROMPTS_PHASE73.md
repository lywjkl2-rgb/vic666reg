# 73단계 업무 지시 프롬프트 (`docs/PROMPTS_PHASE73.md`) — `S71` (Claude) ∥ `A71` (6.3 아스트라)

> **작성 기준**: `H79` 완료 (`A70` #223 · `S70` #224 · `H79` 자동 병합 후 최신 `main`, `B-22 rsiege16` 독립 `k16 62.5%`·투석기 `FORTIFY 39.0%` 돌파 및 `B-22b` `b16b_conq` `king` 최적 부모 확정, Kaggle `B-23` ∥ `B-23b` 커밋 SHA 고정 가동 중)  
> **실행 순서 (`multi-order-sequencing`)**:
> 1. **`[1단계 · 지금 전달 · 병렬 가능]`**: **`S71` (Claude, `sim/`)** 와 **`A71` (6.3 아스트라, `rl/`)** 는 수정 디렉터리가 100% 분리되어 있고, `A71`이 활용할 `ai_capital_wall_overflow_cap`과 `S71`이 활용할 `--pool-file`이 모두 `main`에 병합 완료되었으므로 **새 Claude 채팅창과 새 Codex 채팅창에서 동시에 시작**합니다.
> 2. **`[2단계 · 1단계 + Kaggle B-23/B-23b 완료 후 · 순차]`**: **Gemini (`H80`)** 가 `S71`·`A71` PR 감사·병합 + `B-23`/`B-23b` 회수 분석 후, `S71`의 지원 공성 유닛 감사 결과(필요 시 `CONTRACT v0.7 §10`)와 `A71`의 고속 자체 릴레이를 결합해 `B-24`를 설계합니다.

---

## `[1단계 · 지금 전달 · 병렬 1]` Claude (`S71`) — 새 Claude 채팅창 (1회 복붙)

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude (`S71`)** 담당이다. 브랜치 `s71-support-siege-audit-and-city-ranged`, 최신 `origin/main` (`H79` 병합 직후: `git checkout main && git pull origin main`) 기준. 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, `docs/submissions/S71.md`만 수정(`rl/`, `eval/`, `docs/CONTRACT_*.md`, `AGENTS.md` 수정 금지).
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수, 인간 정석 비주입, `sim/` 내 `torch`/`rl` 미임포트(체크포인트 CLI 인자 시에만 지연 임포트), RTX 3050 예산, **이번 과제는 순수 읽기 전용 감사(규칙·관측·마스크 변경 0건!)** — `sim/env.py`·`sim/world.py`·`data/`는 한 줄도 수정하지 마세요! (규칙/관측 개선이 필요하면 `docs/submissions/S71.md` 변경 제안 섹션에 `CONTRACT v0.7 §10` 후보로만 제안)
3. 직전 맥락 요약: `S70`(#224) 권고대로 `B-23b`부터 `king`에 `--ai-capital-wall-overflow-cap` ON이 투입됐습니다. 한편 `B-21b`·`B-22`·`B-22b`에서 **투석기 `open_actions.FORTIFY`는 `82.7%→39.0%`까지 깨졌는데, 망치(`BATTERING_RAM`)와 공성탑(`SIEGE_TOWER`)만 모든 T1 모델에서 `100.0% FORTIFY`** 로 고착된 반면 `b17_s1`만 독립 `k16`에서 망치 `FORTIFY 36.0%`를 깼습니다. 그 구조적 원인과 `S68 §2.1` 이월 항목(도시 원거리 포격 위력)을 규명합니다.
4. 필독 최소 파일 목록: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§8~§9), `sim/env.py`, `sim/world.py`, `sim/t1_anatomy.py`, `data/units.json`, `docs/submissions/S68.md`, `docs/submissions/S70.md`, `docs/submissions/H79.md`. (저장소 전체 탐색 금지)
5. 완료·제출 규칙: L1 검증(`ruff check sim tests/sim`, 수정/신규 파일 `ruff format --check`, `pytest -m "not slow" -n 4 tests/sim` [노트북 `-n 2`]) 통과 → `docs/submissions/S71.md` 작성 → `S71: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

[본 지시 — S71 읽기 전용 근본 원인 감사 요구사항]
- P5 예상 소요·권장 `--jobs`: 코드 감사 + `S70 --pool-file` 측정(`king` 14건 + `prince` 32건, `--jobs 4`, ~5분) + 도시 원거리 위력 민감도 읽기 전용 측정(~5분) + L1 시험(~5분), 총 ~20~25분.
1. [P0 · 지원 공성 유닛(`BATTERING_RAM`/`SIEGE_TOWER`) 100% `FORTIFY` 근본 원인 정밀 감사 (읽기 전용!)]
   - `sim/env.py`, `sim/world.py`, `data/units.json`을 정밀 감사해 아래 5가지를 코드 근거(파일·함수·줄 번호)와 실측으로 답하세요:
     1) **관측 표현(`obs`)**: `nearest_14_10` 16열/18열 유닛 행에서 `BATTERING_RAM`/`SIEGE_TOWER`가 `CATAPULT`·`WARRIOR`·`SCOUT`와 어떤 열 값으로 구별되는가? (예: `unit_type`, `combat=0`, `ranged=0`, 지원 유닛 전용 표시 유무)
     2) **행동 공간 및 합법 마스크(`legal_action_mask`)**: 망치·공성탑이 활성 유닛일 때 어떤 행동이 합법인가? (특히 ① `A_FORTIFY`가 합법인지, 문명 6 원작에서 지원 유닛이 요새화/수비할 수 있는지, ② **아군 근접 전투 유닛과 같은 타일에 겹치기/호위(escort) 이동**이 현재 `sim/world.py`에서 허용되는지 차단되는지!)
     3) **전투·성벽 지원 판정**: 현재 `sim/world.py`에서 망치·공성탑의 성벽 지원 효과가 정확히 어떤 거리/위치 조건(인접 타일 vs 동일 타일)에서 발동하는가?
     4) **보상·셰이핑(`shaping`) 신호**: 망치·공성탑이 적 성벽 도시 쪽으로 전진하거나 인접했을 때 PPO `shaping_coef=0.05`가 주는 즉각 보상이 0인지 양수인지(투석기/전사의 공격·피해 셰이핑과 비교)!
     5) **왜 `b17_s1`만 `k16`에서 망치를 움직였는가?**: `S70`의 `sim/t1_anatomy.py --pool-file`로 ① `prince+성벽` 독립 `k16` (`5950000`, 32건)과 ② `A70`의 `king` `rear_siege` `k16` (`6250000`, 14건, `A70.md` 명령 그대로 재현)에서 `conquest`, `b15b_k20` (`ckpt-b15`), `b16b_conq` (`ckpt-b16`), `b17_s1` (`ckpt-b17`)을 실행해 망치·투석기의 `open_actions.FORTIFY`·`own_blocked`·전방 도달·성벽 피해 몫을 비교하세요. *(공식 Release `ckpt-b15`/`ckpt-b16`/`ckpt-b17`만 사용!)*
   - 위 감사 결과 문명 6 공개 규칙과의 불일치(예: 지원 유닛 타일 겹치기/호위, 지원 유닛 `FORTIFY` 합법성, 공개 관측 열 등)가 있으면 **코드는 고치지 말고** `docs/submissions/S71.md` §변경 제안에 `CONTRACT v0.7 §10` 후보로 명확히 제시하세요.
2. [P0 · `S68 §2.1` 이월 감사: 도시 원거리 포격 위력(도시 전투력 vs 문명 최강 원거리 유닛)]
   - `sim/world.py`에서 성벽 있는 AI/플레이어 도시의 원거리 포격 위력이 현재 어떻게 계산되는지 공개 문명백과/CivFanatics 기준(문명이 생산한 최강 원거리 유닛 위력 기반)과 대조하세요.
   - 규칙을 바꾸지 않은 상태에서, `prince+성벽` 및 `king` (`210000..210063`, 64판) 기록을 바탕으로 실제 고대~중세(T1~T120) 구간에서 두 공식 간 위력 격차(예: 궁수 25/석궁병 40 vs 성벽 도시 전투력)가 얼마나 발생하는지 정량 추정하고, `CONTRACT v0.7` 옵트인 보정이 필요한지 유지로 충분한지 권고하세요.
3. [P1 · 진단 단위 시험(`tests/sim/test_s71_support_siege_audit.py`) & `docs/submissions/S71.md`]
   - 현재 `sim/`의 `BATTERING_RAM`/`SIEGE_TOWER` 관측 행, 합법 마스크, 아군 타일 겹치기/성벽 지원 발동 조건을 문서화하는 읽기 전용 회귀 시험을 추가하세요(`sim/env.py`·`sim/world.py`·`data/` 무변경!).
   - `docs/submissions/S71.md`에 5종 판정 용어(`✅/❌/⚠️/⬜/🔄`) 표로 감사 결과, `king` `--pool-file` 해부표, 도시 원거리 위력 감사, `CONTRACT v0.7 §10` 후보 권고, L1 결과를 간결히 보고하세요.
```

---

## `[1단계 · 지금 전달 · 병렬 2]` 6.3 아스트라 (`A71`) — 새 Codex 채팅창 (1회 복붙)

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라 (`A71`)** 담당이다. 브랜치 `a71-fast-self-relay-and-king-self-yield`, 최신 `origin/main` (`H79` 병합 직후: `git checkout main && git pull origin main`) 기준. 전담 디렉터리 `rl/`, `tests/rl/`, `docs/submissions/A71.md`만 수정(`sim/`, `data/`, `tests/sim/`, `eval/`, `docs/CONTRACT_*.md`, `AGENTS.md` 수정 금지).
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수, 인간 정석 비주입(행동 미저장·보상/마스크 무변경), **`worker_torch=[False]` 엄수**, RTX 3050 예산(VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB), **기본값 100% 하위 호환**(기존 13종 드라이런 SHA-256 + `--jobs 1` 체크포인트 릴레이 및 교사 릴레이 스냅샷 바이트 100% 불변).
3. 직전 맥락 요약: `A70`(#223)과 `S70`(#224)가 모두 `main`에 병합됐고, 현재 Kaggle `B-23`(`prince+성벽` `rsiege` + 자체 `b16b` 50% 혼합 + `--eval-seeds 128`) ∥ `B-23b`(`king` `--ai-capital-wall-overflow-cap` ON + `rsiege12`)가 가동 중입니다. 그런데 `B-21`에서 자체 릴레이(`--checkpoint`) 32건 수집에 단일 프로세스로 103.7분이 걸려 향후 `B-24` 반복 자체 릴레이 및 `king` 자체 혼합의 병목이 되고 있습니다. 이번 `A71`에서 자체 릴레이를 멀티워커 배치 추론으로 고속화하고 `king overflow_cap=ON` 자체 수확률을 실측합니다.
4. 필독 최소 파일 목록: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§7~§9), `rl/relay.py`, `rl/ppo.py` (`EvaluationPool` 구간), `rl/eval_compare.py`, `docs/submissions/A68.md`, `docs/submissions/A70.md`, `docs/submissions/S70.md`. (저장소 전체 탐색 금지)
5. 완료·제출 규칙: L1 검증(`ruff check rl tests/rl`, `ruff format --check rl tests/rl`, `python -m pytest -q -m "not slow" tests/rl` 직렬 1회, 13종 드라이런 SHA-256 무변경 확인) 통과 → `docs/submissions/A71.md` 작성 → `A71: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

[본 지시 — A71 자체 릴레이 고속화 및 king 수확률 실측 요구사항]
- P5 예상 소요·권장 `--jobs`: 구현 + 집중 시험 ~8분, 속도 벤치마크 & `king overflow_cap=ON` 512시드 실측(`--jobs 4`) ~8~12분, `tests/rl` 직렬 전체 1회 ~15~20분, 총 ~35분.
1. [P0 · `rl/relay.py --checkpoint` 멀티워커 배치 추론 고속화 (`worker_torch=[False]` 엄수!)]
   - 현재 `rl/relay.py`는 `--checkpoint` 지정 시 `--jobs > 1`이어도 부모 단일 프로세스에서 순차 실행해 `B-21` 32건 수집에 103.7분이 걸렸습니다.
   - `rl/ppo.py`의 `EvaluationPool`과 동일한 **부모 프로세스 배치 추론 + `N`개 서브프로세스 시뮬레이터 워커(`worker_torch=[False]`)** 구조로 `rl/relay.py --checkpoint --jobs N`을 고속화하세요!
   - **결정론적 시드 순서 보장**: 워커가 병렬 완료되더라도 최종 JSONL 스냅샷은 반드시 `seed` 오름차순으로 정렬·절단(`--size` 도달 시 시드 순서 기준 앞 N건)하여 재현성을 보장하세요.
   - **하위 호환·메모리 엄수**: `--jobs 1`일 때는 기존 코드와 **바이트 100% 동일**해야 하고, 교사(`--policies conquest`) 경로·기존 13종 드라이런 SHA-256도 100% 불변이어야 합니다. 워커 프로세스에서 `torch`가 절대 임포트되지 않음을 단위 시험(`worker_torch=[False]`)으로 증명하세요!
   - **속도·메모리 실측**: `prince+성벽` `b16b_conq` (`ckpt-b16`, `seed-start 6350000`, 32시드 또는 `size=4`)에서 `--jobs 1` vs `--jobs 4` 소요 시간(배속), 최대 RSS, 결과 일치도(배치 크기 차이로 인한 `1e-7` 동점 분기 여부 포함, `S70 §2.3` 참고)를 표로 보고하세요.
2. [P0 · `king b1 + --ai-capital-wall-overflow-cap` ON 자체(`b16b_conq`) vs 교사(`conquest`) 수확률 실측 (`seed-start 6350000`, 최대 512시드 한도!)]
   - **시간 엄수**: 512시드 상한을 넘기지 말고, `king b1` + `--ai-capital-wall-overflow-cap` ON (`--stage medieval --max-turns 120 --difficulty king --continue-after-capital --victory-capitals 1 --conquest-edge-fixes --rome-capture-effects --ai-capital-wall-overflow-cap`, `--jobs 4`)에서 아래를 측정하세요:
     - ① 교사(`conquest`, 512시드): `k16` `--require-walled-target --min-rear-siege-dist 5` 수확률 (`A70` OFF `14/512 = 2.73%`와 비교)
     - ② **자체(`b16b_conq` greedy, 신규 고속 `--jobs 4`, 512시드)**: `k16` 일반 수확률 및 `--require-walled-target` 수확률, 소요 시간, 최대 RSS → **`B-24` `king` 자체 혼합(50% `rsiege` + 50% self) 실현 가능성 및 권장 `--size`/`--max-seeds`** 제시! *(공식 Release `ckpt-b16`만 사용!)*
3. [P1 · `S70 §5 #4` 후속: `rl/eval_compare.py` 평가 배치/워커 메타데이터 기록]
   - `rl/eval_compare.py` JSON 출력 최상위 메타데이터에 `eval_jobs` (정수)를 추가 기록해 도구 간 1판 동점 비교(`S70 §2.3`) 시 추론 배치 조건을 추적할 수 있게 하세요(기존 키·값 무변경, 완전 하위 호환).
4. [P1 · 단위 시험(`tests/rl/test_a71_fast_self_relay.py`) & `docs/submissions/A71.md`]
   - `--checkpoint --jobs 2`에서 `worker_torch=[False]`, 시드 오름차순 결정론성, `--jobs 1` 바이트 불변, `eval_compare` `eval_jobs` 기록, 13종 드라이런 SHA-256 100% 불변 확인.
   - `docs/submissions/A71.md`에 5종 판정 용어 표로 고속화 배속·RSS·`king overflow_cap=ON` 자체/교사 수확률·`B-24` 권고·L1 결과를 간결히 보고하세요.
```
