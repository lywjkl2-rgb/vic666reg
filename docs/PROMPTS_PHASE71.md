# 71단계 업무 지시 프롬프트 (`docs/PROMPTS_PHASE71.md`) — `S69` (Claude) ∥ `A69` (6.3 아스트라)

> **작성 기준**: `H77` 완료 (`S68` #217 · `A68` #218 · `H77` 자동 병합 후 최신 `main`, `B-20`/`B-20b` `draw_penalty=-0.75` 가설 기각 확정, `CONTRACT v0.7 §9` 승인, Kaggle `B-21` ∥ `B-21b` 커밋 SHA 고정 가동 중)  
> **실행 순서 (`multi-order-sequencing`)**:
> 1. **`[1단계 · 지금 전달 · 병렬 가능]`**: **`S69` (Claude, `sim/`)** 와 **`A69` (6.3 아스트라, `rl/`)** 는 수정 디렉터리가 100% 분리되어 있고 둘 다 최신 `main`(`H77` 병합 후) 기준이므로 **새 Claude 채팅창과 새 Codex 채팅창에서 동시에 시작**합니다. *(의존성 참고: `S69`가 구현하는 `ai_capital_wall_overflow_cap`의 RL CLI 패스스루는 `S69` 병합 후 후속 `A70`에서 연결하므로 `A69`와 충돌하지 않습니다.)*
> 2. **`[2단계 · 1단계 + Kaggle B-21/B-21b 완료 후 · 순차]`**: **Gemini (`H78`)** 가 `S69`·`A69` PR 감사·병합 + `B-21`/`B-21b` 회수 분석 후 `B-22` (공성 전용 후방 커리큘럼 / `king` 돌파)를 투입합니다.

---

## `[1단계 · 지금 전달 · 병렬 1]` Claude (`S69`) — 새 Claude 채팅창 (1회 복붙)

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude (`S69`)** 담당이다. 브랜치 `s69-wall-overflow-cap-and-siege-diag-b17`, 최신 `origin/main` (`H77` 병합 직후: `git checkout main && git pull origin main`) 기준. 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, `docs/submissions/S69.md`만 수정(`rl/`, `eval/`, `docs/CONTRACT_*.md`, `AGENTS.md` 수정 금지).
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수, 인간 정석 비주입, `sim/` 내 `torch`/`rl` 미임포트(체크포인트 CLI 인자 시에만 지연 임포트), RTX 3050 예산, **기본값 100% 하위 호환**(`ai_capital_wall_overflow_cap=False` 기본 시 `state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시·기존 `sim/t1_anatomy.py` 출력 바이트 100% 불변).
3. 직전 맥락 요약: `S68`(#217)에서 `b16b_conq` 투석기 미이동 주원인이 길이 열렸을 때 `FORTIFY 82.7%`(망치 51/51·공성탑 29/29 100% 미이동)임과, `king` AI 수도 성벽 14.5%(64/442)가 무제한 `overflow`로 1턴 완성됨을 규명했습니다. `H77`이 `B-20`/`B-20b`에서 보상 압박(`dp=-0.75`) 단독 해법 기각을 확정하고 `CONTRACT v0.7 §9` (`ai_capital_wall_overflow_cap`)을 승인했습니다. 현재 Kaggle `B-21`(자체 vs 교사 릴레이) ∥ `B-21b`(성벽 근접 `k16` vs 후방 `k24`)가 가동 중입니다.
4. 필독 최소 파일 목록: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6~§9), `sim/env.py` (`V06_DEFAULTS`), `sim/world.py` (`ai_capital_walls` 및 `ai_noncapital_walls` `S43 §1.2` overflow 상한부), `sim/t1_anatomy.py`, `docs/submissions/S68.md`. (저장소 전체 탐색 금지)
5. 완료·제출 규칙: L1 검증(`ruff check sim tests/sim`, `ruff format --check sim tests/sim`, `pytest -m "not slow" -n 4 tests/sim` [노트북 `-n 2`]) 통과 → `docs/submissions/S69.md` 작성 → `S69: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

[본 지시 — S69 구현 및 읽기 전용 해부 요구사항]
- P5 예상 소요·권장 `--jobs`: 구현 + L1 시험 약 5~7분(`pytest -n 4` / 노트북 `-n 2`), 64판 민감도 + `b17_s1`/`b15b_k20` `siege_diag` 해부 약 5~7분(`--jobs 4`), 총 ~13분.
1. [P0 · `CONTRACT v0.7 §9` 옵트인 `ai_capital_wall_overflow_cap` 구현 (`sim/env.py`, `sim/world.py`, `sim/t1_anatomy.py`)]
   - `sim/env.py` `V06_DEFAULTS["ai_capital_wall_overflow_cap"] = False` 추가 (`ancient` 단계에서 `True` 거부, `False` 시 스냅샷/`state_hash()` 100% 무흔적·하위 호환, `True` 시에만 `env.v06` 및 스냅샷/`state_hash()` 반영).
   - `sim/world.py`: `ai_capital_wall_overflow_cap=True`일 때 AI 주요 문명 수도가 성벽을 착공하는 시점의 이월 생산력(`overflow`)을 기존 `ai_noncapital_walls` (`S43 §1.2`)와 동일하게 **최대 1턴 생산력**으로 상한 제한하세요.
   - `sim/t1_anatomy.py`: `--rules-on ai_capital_wall_overflow_cap` 지원 추가.
   - **64판 OFF vs ON 실측 (`210000..210063`, `king b1` 및 `prince + ai_capital_walls`, `v0.4` 레이아웃 통일)**:
     - 교사 `VIC-Classic-Conquest`와 `b16b_conq` (`ckpt-b16`) 기준으로 `king` 1턴 완성 성벽 수가 `64/442 (14.5%) → 0%`로 해소되는지, 완성 턴 분포(최소/중앙/p90)와 승패가 얼마나 달라지는지 보고하세요.
2. [P0 · `b17_s1` (성벽 전술 전문가) & `b15b_k20` (`king` 챔피언) `S68 siege_diag` 64판 해부 (읽기 전용)]
   - `eval.sync_ckpts pull`로 `ckpt-b17/b17_s1.pt`와 `ckpt-b15/b15b_k20.pt`를 받아 `sim/t1_anatomy.py` (`210000..210063`, 64판, `--jobs 4`)로 아래를 측정해 `S68`의 `b16b_conq`와 나란히 비교하세요:
     - `prince + ai_capital_walls`: `b17_s1` (vs `b16b_conq` · 교사) — 성벽 `k16`에서 `62.5%`를 찍는 `b17_s1`은 과연 투석기/망치/공성탑의 `open_actions.FORTIFY`를 깼는가, 아니면 `b17_s1`조차 전방 배치된 투석기만 쏘고 후방 공성은 `FORTIFY`하는가?
     - `king b1`: `b15b_k20` (vs `b16b_conq` · 교사) — `king` 챔피언의 투석기·망치·공성탑 `open_actions.FORTIFY`와 `reached_front` 비교.
3. [P1 · 단위·회귀 시험 (`tests/sim/test_s69_wall_overflow_cap.py`) & `docs/submissions/S69.md`]
   - 기본 `False` 시 `state_hash()`·`deity 90/90`·기존 `b1`/`b5` 해시 100% 불변, `ancient` 거부, `True` 시 수도 성벽 1턴 완성 차단 및 스냅샷 저장/복원 일치 확인.
   - `docs/submissions/S69.md`에 5종 판정 용어(`✅/❌/⚠️/⬜/🔄`) 표로 OFF vs ON 결과, `b17_s1`/`b15b_k20` `siege_diag` 비교, L1 결과를 간결히 보고하세요.
```

---

## `[1단계 · 지금 전달 · 병렬 2]` 6.3 아스트라 (`A69`) — 새 Codex 채팅창 (1회 복붙)

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라 (`A69`)** 담당이다. 브랜치 `a69-rear-siege-relay-filter`, 최신 `origin/main` (`H77` 병합 직후: `git checkout main && git pull origin main`) 기준. 전담 디렉터리 `rl/`, `tests/rl/`, `docs/submissions/A69.md`만 수정(`sim/`, `data/`, `tests/sim/`, `eval/`, `docs/CONTRACT_*.md`, `AGENTS.md` 수정 금지).
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수(기억된 외국 수도 `known_cities` + 아군 유닛만 참조), 인간 정석 비주입(행동 미저장·보상/마스크 무변경), `worker_torch=[False]` 엄수, RTX 3050 예산(VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB), **기본값 100% 하위 호환**(기존 13종 드라이런 SHA-256 + `A68` 자체 릴레이/MAP-Elites 동작·기존 교사 릴레이 스냅샷 바이트 100% 불변).
3. 직전 맥락 요약: `A68`(#218)과 `S68`(#217)이 병합 완료됐습니다. `S68`에서 `b16b_conq` 투석기 미이동 주원인이 길막(23%)이 아닌 **정책의 `FORTIFY 82.7%` 고착**(망치 51/51·공성탑 29/29 100% 미이동)임이 확정됐고, `B-20`/`B-20b`에서 보상 압박(`dp=-0.75`) 단독 해법이 기각됐습니다. 기존 `--min-rear-unit-dist 9` 필터는 전사(판당 32기) 비중이 압도적이라 **후방에 공성/지원 유닛이 실제로 있는 출발점**을 보장하지 못합니다(`S68 §4 #1` 최우선 권고). 현재 Kaggle `B-21`(자체 vs 교사 릴레이) ∥ `B-21b`(성벽 근접 `k16` vs 일반 후방 `k24`)가 가동 중입니다.
4. 필독 최소 파일 목록: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6~§8), `rl/relay.py` (`rear_start`, `walled_target`, `_play`, `generate`, CLI), `rl/tactical_eval.py` (`rear_start` 분기), `docs/submissions/S68.md`, `docs/submissions/A68.md`. (저장소 전체 탐색 금지)
5. 완료·제출 규칙: L1 검증(`ruff check rl tests/rl`, `ruff format --check rl tests/rl`, `python -m pytest -q -m "not slow" tests/rl` 직렬 1회, 13종 드라이런 SHA-256 무변경 확인) 통과 → `docs/submissions/A69.md` 작성 → `A69: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

[본 지시 — A69 구현 및 수확률 실측 요구사항]
- P5 예상 소요·권장 `--jobs`: 구현 + 집중 시험 ~5분, 512시드 수확률·전술 실측 ~5분(`--jobs 4` 교사 / 부모 1코어 자체), `tests/rl` 직렬 전체 1회 ~15~18분, 총 ~28분.
1. [P0 · `rl/relay.py` 공성·지원 유닛 전용 후방 출발 필터 `--min-rear-siege-dist` (`S68 §4 #1` 구현)]
   - 선택적 CLI/API 옵션 `--min-rear-siege-dist <int>` (기본 `None`, 허용 `>= 1`, `capture_countdown` / `siege_contact` / `pre_war_countdown`에서 사용 가능; `era`에서는 거부)를 추가하세요.
   - 필터 판정 함수 `rear_siege_start(snap, cid, world, distance)`:
     - **공개 정보(FoW) 엄수**: `snap["known_cities"]`에서 선택된 외국 주요 수도 `cid`와 플레이어 살아있는(`hp > 0`) 공성·지원 유닛(`CATAPULT`, `TREBUCHET`, `BATTERING_RAM`, `SIEGE_TOWER`)만 검사해, **해당 공성·지원 유닛이 최소 1기 이상 존재하고 그중 1기 이상이 목표 수도로부터 헥스 거리 `>= distance`** 일 때 `True`를 반환하세요.
     - 기존 `--require-walled-target` 및 `--min-rear-unit-dist`와 자유롭게 조합 가능해야 하며, 기본값 `None`일 때 기존 스냅샷·바이트 결정론성·13종 드라이런 SHA-256이 1바이트도 변하지 않아야 합니다.
     - `max_seeds` 자동 기본값도 희소 필터(`min_rear_siege_dist is not None`)에 안전하게 대응하도록 설정하세요(기존 기본값 분기 불변).
2. [P0 · `rl/tactical_eval.py` 공성 후방 출발점 분기 집계 (`--min-rear-siege-dist`)]
   - `rl/tactical_eval.py`에 선택적 `--min-rear-siege-dist <int>` (기본 `None`)를 추가해, 지정 시 JSON/요약에 `rear_siege` (후방 공성 유닛 보유 시작) vs `non_rear_siege` 승률 분기를 함께 보고하세요(기본 `None` 시 기존 출력 100% 불변).
3. [P0 · `rear_siege` 수확률 & 전술 비교 실측 (`prince + ai_capital_walls`, `seed-start 6150000`, 최대 512시드 한도!)]
   - **시간 엄수**: 512시드 상한을 넘기지 말고(미달 시 확보된 건수와 히트율 분모 512를 그대로 정직하게 보고!), 아래 2가지를 측정하세요:
     - ① 교사(`conquest`, `--jobs 4`)로 `k16` 및 `k24`에서 `--require-walled-target --min-rear-siege-dist 5` vs `9`의 512시드 수확률(확보 건수/512) 측정 → `B-22`에서 쓸 적정 거리(`5` vs `9`)와 `max_seeds` 권장치 산출.
     - ② 자체(`b16b_conq`, `ckpt-b16`, `--checkpoint-eval-policy greedy`)로 256시드(`6150000..6150255`)에서 `k16` + `--min-rear-siege-dist 5` (성벽 필터 OFF/ON) 수확률 측정.
     - ③ ①에서 확보된 교사 성벽 `rear_siege` 풀(최대 16건)에서 `conquest` vs `b16b_conq` vs `b17_s1` (`ckpt-b17`)의 `rl.tactical_eval` 승률 비교!
4. [P1 · 단위·통합 시험 (`tests/rl/test_a69_rear_siege_relay.py`) & `docs/submissions/A69.md`]
   - `rear_siege_start` 단위 경계 검증(전사만 후방이면 `False`, 투석기/망치/공성탑 후방이면 `True`, 미발견 수도 `False`), `--jobs 1` vs `2` 바이트 결정론성 + `worker_torch=[False]`, `tactical_eval --min-rear-siege-dist` 분기 출력, 기존 13종 드라이런 SHA-256 100% 불변 확인.
   - `docs/submissions/A69.md`에 5종 판정 용어 표로 구현·수확률·전술 비교·`B-22` 권장 설정·L1 결과를 간결히 보고하세요.
```
