# 68단계 업무 지시 프롬프트 (`docs/PROMPTS_PHASE68.md`) — `S66` (Claude) ∥ `A66` (6.3 아스트라)

> **작성 기준**: `H74` 완료 (`A65` #208 · `S65` #209 · `H74` 자동 병합 후 최신 `main`, `ckpt-b17` 동기화 완료, Kaggle `B-18` ∥ `B-18b` 가동 중)  
> **실행 방식**: `S66`과 `A66`은 수정 경로(`sim/` vs `rl/`)가 100% 분리되어 **새 Claude 채팅창과 새 Codex 채팅창에서 완전 병렬 실행**합니다. (`AGENTS.md §4.5` 1과제 = 1새 채팅 원칙 준수)

---

## 1. Claude (`S66`) — 새 채팅용 프롬프트

### `[인수인계 프롬프트 — 새 채팅용]`
1. **역할·범위**: Claude (`S66`), 브랜치 `s66-siege-no-move-fire-and-b17-audit`, 최신 `origin/main` (`H74` 병합 직후) 기준. 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, `docs/submissions/S66.md`만 수정(`rl/`, `eval/`, `docs/CONTRACT_*.md` 수정 금지).
2. **절대 원칙·제약 요약**: 공개 정보(FoW) 엄수, 인간 정석 비주입, `sim/` 내 `torch`/`rl` 미임포트(체크포인트 CLI 인자 시에만 지연 임포트), RTX 3050 예산, **기본값(`siege_no_move_and_fire=False`) 100% 하위 호환**(`state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시 바이트 불변).
3. **직전 맥락 요약**: `S65`(#209)에서 `sim/t1_anatomy.py`에 `summary.march.wait`/`reach`를 탑재하고 `b16b_conq`(`9~15칸` 대기 `57.1%`)·`b15b_k20`(`53.8%`) 기준선을 확정했습니다. `B-17` S1(`b17_s1`, `ckpt-b17`)은 순수 성벽 `k16`에서 **`14/16 (87.5%)`**·원거리 대기 `-31.8%p`를 돌파했으나 `T1`에서 정찰·선전포고를 망각해 `1/64`에 그쳤습니다. L3 실전 투입 전 마지막 L2 규칙 갭인 `siege_no_move_and_fire`가 `docs/CONTRACT_v0.7.md §7`로 승인되었습니다.
4. **필독 최소 파일 목록**: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6~§7), `sim/world.py` (`ranged_targets`, `it_bombard`, `mp` 갱신/스냅샷), `sim/env.py` (`V06_DEFAULTS`, `_NOT_STATE_CONFIG`), `sim/t1_anatomy.py` (`--rules-on`), `docs/submissions/S65.md`. (저장소 전체 탐색 금지)
5. **완료·제출 규칙**: L1 검증(`ruff check sim tests/sim`, `ruff format --check`, `pytest -m "not slow" -n 4 tests/sim` [노트북 `-n 2`]) 통과 → `docs/submissions/S66.md` 작성 → `S66: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

### 본 지시 (`S66`)
> **P5 예상 소요·권장 `--jobs`**: 구현 + L1 테스트 약 5~7분(`pytest -n 4` / 노트북 `-n 2`), 체크포인트 64판 × 3종 해부 약 7~8분(`--jobs 4`), 총 ~15분.

1. **`CONTRACT v0.7 §7` `siege_no_move_and_fire: bool = False` 구현 (`sim/world.py`, `sim/env.py`, `sim/t1_anatomy.py`, `tests/sim/`)**:
   - `sim/env.py` `V06_DEFAULTS["siege_no_move_and_fire"] = False` 추가 (`ai_capital_walls`와 동일한 opt-in 규칙 패턴, `_NOT_STATE_CONFIG`에 넣지 않되 기본값 `False`일 때 기존 스냅샷·`state_hash()`·`deity 90/90` 지문 100% 바이트 불변 유지).
   - `sim/world.py`: `ranged_targets(u)`에서 `siege_no_move_and_fire`가 `True`이고 `self.it_bombard[ut]`가 `True`(`CATAPULT`, `TREBUCHET`)인 유닛이 **해당 턴에 이동했다면**(`u["mp"] < self.it_mp[ut]` 또는 유닛별 `moved_this_turn` 플래그 — 실제 `mp` 소모·복구·도로/보너스 이동력 경로를 코드로 확인해 빈틈없이 일치시킬 것) `[]`를 반환해 `A_RANGED` 사격을 차단합니다.
   - 플레이어와 AI 주요 문명·도시국가·야만인 공성 유닛 모두 `ranged_targets(u)`를 통해 동일 규칙을 공정하게 적용받도록 확인하세요. 일반 원거리(`SLINGER`, `ARCHER`, `CROSSBOWMAN`)는 영향받지 않아야 합니다.
   - `sim/t1_anatomy.py`의 `--rules-on siege_no_move_and_fire`가 정상 동작하는지 확인하세요(필요 시 `V06_DEFAULTS` 연동).
   - `tests/sim/test_s66_siege_no_move_fire.py`:
     - 기본값(`False`) 시 투석기/트레뷰셋 이동 후 사격 허용 및 기존 `state_hash()`·스냅샷 바이트 동일성 검증.
     - 옵트인(`True`) 시 투석기/트레뷰셋이 미이동 상태에서는 사격 합법, 1칸 이동 후에는 `A_RANGED` 전 비트 `False` 차단, 다음 턴 시작 시 다시 사격 합법, 궁수/석궁병은 이동 후에도 사격 합법, 스냅샷 저장/복원 후에도 같은 턴 이동 여부가 정확히 보존됨을 검증.
2. **읽기 전용 `S65` 행군 해부 (`b17_s1` · `b17_s2_conq` · `b17b_s2_conq`) + `siege_no_move_and_fire` L2 영향 교사/챔피언 32판 점검**:
   - `python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1,b17_s2_conq,b17b_s2_conq --dest runs/synced_ckpts` (및 `ckpt-b16` `b16b_conq`)로 가중치를 받은 뒤:
     - `prince b1 + ai_capital_walls` 64판(`seed 200000..200063`, `--jobs 4`): **`b17_s1`** 과 **`b17_s2_conq`** 의 `summary.march.wait.WARRIOR["9..15"].wait_rate` 및 `reach` 측정 (`b17_s1`이 `T1`에서도 원거리 대기를 실제로 낮췄는지, 정찰·개전 망각 때문에 결정 수가 얼마나 줄었는지 확인).
     - `king b1` 64판(`seed 200000..200063`, `--jobs 4`): **`b17b_s2_conq`** 의 `summary.march.wait` / `reach` 측정 (`b15b_k20` `53.8%` 대비 비교).
     - L2 사전 영향 측정 (`prince b1 + ai_capital_walls`, 32판 `200000..200031`, `--jobs 4`): `VIC-Classic-Conquest` 교사와 `b16b_conq`에서 `siege_no_move_and_fire` OFF vs ON 시 승률·성벽 파괴 수·투석기 사격 수 변화 측정(L3 진입 전 규칙 보정 필요성 판단 근거).
3. **`docs/submissions/S66.md` 작성**: 5종 판정 용어(`✅/❌/⚠️/⬜/🔄`)로 구현 검증 표, `b17_s1`/`b17_s2_conq`/`b17b_s2_conq` `S65` 행군 해부 표, `siege_no_move_and_fire` OFF vs ON 영향 표, L1 실행 결과를 간결히 보고하세요.

---

## 2. 6.3 아스트라 (`A66`) — 새 채팅용 프롬프트

### `[인수인계 프롬프트 — 새 채팅용]`
1. **역할·범위**: 6.3 아스트라 (`A66`), 브랜치 `a66-tactical-rear-eval-and-ppo-diag`, 최신 `origin/main` (`H74` 병합 직후) 기준. 전담 디렉터리 `rl/`, `tests/rl/`, `docs/submissions/A66.md`만 수정(`sim/`, `data/`, `eval/`, `docs/CONTRACT_*.md` 수정 금지).
2. **절대 원칙·제약 요약**: 공개 정보(FoW) 엄수, 인간 정석 비주입(보상·마스크·관측에 인간 규칙/병종 선호 주입 금지), `worker_torch=[False]`, RTX 3050 예산(VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB), **기본값 100% 하위 호환**(기존 A56 7종 + A61~A65 드라이런 바이트·SHA-256 불변).
3. **직전 맥락 요약**: `A65`(#208)에서 공개 후방 거리 필터(`--min-rear-unit-dist`, `--min-rear-unit-frac`)가 병합되어 Kaggle `B-18`·`B-18b`에 즉시 투입되었습니다. 직전 `B-17`/`B-17b`에서 **`b17_s1`은 `k16` 순수 성벽에서 `87.5%(14/16)`** 를 돌파했으나, S2 `T1` 전환 시 **`pw0` 부재**로 선전포고율(`51.6% → 1.6%`)이 붕괴하고 `PASS`율이 `33.8~40.5%`로 폭증한 사실을 학습이 끝난 뒤에야 사후 평가에서 발견했습니다.
4. **필독 최소 파일 목록**: `AGENTS.md`, `rl/tactical_eval.py`, `rl/ppo.py` (평가 루프 및 `train.jsonl` 기록부), `rl/run_gate.py` (`gate_t120` `include_t1` 구간), `rl/relay.py` (`rear_start`, `walled_target`), `docs/submissions/A65.md`. (저장소 전체 탐색 금지)
5. **완료·제출 규칙**: L1 검증(`ruff check rl tests/rl`, `ruff format --check`, `python -m pytest -q -m "not slow" tests/rl` 직렬 1회, 기존 드라이런 SHA-256 무변경 확인) 통과 → `docs/submissions/A66.md` 작성 → `A66: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

### 본 지시 (`A66`)
> **P5 예상 소요·권장 `--jobs`**: 구현 + 집중 시험 ~3분, `tests/rl` 직렬 전체 1회 ~10~12분, 총 ~15분.

1. **`rl/tactical_eval.py` 후방 출발 전술 평가 지표 추가 (`A64` 성벽 전술 평가의 후방 행군 버전)**:
   - `rl/relay.py`의 공개 함수 `rear_start(snap, cid, world, distance, fraction)`(FoW 준수, 비정찰 전투 유닛 전체 대상)를 재사용해, `rl/tactical_eval.py`에 선택적 CLI 옵션 `--min-rear-unit-dist` / `--min-rear-unit-frac`(기본 미지정 시 기존 동작·출력 키 호환)을 추가합니다.
   - 풀 각 출발 스냅샷에 대해 `rear_starts`, `rear_conquests`, `rear_win_rate` 및(성벽과 동시 충족 시) `walled_rear_starts`, `walled_rear_conquests`, `walled_rear_win_rate`를 JSON(`--json`)과 요약 표에 분리 보고하세요.
   - 기존 `--min-rear-unit-dist` 미지정 호출 시 기존 출력 스키마·수치가 깨지지 않도록 100% 하위 호환을 유지하세요.
2. **`rl/ppo.py` 평가 주기 조기경보 스칼라 3종 기록 (`eval_pass_rate`, `eval_fortify_rate`, `eval_declare_war_rate`)**:
   - `B-17`/`B-17b`에서 50업데이트 학습 도중 `PASS 34~40%` 폭증과 `declare_war_rate 1.6%` 망각을 실시간 로그에서 못 본 맹점을 해소합니다.
   - `rl/ppo.py`의 주기적 평가(`eval_interval`)에서 이미 수집되는 greedy 평가 에피소드의 행동 분포로부터 **`eval_pass_rate`**, **`eval_fortify_rate`**, **`eval_declare_war_rate`**(에피소드당 1회 이상 플레이어 선전포고 비율, 즉 `t1_diagnostics`와 동일 정의) 3개 공개 스칼라를 계산해 `train.jsonl`에 기록하고 `--compact-log` 한 줄 출력에도 간결히 표시하세요(예: `pass=0.22 decl=0.50` — 기존 파서가 읽는 `fit=`, `best=`, `surv=`, `conq=` 등 기존 필드명·순서 100% 유지!).
   - **주의**: 보상·손실함수·합법 마스크·정책 선택 기준(`best_ppo` / `best_conquest`)은 절대 건드리지 마세요(순수 관측/로깅 전용, 인간 편향 0건).
3. **`rl/run_gate.py` `gate_t120` `T1` 단계 `pw0` + 직전 릴레이 풀 혼합 옵션 (`--t1-pw0-weight`)**:
   - 현재 `gate_t120 --include-t1 --t1-pre-war-k 0`은 `T1` 단계에서 `pw0`만 100% 릴레이 풀로 쓰므로 성벽·후방 `k24` 풀과 동시에 섞기 어렵습니다.
   - 선택적 옵트인 플래그 `--t1-pw0-weight` (기본 `None` → 기존 동작 100% 불변; `(0, 1)` 지정 시 `T1` 단계 `--relay-pool`에 `pw0` 풀과 직전 단계 릴레이 풀을 지정 비중으로 결합해 `B-18`형 망각 방지 통합 학습을 1줄 CLI로 재현 가능)를 추가하고, 출력 디렉터리 태그를 기존 경로와 충돌 없게 분리하세요.
4. **L1 검증 & `docs/submissions/A66.md` 보고**:
   - 신규 단위 시험(`tests/rl/test_a66_tactical_rear_and_diag.py`): `tactical_eval` 후방/결합 집계(FoW 공개 기억만 사용), `ppo` 1업데이트 실환경 `train.jsonl` 3종 스칼라 기록·`worker_torch=[False]`·메모리 예산(RAM < 4 GB / VRAM < 2.5 GB), `run_gate --t1-pw0-weight` 드라이런 및 기본값 미지정 시 기존 11종 드라이런 SHA-256 100% 바이트 일치 검증.
   - `docs/submissions/A66.md`에 5종 판정 용어 표와 L1 결과를 보고하세요.
