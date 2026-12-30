# 69단계 업무 지시 프롬프트 (`docs/PROMPTS_PHASE69.md`) — `S67` (Claude) ∥ `A67` (6.3 아스트라)

> **작성 기준**: `H75` 완료 (`A66` #211 · `S66` #212 · `H75` 자동 병합 후 최신 `main`, `CONTRACT v0.7 §7~§8` 확정, `ckpt-b18` 동기화 완료, Kaggle `B-19` ∥ `B-19b` 커밋 SHA 고정 가동 중)  
> **실행 방식**: `S67`과 `A67`은 수정 경로(`sim/` vs `rl/`)가 100% 분리되어 **새 Claude 채팅창과 새 Codex 채팅창에서 완전 병렬 실행**합니다. (`AGENTS.md §4.5` 1과제 = 1새 채팅 원칙 준수)  
> **핵심 목표**: 프로젝트 개선 제안서 최우선 과제인 **`P0-1`(평가 도구 간 교사 기준선 64판 시드별 100% 일치)** 해결 + **`S66` `siege_no_move_and_fire` RL CLI 연결** + **`P1-5` 규칙 민감도 검증**.

---

## 1. Claude (`S67`) — 새 채팅용 프롬프트

### `[인수인계 프롬프트 — 새 채팅용]`
1. **역할·범위**: Claude (`S67`), 브랜치 `s67-eval-baseline-parity-and-l2-rules`, 최신 `origin/main` (`H75` 병합 직후) 기준. 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, `docs/submissions/S67.md`만 수정(`rl/`, `eval/`, `docs/CONTRACT_*.md` 수정 금지).
2. **절대 원칙·제약 요약**: 공개 정보(FoW) 엄수, 인간 정석 비주입, `sim/` 내 `torch`/`rl` 미임포트(체크포인트 CLI 인자 시에만 지연 임포트), RTX 3050 예산, **기본값 100% 하위 호환**(`state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시·기존 `sim/t1_anatomy.py` 기본 동작 바이트 불변).
3. **직전 맥락 요약**: `S66`(#212)에서 `siege_no_move_and_fire=False`가 병합되었습니다. `H75` 감사(개선 제안서 `P0-1`)에서 `prince+성벽` 64판(`200000..200063`) `VIC-Classic-Conquest` 교사 기준선이 `rl.eval_compare`(`legacy` 관측 → `15승 37무 12패`)와 `sim.t1_anatomy`(기본 `v0.4` 관측 → `14승 38무 12패`) 간에 8판 불일치하는 원인이 규명되었습니다. `CONTRACT v0.7 §8`로 평가 시드 3구획(`200000` 회귀 / `210000` 개발 / `250000` 봉인 최종)도 확정되었습니다.
4. **필독 최소 파일 목록**: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6~§8), `sim/t1_anatomy.py`, `sim/replay_inspector.py`, `sim/env.py` (`obs_units_layout`, `obs_cities_layout`), `docs/submissions/S66.md`. (저장소 전체 탐색 금지)
5. **완료·제출 규칙**: L1 검증(`ruff check sim tests/sim`, `ruff format --check`, `pytest -m "not slow" -n 4 tests/sim` [노트북 `-n 2`]) 통과 → `docs/submissions/S67.md` 작성 → `S67: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

### 본 지시 (`S67`)
> **P5 예상 소요·권장 `--jobs`**: 구현 + L1 시험 약 5~7분(`pytest -n 4` / 노트북 `-n 2`), 64판 일치 확인 + 규칙 민감도 측정 약 6~8분(`--jobs 4`), 총 ~15분.

1. **`P0-1` — `sim/t1_anatomy.py` 교사 정책 관측 레이아웃 명시 옵션 추가 & 동일 조건 64판 100% 일치 검증**:
   - `sim/t1_anatomy.py`에 선택적 CLI 옵션 `--obs-units-layout` (기본값 `None` → 체크포인트는 체크포인트 저장값, 비체크포인트 교사는 기존 기본값 `nearest_14_10` 그대로 유지하여 하위 호환 100% 보존) 및 `--obs-cities-layout` (기본값 `None` → 기존 기본값 `cap_reserve_1` 유지)을 추가합니다.
   - 단, 체크포인트(`--policy checkpoint`)와 충돌하는 레이아웃을 명시하면 명확히 `ValueError`로 거부하세요.
   - JSON 출력 최상위 및 렌더 표 헤더에 `obs_units_layout`, `obs_cities_layout`, 활성화된 규칙(`v06` 키 목록)이 항상 빠짐없이 기록되는지 확인·보강하세요.
   - **L1 일치 회귀 시험 (`tests/sim/test_s67_eval_parity.py`)**:
     - 동일 조건(`medieval`, `max_turns=120`, `prince`, `b1 + ai_capital_walls`, `obs_units_layout="legacy"`, `obs_cities_layout="legacy"`, `VIC-Classic-Conquest`)에서 `sim.t1_anatomy`와 `Civ6EraEnv` 직접 실행(및 `sim.replay_inspector.builtin_policy("conquest")` 경로)이 시드별 승/패/시간종료·종료 턴을 **100% 일치**시킴을 검증하세요(빠른 L1 시험은 8판, `@pytest.mark.slow` 또는 수동 실측으로 `200000..200063` 64판 전체 100% 일치 확인 후 `S67.md`에 기록!).
2. **`P1-5` — L2 실기 규칙 차이 민감도 사전 점검 (`prince+성벽` 개발 시드 `210000..210063` 64판, 읽기 전용)**:
   - 개선 제안서 `P1-5` 권장 순서에 따라, 기존 대표 모델 2종(`b16b_conq` vs 교사 `VIC-Classic-Conquest`)을 **새 개발 시드 `210000..210063` (64판, 동일 레이아웃 통일!)** 에서 다음 규칙 조합별 승/무/패 및 순위 변화를 읽기 전용으로 측정하세요:
     - 기준선: `b1 + ai_capital_walls` (OFF)
     - 변형 A: `+ siege_no_move_and_fire` (S66 규칙 ON)
     - 변형 B: `+ peace_treaty + loyalty + amenities + war_weariness` (`b1~b5 + ai_capital_walls` 전체 규칙 ON, `obs_cities_columns=16` 유지)
   - 핵심 질문: **"규칙 ON/OFF에 따라 `b16b_conq`와 교사의 상대 순위·성벽 파괴율·`9~15칸` 대기율이 크게 뒤집히는가?"**
3. **`docs/submissions/S67.md` 작성**: 5종 판정 용어(`✅/❌/⚠️/⬜/🔄`)로 `P0-1` 64판 시드별 일치 표(교사 `legacy` vs `v0.4` 비교 포함), `P1-5` 3조건 64판 민감도 표, L1 실행 결과를 간결히 보고하세요.

---

## 2. 6.3 아스트라 (`A67`) — 새 채팅용 프롬프트

### `[인수인계 프롬프트 — 새 채팅용]`
1. **역할·범위**: 6.3 아스트라 (`A67`), 브랜치 `a67-siege-nmf-cli-and-eval-layout-meta`, 최신 `origin/main` (`H75` 병합 직후) 기준. 전담 디렉터리 `rl/`, `tests/rl/`, `docs/submissions/A67.md`만 수정(`sim/`, `data/`, `eval/`, `docs/CONTRACT_*.md` 수정 금지).
2. **절대 원칙·제약 요약**: 공개 정보(FoW) 엄수, 인간 정석 비주입, `worker_torch=[False]`, RTX 3050 예산(VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB), **기본값 100% 하위 호환**(기존 A56 7종 + A61~A66 드라이런 바이트·SHA-256 불변).
3. **직전 맥락 요약**: `S66`(#212)에서 `sim/env.py` `V06_DEFAULTS["siege_no_move_and_fire"] = False`가 병합되었고, `A66`(#211)의 후방 전술 지표·PPO `pass/fort/decl` 조기경보·`--t1-pw0-weight`가 병합되어 Kaggle `B-19`/`B-19b`에 투입되었습니다. `H75` 감사(`P0-1`)에서 `rl/eval_compare.py`의 기준선 정책(`VIC-Classic`, `VIC-Classic-Conquest`)이 `legacy` 레이아웃을 쓰며 JSON 요약에 규칙·레이아웃 메타가 불완전하게 노출되던 점과 `S66 §5`의 `--siege-no-move-and-fire` RL CLI 연결 요청이 확정되었습니다.
4. **필독 최소 파일 목록**: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6~§8), `rl/relay.py` (`parse_sim_args`, `v06_overrides`, `--ai-capital-walls` 패턴), `rl/ppo.py`, `rl/eval_compare.py`, `rl/run_gate.py`, `rl/tactical_eval.py`, `docs/submissions/A63.md`, `docs/submissions/S66.md`. (저장소 전체 탐색 금지)
5. **완료·제출 규칙**: L1 검증(`ruff check rl tests/rl`, `ruff format --check`, `python -m pytest -q -m "not slow" tests/rl` 직렬 1회, 기존 드라이런 SHA-256 무변경 확인) 통과 → `docs/submissions/A67.md` 작성 → `A67: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

### 본 지시 (`A67`)
> **P5 예상 소요·권장 `--jobs`**: 구현 + 집중 시험 ~4분, `walled_k16` OFF/ON 측정 ~2분, `tests/rl` 직렬 전체 1회 ~10~12분, 총 ~17분.

1. **`S66` 연동 — `--siege-no-move-and-fire` RL 전체 CLI 패스스루 (`A63` `--ai-capital-walls` 동일 패턴)**:
   - `rl/relay.py` (`parse_sim_args`, `v06_overrides`), `rl/ppo.py` (체크포인트 메타 저장 + `--resume` 불일치 거부), `rl/eval_compare.py`, `rl/run_gate.py` (`gate_t120` 경로 분리 `_siege_nmf`), `rl/tactical_eval.py`에 옵트인 플래그 `--siege-no-move-and-fire` (기본 `False`)를 연결합니다.
   - 기본값(`False`)일 때 기존 모든 CLI·스냅샷·체크포인트·드라이런 12종 SHA-256이 1바이트도 바뀌지 않아야 합니다.
2. **`P0-1` — `rl/eval_compare.py` 기준선별 관측 레이아웃 명시 기록 & 선택 통일 옵션**:
   - `rl/eval_compare.py` JSON 출력의 `summary[policy]`에 **체크포인트뿐 아니라 `VIC-Random`, `VIC-Classic`, `VIC-Classic-Conquest` 모든 기준선의 `obs_units_layout` 및 `obs_cities_layout`을 빠짐없이 기록**하고, 콘솔 요약 표에도 레이아웃 차이를 한눈에 확인할 수 있게 표시하세요.
   - 선택적 CLI 옵션 `--baseline-units-layout` / `--baseline-cities-layout` (기본값 `None` → 기존 `legacy` 동작 100% 유지; `nearest_14_10` / `cap_reserve_1` 지정 시 `sim.t1_anatomy` 기본 교사와 동일 관측 레이아웃으로 비교 가능)을 추가합니다.
   - `tests/rl/test_a67_siege_nmf_and_eval_meta.py`에 **동일 조건에서 `rl.eval_compare`와 `sim.t1_anatomy`의 교사 시드별 승/무/패 100% 일치 회귀 시험**(빠른 L1 8판)을 포함하세요.
3. **`S66 §5` 후속 실측 — `b17_s1` 성벽 전술(`walled_k16`) `siege_no_move_and_fire` OFF vs ON 비교**:
   - `python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1 --dest runs/synced_ckpts` (및 `ckpt-b16` `b16b_conq`) 후, 독립 시드(`--seed-start 5950000`, `size 16`, `prince + ai_capital_walls`)에서 규칙 OFF 풀과 규칙 ON 풀을 각각 16건 수집해 `rl.tactical_eval`로 교사/`b16b_conq`/`b17_s1`의 `walled_win_rate` 차이를 측정해 `A67.md`에 보고하세요.
4. **L1 검증 & `docs/submissions/A67.md` 보고**:
   - 신규 단위 시험(`tests/rl/test_a67_siege_nmf_and_eval_meta.py`): `--siege-no-move-and-fire` 풀 수집·PPO 1업데이트(`worker_torch=[False]`, RAM < 4 GB / VRAM < 2.5 GB)·`--resume` 불일치 거부·`run_gate` `_siege_nmf` 경로 분리, `eval_compare` 기준선 레이아웃 메타 기록 및 `t1_anatomy` 일치 시험, 기존 드라이런 12종 SHA-256 바이트 일치 검증.
   - `docs/submissions/A67.md`에 5종 판정 용어 표와 L1 결과를 보고하세요.
