# 70단계 업무 지시 프롬프트 (`docs/PROMPTS_PHASE70.md`) — `S68` (Claude) ∥ `A68` (6.3 아스트라)

> **작성 기준**: `H76` 완료 (`A67` #214 · `S67` #215 · `H76` 자동 병합 후 최신 `main`, `P0-1` 64/64 완전 일치 완료, Kaggle `B-20` ∥ `B-20b` 커밋 SHA 고정 가동 중)  
> **실행 방식**: `S68`과 `A68`은 수정 경로(`sim/` vs `rl/`)가 100% 분리되어 **새 Claude 채팅창과 새 Codex 채팅창에서 완전 병렬 실행**합니다. (`AGENTS.md §4.5` 1과제 = 1새 채팅 원칙 준수)  
> **핵심 목표**: **`S68`** = 투석기 미이동·70% 대기 원인 정밀 해부 + `P1-5` 1순위(`ai_capital_walls` 등장 시점·스펙 실기 대조) · **`A68`** = **`P1-4` 본격 구현**(자체 릴레이 관측 정합·실측 + MAP-Elites 다중 셀 다양성 축 개방).

---

## 1. Claude (`S68`) — 새 채팅용 프롬프트

### `[인수인계 프롬프트 — 새 채팅용]`
1. **역할·범위**: Claude (`S68`), 브랜치 `s68-siege-march-rootcause-and-walls-audit`, 최신 `origin/main` (`H76` 병합 직후) 기준. 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, `docs/submissions/S68.md`만 수정(`rl/`, `eval/`, `docs/CONTRACT_*.md` 수정 금지).
2. **절대 원칙·제약 요약**: 공개 정보(FoW) 엄수, 인간 정석 비주입, `sim/` 내 `torch`/`rl` 미임포트(체크포인트 CLI 인자 시에만 지연 임포트), RTX 3050 예산, **기본값 100% 하위 호환**(`state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시·기존 `sim/t1_anatomy.py` 기존 JSON 키 값 불변).
3. **직전 맥락 요약**: `S67`(#215)에서 `P0-1` 64/64 일치와 `P1-5` 4조건(OFF/A/B/B+) 민감도 측정이 완료됐습니다. 이어진 Kaggle `B-19b` 해부에서 `b19b_low_conq`가 투석기를 판당 `1.75`기(64판 95기)나 생산해 놓고도 **41.1%(39기)가 한 번도 움직이지 않고, `9~15`칸 대기율 `70.0%`, 수도 성벽 타격은 단 2회(타격당 피해 14.5 vs 전사 3.17)**에 그친 심각한 병목이 포착됐습니다. 또한 `P1-5` 1순위 항목인 `ai_capital_walls` 등장 조건·시점 감사가 남아 있습니다.
4. **필독 최소 파일 목록**: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6~§8), `sim/t1_anatomy.py` (`march`/`siege` 집계부), `sim/world.py` (`ai_capital_walls` 건설·성벽 전투부), `sim/env.py` (`nearest_14_10` 슬롯 정렬부), `docs/submissions/S67.md`. (저장소 전체 탐색 금지)
5. **완료·제출 규칙**: L1 검증(`ruff check sim tests/sim`, `ruff format --check`, `pytest -m "not slow" -n 4 tests/sim` [노트북 `-n 2`]) 통과 → `docs/submissions/S68.md` 작성 → `S68: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

### 본 지시 (`S68`)
> **P5 예상 소요·권장 `--jobs`**: 구현 + L1 시험 약 5~7분(`pytest -n 4` / 노트북 `-n 2`), 64판 해부 + 성벽 시점 감사 약 4~6분(`--jobs 4`), 총 ~13분.

1. **공성 유닛 행군 정지 원인 분해 (`sim/t1_anatomy.py`, 읽기 전용·가산 키만 추가)**:
   - 기존 `summary.march`의 키/값은 그대로 유지하면서, 전쟁 중 공성/지원 유닛(`CATAPULT`, `TREBUCHET`, `BATTERING_RAM`, `SIEGE_TOWER`) 결정에 대한 원인 분해(`summary.march.siege_diag` 등 신규 키)를 추가하세요:
     - **행동 분포**: `MOVE_TOWARD`, `MOVE_SAME`, `MOVE_AWAY`, `ATTACK`, `FORTIFY`, `PASS`, `OTHER` 비율
     - **길막(Traffic block) 여부**: 적 수도 방향 인접 타일 중 이동 가능한 타일이 아군 유닛으로 전부 막혀 접근 이동 자체가 불가능했던 결정 비율(`toward_blocked_rate`) vs 접근 가능했는데 대기/후퇴한 비율
     - **관측 슬롯 가시성**: `obs_units_layout` (`nearest_14_10` vs `legacy`)에서 해당 공성 유닛 차례일 때 활성 유닛(row 0)으로 정상 노출되는지, 그리고 적 수도/적 도시가 `obs["cities"]` 슬롯에 들어 있었는지(`target_city_in_obs_rate`)
     - **생존/손실 구간**: `9+`칸 후방에서 죽은 수 vs 전방(`0..4`칸) 도달 전후 손실 수
   - **64판 실측 (`prince + ai_capital_walls`, 개발 시드 `210000..210063`, `v0.4` 레이아웃 통일)**:
     - `b16b_conq` (`ckpt-b16`) vs 교사 `VIC-Classic-Conquest` (`--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1`)의 `CATAPULT` 결정 분해를 비교해 **"투석기가 못 오는 진짜 이유가 ① 길막(전사 35기 정체) ② 관측 누락 ③ 정책의 `FORTIFY`/`PASS` 선택 중 무엇인지"** 정량 규명하세요.
2. **`P1-5` 1순위 — `ai_capital_walls` 등장 조건·시점·스펙 실기 대조 감사 (규칙 변경 금지, 읽기 전용 분석)**:
   - `sim/world.py` / `data/`의 현행 `ai_capital_walls` 발동 조건(기술·생산비·건설 우선순위·성벽 HP·도시 원거리 전투력)을 정리하고, `210000..210063` 64판에서 `prince` 및 `king` AI 수도 성벽 완성 턴 분포(최소/중앙/p90/완성률)를 측정하세요.
   - 공개 문명 6 위키·문명백과 기준(고대 성벽: 석공술, 생산력 80, 외곽 방어력 100 등) 및 `vic666idle` 실기 로그(없으면 `⬜ 미관측` 명시)와 대조해, 시뮬레이터 성벽 시점이 지나치게 빠르거나 느린지·`CONTRACT v0.7` 보정이 필요한지 객관적 의견을 제시하세요.
3. **L1 검증 & `docs/submissions/S68.md` 작성**:
   - `tests/sim/test_s68_siege_march_diag.py`: `state_hash()` 불변, FoW 금지 키 0건, 길막·행동 분해 수치 정확성, 기존 `S65`/`S67` JSON 키 하위 호환 확인.
   - `docs/submissions/S68.md`에 5종 판정 용어(`✅/❌/⚠️/⬜/🔄`)로 투석기 병목 분해 표, `ai_capital_walls` 시점 분포·실기 대조 표, L1 결과를 간결히 보고하세요.

---

## 2. 6.3 아스트라 (`A68`) — 새 채팅용 프롬프트

### `[인수인계 프롬프트 — 새 채팅용]`
1. **역할·범위**: 6.3 아스트라 (`A68`), 브랜치 `a68-self-relay-layout-and-mapelites-axes`, 최신 `origin/main` (`H76` 병합 직후) 기준. 전담 디렉터리 `rl/`, `tests/rl/`, `docs/submissions/A68.md`만 수정(`sim/`, `data/`, `eval/`, `docs/CONTRACT_*.md` 수정 금지).
2. **절대 원칙·제약 요약**: 공개 정보(FoW) 엄수, 인간 정석 비주입, `worker_torch=[False]`, RTX 3050 예산(VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB), **기본값 100% 하위 호환**(기존 A56 7종 + A61~A66 드라이런 SHA-256 및 기존 교사 릴레이 스냅샷 바이트 불변).
3. **직전 맥락 요약**: `A67`(#214)가 성공적으로 병합되어 `P0-1`이 완료됐습니다. `H76` 감사에서 `P1-4`(전략 다양성 및 교사 의존 탈피) 실행을 막고 있던 두 가지 구체적 결함이 발견됐습니다: (1) `rl/relay.py` `--checkpoint`가 `v8`(`nearest_14_10`/`cap_reserve_1`) 체크포인트를 불러와도 `Civ6EraEnv`를 `legacy` 레이아웃으로 생성해 관측이 어긋남, (2) `rl/ppo.py`가 `Archive()`를 `axes=(0, 1), bins=8`로 고정해 모든 정복 fine-tune이 단일 셀 `(0, 7)`에만 쌓여 `archive.json`의 엘리트 수가 1개에 머무름(`diverse_elites: []`).
4. **필독 최소 파일 목록**: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6~§8), `rl/relay.py` (`checkpoint_policy`, `generate`, `env_config`), `rl/ppo.py` (`Archive()`, `train`, CLI), `rl/map_elites.py`, `rl/tactical_eval.py`, `docs/submissions/A67.md`. (저장소 전체 탐색 금지)
5. **완료·제출 규칙**: L1 검증(`ruff check rl tests/rl`, `ruff format --check`, `python -m pytest -q -m "not slow" tests/rl` 직렬 1회, 기존 드라이런 SHA-256 무변경 확인) 통과 → `docs/submissions/A68.md` 작성 → `A68: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

### 본 지시 (`A68`)
> **P5 예상 소요·권장 `--jobs`**: 구현 + 집중 시험 ~5분, 자체 릴레이 실측 ~3분, `tests/rl` 직렬 전체 1회 ~10~12분, 총 ~19분.

1. **`P1-4` ① — `rl/relay.py` 자체 릴레이(`--checkpoint`) 관측 레이아웃 자동 정합 및 정책 선택 옵션**:
   - `--checkpoint <path>` 사용 시 체크포인트에 저장된 `obs_units_layout`·`obs_cities_layout`을 읽어, **체크포인트 에피소드 실행 시에는 체크포인트와 100% 일치하는 관측 레이아웃 환경**에서 플레이되도록 수정하세요.
   - 단, 혼합 회전(`--policies conquest --checkpoint <pt>`)에서 교사 에피소드의 기존 `legacy` 동작과, `--checkpoint` 미사용 시 모든 기존 릴레이 스냅샷의 바이트·시드 결정론성은 **100% 불변**이어야 합니다.
   - 스냅샷을 저장할 때는 체크포인트가 만든 시점의 정당한 게임 상태(`config` 포함)를 보존하되, PPO가 `load_pool`/`validate`로 정상 로드할 수 있도록(`obs_units_layout`·`obs_cities_layout` 차이로 거부되지 않는지 확인!) 검증하세요.
   - 선택적 CLI 옵션 `--checkpoint-eval-policy {stochastic,greedy}` (기본값 `stochastic` 유지) 및 `--checkpoint-temperature <float>` (기본값 `1.0` 유지)을 추가해, 추후 `B-21`에서 깨끗한 자체 릴레이 풀을 수집할 수 있게 하세요. `worker_torch=[False]`는 엄수합니다.
2. **`P1-4` ② — `rl/ppo.py` MAP-Elites 아카이브 축·구간 설정 (`--archive-axes`, `--archive-bins`)**:
   - `rl/ppo.py`에 선택적 CLI 옵션 `--archive-axes` (기본 `"0,1"`, 쉼표 구분 2~3개 축 예: `"0,3"` 또는 `"0,1,3"`, `0=확장, 1=군사, 2=벌목, 3=탐험`) 및 `--archive-bins` (기본 `8`)를 추가해 `Archive(axes=..., bins=...)`에 전달하세요.
   - 기본값(`"0,1"`, `8`)일 때 기존 모든 로그·체크포인트·드라이런 SHA-256이 1바이트도 변하지 않아야 합니다.
   - `train.jsonl` 메타데이터에 `archive_axes`/`archive_bins`를 기록(기본값이면 기존 키 보존)하고 `--resume` 시 불일치를 거부하세요.
   - `eval/kaggle_runner.py`의 `extract_diverse_elites_from_tar()`가 `archive.json`과 `elite-*.pt`를 통해 비중복 다양성 엘리트(`best_diverse.pt`)를 정상 추출할 수 있는지(체크포인트 경로 형식 호환성) 확인하세요.
3. **`P1-4` ③ — 자체 생성 출발점 vs 교사 출발점 비교 실측 (`prince + ai_capital_walls`, `seed-start 6050000`)**:
   - `b16b_conq` (`ckpt-b16`)로 `pre_war_countdown` (`pw0`, `size 16`, `--checkpoint-eval-policy greedy`) 및 가능하면 `capture_countdown` (`k16`, `size 8` 또는 `16`, `--max-seeds 512`) 자체 릴레이 풀을 수집해, 같은 시드 대역의 교사 `conquest` 풀과 비교하세요:
     - 수집 성공률(히트율), 평균 시작 턴, 성벽 존재 비율, `rl.tactical_eval`에서 `b16b_conq`·`b17_s1`·교사의 자체 출발점 vs 교사 출발점 승률 차이!
     - (자체 `k16` 히트가 512시드 내 부족하면 확보된 건수 또는 `pw0` 중심으로 정직하게 보고하세요.)
4. **L1 검증 & `docs/submissions/A68.md` 작성**:
   - 신규 단위 시험(`tests/rl/test_a68_self_relay_and_archive_axes.py`): `v8` 체크포인트 릴레이 시 `nearest_14_10`/`cap_reserve_1` 정합 & 혼합 회전 시 교사 `legacy` 불변 & `worker_torch=[False]`, 자체 릴레이 풀로 PPO 1업데이트 통과, `--archive-axes 0,3 --archive-bins 8` 다중 셀 `elite-*.pt` 생성 및 `--resume` 불일치 거부, 기존 드라이런 12종+A66 `pw0` SHA-256 무변경 확인.
   - `docs/submissions/A68.md`에 5종 판정 용어 표로 구현·실측·L1 결과를 보고하세요.
