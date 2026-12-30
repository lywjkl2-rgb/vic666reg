# 72단계 업무 지시 프롬프트 (`docs/PROMPTS_PHASE72.md`) — `S70` (Claude) ∥ `A70` (6.3 아스트라)

> **작성 기준**: `H78` 완료 (`A69` #220 · `S69` #221 · `H78` 자동 병합 후 최신 `main`, `B-21b` `wcd16` `dev 128` 14/128 신기록·투석기 `FORTIFY` 82.7%→53.9% 돌파, 주간 slow CI 신설, Kaggle `B-22` ∥ `B-22b` 커밋 SHA 고정 가동 중)  
> **실행 순서 (`multi-order-sequencing`)**:
> 1. **`[1단계 · 지금 전달 · 병렬 가능]`**: **`S70` (Claude, `sim/`)** 와 **`A70` (6.3 아스트라, `rl/`)** 는 수정 디렉터리가 100% 분리되어 있고, `A70`이 연동할 `ai_capital_wall_overflow_cap`은 선행 `S69`(#221)로 이미 `main`에 병합 완료되었으므로 **새 Claude 채팅창과 새 Codex 채팅창에서 동시에 시작**합니다.
> 2. **`[2단계 · 1단계 + Kaggle B-22/B-22b 완료 후 · 순차]`**: **Gemini (`H79`)** 가 `S70`·`A70` PR 감사·병합 + `B-22`/`B-22b` 회수 분석 후 `B-23` (`king` 공성 돌파 또는 `emperor` 진입 준비)을 투입합니다.

---

## `[1단계 · 지금 전달 · 병렬 1]` Claude (`S70`) — 새 Claude 채팅창 (1회 복붙)

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude (`S70`)** 담당이다. 브랜치 `s70-pool-anatomy-and-king-overflow-128`, 최신 `origin/main` (`H78` 병합 직후: `git checkout main && git pull origin main`) 기준. 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, `docs/submissions/S70.md`만 수정(`rl/`, `eval/`, `docs/CONTRACT_*.md`, `AGENTS.md` 수정 금지).
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수, 인간 정석 비주입, `sim/` 내 `torch`/`rl` 미임포트(체크포인트 CLI 인자 시에만 지연 임포트), RTX 3050 예산, **기본값 100% 하위 호환**(`sim/env.py`·`sim/world.py`·`data/` 규칙 변경 0건! `--pool-file` 미지정 시 기존 `sim/t1_anatomy.py` JSON·표 바이트 100% 불변).
3. 직전 맥락 요약: `S69`(#221)에서 `ai_capital_wall_overflow_cap` 구현(`king` 1턴 성벽 완성 64→0) 및 독립 `k16`에서 `b17_s1`의 망치 `FORTIFY 63.9%→36.0%` 돌파를 규명했습니다. 이어진 `B-21b`에서 `wcd16`(`relay 0.20→0.00`)이 투석기 `FORTIFY`를 `82.7%→53.9%`로 깨며 `dev 128` 14/128(10.94%) 신기록을 세웠으나 망치는 여전히 100% `FORTIFY`입니다. `S69 §4 #2·#4` 권고에 따라 ① `sim/t1_anatomy.py`에 공식 `--pool-file` 모드를 추가하고, ② `king` `overflow_cap` OFF vs ON을 128판으로 확정합니다.
4. 필독 최소 파일 목록: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§8~§9), `sim/t1_anatomy.py`, `sim/snapshot_pool.py`, `docs/submissions/S69.md`, `docs/submissions/H78.md`. (저장소 전체 탐색 금지)
5. 완료·제출 규칙: L1 검증(`ruff check sim tests/sim`, 수정/신규 파일 `ruff format --check`, `pytest -m "not slow" -n 4 tests/sim` [노트북 `-n 2`]) 통과 → `docs/submissions/S70.md` 작성 → `S70: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

[본 지시 — S70 읽기 전용 도구 확장 및 128판 검증 요구사항]
- P5 예상 소요·권장 `--jobs`: 구현 + L1 시험 ~5~7분(`pytest -n 4` / 노트북 `-n 2`), 128판 검증(교사 2회 + `b15b_k20`·`b16b_conq` 체크포인트 각 2회, `--jobs 4` 기준 체크포인트 128판당 ~8분) ~30~35분, 총 ~40분.
1. [P0 · `sim/t1_anatomy.py` 공식 `--pool-file` 스냅샷 풀 해부 모드 추가 (`S69 §4 #4`, 읽기 전용)]
   - 선택적 CLI 옵션 `--pool-file <path>` (기본 `None`) 및 `--pool-max-turns <int>` (기본 `32`, `>= 1`)을 추가하세요.
   - `--pool-file` 지정 시 `SnapshotPool.load()`로 스냅샷을 불러와 각 스냅샷의 `config`(규칙·난이도·`max_turns`)와 상태(`env.load_snapshot`)로 시작해 최대 `--pool-max-turns` 턴(또는 에피소드 종료)까지 실행하고, 기존 `T1`과 동일한 `summary.march.siege_diag` (투석기·망치·공성탑 `open_actions.FORTIFY`, `fate.reached_front`, 성벽 피해 몫) 및 승/무/패 요약을 출력하세요(`--episodes`가 지정되면 앞 N개만 실행 가능, 생략 시 풀 전체 실행).
   - **하위 호환·FoW 엄수**: `sim/env.py`·`sim/world.py`·`data/` 무변경! `--pool-file` 미지정 시 기존 CLI·JSON·표 출력 바이트 100% 불변! `check_public()` 금지 키 0건!
   - **간단 재현 확인**: `S69 §2.2`의 독립 `k16` (`5950000`, 32건)에서 `--pool-file`로 `b17_s1` (`ckpt-b17`) vs `b16b_conq` (`ckpt-b16`)를 실행해 `S69 §2.2` 수치(`20/32` vs `13/32`, 망치 `FORTIFY 36.0% vs 63.9%`)와 정확히 일치하는지 확인하세요.
2. [P0 · `king b1` `ai_capital_wall_overflow_cap` OFF vs ON 128판 통계 검증 (`S69 §4 #2`, 개발 시드 `210000..210127`)]
   - 공식 Release 체크포인트만 사용 (`eval.sync_ckpts pull`: `ckpt-b15/b15b_k20.pt`, `ckpt-b16/b16b_conq.pt`, `ckpt-b17/b17_s1.pt`; 미업로드 `ckpt-b21`은 호출하지 말 것!).
   - `king b1` (`210000..210127`, 128판, `nearest_14_10` + `cap_reserve_1` 통일)에서 `overflow_cap` OFF vs ON으로 ① 교사 `VIC-Classic-Conquest`, ② `b15b_k20`, ③ `b16b_conq`를 각각 측정해 1턴 완성 수, 성벽 완성 턴 분포, 짝지은 128판 승률/피트니스 차이와 95% CI·p값을 보고하세요.
   - 이를 바탕으로 **"향후 `king` 본학습(`B-23+`) 기본 프리셋에 `ai_capital_wall_overflow_cap=True`를 켤지, L3 최종 관문 옵트인으로만 둘지"** 명확한 권고 의견을 제시하세요.
3. [P1 · 단위 시험 (`tests/sim/test_s70_pool_anatomy.py`) & `docs/submissions/S70.md`]
   - `--pool-file` 지정 시 스냅샷 수·`siege_diag` 집계·`--pool-max-turns` 경계·`state_hash()` 불변·`check_public()` 통과·미지정 시 기존 바이트 일치 확인.
   - `docs/submissions/S70.md`에 5종 판정 용어(`✅/❌/⚠️/⬜/🔄`) 표로 구현, 128판 OFF vs ON 통계 결과 및 권고, L1 결과를 간결히 보고하세요.
```

---

## `[1단계 · 지금 전달 · 병렬 2]` 6.3 아스트라 (`A70`) — 새 Codex 채팅창 (1회 복붙)

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라 (`A70`)** 담당이다. 브랜치 `a70-wall-overflow-cli-and-king-rsiege`, 최신 `origin/main` (`H78` 병합 직후: `git checkout main && git pull origin main`) 기준. 전담 디렉터리 `rl/`, `tests/rl/`, `docs/submissions/A70.md`만 수정(`sim/`, `data/`, `tests/sim/`, `eval/`, `docs/CONTRACT_*.md`, `AGENTS.md` 수정 금지).
2. 절대 원칙·제약 요약: 공개 정보(FoW) 엄수, 인간 정석 비주입(행동 미저장·보상/마스크 무변경), `worker_torch=[False]` 엄수, RTX 3050 예산(VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB), **기본값 100% 하위 호환**(기존 13종 드라이런 SHA-256 + `A68`/`A69` 동작·기본값 릴레이 스냅샷 바이트 100% 불변).
3. 직전 맥락 요약: `A69`(#220)과 `S69`(#221)이 모두 `main`에 병합됐습니다. `S69`가 `CONTRACT v0.7 §9` 옵트인 `ai_capital_wall_overflow_cap`을 `sim/`에 구현했고, `B-21b`에서 저릴레이 성벽 `k16`이 `dev 128` 14/128(10.94%) 신기록·투석기 `FORTIFY 82.7%→53.9%` 돌파를 달성해 현재 Kaggle `B-22`(성벽 `A69 rsiege16` A/B) ∥ `B-22b`(`king b1` 저릴레이 `wcd16`)가 가동 중입니다. 이번 `A70`에서는 `S69`의 `ai_capital_wall_overflow_cap`을 `rl/` 전 모듈에 연결하고, 후속 `B-23` 대비 `king b1`의 `A69 --min-rear-siege-dist` 수확률을 실측합니다.
4. 필독 최소 파일 목록: `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§7~§9), `rl/cli.py`, `rl/relay.py`, `rl/ppo.py`, `rl/eval_compare.py`, `rl/run_gate.py`, `rl/tactical_eval.py`, `rl/watch.py`, `docs/submissions/A67.md`, `docs/submissions/A69.md`. (저장소 전체 탐색 금지)
5. 완료·제출 규칙: L1 검증(`ruff check rl tests/rl`, `ruff format --check rl tests/rl`, `python -m pytest -q -m "not slow" tests/rl` 직렬 1회, 13종 드라이런 SHA-256 무변경 확인) 통과 → `docs/submissions/A70.md` 작성 → `A70: ...` 제목으로 `main` 대상 Ready PR 생성(**자체 Merge 금지** — Gemini가 통합 감사 후 자동 병합).

[본 지시 — A70 구현 및 king 수확률 실측 요구사항]
- P5 예상 소요·권장 `--jobs`: 구현 + 집중 시험 ~5분, `king` 512시드 수확률·전술 실측 ~5~7분(`--jobs 4`), `tests/rl` 직렬 전체 1회 ~20~25분, 총 ~35분.
1. [P0 · `CONTRACT v0.7 §9` `--ai-capital-wall-overflow-cap` RL 전 모듈 CLI 패스스루 (`A67` `--siege-no-move-and-fire`와 동일 패턴)]
   - `rl/cli.py`, `rl/relay.py`, `rl/ppo.py`, `rl/eval_compare.py`, `rl/run_gate.py`, `rl/tactical_eval.py`, `rl/watch.py`에 선택적 불리언 플래그 `--ai-capital-wall-overflow-cap` (기본 `False`)을 추가해 `v06["ai_capital_wall_overflow_cap"] = True`로 전달하세요.
   - `rl/run_gate.py`: 활성화 시 풀/실행 경로 접미사 구분(예: `_wall_ovf` 등 기존 `siege_nmf`와 충돌 없는 패턴)을 추가해 OFF/ON 풀 혼용을 차단하되, **기본 `False` 시 기존 13종 드라이런 SHA-256이 1바이트도 변하지 않아야 합니다**.
   - `rl/ppo.py` (`--resume`), `rl/relay.py` (`validate`), `rl/tactical_eval.py` (`check_pool_rules`)에서 `ai_capital_wall_overflow_cap` OFF/ON 불일치 스냅샷·재개를 정상 거부하는지 확인하세요.
2. [P0 · `king b1` `A69 --min-rear-siege-dist` 수확률 & 전술 실측 (`seed-start 6250000`, 최대 512시드 한도!)]
   - **시간 엄수**: 512시드 상한을 넘기지 말고(미달 시 확보 건수와 분모 512를 정직하게 보고!), `king b1` (`--stage medieval --max-turns 120 --difficulty king --continue-after-capital --victory-capitals 1 --conquest-edge-fixes --rome-capture-effects`, `overflow_cap` OFF)에서 아래를 측정하세요:
     - ① 교사(`conquest`, `--jobs 4`)로 `k16` 및 `k24`에서 `--require-walled-target --min-rear-siege-dist 5` vs `9`의 512시드 수확률(확보 건수/512) 측정 → `B-23` `king` `rear_siege`용 적정 거리·`size`·`max_seeds` 권장치 산출.
     - ② ①에서 확보된 `king` 성벽 거리 5 `k16` 출발점(최대 16건)에서 `conquest` vs `b15b_k20` (`ckpt-b15`) vs `b16b_conq` (`ckpt-b16`) vs `b17_s1` (`ckpt-b17`)의 `rl.tactical_eval --min-rear-siege-dist 9` 승률 비교! *(공식 Release `ckpt-b15`/`ckpt-b16`/`ckpt-b17`만 사용; 미업로드 `ckpt-b21` 호출 금지!)*
3. [P1 · 단위·통합 시험 (`tests/rl/test_a70_wall_overflow_cli.py`) & `docs/submissions/A70.md`]
   - `--ai-capital-wall-overflow-cap` 전 모듈 전달, OFF/ON 풀 혼용 거부, `run_gate --dry-run` 플래그 전파, `worker_torch=[False]`, 기존 13종 드라이런 SHA-256 100% 불변 확인.
   - `docs/submissions/A70.md`에 5종 판정 용어 표로 구현·`king` 수확률·전술 비교·`B-23` 권장 설정·L1 결과를 간결히 보고하세요.
```
