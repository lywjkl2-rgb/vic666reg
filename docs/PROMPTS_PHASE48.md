# 48단계 작업 프롬프트 (docs/PROMPTS_PHASE48.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[즉시 실행 · 37차 GPU-35]`**: 코드 대기 없이 검증된 **`r36_k8_best`**에서 `--start-from-step g20_assembly --min-stage-updates 40 --logit-l2-coef 0.001` 실행! ([LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1)
> 2. **`[48단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`A46` · 새 Codex 채팅창 · 최우선 `P0`)**: `S44` `v0.6a` 4옵션 최소 옵트인 CLI 패스스루(`rl/relay.py` · `rl/ppo.py` · `rl/eval_compare.py`) + `restart_yield_gap` 릴레이 연계.
>    - **섹션 2 (`S46` · 새 Claude Code 채팅창 · 병렬 2)**: 읽기 전용 `v0.6a` 기준선 실측(`T120`, 비수도 성벽, `victory_capitals=2`, `yield_gap`, `S44 §6.4` 잔여 엣지 3건 실제 발생 빈도).
> 3. **`[수동 Merge · 사용자 검토 후]`**: `A45` PR #144, `S45` PR #143, `H51` PR 순으로 병합 후 [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)로 200~1,000시드 대규모 검증을 병행합니다.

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

## `[48단계 · 병렬 1 · 최우선 P0]` 6.3 아스트라 (`A46`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A46]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A46`** 1건만 수행한다.
  - 기준 `main`: `A45` PR #144, `S45` PR #143, `H51` PR 병합 후 최신 `main` (`S44` PR #140 `52240ec` 기병합)
  - 작업 브랜치: `a46-v06a-optin-cli-passthrough` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A46.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - **4개 신규 옵션 모두 기본값 비활성** (`ai_noncapital_walls=False`, `continue_after_capital=False`, `victory_capitals="all"`, `timeout_reward_mode="sparse"`) → **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`gate_i: 414458fb...`)
- 직전 맥락 요약:
  - `A45`(#144)로 `--episodes`, `--jobs > 6`, `run_gate --workers/--envs-per-worker/--eval-jobs/--no-amp`, `won` 승리 판정 통합 완료(`82 passed`, SHA-256 4종 불변).
  - `GPU-34`에서 `v7 + logit-l2=0.0005`로 `k8 (0.40625)`·`assembly (0.250)` 돌파 완료; `contact (0.125)`는 37차 `GPU-35`(`r36_k8_best`→`assembly` `min_upd=40`, `logit-l2=0.001`)로 병행 돌파 예정.
  - `S44`(#140)에서 `sim/`에 옵트인 `v0.6a` 4종이 이미 구현됐으나 `rl/` CLI에서 켜는 통로와 릴레이 `restart_yield_gap` 연계가 아직 없음.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/S44.md`, `docs/submissions/H51.md`
  - `rl/relay.py` (`env_config`, `parse` CLI), `rl/vec_env.py` (`RelayEnv.reset`), `rl/ppo.py` (CLI/`config`), `rl/eval_compare.py` (`config`)
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 5~15초.

[구현 요구사항]
1. [P0 · `v0.6a` 4옵션 공통 옵트인 CLI 패스스루 (`rl/relay.py`, `rl/ppo.py`, `rl/eval_compare.py`)]
   - 공용 헬퍼(예: `rl/cli.py` 또는 `rl/relay.py`)로 아래 4개 옵트인 인자를 정의하고 `env_config`에 **기본값과 다를 때만** 포함하세요(기본값 명시/생략 시 기존 config dict·SHA-256·스냅샷 태그 `0.3.5` 100% 불변):
     - `--ai-noncapital-walls` (flag, default `False`)
     - `--continue-after-capital` (flag, default `False`)
     - `--victory-capitals` (str, `"all"` 또는 `"1".."7"`, default `"all"`)
     - `--timeout-reward-mode` (`choices=("sparse", "yield_gap")`, default `"sparse"`)
   - `sim/env.py`의 유효성 검사(`ancient` 거부, `victory_capitals` 단독 거부, `yield_gap`+`stage1_neutral_end` 거부)를 그대로 존중하세요.
2. [P0 · `RelayEnv` `restart_yield_gap` 연계 (`rl/vec_env.py`)]
   - `env.v06["timeout_reward_mode"] == "yield_gap"` (또는 `config.get("timeout_reward_mode") == "yield_gap"`)인 릴레이 환경에서 `reset()`이 스냅샷을 복원할 때 `options={"snapshot": snap, "restart_yield_gap": True}`를 전달해 릴레이 시작 턴 $t_0$부터 격차를 집계하도록 연결하세요.
   - 기본(`"sparse"`)일 때는 기존 `load_snapshot` 호출 경로를 그대로 유지하세요.
3. [P1 · 단위 테스트 및 보고서]
   - 신규 `tests/rl/test_a46_v06a_cli_passthrough.py`:
     ① 기본값 미지정·명시 시 `env_config` 무흔적 + `contract_version == "0.3.5"` + **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변**(`gate_i: 414458fb...`).
     ② `--continue-after-capital --victory-capitals 2 --ai-noncapital-walls --timeout-reward-mode yield_gap` 전달 시 `Civ6EraEnv` `contract_version == "0.6"` 생성, 잘못된 조합 거부.
     ③ `RelayEnv` + `yield_gap` 짧은 스모크에서 `restart_yield_gap=True`로 $t_0$ 재시작 및 `won` 집계·`obs` 미노출 확인.
     ④ `worker_torch=[False]` 및 체크포인트 포맷 불변.
   - 평가 재현성: `docs/submissions/A46.md`에 체크포인트 내부 `iteration` 및 평가 장치/정밀도/배치 방식 병기.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a46_v06a_cli_passthrough.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)
  - `docs/submissions/A46.md` 작성 후 `A46: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[48단계 · 병렬 2 · v0.6a 실측 기준선]` Claude (`S46`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S46]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S46`** (코드 수정 없는 **읽기 전용 `v0.6a` 기준선 실측 리포트 1건**)만 수행한다.
  - 기준 `main`: `A45` PR #144, `S45` PR #143, `H51` PR 병합 후 최신 `main` (`S44` PR #140 `52240ec` 기병합)
  - 작업 브랜치: `s46-v06a-baseline-and-edge-audit` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `docs/submissions/S46.md` (신규 1개 파일만)
  - 수정 금지: `sim/`, `data/`, `tests/`, `rl/`, `bridge/`, `eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `v0.6b` 구현은 `Gate-G` 완주 및 `v0.6a` 1차 검증 이후로 동결 유지
  - 재현 가능한 임시 측정 스크립트는 저장소 밖에 두고 커밋하지 말 것(`docs/submissions/S46.md`만 제출)
- 직전 맥락 요약:
  - `S44`(#140)로 옵트인 `v0.6a` 4종 구현 및 Windows `111 passed` 완료.
  - `S45`(#143) `v0.6b` 설계 메모의 결정 11건이 모두 `H51`에서 권장안 채택됨. 이제 `v0.6a` 실제 난이도·보상 분포와 `S44 §6.4` 잔여 엣지 3건의 빈도를 실측해 `v0.6a` 학습 목표선을 확정해야 함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/submissions/S44.md`, `docs/submissions/S45.md`, `docs/submissions/H51.md`
  - `sim/env.py` (`V06_DEFAULTS`), `sim/world.py` (`_capture_city`, `_destroy_city`, `ai_noncapital_walls`), `sim/random_agent.py`, `eval/classic_baseline.py` (또는 `conquest` 기준선 호출부)
- 예상 실행 시간 · 권장 `--jobs`: `prince`/`king` 각 16~32판 T120 실측(약 2~5분), 문서 작성 포함 15분.

[실측 요구사항 — `docs/submissions/S46.md`]
1. **`v0.6a` 기준선 승률·종료 분포 (`medieval`, `T120`, `prince`·`king`·`emperor`·`deity`, `conquest` 및 `random` 기준선)**:
   - 기본(`v0.4`, `T80`, `continue=False`) vs **`v0.6a` (`T120`, `ai_noncapital_walls=True`, `continue_after_capital=True`, `victory_capitals=1/2/3/"all"`, `timeout_reward_mode="yield_gap"`)** 비교표.
   - 보고 지표: 승률(`won`), 패배율(`capital_lost`), 타임아웃율, 보유 원수도 분포(`0 / 1 / 2 / 3+`), 평균 종료 턴.
2. **비수도 성벽 발생률 & `yield_gap` 보상 분포**:
   - 난이도별 비수도 고대/중세 성벽 착수·완성 건수 및 1턴 성벽 잔존 건수(특히 `DEITY` 고대 성벽).
   - `yield_gap` 타임아웃 보상 $R_T$의 중앙값·IQR·최소/최대 및 $0$ 대비 부호 분포(`prince`/`king` `conquest` 기준).
3. **`S44 §6.4` 잔여 엣지 3건 실제 발생 빈도 (기본 모드 포함!)**:
   - ① 재점령 시 시대 점수 `+3` 중복 부여(원소유 플레이어 도시 되찾기 포함), ② 멸망 문명의 `global[24]` 전쟁 수 잔존, ③ 야만인에게 마지막 도시가 파괴된 문명의 `alive=True` 및 잔여 유닛 유지.
   - 발생 판수/비율과 `b1`(`conquest_edge_fixes`) 우선순위 의견 1줄.
4. **`v0.6a` 1차 학습 커리큘럼 권장안**:
   - 위 실측을 근거로 `v0.6a` 첫 학습 단계의 `difficulty`, `max_turns`, `victory_capitals=K`, `timeout_reward_mode` 권장안을 표 1개로 제시.
- 완료·제출 규칙:
  - `docs/submissions/S46.md` 1개 파일만 작성(코드 수정 0건) 후 `S46: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[37차 GPU-35 · 즉시 실행 가능]` `r36_k8_best` 출발 `assembly (min_upd=40) → contact`, `logit-l2=0.001`

```bat
rem [37차 GPU-35] r36_k8_best(k8 0.40625, 원거리 90.9%)에서 assembly 진입 + min-stage-updates 40(4..8/≥9 장거리 행군 확보) + logit-l2-coef 0.001(contact 재상승 억제)
.venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 ^
  --start-from-step g20_assembly --init-weights runs/g20_s128_v32_k8_a44_r36_v7_l2_from_r34k4/best_ppo.pt ^
  --arch v7 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 ^
  --run-tag a44_r37_v7_asm40_l2 --handover-weights best --min-stage-updates 40 ^
  --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 ^
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 ^
  --logit-l2-coef 0.001 --eval-at-start ^
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools ^
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 ^
  --lr 5e-5 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass
```
