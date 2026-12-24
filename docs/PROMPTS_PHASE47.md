# 47단계 작업 프롬프트 (docs/PROMPTS_PHASE47.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[즉시 실행 · 36차 GPU-34]`**: 코드 대기 없이 검증된 **`r34_k4_best`**에서 `--start-from-step g20_k8 --logit-l2-coef 0.0005`로 **`k8 → assembly → contact` 직행**! ([LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1)
> 2. **`[47단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`A45` · 새 Codex 채팅창 · 최우선 `P0`)**: 클라우드/Kaggle 대규모 검증(`--episodes`, `--jobs > 6`, `run_gate` `--workers`/`--envs-per-worker`/`--eval-jobs`/`--no-amp`) + `S44 §6.1` `continue_after_capital` 승리 판정(`won`) 연계.
>    - **섹션 2 (`S45` · 새 Claude Code 채팅창 · 병렬 2)**: **`CONTRACT v0.6b` 사전 설계 메모** (`docs/submissions/S45.md` — 충성도·쾌적도·전쟁피로도·평화조약·`cities` 20열 + `S44 §6.4` 잔여 3건 + 트라야누스 출처 최종 정리).
> 3. **`[수동 Merge · 사용자 검토 후]`**: `S44` PR #140, `H50` PR, `A45` PR, `S45` PR 순으로 `main` 병합.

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

## `[47단계 · 병렬 1 · 최우선 P0]` 6.3 아스트라 (`A45`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A45]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A45`** 1건만 수행한다.
  - 기준 `main`: `S44` PR #140 및 `H50` PR 병합 후 최신 `main` (직전 `A44` PR #141 `3da438b` 기병합)
  - 작업 브랜치: `a45-cloud-eval-and-won-metric` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A45.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - **모든 신규 옵션은 기본값 하위 호환** (`eval_compare --episodes 30`, `run_gate` 미지정 시 기존 `workers=6 / envs_per_worker=2 / eval_jobs=4 / --amp` 유지) → **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`gate_i: 414458fb...`)
- 직전 맥락 요약:
  - `A44`(#141) `--logit-l2-coef`가 `GPU-33`에서 `MOVE` 폭주를 완치(`원거리 5.1%→76.1%`, `maxR-maxM -0.174→+0.273`, `≥9 [C] 30.9%→41.0%`). 단 `k1→k4` 저학습+`u0` 단락 인계(`r35_k2_best`==`r35_k4_best`==`r35_k8_best`)로 실패해 36차 `GPU-34`는 `r34_k4_best`에서 `k8` 직행 검증 예정.
  - 32시드 분산 해소 및 Kaggle(Xeon 2.2GHz 4 vCPU, 31 GiB RAM, 신규 계정 CPU-only) / 고vCPU 클라우드(32~64 vCPU) 대규모 검증을 위해 `eval_compare.py`·`run_gate.py` 제약 해제가 필요함.
  - `S44`(#140)에서 옵트인 `continue_after_capital=True`가 도입됐으며 `S44 §6.1`이 `rl/`의 `captured_ai_capitals >= 1` 승리 집계를 `won` 호환으로 갱신 요청함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/KAGGLE_GUIDE.md`, `docs/submissions/H50.md`
  - `rl/eval_compare.py`, `rl/run_gate.py`, `rl/contact_eval.py`, `rl/ppo.py` (`captured_ai_capitals` 검색 위치만)
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 5~15초.

[구현 요구사항]
1. [P0 · `rl/eval_compare.py` 대규모 검증 지원]
   - 옵트인 `--episodes` (int, 기본 `30`, `>= 1`) 추가: 기존 30시드 기본 동작·출력 스키마 100% 유지(비기본 시 `seed_start .. seed_start + episodes - 1` 평가).
   - `--jobs` 상한을 `choices=range(1, 7)` 고정에서 `>= 1` 정수 검증(예: `1..64` 또는 양수, 기본 `1`)으로 완화하세요.
2. [P0 · `rl/run_gate.py` 클라우드/Kaggle CPU-only 오버라이드]
   - 선택적 `--workers` (int, `1..64`, 미지정 시 기존 기본 `6`), `--envs-per-worker` (int, `>= 1`, 미지정 시 `2`), `--eval-jobs` (int, `>= 1`, 미지정 시 `4`), `--no-amp` (flag, 켜지면 생성 `rl.ppo` 명령에서 `--amp` 제거) 추가.
   - 주의: 미지정 시 생성되는 `Gate-F/G/H/I` 명령줄 및 SHA-256 4종이 바이트 단위로 100% 동일해야 합니다.
   - `rl/ppo.py`의 `--workers` 상한(`choices=range(1, 9)`)도 필요 시 `1..64` 양수 검증으로 맞추세요(기본 `4` 유지).
3. [P0 · `S44 §6.1` `continue_after_capital` 승리 판정(`won`) 호환]
   - `rl/ppo.py`, `rl/eval_compare.py`, `rl/contact_eval.py`에서 `captured_ai_capitals >= 1`로 승리를 판정하는 지점을 전수 점검하세요.
   - `info.get("won")` 또는 `metrics.get("won")`가 존재할 때(특히 `continue_after_capital=True`) 우선 사용하고, 없는 레거시/모의 환경에서는 기존 `captured_ai_capitals >= 1`로 폴백하는 공통 헬퍼(또는 동일 규칙)를 적용하세요.
   - 기본 `v0.4` 모드(`continue_after_capital=False`)에서는 `won`과 `captured_ai_capitals >= 1`이 동일함을 단위 테스트로 증명하세요.
4. [P1 · 단위 테스트 및 보고서]
   - 신규 `tests/rl/test_a45_cloud_eval_and_won_metric.py`:
     ① `eval_compare --episodes 4` / 기본 `30` 하위 호환 및 `--jobs 8` 파싱 허용(잘못된 값 `0`/음수 거부).
     ② `run_gate --workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp --dry-run` 정상 반영 + 미지정 시 **`Gate-F/G/H/I` SHA-256 4종 불변** (`gate_i: 414458fb...`).
     ③ `won=False, captured_ai_capitals=1` (`continue_after_capital=True`, `victory_capitals=2` 진행 중 또는 패배)에서 승리로 오집계되지 않고, 기본 모드(`won`과 일치)에서는 결과 불변 검증.
     ④ `worker_torch=[False]` 및 체크포인트 포맷 불변.
   - 평가 재현성: `docs/submissions/A45.md`에 체크포인트 내부 `iteration` 및 평가 장치/정밀도/배치 방식 병기.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a45_cloud_eval_and_won_metric.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)
  - `docs/submissions/A45.md` 작성 후 `A45: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[47단계 · 병렬 2 · v0.6b 사전 설계]` Claude (`S45`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S45]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S45`** (코드 수정 없는 **설계 메모 1건**)만 수행한다.
  - 기준 `main`: `S44` PR #140 및 `H50` PR 병합 후 최신 `main`
  - 작업 브랜치: `s45-v06b-realism-design-memo` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `docs/submissions/S45.md` (신규 1개 파일만)
  - 수정 금지: `sim/`, `data/`, `tests/`, `rl/`, `bridge/`, `eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · 원본 게임 파일/API 키/개인 로그 사용 금지(공개 문명백과·위키 출처만 기재)
  - 코드 구현 없음(설계·수치·관측 스키마·리스크 사전 확정 전용 — `Gate-G` 완주 및 `v0.6a` 1차 검증 전까지 구현 동결)
- 직전 맥락 요약:
  - `S44`(#140)로 옵트인 `v0.6a` (`ai_noncapital_walls`, `continue_after_capital`, `victory_capitals`, `timeout_reward_mode`) 구현 및 Windows `111 passed` 검증 완료.
  - `H49` 결정에 따라 `v0.6b`(충성도·쾌적도·전쟁피로도·강화/평화조약 + `cities` 20열 옵트인)와 트라야누스 점령 도시 효과 원문 대조, `S44 §6.4` 잔여 엣지 3건이 다음 설계 범위로 이관됨.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/submissions/S43.md`, `docs/submissions/S44.md`, `docs/submissions/H50.md`
  - `data/game_constants.json` (필요 섹션만), `sim/env.py` (`_obs_cities`), `sim/world.py` (트라야누스 관련 줄만)
- 예상 실행 시간 · 권장 `--jobs`: 문서 작업 전용 (테스트 없음, 10~15분).

[설계 메모 요구사항 — `docs/submissions/S45.md`]
1. **`v0.6b` 핵심 규칙 최소 MVP 스펙 (옵트인, `v0.4`/`v0.6a` 하위 호환)**:
   - **충성도(Loyalty)** · **쾌적도(Amenities)** · **전쟁피로도(War Weariness)** 각각에 대해: 공개 문명백과/위키 공식(출처 명시), 시뮬레이터 단순화 가정, 난이도/턴 비용, `obs` 미노출 정보 누출 여부(FoW).
   - **강화(평화조약) 규칙**: `Discrete(96)` 행동 공간 변경 여부(최소 변경안 vs 별도 행동 슬롯안 비교) 및 학습 오용(무한 휴전/전쟁 반복) 방지.
2. **관측 스키마 (`cities` `(8, 16)` → 옵트인 `(8, 20)`, `global` 32열 유지)**:
   - 신규 4열의 정확한 정의·정규화 범위·FoW 규칙(타 문명 도시의 숨겨진 내부 수치 노출 금지)과 `v0.6a`/`v0.4` 레이아웃 호환 방식.
3. **`S44 §6.4` 잔여 엣지 3건 처리안**:
   - ① 재점령 시 시대 점수 `+3` 중복 부여, ② 멸망 문명이 `global[24]` 전쟁 수에 잔존, ③ 야만인에게 마지막 도시가 파괴된 문명의 `alive=True` 및 잔여 유닛 유지 — 각각 기본 모드 영향과 옵트인 가드 필요성 정리.
4. **트라야누스 점령 도시 효과 공개 출처 최종 정리 (`H49 §3.5`)**:
   - 문명백과/공개 위키 원문 기준(창건 도시 vs 점령 도시 기념비 지급 여부)과 현재 `sim/world.py`·`CONTRACT` 불일치 해소 권장안(`⚠️ 확인 필요` → 결정안 제시).
5. **처리량·구현 분리안 & `H*` 결정 요청 목록**:
   - `v0.6b`를 단일 PR 대신 몇 개 작은 옵트인 PR로 나눌지 제안하고, `H*`가 결정해야 할 항목을 번호 목록(기본 권장안 포함)으로 정리.
- 완료·제출 규칙:
  - `docs/submissions/S45.md` 1개 파일만 작성(코드 수정 0건) 후 `S45: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[36차 GPU-34 · 즉시 실행 가능]` `r34_k4_best` 출발 `k8 → assembly → contact` 직행

```bat
rem [36차 GPU-34] r34_k4_best(원거리 90.0%)에서 k8 직행 + logit-l2-coef 0.0005 + u0 평가(--eval-at-start) + lr 5e-5/1e-4
.venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 ^
  --start-from-step g20_k8 --init-weights runs/g20_s128_v32_k4_a43_r34_v7_turn_glam/best_ppo.pt ^
  --arch v7 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 ^
  --run-tag a44_r36_v7_l2_from_r34k4 --handover-weights best --min-stage-updates 10 ^
  --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 ^
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 ^
  --logit-l2-coef 0.0005 --eval-at-start ^
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools ^
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 ^
  --lr 5e-5 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass
```
