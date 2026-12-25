# 53단계 작업 프롬프트 (docs/PROMPTS_PHASE53.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[수동 Merge · 선행]`**: `A50` PR #160 → `S50` PR #161 → `H56` PR 순으로 `main` 병합 (`git checkout main && git pull origin main`).
> 2. **`[H-1 승격 · 1줄]`**: `eval.sync_ckpts import-tar C:\Users\User\Downloads\vic666_kag_h_v8_lr1e4.tar.gz --dest runs\imported_ckpts --push --run-tag kag_h_v8_ml2_l2_lr1e4` (`Gate-H` 돌파 `hp150.pt` 15.6% 교사 추월 → `ckpt-latest` 업로드).
> 3. **`[클라우드 2트랙 병렬 · Kaggle Save & Run All]`**: [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 I-1 (`Gate-I emperor`, `hp150.pt` 출발)** · **셀 B-3 (`v0.6a+b1 K=1` 50:50 Relay+Fresh 브릿지, `gamma=0.995`, `steps=1024`)** 를 병렬 투입합니다.
> 4. **`[53단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S51` · 새 Claude Code 채팅창 · 병렬 1)**: `S50 §1.1 #1` `amenities.levels` 양수 단계 `food: 1.0` 교정 + `S45 §1.3 · §5.1 b5` 옵트인 `war_weariness`(전쟁 피로도, 19열 자국 도시 채움) + `prince T120 K=1` 200시드 비교 (`b1~b5` 완성).
>    - **섹션 2 (`A51` · 새 Codex 채팅창 · 병렬 2)**: `S50` `--amenities` CLI 패스스루 + `B-3` 혼합 브릿지(`v0.6a+b1~b4 K=1` 20열) L1/메모리 프로파일 + `train.jsonl` `eval_reward` 진단 필드 보강.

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

## `[53단계 · 병렬 1 · b4 food 교정 + v0.6b b5 전쟁 피로도]` Claude (`S51`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S51]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S51`** (`S50 §1.1 #1` 쾌적도 양수 단계 `food: 1.0` 교정 + `S45 §1.3 · §5.1 b5` 옵트인 `war_weariness` 구현 + `prince T120 K=1` 200시드 비교) 1건만 수행한다.
  - 기준 `main`: `A50` PR #160, `S50` PR #161, `H56` PR 병합 후 최신 `main`
  - 작업 브랜치: `s51-v06b-b5-war-weariness` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S51.md`
  - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · Windows CRLF 호환(`\r\n → \n`)
  - **기본값 100% 하위 호환**: `war_weariness=False` 기본 꺼짐 → **`deity 90/90` 지문 및 `v0.6a`/`b1`/`b2`/`b3` 해시 100% 불변** (`amenities=True` 해시만 양수 단계 `food: 1.0` 교정으로 `🔄 의도된 변경` 명시!)
  - **`env.v06` 부분집합 규약 유지**: `war_weariness`는 켰을 때만 노출; `war_weariness=True`는 `amenities=True` 선행 필수(아니면 `ValueError`). `obs_cities_columns=20`일 때 자국 도시 19열만 채우고 외국 도시 16~18열 `0` 고정(19열 외국 행은 기존 `diplo` 유지).
- 직전 맥락 요약:
  - `S50`(#161)이 `H56`에서 `✅ 통과`(격리 통합 `183 passed`, 로컬 노트북 처리량 끔 `+1.60%` / `b1~b4 vs main -0.81%`).
  - **`H56` 결정 (`S50 §1.1`)**: ②성장 정지 시 식량 보존, ③턴 시작 쾌적도 고정, ④충성도 곱연산은 승인. **① 양수 단계 `food: 1.2/1.1`은 Gathering Storm 실기 규칙(비식량 산출 + 성장률만 증폭)에 맞춰 `1.0`으로 교정**.
  - **`S45 §1.3` 설계 요약**: 상대 주요 문명별 `W_i` 분리 저장(도시국가·야만인 제외), 전투 시 `W_i += B_era * (m_loc + 3*k)`(`B=16/22/28`, `m_loc` 자국 `1`/그 밖 `2`, 아군 사망 `k`), 무전투 턴 `-50`, 전체 평화 턴 `-200`(비율 분배), 강화 시 해당 상대만 `-min(2000, W_i)`, 총 피로도 `M = floor(sum(W_i)/400)`를 인구 많은 도시부터 1씩 `N(pop)` 상한으로 배분, `amenity_surplus()`에서 사치 자원 배분 전 차감. **플레이어 전용 적용**.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/submissions/S45.md` (§1.3, §2, §5.1~5.2), `docs/submissions/S50.md`, `docs/submissions/H56.md`
  - `sim/env.py` (`V06_DEFAULTS`, `_V06B_KEYS`, `city_extra_features`), `sim/world.py` (`amenity_surplus`, 전투/사망/강화 훅), `data/game_constants.json` (`amenities` 블록)
  - `tests/sim/deity_fp.py`, `tests/sim/test_s50_v06b_b4_amenities.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 8~12분 (200시드 비교 포함).

[구현 요구사항]
1. [P0 · `S50 §1.1 #1` 교정 (`data/game_constants.json`, `tests/sim/test_s50_v06b_b4_amenities.py`)]
   - `amenities.levels`의 양수 단계(`min: 5`, `min: 3`) `food`를 `1.2 / 1.1` → **`1.0`**으로 수정하고 `_unverified` 주석을 갱신하세요. 기존 `S50` 테스트 기대값을 맞추고 `🔄 의도된 변경`으로 보고하세요.
2. [P0 · 옵트인 `war_weariness: bool = False` (`S45 §1.3 · §5.1 b5`)]
   - 기본값 `False`, `_V06B_KEYS` 등록, `ancient`/비불리언/`amenities=False` 조합 거부. 켰을 때만 상태·`state_hash()`·`env.v06`·`contract_version="0.6"` 반영.
   - `data/game_constants.json`에 `war_weariness` 수치표 + `calibration_targets` 등록(출전/사망/회복/강화 차감 수치 `⚠️ 확인 필요` 표기).
   - 상대 주요 문명별 `W_i` 저장(스냅샷 왕복 포함), `peace_treaty=True` 강화 시 해당 문명만 `-min(2000, W_i)`, `amenity_surplus()`의 `b5` 주석 위치에 도시별 `W_city` 차감 연결.
   - 관측 19열(`obs_cities_columns=20`): 자국 도시에 `clip(W_city / 5.0, 0.0, 2.0)` (외국 행 19열은 기존 `diplo` 유지, 16~18열 `0.0` 유지).
   - 플레이어 전용 비대칭 및 온라인 속도 회복 보정 미확인(`⚠️`)을 `S51.md`에 명시.
3. [P0 · `prince T120 K=1` 200시드 비교 (`VIC-Classic`)]
   - `b1~b4` (`food=1.0` 교정판) vs `b1~b5` (`+war_weariness`) `K=1` 200시드 승률·평균 `W_city`·불만 비율·`yield_gap` 분포를 표로 보고하세요(`K=2`는 참고 선택).
4. [P1 · L1 검증 및 처리량 A/B]
   - 신규 `tests/sim/test_s51_v06b_b5_war_weariness.py`:
     ① 기본값(`war_weariness=False`) `deity_fp 90/90` · `v0.6a` · `b1` · `b2` · `b3` 해시 불변.
     ② 상대별 `W_i` 분리 누적(자국/원정/아군 사망), 무전투/전체 평화 감쇠(비율 분배·음수 방지), 강화 시 해당 상대만 `-2000` 차감, 도시별 `N(pop)` 상한 배분(인구순·동률 id순), 야만인/도시국가 전투 제외.
     ③ 관측 19열 자국 `[0, 2]` / 외국 `diplo` 공존 및 16~18열 `0` 고정(FoW 무누출).
     ④ 스냅샷 왕복·결정론·`amenities=False` 거부·옵션 불일치 풀 거부.
   - 처리량 A/B(끔 ±1% 이내, 켬 -6% 이내, `b1~b5` 누적 -20% 이내, 바이트코드 병기)를 `docs/submissions/S51.md`에 수록하세요.
- 완료·제출 규칙:
  - `ruff check sim tests/sim` (0건), 신규 파일 `ruff format --check`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s51_v06b_b5_war_weariness.py tests/sim/test_s50_v06b_b4_amenities.py`
  - 제출 직전(1회): `python -m pytest -n 4 tests/sim` (로컬 `-n 2`, 0 failed)
  - `docs/submissions/S51.md` 작성 후 `S51: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[53단계 · 병렬 2 · --amenities CLI + B-3 브릿지 검증 + eval_reward 로그]` 6.3 아스트라 (`A51`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A51]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A51`** (`S50 --amenities` CLI 패스스루 + `B-3` 50:50 Relay+Fresh 브릿지 L1/메모리 프로파일 + `train.jsonl` `eval_reward` 진단 필드) 1건만 수행한다.
  - 기준 `main`: `A50` PR #160, `S50` PR #161, `H56` PR 병합 후 최신 `main`
  - 작업 브랜치: `a51-amenities-cli-and-bridge-eval` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A51.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]`, RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - **기본 16열 · `amenities=False` 100% 하위 호환**: **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변**
  - 기존 PPO 보상·목표 함수·체크포인트 호환성 변경 금지(`eval_reward`는 순수 진단 로그 필드만 추가!)
- 직전 맥락 요약:
  - `A50`(#160)·`S50`(#161)가 `H56`에서 `✅ 통과`(격리 통합 `183 passed`, `v8 20열` + `amenities+loyalty` 교차 정상).
  - **`Gate-H` (`king`) 돌파!**: Kaggle `H-1`(`50a1b` 출발, `v8`, `lr 1e-4/1.5e-4`) 7단계 전 통과; **`h_hp150` (`u15`) `5/32 (15.6%)`** 로 교사(`12.5%`) 추월(`h_ct`는 `pass 64.6%` 수동화 → `Gate-I` 출발점은 `hp150.pt`).
  - **`B-2` (`v0.6a+b1 K=1`, T1→T120) 진단**: `yield_gap` 내정 향상(`cum_y +37.6%`, `R -0.194 → -0.084`), 단 `rollout_conquests = 0/414` + `gamma=0.98` + `steps=512`로 정복 0%. **`B-3` (`--relay-ratio 0.5 --gamma-mode turn --gamma 0.995 --gae-lambda 0.97 --steps 1024`)** 로 해결 예정.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/A50.md`, `docs/submissions/S50.md`, `docs/submissions/H56.md`
  - `rl/relay.py` (`parse_sim_args`, `env_config`), `rl/ppo.py`, `rl/run_gate.py`, `rl/eval_compare.py`
  - `tests/rl/test_a50_cities_20col_and_loyalty_cli.py`, `tests/rl/test_a46_v06a_cli_passthrough.py`, `tests/rl/test_a45_cloud_eval_and_won_metric.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 15~30초.

[구현 요구사항]
1. [P0 · `--amenities` CLI 패스스루 (`rl/relay.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/eval_compare.py`)]
   - `parse_sim_args`에 `--amenities` (`action="store_true"`, 기본 `False`, `v06_overrides` 생략)를 추가하세요.
   - 4진입점(`relay/ppo/run_gate/eval_compare`) 전달, `ancient` 거부, 기본 `False` 시 무흔적(**`Gate-F/G/H/I` SHA-256 4종 불변**).
2. [P0 · `train.jsonl` `eval_reward` 진단 필드 및 `B-3` 혼합 브릿지 검증 (`rl/ppo.py`)]
   - 평가 종료(`evaluate`) 시 평균 최종 보상(`eval_reward`, `yield_gap` 모드에서 `R_T` 추이 추적용)을 `train.jsonl`에 기록하세요. 기존 `fitness`, `best_tie`, `A45/A46` 필수 키 집합 검사를 깨지 않도록 테스트와 함께 확인하세요(`eval_reward`는 순수 로그이며 선택/정렬 기준에 쓰지 않음).
   - `B-3` 모드(`--relay-ratio 0.5` + `--eval-relay-pool` 생략 = 검증 100% 순수 `T1→T120` + `--timeout-reward-mode yield_gap` + `--gamma-mode turn --gamma 0.995` + `--steps 1024`)가 `v0.6a+b1`에서 오류 없이 1 update 완주하는지(Mock/실 `sim` 스모크) 및 RTX 3050 메모리 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB, `worker_torch=[False]`) 통과 여부를 실측하세요.
3. [P1 · 단위 테스트 및 `v0.6a+b1~b4` 드라이런]
   - 신규 `tests/rl/test_a51_amenities_cli_and_bridge_eval.py`:
     ① `--amenities` 기본 무흔적 · 4진입점 전달 · `ancient` 거부 · `worker_torch=[False]` (`--amenities --obs-cities-columns 20`).
     ② `eval_reward` 기록(`yield_gap` 평가에서 `[-1, 1]` 유한값, `fitness`/`best_tie` 불변).
     ③ `B-3` 스모크(`--relay-ratio 0.5`, 검증 풀 미지정 시 순수 `T1→T120` 평가 동작, `--resume` 일치 검사).
     ④ **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변**.
   - `v0.6a+b1~b4 K=1` (`--loyalty --amenities --obs-cities-columns 20 --arch v8`) `run_gate --dry-run` 및 `B-3` `steps=1024` 메모리 프로파일을 `docs/submissions/A51.md`에 수록하세요.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a51_amenities_cli_and_bridge_eval.py tests/rl/test_a50_cities_20col_and_loyalty_cli.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)
  - `docs/submissions/A51.md` 작성 후 `A51: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```
