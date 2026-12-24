# 51단계 작업 프롬프트 (docs/PROMPTS_PHASE51.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[수동 Merge · 선행]`**: `S48` PR #155(`s48-v06b-b2-peace-treaty`) 및 `H54` PR 순으로 `main` 병합 (`A48` PR #153 · `H53-fix` PR #154 기병합 `0c87633`).
> 2. **`[51단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S49` · 새 Claude Code 채팅창 · 병렬 1)**: `S48 §3` 1안(`defeat_mil` 소패치) + `S45 §5.1 b3` 옵트인 `obs_cities_columns=20` 뼈대 + `loyalty=False`.
>    - **섹션 2 (`A49` · 새 Codex 채팅창 · 병렬 2)**: `rl/relay.py` `--peace-treaty` 패스스루 + 클라우드 CPU 대타용 `rl/run_gate.py` `--eval-interval`/`--seed` + CPU `update` 스레드 경량 최적화 + `b3` 20열 체크포인트 0-확장 설계 메모.
> 3. **`[클라우드 주력 학습 · 병렬 실행]`**: 노트북 GPU 대신 [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 A-1(A/B 2병렬)** `v8` 풀체인 `from scratch` (`ml2=0.01, l2=0.0002, min_upd=20`)를 **`Save Version → Save & Run All (Commit)`**으로 투입합니다. *(완료 후 `.tar.gz`는 `eval.sync_ckpts import-tar`로 1줄 회수!)*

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

## `[51단계 · 병렬 1 · defeat_mil 보강 + v0.6b b3 20열/충성도]` Claude (`S49`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S49]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S49`** (`S48 §3` 1안 `defeat_mil` + `S45 §5.1 b3` 옵트인 `obs_cities_columns=20` 뼈대 및 `loyalty`) 1건만 수행한다.
  - 기준 `main`: `S48` PR #155, `H54` PR 병합 후 최신 `main` (`A48` #153 · `H53-fix` #154 기병합 `0c87633`)
  - 작업 브랜치: `s49-defeat-mil-and-b3-loyalty` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S49.md`
  - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · Windows CRLF 호환(`\r\n → \n`)
  - **기본값 100% 하위 호환**: `obs_cities_columns=16`, `loyalty=False`, `peace_treaty=False` 기본 시 **`deity 90/90` 지문 및 기존 `v0.6a`/`b1`/`b2` 해시 100% 불변**
  - **`env.v06` 부분집합 규약 유지** (`b3` 규칙 키는 켰을 때만 노출; `obs_cities_columns`는 표시 옵션이므로 `_NOT_STATE_CONFIG`에 배치 → `state_hash()`/스냅샷 불변)
- 직전 맥락 요약:
  - `S48`(#155)이 `H54`에서 `✅ 통과`(격리 통합 `77 passed`, `v0.6a+b1` 200시드 기준선 `K=1 38.5% / K=2 4.0%`, 20턴 무조건 수락 제외 승인).
  - `S48 §3`에서 안개 속 멸망 문명 강화 제안 `35/35`건이 모두 생존 최강 AI보다 플레이어가 압도적으로 강한 상황이었음 → **`H54`에서 1안(`defeat_mil` 저장 후 동일 `1.8×` 판정) 채택 확정.**
  - `S45 §2 · §5.1 b3 · §5.3`: `cities` `(8, 20)` 옵트인(`16: loyalty`, `17: loyalty_delta`, `18: amenity_surplus`, `19: weariness/diplo`), 자유 도시 생략·즉시 이전(#7), [백과] 3단계 충성도 벌점표 기본값(#5), `CONTRACT v0.2` 39행 기념비 문구 오류 참고.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/submissions/S45.md` (§2, §3, §4.2, §5.1~5.3), `docs/submissions/S48.md`, `docs/submissions/H54.md`
  - `sim/env.py` (`OBS_SPEC`, `_obs_cities`, `_NOT_STATE_CONFIG`, `V06_DEFAULTS`, `_V06B_KEYS`, `_v06_options`), `sim/world.py` (`_check_elimination`, `propose_peace_nearest`, `owner_military_strength`), `sim/obs_audit.py`, `data/game_constants.json`
  - `tests/sim/deity_fp.py`, `tests/sim/test_s48_v06b_b2.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 8~12분 (200시드 기준선 비교 포함).

[구현 요구사항]
1. [P0 · `S48 §3` 1안 `defeat_mil` 소패치 (`sim/world.py`)]
   - `conquest_edge_fixes` + `peace_treaty` 활성 시 문명이 안개 속에서 멸망(`_check_elimination(..., seen=False)`)하는 순간의 `owner_military_strength(old)`를 `pl["defeat_mil"]`에 저장하세요(옵션 끔 시 무흔적).
   - `propose_peace_nearest`에서 `not pl["alive"]`인 경우 무조건 거절 대신 `defeat_mil >= war_superiority_ratio * self.military_strength()`로 판정해 약했던 멸망 문명은 수락·휴전 처리되도록 하세요.
   - `S48 §3` 재실측으로 `35/35` 간접 단서 해소 여부를 수치로 보고하세요.
2. [P0 · `S45 §2 · §5.1 b3` 옵트인 `obs_cities_columns=20` 뼈대 + `loyalty: bool = False`]
   - 표시 옵션 `obs_cities_columns` (기본 `16`, 허용 `(16, 20)`): `_NOT_STATE_CONFIG`에 넣어 `state_hash()`/스냅샷/풀 호환을 유지하고, `OBS_SPEC` 및 `env.observation_space`를 환경별 값으로 반환하세요(`sim/obs_audit.py` 포함).
   - 열 매핑(`S45 §2`): `0~15` 불변, `16: loyalty (L/100)`, `17: loyalty_delta (clip(ΔL/20, -1.5, 1.5))`, `18: amenity_surplus (0 — b4 대기)`, `19: weariness/diplo` (자국 `0 — b5 대기`; 외국 주요 문명: 전쟁 `1`, 휴전 `-남은턴/10`, 그 밖 `0`, 도시국가 `0` — 공개 기억 소유자·외교 상태만 사용!). 외국 도시의 16~18열은 `0` 고정.
   - 규칙 옵션 `loyalty: bool = False` (기본 꺼짐, `_V06B_KEYS`, `ancient`/비불리언 거부): `data/game_constants.json`에 `loyalty` 표 + `calibration_targets` 등록([백과] 3단계 벌점표 기본값, 자유 도시 생략·즉시 이전, 점령 직후 `50` / 불명 수치는 `⚠️ 확인 필요` 표기).
   - `S45 §4.2`: 목욕탕(`BATH`) 건설 후 기념비(`MONUMENT`) 슬롯 복원 여부를 검토하고, 필요 시 `loyalty` 활성 시에만 안전 적용하세요(불필요 시 이유 명시).
   - `b3` 활성 시 `eval` 비교용 `prince T120 K=1/K=2` (200시드, `v0.6a+b1+b2` vs `+loyalty`) 승률·이탈 건수를 보고하세요.
3. [P1 · L1 검증 및 처리량 A/B]
   - 신규 `tests/sim/test_s49_defeat_mil_and_b3_loyalty.py`:
     ① 기본값(`16`, `loyalty=False`) `deity_fp 90/90` · `v0.6a` · `b1` · `b2`(강화 끔) 해시 불변.
     ② `defeat_mil`: 약한 안개 멸망 문명 수락·휴전 / 강한 안개 멸망 문명 거절·쿨다운 짝 비교(관측·마스크 무누출).
     ③ `obs_cities_columns=20`: 같은 스냅샷을 16열/20열 양쪽 로드 가능, `state_hash()` 불변, 외국 도시 16~18열 0 고정, 19열 외교 상태 공개 정보만 사용.
     ④ `loyalty`: 충성도 경계(0 이탈/멸망/점령 점수 0회, 100 상한, 이탈로 마지막 도시 상실 시 멸망), 스냅샷 왕복·옵션 불일치 거부.
   - 짧은 처리량 A/B(끔 ±1% 이내, 켬 -6% 이내)를 `docs/submissions/S49.md`에 수록하세요.
- 완료·제출 규칙:
  - `ruff check sim tests/sim` (0건), 신규 파일 `ruff format --check`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s49_defeat_mil_and_b3_loyalty.py tests/sim/test_s48_v06b_b2.py`
  - 제출 직전(1회): `python -m pytest -n 4 tests/sim` (로컬 `-n 2`, 0 failed)
  - `docs/submissions/S49.md` 작성 후 `S49: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[51단계 · 병렬 2 · peace_treaty CLI + 클라우드 CPU 학습 편의 + 20열 확장 메모]` 6.3 아스트라 (`A49`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A49]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A49`** 1건만 수행한다.
  - 기준 `main`: `S48` PR #155, `H54` PR 병합 후 최신 `main` (`A48` #153 · `H53-fix` #154 기병합 `0c87633`)
  - 작업 브랜치: `a49-peace-cli-and-cloud-cpu-opts` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A49.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]`, RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (새 CLI 옵션은 명시 시에만 출력!)
- 직전 맥락 요약:
  - `A48`(#153)이 `H54`에서 `✅ 통과`(`v7→v8` diff=0.0 실증, `b1` 2플래그 전달).
  - `GPU-37` 절제 실증(`H54`): `r36_k8(v7)` 계보는 `pure_ecap_ctx = -0.23 (C>F 0%)` 부호 반전 확정 → 워밍업 영구 중단, **`v8` 처음부터(`from scratch`)** 학습으로 전환!
  - 클라우드 대타 전환(`H54`): Kaggle 무료 CPU-only(`4 vCPU`)가 `contact` 70회 `~37분`(로컬의 `1.25배`, 2~3병렬 시 실질 `1.6~3.2배`) → 노트북 부하 85% 이관 결정.
  - `S48`(#155)이 `peace_treaty`(`PH_CITY` 92번)를 추가했으나 `rl/relay.py`에 `--peace-treaty`가 아직 없음. 또 `S49`가 `obs_cities_columns=20` 뼈대를 병렬 구현 중.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/H54.md`, `docs/submissions/S48.md` (§6)
  - `rl/relay.py` (`parse_sim_args`), `rl/run_gate.py` (`training_args`, `main`), `rl/models.py` (`SpatialEntityPolicy`, `InvariantCritic`), `rl/ppo.py`, `rl/mock_env.py`
  - `tests/rl/test_a48_v7_to_v8_and_b1_cli.py`, `tests/rl/test_a46_v06a_cli_passthrough.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 5~15초.

[구현 요구사항]
1. [P0 · `--peace-treaty` CLI 패스스루 (`rl/relay.py`)]
   - `rl/relay.py` `parse_sim_args`에 `--peace-treaty` (`action="store_true"`)를 추가하세요(기본 `False`, `v06_overrides`에서 기본값 생략 → `v0.4` 무흔적 유지).
   - `rl.relay` / `rl.ppo` / `rl.eval_compare` / `rl.run_gate` 4진입점 모두에서 기본 무흔적, 옵트인 전달, `ancient` 거부를 단위 테스트로 검증하세요.
   - `rl/mock_env.py`에서 `PH_CITY` 92번과 `PH_UNIT` 92번 처리가 충돌하지 않는지 확인하세요(`S48` §1 참고).
2. [P0 · 클라우드 CPU 대타 학습 편의 (`rl/run_gate.py`)]
   - `rl/run_gate.py`에 옵트인 `--eval-interval <N>` 및 `--seed <N>` 오버라이드를 추가하세요(미지정 시 기존 기본값 출력 무변경 → **`Gate-F/G/H/I` SHA-256 4종 불변!**).
   - Kaggle 4 vCPU 환경에서 병렬 시드 스윕 시 평가 주기를 `10`으로 늘려 벽시계 시간을 단축하고, 서로 다른 시드를 재현 가능하게 분리할 수 있도록 하세요.
   - CPU 전용(`--no-amp`) 실행 시 `torch.get_num_threads()`가 과다 경쟁하지 않도록(또는 현재 값 측정) 1회 마이크로 벤치마크(옵트인 `--cpu-threads` 추가 여부는 실측 이익 ≥ 10%일 때만 결정) 결과를 `A49.md`에 수치로 보고하세요.
3. [P1 · `S49` `b3` (`obs_cities_columns=20`) 대비 설계 검토 메모 (코드 변경 금지)]
   - `docs/submissions/A49.md`에 10~15줄로 정리: `rl/models.py`(`cities` 인코더 `Linear(16→20)` + `InvariantCritic.cities` `Linear(13→17)`), 기존 16열 체크포인트의 새 4열 가중치 `0` 확장 등가성 유지 방안, `rl/mock_env.py` 및 `rl/ppo.py` 영향 파일 목록.
4. [P1 · 단위 테스트 및 Kaggle `v8` 스윕 `--dry-run`]
   - 신규 `tests/rl/test_a49_peace_cli_and_cloud_opts.py`:
     ① `--peace-treaty` 기본 무흔적 · 4진입점 전달 · `ancient` 거부 · `worker_torch=[False]`.
     ② `run_gate.py` `--eval-interval 10 --seed 101` 오버라이드 반영 + 미지정 시 `Gate-F/G/H/I` SHA-256 4종 불변.
   - Kaggle 4 vCPU `v8` 풀체인 `from scratch` (`--workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp --eval-interval 10 --seed 101 --arch v8 --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --min-stage-updates 20`) 드라이런 명령·결과를 `docs/submissions/A49.md`에 수록하세요.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a49_peace_cli_and_cloud_opts.py tests/rl/test_a48_v7_to_v8_and_b1_cli.py tests/rl/test_a46_v06a_cli_passthrough.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)
  - `docs/submissions/A49.md` 작성 후 `A49: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```
