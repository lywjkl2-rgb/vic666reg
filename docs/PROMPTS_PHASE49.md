# 49단계 작업 프롬프트 (docs/PROMPTS_PHASE49.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[수동 Merge · 선행]`**: `A46` PR #147, `S46` PR #148, `H52` PR 순으로 `main` 병합 (`H51-sync` PR #146 기병합 `c33cfd8`).
> 2. **`[49단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`A47` · 새 Codex 채팅창 · 최우선 `P0`)**: 옵트인 **`--arch v8`** (`self.ranged_context` 분리, `+896` params) + 옵트인 **`--logit-mean-l2-coef`** (`mean_legal(z)²` 평균 오프셋만 억제, 마진 보존).
>    - **섹션 2 (`S47` · 새 Claude Code 채팅창 · 병렬 2)**: `S45 §5.1` **`b1`** 옵트인 구현 (`conquest_edge_fixes` + `rome_capture_effects`, 모두 기본 꺼짐, `deity 90/90` 불변).
> 3. **`[38차 GPU-36 · A47 병합 직후]`**: `v8` + `--logit-mean-l2-coef`로 `Gate-G contact` 최종 돌파 → **`v0.6a` 1단계(`prince · T120 · K=1 · yield_gap`)** 파일럿!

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

## `[49단계 · 병렬 1 · 최우선 P0]` 6.3 아스트라 (`A47`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A47]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A47`** 1건만 수행한다.
  - 기준 `main`: `A46` PR #147, `S46` PR #148, `H52` PR 병합 후 최신 `main` (`H51-sync` PR #146 기병합 `c33cfd8`)
  - 작업 브랜치: `a47-v8-split-ranged-context-and-mean-logit-l2` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A47.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입(특정 행동 강제/마스킹/보상 페널티 금지 — 합법 행동 전체에 대칭인 수학적 정규화만 허용)
  - `worker_torch=[False]`, RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB; 목표 `VRAM ≤ 80 MiB`, `RAM ≤ 2.6 GiB`)
  - **`v1~v7` 구조·체크포인트 100% 무변경**, `--logit-mean-l2-coef` 기본값 `0.0` → **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`gate_i: 414458fb...`)
- 직전 맥락 요약:
  - `GPU-35`(`v7`, `r36_k8_best`→`assembly min_upd=40`→`contact`, `logit-l2=0.001`)에서 **`assembly 0.3125 @ u15`** 돌파 및 **`contact` 전 구간 원거리 붕괴 차단(`u70 RNG 84.2%`, `pingpong 33.0%`, 신규 `[0, 2]` 정복)** 성공.
  - 그러나 `contact` `best 0.125 @ u70`(하한 `0.1875` 대비 2판 차). `H52` 전술 해부로 남은 2대 원인 확정:
    ① `v7`에서 18개 원거리 타깃(`R=+5.93`, 3배 슬롯)이 `self.move`의 `self.context = Linear(27, 32)`를 공유해 장거리 행군(`4..8/≥9 [C]`)이 `v5(60~65%)`/`v6(50%)`에서 `37~38%`로 희석됨.
    ② `--logit-l2-coef 0.001` (`mean(z²)`)가 공통 오프셋뿐 아니라 `M−P` 마진까지 `0`으로 수축(`u01 +2.58 → u55 +0.11 → u70 +0.45`)시켜 후방 `PASS`가 `36.1%`로 반등함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/H52.md`
  - `rl/models.py` (`SpatialEntityPolicy`, `SymmetricRangedHybridPolicy`, `build_policy`), `rl/ppo.py` (`legal_logit_l2`, `PPO.update`, `train`, CLI), `rl/run_gate.py` (CLI `--arch` 및 passthrough)
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 5~15초.

[구현 요구사항]
1. [P0 · 옵트인 `--arch v8` (`rl/models.py`, `rl/ppo.py`, `rl/run_gate.py`, 등 `--arch` 목록)]
   - `SymmetricRangedHybridPolicy`(`v7`)를 상속한 `SplitRangedContextHybridPolicy` (`arch = "v8"`)를 추가하세요.
   - `self.ranged_context = nn.Sequential(nn.Linear(24 + 3, 32), nn.SiLU())` (`+896` params)를 신설해 `_ranged_logits`의 18개 원거리 타깃은 `self.ranged_context`만 사용하고, `self.move`의 6방향은 `self.context`만 사용하도록 **완전히 분리**하세요(반드시 ring-1 6타깃도 `move_pooled`를 재사용하지 않고 `self.ranged_context`로 계산!).
   - `self.critic`(`InvariantCritic`) 격리 및 `v1~v7` 코드·파라미터 완전 불변. `rl/run_gate.py` 등 `--arch` choices가 있는 모든 진입점에 `"v8"` 추가(기본값 불변).
2. [P0 · 옵트인 `--logit-mean-l2-coef` (`rl/ppo.py`, `rl/run_gate.py`, 기본 `0.0`)]
   - 상태별로 합법 행동 로짓의 **평균의 제곱** `mean_legal(z)²`을 배치 평균해 액터 손실에 `+ logit_mean_l2_coef * penalty`로 더하세요:
     - `denom = mask.sum(-1).clamp_min(1)`
     - `mean_legal = logits.masked_fill(~mask, 0.0).sum(-1) / denom`
     - `penalty = mean_legal.square().mean()`
   - 수학적 핵심: 모든 합법 행동 로짓에 같은 상수 `+c`를 더하면 패널티가 증가하고(`(mean+c)²`), **로짓 간 차이(`M−P`, `R−M`)는 그래디언트가 정확히 `0`**이라 마진을 전혀 수축시키지 않습니다!
   - `train.jsonl`에 `logit_mean_l2_coef`, `logit_mean_l2_loss` 기록(기본 `0.0`). 재개 시 로그와 계수 일치 검사(`--logit-l2-coef`와 동일 규칙).
   - 기본값(`0.0`)일 때 `Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변.
3. [P1 · 단위 테스트 및 38차 `GPU-36` `--dry-run`]
   - 신규 `tests/rl/test_a47_v8_and_mean_logit_l2.py`:
     ① `v8` 파라미터 수(`v7 + 896`), `v1~v7` 불변, ring-1 원거리 포함 **18개 원거리 타깃 그래디언트가 `self.context`로 0**, **6개 이동 방향 그래디언트가 `self.ranged_context`로 0**, 크리틱 격리 검증.
     ② `legal_logit_mean_l2`: 합법 로짓 전체에 공통 오프셋 `+5.0` 추가 시 패널티 증가·수축 그래디언트 생성, **합법 로짓 차이(`z_i - z_j`)에 대한 그래디언트가 정확히 `0` (`grad_i == grad_j`)**, 불법 슬롯(`-1e9`) 미포함 검증.
     ③ `--logit-mean-l2-coef 0.0`일 때 직전 `PPO.update` 결과·그래디언트 완전 동일, 재개 불일치 거부.
     ④ **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변**(`gate_i: 414458fb...`).
     ⑤ `worker_torch=[False]` 및 체크포인트 저장·복원(`arch="v8"`).
   - 38차 `GPU-36` `--dry-run` 결과 및 권장 `--logit-mean-l2-coef` (`0.005` vs `0.01`) 1줄 메모를 `docs/submissions/A47.md`에 수록하세요:
     .venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --arch v8 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 --run-tag a47_r38_v8_ml2 --handover-weights best --min-stage-updates 10 --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 --logit-mean-l2-coef 0.01 --eval-at-start --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 --lr 1e-4 --lr-max 1.5e-4 --eval-policy greedy --stop-on-gate-pass --dry-run
   - 평가 재현성: 체크포인트 내부 `iteration` 및 평가 장치/정밀도/배치 방식 병기.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a47_v8_and_mean_logit_l2.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)
  - `docs/submissions/A47.md` 작성 후 `A47: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[49단계 · 병렬 2 · v0.6b b1 옵트인]` Claude (`S47`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S47]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S47`** (`S45 §5.1` **`b1`** 옵트인 구현) 1건만 수행한다.
  - 기준 `main`: `A46` PR #147, `S46` PR #148, `H52` PR 병합 후 최신 `main` (`S44` PR #140 `52240ec`, `S45` PR #143 기병합)
  - 작업 브랜치: `s47-v06b-b1-edge-fixes-and-rome-capture` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S47.md`
  - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · Windows CRLF 호환(`\r\n → \n`)
  - **신규 옵션 2종 모두 기본 꺼짐** (`conquest_edge_fixes=False`, `rome_capture_effects=False`) → **`v0.4` `deity 90/90` 지문 및 기존 `v0.6a` 기본 동작(옵션 미지정) 바이트 단위 100% 불변!**
- 직전 맥락 요약:
  - `S45`(#143) §5.3 결정 11건이 `H51`에서 전부 권장안 채택됨(`#1` 트라야누스 옵트인 보완, `#8` `defeat_known` 안개 속 멸망 은닉, `#9` `conquest_edge_fixes` 별도 옵트인).
  - `S46`(#148) 3,168판 실측에서 `v0.6a` prince `②` 멸망 문명 전쟁 수 잔존 **`17.5%`**, `③` 야만인 파괴 후 주요 문명 `alive=True` **`3.1%`(안개 속 파괴 `25/25`)**, `①` 재점령 `+3` 중복 **`2.0~3.5%`** 확인 → `K ≥ 2` 진입 전 `b1` 선제 구현 확정.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/submissions/S44.md`, `docs/submissions/S45.md`, `docs/submissions/S46.md`, `docs/submissions/H52.md`
  - `sim/env.py` (`V06_DEFAULTS`, `_obs_global` `global[24]`, `_export_state`/`_restore`), `sim/world.py` (`_capture_city`, `_destroy_city`, `found_city` L1088-1097, `_after_city_lost`, `refresh_vision`), `sim/snapshot_pool.py` (`check_env`)
  - `tests/sim/deity_fp.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 3~6분.

[구현 요구사항]
1. [P0 · 옵트인 `conquest_edge_fixes: bool = False` (`S45 §3`, `S46 §3`)]
   - 기본값(`False`)일 때 `config`/`state_hash`/`contract_version` 무흔적. 켜지면 `contract_version = "0.6"`(및 `SnapshotPool.check_env` 불일치 거부).
   - **① 재점령 `+3` 중복 차단**: 도시 id별 1회만 `_moment("enemy_city_captured")` 지급, 원소유자가 `PLAYER`인 도시 탈환 시 0회(지급 집합은 옵션 활성 시에만 상태에 저장·직렬화).
   - **② 멸망 문명 `global[24]` 잔존 차단 + FoW `defeat_known` 분리**: 내부 `alive`와 공개 `defeat_known`을 분리하세요. 플레이어가 마지막 도시를 직접 점령하거나 그 파괴를 **시야 내에서** 확인한 경우에만 `defeat_known = True`로 전환하고, 그 이후에만 `at_war = False`로 정리(관측 `global[24]`·외교 마스크 누출 0건!).
   - **③ 야만인 파괴 후 `alive=True` 차단**: `_destroy_city`에서도 마지막 도시를 잃으면(주요 문명·도시국가 공통) `alive = False`로 전환하고 잔여 유닛을 처치 수 증가 없이 제거하세요(`S44` `continue_after_capital`과 함께 켜질 때 포함).
2. [P0 · 옵트인 `rome_capture_effects: bool = False` (`S45 §4.2`)]
   - 기본값(`False`)일 때 무흔적. 켜지면 플레이어가 도시 점령 시 `TRADING_POST` 부여(이미 있으면 생략) 및 수도에서 15타일 이내면 `_build_road` 호출.
   - **기념비(`MONUMENT`)는 점령 시 새로 지급하지 않음**(원래 있던 기념비만 유지).
3. [P1 · L1 검증 및 처리량 A/B]
   - 신규 `tests/sim/test_s47_v06b_b1.py`:
     ① 두 옵션 모두 꺼짐(생략·명시) 시 `deity_fp` 90/90 지문 100% 불변 및 기존 `v0.6a` 16판 해시 불변.
     ② `conquest_edge_fixes=True`: ① 재점령/자국 도시 탈환, ② `global[24]` 공개 멸망 후 해제 + 안개 속 야만인 멸망 시 관측/마스크 불변(`defeat_known=False`), ③ 야만인 마지막 도시 파괴 시 `alive=False` 및 잔여 유닛 제거 검증.
     ③ `rome_capture_effects=True`: 점령 시 `TRADING_POST`·수도 15타일 이내 도로 생성(16타일+ 미생성), 무료 기념비 미지급, 결정론 검증.
     ④ `state_hash()` 결정론, 스냅샷 저장·복원 및 옵션 불일치 풀 거부 검증.
   - 짧은 처리량 A/B(끔 vs 켬, 목표: 끔 ±1% 이내, 켬 -6% 이내)를 `docs/submissions/S47.md`에 보고하세요.
- 완료·제출 규칙:
  - `ruff check sim tests/sim` (0건; `ruff format`은 기존 59파일 미정렬 상태이므로 신규 파일만 정렬 확인)
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s47_v06b_b1.py`
  - 제출 직전(1회): `python -m pytest -q -n 2 tests/sim` (클라우드 `-n 4`, 0 failed)
  - `docs/submissions/S47.md` 작성 후 `S47: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```
