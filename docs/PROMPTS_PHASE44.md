# 44단계 작업 프롬프트 (docs/PROMPTS_PHASE44.md)

> **실행 순서 안내**:
> 1. **`[44단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**:
>    - **섹션 1 (`A42` · 새 Codex 채팅창 · 최우선 `P0`)**: 옵트인 **`--arch v6` (`InvariantCriticHybridPolicy`)** 구현 (`H47` PR 병합 직후 또는 `main` `a300379` 기준 즉시 착수 가능 — `rl/` 전담).
>    - **섹션 2 (`S42-fix` · Claude PR #133 후속 · 경량 보완)**: **`tests/sim/test_s42_render_from_and_wall_strata.py:324`** Windows CRLF 비교 1줄 수정 후 PR #133 업데이트.
> 2. **`[수동 Merge · 사용자 검토 후]`**: `H47` PR (Gemini · ✅ 통과), `PR #133 (S42-fix 재검증 통과 후)`, `A42` PR을 `main`에 병합합니다. (`CONTRACT v0.4` 동결 유지)
> 3. **`[33차 GPU-31 · A42 병합 직후]`**: [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`GPU-31`** (`--arch v6 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 --sil-coef 0 --critic-warmup-updates 3 --entropy-coef 0.002 --min-stage-updates 10 --handover-weights best --lr 1e-4 --lr-max 1.5e-4`)을 실행합니다. (`A42` `--dry-run` 확인 필수)

---

## 0. Phase 42+ 공통 L1 실행 규칙 (`P1~P5`)

| # | 규칙 | 적용 대상 | 내용 |
|---|---|---|---|
| **P1** | `pytest-xdist` 병렬 기본값 | `tests/sim` / `tests/rl` | **`tests/sim tests/eval`**: 클라우드 `-n 4`, 노트북 로컬 `-n 2` *(미설치 시 1코어 폴백)*. **`tests/rl`**: **1코어(직렬) 기본** *(PyTorch/CUDA 및 RAM 4 GB 보호)*. |
| **P2** | `siege_anatomy --pool-cache <path>` | `S*` (`sim/`) | `--pool-cache runs/pools_<난이도>.json.gz` 재사용 (`runs/`는 `.gitignore` 대상). |
| **P3** | 2단계 L1 (`@pytest.mark.slow`) | `S*` · `A*` 공통 | 작업 중 `-m "not slow"` + 관련 파일만, **제출 직전에만 전체 1회**. |
| **P4** | `deity 90/90` 공용 `session` fixture | `S*` (`tests/sim`) | `tests/sim/deity_fp.py` `deity_fp` 사용. |
| **P5** | 예상 시간·권장 `--jobs` 명시 | `PROMPTS` 공통 | 모든 본 지시에 1줄 명시. |

---

## `[44단계 · 병렬 1 · 최우선 P0]` 6.3 아스트라 (`A42`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A42]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A42`** 1건만 수행한다.
  - 기준 `main`: `H47` PR 병합 후 최신 `main` (직전 `A41` PR #132 `a300379` 기병합)
  - 작업 브랜치: `a42-v6-invariant-critic` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A42.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (`S42-fix` 보완 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 — `PASS`/`FORT` 마스크 차단·보상 페널티 등 인간 정석 하드코딩 절대 금지!
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB; 목표 `VRAM ≤ 70 MiB`, `RAM ≤ 2.6 GiB`)
  - 모든 신규 기능은 옵트인, 기존 `v1~v5` 및 **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`Gate-I`: `414458fb...`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `A41`(#132) `--gae-lambda-mode turn`으로 32차 `GPU-30`(`v5`) 실기에서 **`PASS`가 `53.3% → 2.0%`로 완치**되고 `k8 u1..10 p0`도 `0.9% → 15.9%`로 회복됨(`H47`).
  - 그러나 **`v5`는 `self.critic(h)`가 액터 트렁크 `h`(활성 유닛 중심 `local_map`, `units[0]`, 상대좌표 `offset`)를 공유**하기 때문에, `turn/turn` GAE의 동일 턴 리턴 $G_{\text{turn}}$과 결합하며 동일 턴 유닛 간 `V(s)` 진폭이 `0.064 → 0.226`(최대 `0.596`)으로 폭증함.
  - 이로 인해 `MOVE`(`12.7%`)·`RNG`(`10.3%`, `adv=-0.220`)가 음의 어드밴티지를, `FORT`(`V=+0.055`, 원거리 가능 시 승률 `3.8%`)가 양의 어드밴티지(`sum=+135.1`)를 받는 역전 발생. 반사실 검증에서 동일 턴 평균 `V` 치환 시 편향이 즉시 절반으로 축소됨.
  - 또한 `ent=0.001, lr=1.5e-4, min_upd=15`로 `k1`부터 `FORTIFY` 조기 잠금 발생 → `GPU-31`은 `ent=0.002, lr=1e-4, min_upd=10`으로 완화 예정.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/H47.md`
  - `rl/models.py` (`SpatialEntityPolicy`, `HybridSpatialEntityPolicy`, `build_policy`)
  - `rl/ppo.py` (`collect`, `optimize`, `critic_warmup`, `train.jsonl` 로깅, `arch` 선택)
  - `sim/env.py` L767-L883 (`cities` `col 0`/`4:6`, `units` `col 0`/`9:11` 공개 피처 인덱스 확인용 읽기 전용)
- 완료·제출 규칙 (Phase 42+ 2단계 L1):
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" <신규·관련 테스트 파일>`
  - 제출 직전(1회): **`python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)**
  - `docs/submissions/A42.md` 작성 후 `A42: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A42: 옵트인 `--arch v6` (`InvariantCriticHybridPolicy`) + 큐-불변 크리틱 진단 로그]
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 단독 프로파일 1~2분.

1. [P0 · 옵트인 `--arch v6` (`rl/models.py`, `rl/ppo.py`, `rl/run_gate.py`)]
   - `build_policy("v6")`에 **`InvariantCriticHybridPolicy(HybridSpatialEntityPolicy)`** 를 추가하세요. 기존 `v1~v5` 동작·파라미터·체크포인트 호환성은 100% 보존합니다.
   - **액터 경로**: `HybridSpatialEntityPolicy` (`v5`)와 100% 동일 (같은 입력·레이어·로짓 산출).
   - **크리틱 경로(`self.critic` — 완전 분리된 독립 모듈)**:
     - 액터 트렁크 `h`, `local_map`, `units[0]`, `cities[0]` 활성 플래그, 모든 상대좌표 `(dr, dc)`를 **절대 사용하지 않습니다.**
     - 공개 상태 피처만 사용:
       - `global` (32차원), `tech_civic` (32차원)
       - `cities`: `col 0`(`is_active_city`)과 `col 4:6`(`dr, dc`)을 제거한 13차원(`cols [1,2,3,6..15]`) → 공유 MLP 인코더 → `cities_mask` 기준 **순열 불변 `mean` · `sum` · `max`** 풀링
       - `units`: `col 0`(`is_active_unit`)과 `col 9:11`(`dr, dc`)을 제거한 13차원(`cols [1..8,11..15]`) → 공유 MLP 인코더 → `units_mask` 기준 **순열 불변 `mean` · `sum` · `max`** 풀링
     - `critic_warmup=True`일 때 기존 `self.model.critic.parameters()`만 업데이트되는 경로(`rl/ppo.py` L534)가 새 독립 크리틱 전체(인코더 + MLP 헤드)를 정상 포함하고 **액터 파라미터 그래디언트가 0.0**임을 보장하세요.
   - `rl/ppo.py`·`rl/run_gate.py` CLI `--arch` choices에 `"v6"`를 추가하세요(기본값 불변, `Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변).

2. [P1 · 읽기 전용 진단 로그 (`rl/ppo.py`)]
   - `train.jsonl`에 읽기 전용 진단 2종을 추가하세요(관측·보상·마스크·그래디언트 영향 0):
     - `rollout_v_turn_std`: 동일 롤아웃·동일 에피소드·동일 공개 `global[0]` 턴 내에서 결정 수가 2 이상인 턴들의 `value` 표준편차 평균(해당 턴이 없으면 `None`).
     - `rollout_entropy`: 롤아웃 `dist.entropy()` 평균(실측 정책 붕괴 조기 감지용).

3. [P1 · 단위 검증 및 33차 `GPU-31` `--dry-run`]
   - 신규 `tests/rl/test_a42_v6_invariant_critic.py`로 아래 5항목을 검증하세요:
     ① **크리틱 큐-불변성**: 동일 공개 엔티티 집합에서 `local_map` 변경, `cities`/`units` 행 순서 셔플, `col 0` 활성 플래그 이동, `offset (dr, dc)` 평행이동 시 `v6` 크리틱 `V(s)`가 `atol=1e-5` 이내로 일치함(반면 `v5`는 달라짐).
     ② **액터/크리틱 그래디언트 완전 분리**: `critic_warmup=True` 역전파 시 액터 파라미터 `.grad`가 `None` 또는 전부 `0.0`, 독립 크리틱 전체 파라미터에는 유한 그래디언트 생성.
     ③ **회귀·하위 호환**: `v1~v5` 모델 출력/체크포인트 복원 정상, `Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변(`I: 414458fb...`).
     ④ **진단 로그**: `rollout_v_turn_std`(불변 크리틱 시 `≈ 0.0`) 및 `rollout_entropy` 정합성.
     ⑤ **프로파일(`A42_PROFILE=1`)**: `v6` Mock, AMP, `6×2×512`, `worker_torch=[False]*6`, **`VRAM ≤ 70 MiB`**, **`RAM ≤ 2.6 GiB`**.
   - 33차 `GPU-31` **`--dry-run`** 결과를 `docs/submissions/A42.md`에 수록하세요:
     ```powershell
     .venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 `
       --arch v6 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 `
       --run-tag a42_r33_v6_turn_glam --handover-weights best --min-stage-updates 10 `
       --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 `
       --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 `
       --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools `
       --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 `
       --lr 1e-4 --lr-max 1.5e-4 --eval-policy greedy --stop-on-gate-pass --dry-run
     ```
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, 제출 직전 1회 `python -m pytest -q tests/rl tests/eval` (0 failed).
```

---

## `[44단계 · 병렬 2 · 경량 보완]` Claude (`S42-fix`) 프롬프트 — **PR #133 기존/새 Claude 채팅창**

```text
[인수인계 프롬프트 — Claude용 · S42-fix (PR #133 Windows CRLF 1줄 수정)]
- 역할·범위: PR #133 (`claude/cool-keller-psq1a4`, `6925251`)의 Windows `.venv` 교차 감사(`H47`)에서 발견된 테스트 1줄 실패를 수정한다.
  - 수정 허용: `tests/sim/test_s42_render_from_and_wall_strata.py` (324행 부근 1건), `docs/submissions/S42.md`(결과 1줄 갱신 선택)
  - 수정 금지: `sim/`, `data/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 실패 상세 (`H47` Windows `.venv` 실측: `1 failed, 89 passed, 1 skipped`):
  - `tests/sim/test_s42_render_from_and_wall_strata.py:324` (`test_v05_wall_strata_cli_json_and_crlf`):
    `assert js.read_bytes() == _bytes(_small_strata())`
  - 원인: Windows에서 텍스트 모드로 저장된 `js.read_bytes()`는 `\r\n`을 포함하지만 `_bytes()`는 `\n`만 생성해 바이트 불일치 발생 (`sim/siege_anatomy.py` 본체 로직은 정상!).
- 수정 지시:
  - `js.read_bytes().replace(b"\r\n", b"\n") == _bytes(_small_strata())` 로 정규화 비교하세요(`_crlf_safe(js.read_bytes())`는 기존 유지).
  - 검증: `ruff check tests/sim/test_s42_render_from_and_wall_strata.py` (0건) + `python -m pytest -q tests/sim/test_s42_render_from_and_wall_strata.py -k test_v05_wall_strata_cli_json_and_crlf` (예상 ~30초) + `python -m pytest -q -m "not slow" tests/sim/test_s42_render_from_and_wall_strata.py`.
  - 동일 브랜치(`claude/cool-keller-psq1a4`)에 커밋·푸시해 PR #133을 갱신하세요 (**Merge 금지** — `H*` 재확인 후 사용자 병합).
```
