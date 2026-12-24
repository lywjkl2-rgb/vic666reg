# 45단계 작업 프롬프트 (docs/PROMPTS_PHASE45.md)

> **실행 순서 안내 (권장안 A 채택)**:
> 1. **`[45단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**:
>    - **섹션 1 (`A43` · 새 Codex 채팅창 · 최우선 `P0`)**: 옵트인 **`--arch v7` (`SymmetricRangedHybridPolicy`)** — `v6`의 `self.ranged` 헤드에 `self.move`와 대칭인 18방향 개체 컨텍스트 부여 (`ranged ATK 2.1%` 단일 병목 해소).
>    - **섹션 2 (`S43` · 새 Claude Code 채팅창 · 경량 설계 준비)**: `CONTRACT v0.6` 장기 전략·현실화(비수도 성벽, 점령 후 계속 진행, 충성도·쾌적도·전쟁피로도) **문서 전용 설계 메모** (`sim/` 코드 수정 0건!).
> 2. **`[수동 Merge · 사용자 검토 후]`**: `H48` PR, `A43` PR, `S43` PR을 `main`에 병합합니다. (`CONTRACT v0.4` 동결 유지)
> 3. **`[34차 GPU-32 · A43 병합 직후]`**: [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`GPU-32`** 실행 → `Gate-G` 완주 직후 [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)로 200~1,000시드 대규모 검증 및 `CONTRACT v0.6` 장기 전략 모드로 전환합니다.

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

## `[45단계 · 병렬 1 · 최우선 P0]` 6.3 아스트라 (`A43`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A43]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A43`** 1건만 수행한다.
  - 기준 `main`: `H48` PR 병합 후 최신 `main` (직전 `A42` PR #135 `9c06156` 기병합)
  - 작업 브랜치: `a43-v7-symmetric-ranged-context` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A43.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 — 원거리 공격 강제/마스크 조작/보상 페널티 절대 금지!
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB; 목표 `VRAM ≤ 75 MiB`, `RAM ≤ 2.6 GiB`)
  - 모든 신규 기능은 옵트인, 기존 `v1~v6` 및 **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`Gate-I`: `414458fb...`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `A42`(#135) `--arch v6` (큐-불변 독립 크리틱)으로 33차 `GPU-31`에서 **`PASS`·`FORT`가 동시 완치**됨(`후방 P+F 2.2~16.2%`, `k8` 진입 `v_turn_std=0.0111`, `pingpong 33.4%` 교사 초과 달성, `행군 ≥9 [C] 49.9%` 교사 근접, `H48`).
  - 남은 단 하나의 병목은 **`self.ranged` 헤드 비대칭성**: `rl/models.py`에서 `self.move`는 `(local[:, :6], *pooled)` (+128차원 개체 방향 컨텍스트)를 받고 ~95% 결정에서 학습되지만, **`self.ranged`는 `local`만 받고** ~3% 결정에서만 합법이라 `prob(M) 0.547→0.776`이 `prob(R) 0.300→0.065`를 압도함(`r33_k8_u10` 원거리 `86.2%` → `r33_k8_best` `2.1%`, 사격 대신 `MOVE 93.0%`).
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/H48.md`
  - `rl/models.py` (`SpatialEntityPolicy`, `InvariantCriticHybridPolicy`, `build_policy`)
  - `rl/ppo.py` (`--arch` choices, `estimated_tensor_bytes`), `rl/run_gate.py` (`--arch` choices)
  - `sim/hexgrid.py` (`DIRS`, `RANGED_OFFSETS` 18개 오프셋 확인용 읽기 전용)
- 완료·제출 규칙 (Phase 42+ 2단계 L1):
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" <신규·관련 테스트 파일>`
  - 제출 직전(1회): **`python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)**
  - `docs/submissions/A43.md` 작성 후 `A43: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A43: 옵트인 `--arch v7` (`SymmetricRangedHybridPolicy`)]
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 단독 프로파일 1~2분.

1. [P0 · 옵트인 `--arch v7` (`rl/models.py`, `rl/ppo.py`, `rl/run_gate.py`)]
   - `build_policy("v7")`에 **`SymmetricRangedHybridPolicy(InvariantCriticHybridPolicy)`** 를 추가하세요. 기존 `v1~v6` 동작·파라미터·체크포인트 호환성은 100% 보존합니다.
   - `InvariantCritic`·액터 트렁크 `h`·`self.move`·`self.actor` 경로는 `v6`와 100% 동일하게 유지합니다.
   - **`self.ranged` 헤드 대칭 컨텍스트 부여**:
     - `sim.hexgrid.RANGED_OFFSETS` (18개 오프셋) 버퍼 `ranged_offsets` (`(18, 2)`, float32, `persistent=False`)를 등록합니다.
     - `self.move`와 동일한 방식(`after = _distance(offset[:, None] - self.ranged_offsets[:, None])` → `geometry = (after - dist, after == 0, 1/(1+dist))` → `self.context` 공유 → `self._pool_context(r_ctx, valid, city_count)`)으로 18개 원거리 타깃 각각의 개체 방향 컨텍스트(`pooled_width=128`)를 계산해 `torch.cat((local, *r_pooled), -1)`을 `self.ranged` (`Linear(128 + local_width + self.pooled_width, 64) → SiLU → Linear(64, 1)`)에 입력합니다.
     - `self.context`는 `move`와 **가중치를 공유**하므로 `move`의 95% 학습 신호가 `self.ranged`의 개체-거리 표현까지 자연스럽게 전이됩니다(추가 파라미터 약 8,192개 이하!).
     - *(참고: `after == 0` 피처가 "해당 타깃 좌표에 적 도시/유닛이 실제로 존재함"을 공개 엔티티 집합에서 직접 전달합니다.)*
   - `rl/ppo.py`(`--arch` choices, `estimated_tensor_bytes`에 `v7` 추가)·`rl/run_gate.py` CLI `--arch` choices에 `"v7"`를 추가하세요(`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변).

2. [P1 · 단위 검증 및 34차 `GPU-32` `--dry-run`]
   - 신규 `tests/rl/test_a43_v7_symmetric_ranged.py`로 아래 5항목을 검증하세요:
     ① **타깃 대칭성 및 컨텍스트 민감성**: 동일 공개 엔티티를 `RANGED_OFFSETS`의 다른 타깃 위치로 이동해도 `v7` `self.ranged`가 반응하며, 특히 `local_map` 변경 없이 패치 밖/엔티티 레이어 변화에도 `ranged` 로짓이 갱신됨을 검증(반면 `v6`의 `ranged`는 `self.context`를 타지 않음을 확인).
     ② **`v6` 큐-불변 크리틱 및 `critic_warmup` 분리 유지**: `local_map`/행 순열/활성 플래그/상대좌표 이동 시 `V(s)` `atol=1e-5` 일치, `critic_warmup` 액터 그래디언트 0.0.
     ③ **`move`/`ranged` `self.context` 공유 그래디언트**: `move` 로짓 역전파 및 `ranged` 로짓 역전파 모두 `self.context`에 유한 그래디언트 생성 확인.
     ④ **회귀·하위 호환**: `v1~v6` 직전 커밋 대비 state_dict·출력 완전 동일, `Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변(`I: 414458fb...`).
     ⑤ **프로파일(`A43_PROFILE=1`)**: `v7` Mock, AMP, `6×2×512`, `worker_torch=[False]*6`, **`VRAM ≤ 75 MiB`**, **`RAM ≤ 2.6 GiB`**.
   - 34차 `GPU-32` **`--dry-run`** 결과를 `docs/submissions/A43.md`에 수록하세요:
     ```powershell
     .venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 `
       --arch v7 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 `
       --run-tag a43_r34_v7_turn_glam --handover-weights best --min-stage-updates 10 `
       --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 `
       --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 `
       --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools `
       --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 `
       --lr 1e-4 --lr-max 1.5e-4 --eval-policy greedy --stop-on-gate-pass --dry-run
     ```
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, 제출 직전 1회 `python -m pytest -q tests/rl tests/eval` (0 failed).
```

---

## `[45단계 · 병렬 2 · 경량 문서 설계]` Claude (`S43`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S43 (문서 전용 설계 메모)]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 과제 **`S43`** 은 **코드 수정 없는 `CONTRACT v0.6` 장기 전략·현실화 사전 설계 메모** 작성 1건이다.
  - 기준 `main`: `H48` PR 병합 후 최신 `main`
  - 작업 브랜치: `s43-v06-realism-design-memo` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `docs/submissions/S43.md` (**단 1파일만 작성!**)
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 필독 최소 파일:
  - `AGENTS.md`, `docs/submissions/H48.md`, `docs/CONTRACT_v0.4.md`
  - `sim/world.py` (`_capture_city`, `_ai_turn` 성벽 건설, `_city_turn` 산출), `sim/env.py` (`OBS_SPEC`, `_obs_global`, `_obs_cities`)
- 제출 규칙: `docs/submissions/S43.md` 작성 후 `S43: Draft CONTRACT v0.6 realism & continue-after-capital design memo` PR 생성 (**Merge 금지**).
```

```text
[본 지시 — S43: CONTRACT v0.6 현실화 & 정복 스노우볼 사전 설계 메모]
- 예상 실행 시간 · 권장 `--jobs`: 코드/테스트 실행 없음(문서 설계 전용, ~5~10분).

아래 4항목을 공개 문명 6 위키 기준 + `sim/world.py`/`sim/env.py` 실측 근거로 간결하게(`~100~180줄`) 정리하세요:
1. **AI 비수도 성벽 건설** (옵트인): 현재 `_ai_turn` L2651-2655 수도 한정 제약 분석, 비수도 확장 시 추가 비용/난이도별 권장 규칙.
2. **점령 후 계속 진행 (`--continue-after-capital`)**: `_capture_city()` 이후 현재 즉시 종료되는 경로 분석, `T80~T120+` 계속 진행 시 스냅샷·종료 조건(`victory`/`capital_lost`/`max_turns`)·보상(인간 정석 비주입: 최종 승리 또는 제국 누적 산출 격차) 설계안.
3. **충성도 · 쾌적도 · 전쟁 피로도 최소 현실화 모델**:
   - 각 메커니즘의 최소 수식(공개 위키 근거), `OBS_SPEC` 변경 범위(`cities` 16→20 또는 `global` 여유 슬롯 활용 — 현재 `global` 32칸 중 미사용 슬롯 명시!), FoW 준수 여부, `state_hash()`/스냅샷 버전(`0.6`) 영향.
4. **CPU 처리 속도 오버헤드 추정 & 구현 단계 분리**:
   - 현재 `GPU-31` `6워커 895.5 steps/s` 기준 예상 속도 저하 폭과, `CONTRACT v0.5`(L2 보정 `R16+R18`) / `v0.6a`(`--continue-after-capital` + 비수도 성벽) / `v0.6b`(충성도·쾌적도·전쟁피로도) 단계 분리 권고안.
```
