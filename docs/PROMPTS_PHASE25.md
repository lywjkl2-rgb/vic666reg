# 25단계 작업 프롬프트 (docs/PROMPTS_PHASE25.md)

> **실행 순서 안내 (정상 3-AI 병렬 · 아키텍처 병목 돌파 집중)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`A23` (PR #72)**, **`S24` (PR #73)**, **`H25` (PR #74)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[25단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **6.3 아스트라 (`A24` · `rl/`, `tests/rl/`)**: 16차 실측(`g20_s64_v32_k1` 보류 `0.21875`, 훈련 `12.9%`)의 근본 원인인 `rl/models.py` 단순 평균 풀링 병목을 해결하는 **`EntityAttentionPolicy` (`--arch v2`)** 구현(활성 엔티티 쿼리 + Multi-Head Attention + Max/Mean 풀링 + `local_map` 중심 3×3 스킵 · `v1` 100% 하위 호환).
>    - **Claude (`S25` · `sim/`, `data/`, `tests/sim/`)**: **`k=1` 관측 가시성·절단 정밀 감사** — 중세 `prince` `k=1` 64개 시작점에서 실제 점령 결정 스텝의 `obs["cities"]`(상한 8), `obs["units"]`(상한 24), `obs["action_mask"]`에 목표 적 수도와 활성 유닛이 누락 없이 들어 있는지 정량 검증 + `deity 90/90` 지문 불변 확인.

---

## `[25단계 · 병렬 1]` 6.3 아스트라 (`A24`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라(ChatGPT/Codex)에 그대로 전달하세요.

```text
PR #72(A23), PR #73(S24), PR #74(H25) 모두 main에 병합 완료했습니다! A23의 `--sil-max-per-seed`, `--weight-decay`, `--post-eval` 모두 깔끔하게 통과했습니다.

그런데 RTX 3050 16차 실측(`g20_s64_v32_k1`, 64/32 풀, 35회)에서 결정적인 아키텍처 병목이 드러났습니다:
- `k=1`(점령 1턴 전, 정복 기준선 100%, 무작위 17.7%)에서 64시드로 늘리자 훈련 정복률이 오히려 `12.92%` (`233/1,803`), 보류 최고점도 `0.21875` (`7/32` → iter 35 `0.125`)로 무작위 수준에 머물렀습니다.
- **원인 분석 (`sim/env.py` ↔ `rl/models.py`)**:
  1. 적 수도의 정확한 상대 방향 `(dr, dc) = ((kc["r"]-cr)/16, (kc["c"]-cc)/16)`은 오직 `obs["cities"]` (`8×16`)에만 들어 있습니다(`local_map`에는 적 도시/유닛 채널 없음).
  2. 그런데 `rl/models.py`의 `SetEncoder`가 모든 도시(8개)와 모든 유닛(활성 유닛 `units[:, 0]` 포함 24개)을 **동일 가중치 평균 풀링**으로 합쳐 버려, 활성 유닛의 정체와 인접 적 수도의 정확한 1칸 방향 `(dr, dc)`가 희석됩니다!
  3. 게다가 `local_map`은 `stride=2` `Conv2d` 2회로 `17×17 → 5×5`로 뭉개져 중심 3×3 인접 타일 해상도가 손실됩니다.

계약(`obs`/`action_mask`/`Discrete(96)`)과 규칙은 **단 1바이트도 바꾸지 않고** 신경망 아키텍처(`rl/models.py`)만으로 이 병목을 근본 해결하는 `A24`를 Claude `S25`와 병렬로 진행해 주세요!

[vic666reg — A24: 활성 엔티티 어텐션 신경망 `EntityAttentionPolicy` (`--arch v2`) + 체크포인트 자동 로드 + `rl/run_gate.py --arch` & `--run-tag` 연결]

최신 `main`(PR #72 + #73 + #74 병합 후)에서 `a24-entity-attention-policy-v2` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/H25.md`, `rl/models.py`, `rl/ppo.py`, `rl/eval_compare.py`, `rl/export_summary.py`, `rl/contact_eval.py`, `rl/run_gate.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `rl/`, `tests/rl/`, 보고서 `docs/submissions/A24.md`만 수정 · `sim/`은 Claude가 병렬로 `S25` 작업 중이므로 건드리지 마세요! Zero Information Leakage · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 예산 **VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB** · 기존 `v1` 체크포인트 및 CLI 기본값 100% 하위 호환을 준수하세요.)

1. [P0 · 핵심 아키텍처 개선] `EntityAttentionPolicy` (`--arch v2`) 구현 (`rl/models.py`)
   - 기존 `Policy`는 `arch="v1"`로 100% 그대로 유지하고, 팩토리 `build_policy(arch: str = "v1") -> nn.Module`를 추가하세요.
   - `EntityAttentionPolicy` (`arch="v2"`, 파라미터 ~1.5M~3.0M 경량 설계, fp32/AMP 지원):
     1. **활성 엔티티 명시적 추출 (Query)**: `units[:, 0]` (유닛 페이즈 활성 유닛, 마스크 적용)과 `cities[:, 0]` (도시 페이즈 활성 도시, 마스크 적용) + `scalar(global + tech_civic)`로 **현재 의사결정 주체 쿼리 벡터**를 구성하세요.
     2. **Query-Conditioned Multi-Head Cross-Attention + Max-Pool + Mean-Pool**:
        - `cities` (`8×16`, `cities_mask`)와 `units` (`24×16`, `units_mask`) 각각에 대해 ① 엔티티 임베딩(`16 → 128`, `LayerNorm` + `SiLU`), ② 활성 쿼리가 엔티티 집합에 집중하는 **Multi-Head Cross-Attention (예: 4 heads, dim 128, `key_padding_mask`로 무효 슬롯 마스킹, 모든 슬롯 무효 시 안전 0벡터)**, ③ **Max-Pool** (가장 두드러진 엔티티 신호 보존) + **Mean-Pool**을 결합하세요!
        - 이렇게 하면 활성 유닛이 인접 1칸 적 수도의 `(dr, dc, hp, is_capital)`에 희석 없이 직접 집중할 수 있습니다(규칙·전략 하드코딩 0%, 순수 일반 어텐션 구조!).
     3. **`local_map` 중심 3×3 고해상도 스킵 연결**: 기존 `Conv2d` 피라미드 외에 `local_map[:, 7:10, 7:10, :]` (`3×3×14 = 126`)을 `Linear(126, 64) + SiLU`로 직접 연결해 인접 1칸 지형·강·소유권 해상도를 보존하세요.
     4. **체크포인트 자동 감지**: `rl/ppo.py`에서 체크포인트 저장 시 `"arch": arch`를 기록하고, `rl/ppo.py` (`--init-weights`, `--resume`), `rl/eval_compare.py`, `rl/export_summary.py`, `rl/contact_eval.py`, `rl/evolve.py`에서 체크포인트의 `"arch"`(구형 체크포인트에 키가 없으면 `"v1"`)를 읽어 자동으로 올바른 모델을 로드하도록 통일하세요.

2. [P0 · CLI & Gate 러너 연결] `rl/ppo.py` & `rl/run_gate.py`
   - `rl/ppo.py`: `--arch {v1,v2}` (기본 `"v1"` → 기존 동작 100% 불변), `train.jsonl`에 `"arch"` 기록.
   - `rl/run_gate.py`: `--arch {v1,v2}` 및 `--run-tag <str>` (예: `--arch v2 --run-tag v2_s64` → 풀 파일은 기존 `g20_s64_v32_*`를 그대로 재사용하면서 학습 출력 폴더만 `runs/g20_v2_s64_k1` 등으로 분리해 `v1`과 `v2`를 같은 풀 위에서 공정 비교 가능!) 지원.

3. [P0 · 아키텍처 개선 실증 스모크] `v1` vs `v2` 소규모 대조 검증 (`docs/submissions/A24.md`)
   - 같은 `k=1` 소규모 풀(예: 훈련 16~32 / 보류 8~16, 동일 시드·동일 하이퍼파라미터·4~6회 업데이트, Linux CPU)에서 `v1` vs `v2`의 파라미터 수, 전향/역전파 속도, RSS, 그리고 훈련/보류 정복률 변화 추이를 비교해 `docs/submissions/A24.md`에 기록하세요.

4. L1 검증 및 제출 (`docs/submissions/A24.md`)
   - 신규 `tests/rl/test_a24.py`에 ① `v2` 전향/역전파·NaN/Inf 0건·전 슬롯 무효(`cities_mask` 또는 `units_mask` all-False) 안전성·액션 마스크 준수, ② 구형 `v1` 체크포인트와 신규 `v2` 체크포인트의 `ppo`/`eval_compare`/`export_summary` 자동 로드 호환성, ③ `rl/run_gate.py --arch v2 --run-tag v2_s64 --dry-run` (기존 64/32 풀 재사용 + 출력 경로 분리) 검증 테스트를 추가하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 전체 `tests/sim tests/eval tests/rl`) 통과 확인 후 `docs/submissions/A24.md` 작성, `A24: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[25단계 · 병렬 2]` Claude (`S25`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #72(A23), PR #73(S24), PR #74(H25) 모두 main에 병합 완료했습니다. PR #73 리뷰/CI 대기는 종료하시고, S24로 4단계 난이도 물리 사다리(prince/king/emperor/deity)를 완벽히 완결해 주셔서 감사합니다!

한편 RTX 3050 16차 실측(`g20_s64_v32_k1`, 64/32 풀)에서 `k=1` 보류가 `0.21875`에 묶였고, `rl/models.py`의 `SetEncoder` 단순 평균 풀링 병목이 규명되어 아스트라가 `A24` (`EntityAttentionPolicy v2`)로 해결하는 중입니다.
이와 병렬로 `sim/` 측에서도 **`k=1` 점령 결정 스텝의 관측(`obs`)에 숨은 절단(truncation)이나 가시성 누락이 정말 0%인지**를 정밀 감사하는 `S25`를 진행해 주세요!

[vic666reg — S25: `k=1` 점령 결정 스텝 `obs` 가시성·절단 정밀 감사(`MAX_CITIES=8` / `MAX_UNITS=24` / `action_mask`) + `deity 90/90` 불변 검증]

최신 `main`(PR #72 + #73 + #74 병합 후)에서 `s25-k1-obs-visibility-audit` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/H25.md`, `sim/env.py` (`_obs_cities`, `_obs_units`, `_obs_local`), `sim/siege_anatomy.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S25.md`만 수정 · `rl/`은 아스트라가 병렬로 `A24` 작업 중이므로 건드리지 마세요! **실제 버그가 없는 한 게임 규칙·관측·보상·마스크 및 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. [P0 · `k=1` 관측 완전성 정밀 감사] 중세 `prince` `k=1` 64개 시작점(`g20_s64_v32_tr_cd_k1`과 동일 시드 `4,100,000+` 또는 `1,400,000+` 64판)에서 `VICClassicConquestPolicy`가 실제로 수도를 점령하는 마지막 턴의 **결정 스텝 관측(`obs`)**을 읽기 전용으로 감사하세요:
   - 점검 항목 5가지:
     1. **목표 적 수도 `obs["cities"]` 포함률**: 점령 스텝 및 직전 스텝들에서 목표 적 수도가 `obs["cities"][:8]` 안에 실제로 들어 있는 비율(`MAX_CITIES=8` 절단으로 밀려나는 판이 몇 %인지).
     2. **목표 적 수도 상대 좌표 `(dr, dc)` 및 공개 HP 정확성**: `obs["cities"][i, 4:6] * 16`이 실제 `(target.r - active_unit.r, target.c - active_unit.c)` 및 `DIRS[capture_action - A_MOVE]`와 100% 일치하는지, 그리고 점령 직전 스텝의 `obs["cities"][i, 7] * 200`이 실제 공개 기억 HP와 일치하는지.
     3. **활성 유닛 `obs["units"][0]` 표현 정확성**: `PH_UNIT` 점령 스텝에서 `obs["units"][0]`이 항상 활성 유닛 자신이며, `is_melee`/HP/MP/전투력이 정확히 들어 있는지, 그리고 `MAX_UNITS=24` 절단으로 인접 적 수비대가 누락되는 비율은 몇 %인지.
     4. **의사결정 스텝 수 & `A_PASS` vs `A_MOVE` 비율**: `k=1` 1턴 안에 정책이 내리는 총 결정 스텝 수(도시/기술/비전선 유닛 포함)와 그중 실제 점령에 기여하는 전선 유닛 스텝의 비율(신용 할당 노이즈 규모 정량화!).
     5. 만약 `obs`에 계약(`CONTRACT v0.3.5`) 위반 누락/버그가 발견되면 정확히 보고하고, 버그가 없다면 **"관측 완전성 `100%` 확인 → 병목은 순수 `rl/models.py` 표현/어텐션(`A24 v2`) 및 스텝 신용 할당에 있음"**을 수치로 확정해 `docs/submissions/S25.md`에 기록하세요.

2. L1 검증 및 제출 (`docs/submissions/S25.md`)
   - 신규 `tests/sim/test_s25_k1_obs_audit.py`에 ① `k=1` 점령 스텝에서 목표 적 수도가 `obs["cities"]`에 존재하고 `(dr, dc)`가 `DIRS[capture_action - A_MOVE]`와 정확히 일치함, ② `obs["units"][0]`이 활성 유닛 자신임, ③ 감사 헬퍼의 읽기 전용·결정론성, ④ **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S25.md` 작성, `S25: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
