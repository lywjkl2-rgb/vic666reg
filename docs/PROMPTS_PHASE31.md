# 31단계 작업 프롬프트 (docs/PROMPTS_PHASE31.md)

> **실행 순서 안내 (`S30` PR #91 + `A29` PR #92 + `H32` 병합 후 RTX 3050 22차 `v0.4` 번들 A/B와 2-AI 모두 새 채팅창 병렬 진행)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`S30` (PR #91)**, **`A29` (PR #92)**, **`H32` (신규 PR)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[즉시 병행 · 사용자 RTX 3050 22차 v0.4 번들 실기 A/B]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--dry-run` 확인 → `rl.run_gate ... --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --sil-coef 0.05 ...`** 를 실행합니다(기존 `128/32` 풀 6개 즉시 `SKIP` 재사용!).
> 3. **`[31단계 · 2-AI 모두 새 채팅창 병렬 전달 · AGENTS.md §4.5 적용]`**:
>    - **Claude (`S31` · 새 Claude 채팅창)**: 읽기 전용 `k8` 실패 공성 해부(`hp_drop_med=0` 원인 분해) & `k6` 징검다리 반사실 타당성 + `v0.4` 번들(`nearest_14_10 + cap_reserve_1`) `VIC-Classic`/`Conquest` 30시드 동등성 감사.
>    - **6.3 아스트라 (`A30` · 새 Codex 채팅창)**: `rl/sil.py` `PENDING_BYTES` 155스텝 앞부분 절단 수정(`4→16 MB` + 드롭 로깅) + `rl/rewards.py` `known_capital_hp==None` 가짜 셰이핑 차단 + `S30+A29` 실제 `Civ6EraEnv` 통합 E2E·T1 재생 검증 + `rl/run_gate.py --steps` 선택 오버라이드.

---

## `[31단계 · 병렬 1]` Claude (`S31`) 프롬프트 (새 Claude 채팅 전용 · 인수인계 포함)

> 아래 블록 전체를 복사해 **새 Claude Code 채팅창**에 그대로 전달하세요. (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개 원칙 적용)

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S31]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S31`** 1건만 수행한다.
  - 기준 `main`: PR #91(`S30`), PR #92(`A29`), `H32` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `s31-k8-siege-anatomy-and-v04-bundle-audit` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/obs_audit.py` 또는 `sim/siege_anatomy.py` (읽기 전용 진단 함수 추가만), `tests/sim/`, `docs/submissions/S31.md`
  - 수정 금지: `sim/env.py`, `sim/world.py`, `data/`, `rl/`, `tests/rl/` (6.3 아스트라 `A30` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 (`sim/siege_anatomy.py` 내부 진단 지표는 절대 `obs`/`reward`/`action_mask`에 노출 금지)
  - **읽기 전용 감사 과제**: 게임 규칙·관측·보상·`sim/env.py` 기본값 `"legacy"` 및 `deity 90/90` 고정 지문 3종은 단 1비트도 바꾸지 말 것!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #91 (S30)` + `PR #92 (A29)`: 옵트인 `config["obs_cities_layout"] = "legacy" | "cap_reserve_1"` (`S29` 안 B) 및 RL CLI/체크포인트 연동 완료. 번들(`nearest_14_10 + cap_reserve_1`) `deity 90/90` 지문 3종 확인(`c4f8b370…`, `a504c9e0…`, `2c4bbae2…`).
  - `RTX 3050 21차 (v2_s128_n14_g, 128/32 + --lr 3e-5 --lr-max 5e-5 + greedy)`: **`k1` 5회(`0.594`) → `k2` 5회(`0.625`) → `k4` 50회(`0.531`, `overfit_gap=-0.140`, 지속 215승) 역사적 3단계 연속 돌파!**
  - 단 `k8`은 `best=0.250(30회)→0.156(70회)`로 `0.40` 미달. `H32` 진단: `tr_cd_k8` 초기 수도 HP 중앙값 `194` (`k4` `158`), `va_cd_k8` 실패 판들의 `hp_drop_med = 0`, `rl/sil.py PENDING_BYTES` 155스텝 앞부분 절단 확인. 현재 사용자는 `S30+A29` 번들(`v2_s128_n14_cap`) 22차 A/B를 실행 중.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/submissions/S30.md`, `docs/submissions/H32.md`
  - `sim/siege_anatomy.py`, `sim/obs_audit.py` (`baseline_scores`, `stage_fingerprint`), `sim/snapshot_pool.py` (`play_to_capture_countdown`)
- 완료·제출 규칙:
  - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 + `deity 90/90` 고정 지문 불변 확인
  - `docs/submissions/S31.md` 작성 후 `S31: ...` 제목으로 `main` 대상 PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — S31: 읽기 전용 `k8` 실패 공성 해부 & `k6` 징검다리 반사실 타당성 + `v0.4` 번들 30시드 기준선·다도시 감사]

1. [P0 · `k4 → k8` 절벽 정량 해부 (`turns_before_capture = 4, 6, 8` 비교 · 읽기 전용)]
   - `prince` 중세(`stage="medieval"`, `difficulty="prince"`) `capture_countdown` 스냅샷(`turns_before_capture = (4, 6, 8)`, 동일 시드 대역 32~64개 표본)에서 시작 상태 및 16턴(`k8`)·13턴(`k6`)·10턴(`k4`) 진행을 정량 비교하세요:
     - 시작 상태 비교: 초기 목표 수도 총 HP(중앙/평균/성벽 유무), 목표 수도 반경 2칸·3칸 내 아군 근접/원거리/공성 유닛 수, 가장 가까운 아군 군사 유닛 거리, 전쟁 중 여부, 아군 총 유닛 수.
     - 정책별(`VICRandomPolicy`, `VICClassicConquestPolicy`, 단순 전진/공격 없는 대기 대비) 정복률·미함락 시 수도 HP 감소량·`hp_drop == 0` 비율·에피소드당 결정 수(중앙/90분위/`>155`·`>512` 비율).
   - 핵심 질문 2가지에 수치로 답하세요:
     1. **`k8`에서 `hp_drop == 0` 실패가 많은 환경적 원인**은 무엇인가? (예: 시작 시 목표 수도까지 거리가 멀어 접근 중 교전/분산, 성벽 방어력/자동 회복 +20/턴 상쇄, 공성/원거리 부족 등)
     2. **`k4`와 `k8` 사이에 `k6` 징검다리**를 두면 시작 상태(초기 수도 HP·거리·전선 유닛 수)와 정복률 간극이 절반 수준으로 매끄럽게 메워지는지, 아니면 `k8` 자체의 `relay_max_turns`·롤아웃 구조 개선(`A30` `PENDING_BYTES` + `--steps`)만으로 충분한지 권고안을 제시하세요.

2. [P1 · `v0.4` 번들(`nearest_14_10 + cap_reserve_1`) 기본값 승격 사전 감사]
   - `sim/obs_audit.py`의 `baseline_scores()`를 확장(기본값 `obs_cities_layout="legacy"` 하위 호환)해 실제 `Civ6EraEnv`에서 **`legacy+legacy` vs `nearest_14_10 + cap_reserve_1`** 의 `VIC-Classic` / `VIC-Classic-Conquest` 30시드(`prince` 중세 및 `deity` 중세 각 30시드) 승률·점령 수·생존율·Fisher 정확 검정 $p$를 보고하세요.
   - `S29`에서 남긴 확인 과제인 **플레이어 도시가 5~8개 이상인 후반 상태에서 `cap_reserve_1`의 자국 도시 탈락 빈도**도 함께 점검하세요(단순 합성/후반 표본 측정, `sim/env.py` 미수정).

3. L1 검증 및 제출 (`docs/submissions/S31.md`)
   - 신규 `tests/sim/test_s31_k8_and_bundle_audit.py`로 진단 함수 결정론성·공개/비공개 경계·`sim/env.py` 기본값 및 `deity 90/90` 지문 불변을 검증하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S31.md` 작성, `S31: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[31단계 · 병렬 2]` 6.3 아스트라 (`A30`) 프롬프트 (새 Codex 채팅 전용 · 인수인계 포함)

> 아래 블록 전체를 복사해 **새 Codex 채팅창**에 그대로 전달하세요. (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개 원칙 적용)

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A30]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A30`** 1건만 수행한다.
  - 기준 `main`: PR #91(`S30`), PR #92(`A29`), `H32` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `a30-sil-pending-horizon-and-s30-e2e` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A30.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S31` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 기존 CLI 기본값·Gate-F~I 기본 드라이런 출력·구형 체크포인트·구형 로그·`sil.bin` 로드 100% 하위 호환
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #91 (S30)` + `PR #92 (A29)`: `obs_cities_layout` (`legacy` | `cap_reserve_1`) 시뮬레이터 + RL 연동 및 `run_gate.py --sil-coef` 병합 완료.
  - `RTX 3050 21차 (v2_s128_n14_g, 128/32 + --lr 3e-5 --lr-max 5e-5 + greedy)`: **`k1` 5회(`0.594`) → `k2` 5회(`0.625`) → `k4` 50회(`0.531`, `overfit_gap=-0.140`, 지속 215승) 돌파!** 단 `k8`은 `best=0.250(30회)→0.156(70회)`로 실패.
  - **`H32` 핵심 병목 발견**:
    1. `rl/sil.py:19` `PENDING_BYTES = 4_000_000`이 12환경(`6×2`)으로 나뉘어 환경당 `333 KB` ≈ **최대 ~155스텝**만 보관되고 그 앞 스텝이 `queue.popleft()`로 조용히 삭제됨! `k8` 평균 `349.9`스텝(승리판 최대 `213`스텝, 실패판 `317~358`스텝)의 **초반 집결·접근·포위 구간(앞 100~350스텝)이 SIL에 전혀 저장되지 못함!**
    2. `rl/rewards.py:60-61` `potential(obs) = -(known_capital_hp(obs) or 0.0) / 200.0`은 `obs["cities"]`에서 적 수도가 일시 절단될 때(`known_capital_hp is None`) `0.0`(함락과 동일값!)으로 튀어 `±0.0475` 가짜 셰이핑 노이즈를 유발함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/submissions/A29.md`, `docs/submissions/S30.md`, `docs/submissions/H32.md`
  - `rl/sil.py`, `rl/rewards.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/log_summary.py`
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인
  - `docs/submissions/A30.md` 작성 후 `A30: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A30: `k8+` 장기 공성 핵심 병목 3종 수정 (`SIL PENDING_BYTES` · 셰이핑 `None` 가드 · `run_gate --steps`) + `S30+A29` 실제 `Civ6EraEnv` 통합 E2E 검증]

1. [P0 · `rl/sil.py` `PENDING_BYTES` 155스텝 앞부분 조용한 절단 해결 + 드롭 계측 로깅]
   - `PENDING_BYTES`를 **`4_000_000 → 16_000_000`** (`16 MB`, 12환경 기준 환경당 `1.33 MB` ≈ **~620스텝** 보존 — `k8` 16턴 에피소드 전 구간 커버! RAM 예산 `4.0 GB` 대비 +12 MB = `0.3%` 수준)으로 상향하세요.
   - `SILBuffer`에 `pending_dropped_steps` (및 `reset_step_stats()` 또는 누적/업데이트당 드롭 카운터)를 추가해, `rl/ppo.py` `train.jsonl`에 `sil_pending_dropped_steps`를 기록하고 `rl/log_summary.py`에서 0보다 큰 경우(또는 항상 요약 행에) 확인할 수 있게 하세요(기존 `sil.bin` 포맷 및 `MAGIC` 100% 하위 호환!).
   - `tests/rl/`에서 12환경 × 450스텝짜리 장기 성공 에피소드가 `PENDING_BYTES` 절단 0건으로 앞부분 스텝까지 전부 SIL에 저장됨을 L1 테스트로 증명하세요.

2. [P0 · `rl/rewards.py` `known_capital_hp(obs) is None` 가짜 셰이핑 스파이크 안전 차단]
   - 현재 `potential(obs) = -(known_capital_hp(obs) or 0.0) / 200.0`은 적 수도가 `obs["cities"]`에서 일시 절단(`None`)되었을 때 `0.0`(함락!)으로 오인해 `shaping_rewards`에 가짜 `+coef*0.95` / `-coef*0.95` 스파이크를 발생시킵니다.
   - `shaping_rewards()`에서 **비종료 전이(`not done[i]`) 중 `known_capital_hp(obs)` 또는 `known_capital_hp(next_obs)` 중 하나라도 `None`이면 해당 스텝의 셰이핑을 `0.0`으로 중립 처리**하세요(단, 실제 종료 `done[i]`이며 `not bootstrap[i]`인 흡수 상태는 기존대로 `future = 0.0` 유지 — 정복 시 `+coef * (known_hp / 200)` 정상 부여; 종료 시 `obs` 자체가 `None`이면 `0.0`!).
   - 기존 `tests/rl/`의 셰이핑 테스트와 포텐셜 기반 무편향성(보존 성질)이 유지되는지 확인하고, "수도 HP=180 → 일시 `None` 절단 → 수도 HP=180 복귀" 시퀀스에서 가짜 스파이크가 `0.0`으로 억제됨을 단위 테스트로 검증하세요.

3. [P1 · `S30 + A29` 실제 `Civ6EraEnv` 통합 E2E 검증 (`A29.md` 변경 제안 반영)]
   - `S30`이 병합된 최신 `main` 위에서 실제 `Civ6EraEnv`로:
     - 동일 절단 시드(`1,700,021` T50 등)에서 `--obs-cities-layout legacy` vs `cap_reserve_1`의 실제 `obs["cities"]` 차이 확인,
     - `rl.ppo` (`--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1`) 1회 저장 → 재개 → `rl.eval_compare` 혼합 후보(`legacy` vs `cap_reserve_1`) 및 `rl.export_summary` **실제 T1 재생(`replay`)** 이 오류·불일치 없이 100% 일치함을 테스트로 고정하세요!

4. [P1 · `rl/run_gate.py --steps <int>` 선택 오버라이드 (`k8+` 장기 롤아웃 실험용)]
   - `rl/run_gate.py`에 선택 옵션 `--steps <int>` (기본값 `None` → 미지정 시 기존 프리셋 `512` 및 Gate-F~I 기본 드라이런 SHA-256 100% 불변!, 양의 정수 검증)를 추가해 PPO 단계에만 전달하세요. (`k8+`에서 `--steps 768` 또는 `1024`로 업데이트당 완료 에피소드 밀도를 늘리는 실험에 사용!)

5. L1 검증 및 제출 (`docs/submissions/A30.md`)
   - 신규 `tests/rl/test_a30_sil_pending_shaping_and_s30_e2e.py`로 위 1~4항 전체 검증 + Mock 12환경 메모리 실측(`worker_torch=[False]`, RAM ≤ 4.0 GB, VRAM ≤ 2.5 GB).
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인 후, **`A30` 적용 후 23차 `k8` 돌파용 Windows CMD 명령(`--dry-run` 검증 완료)** 과 함께 `docs/submissions/A30.md` 작성, `A30: ...` 제목으로 `main` 대상 Ready PR을 열어 주세요.
```
