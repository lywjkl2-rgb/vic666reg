# 32단계 작업 프롬프트 (docs/PROMPTS_PHASE32.md)

> **실행 순서 및 전달 주의 안내 (전달 대상 AI 꼭 확인!)**:
> 1. **`[선행 · 사용자 수동 처리]`**: GitHub에서 **PR #94 (`S31` · Claude)** 병합, **PR #95 (Codex 중복 Draft)** 닫기(Close without merge), **`H33` (신규 PR)** 병합.
> 2. **`[32단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**:
>    - ⚠️ **전달 주의**: 아래 **섹션 1은 6.3 아스트라(`A30` · 새 Codex 채팅)** 용, **섹션 2는 Claude(`S32` · 새 Claude Code 채팅)** 용입니다! (31단계에서 `A30`이 누락되었으므로 이번엔 **새 Codex 채팅에 반드시 섹션 1 `A30`을 전달**해 주세요!)
> 3. **`[RTX 3050 GPU]`**: `A30`이 `k8` 본 돌파의 핵심 선행 과제이므로 **`A30` PR 병합 직후 23차(`PENDING_BYTES 16 MB + --steps 1024`)** 를 실행합니다(대기 중 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 5분 `rl.contact_eval` 진단만 선택 가능).

---

## `[32단계 · 최우선 1]` 6.3 아스트라 (`A30`) 프롬프트 — **새 Codex 채팅창 전용!**

> ⚠️ **반드시 새 Codex(6.3 아스트라) 채팅창에 복사·전달하세요!** (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개)

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A30]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A30`** 1건만 수행한다.
  - 기준 `main`: PR #94(`S31`), `H33` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `a30-sil-pending-horizon-and-s30-e2e` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A30.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S32` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 기존 CLI 기본값·Gate-F~I 기본 드라이런 출력·구형 체크포인트·구형 로그·`sil.bin` 로드 100% 하위 호환
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #91 (S30)` + `PR #92 (A29)`: `obs_cities_layout` (`legacy` | `cap_reserve_1`) 시뮬레이터 + RL 연동 및 `run_gate.py --sil-coef` 병합 완료.
  - `RTX 3050 22차 (v2_s128_n14_cap, nearest_14_10 + cap_reserve_1 + --sil-coef 0.05)`: **`k1` 5회(`0.781`) → `k2` 5회(`0.719`) → `k4` 10회(`0.469`) → `k8` `0.3125` (40회, +6.25%p vs 21차 `0.250`!)** 로 전 단계 최고치를 경신했으나 `k8` 70회에서 `0.156`으로 진동해 `0.40` 미달.
  - **`H32` + `S31` (PR #94, 12,700롤아웃 해부) 공동 결론**:
    1. `rl/sil.py:19` `PENDING_BYTES = 4_000_000`이 12환경(`6×2`)으로 나뉘어 환경당 `333 KB` ≈ **최대 ~155스텝**만 보관되고 앞부분이 `queue.popleft()`로 조용히 삭제됨. `S31` 실측상 **`k6`/`k8` 승리판의 64~90%가 `155`스텝 초과**, 90분위 에피소드 길이 **`470~766`스텝** → **`PENDING_BYTES` 상향 + `--steps 1024`가 `k8` 돌파의 1순위 필수 조건!**
    2. `rl/rewards.py:60-61` `potential(obs) = -(known_capital_hp(obs) or 0.0) / 200.0`은 `obs["cities"]`에서 적 수도가 일시 절단될 때(`None`) `0.0`(함락과 동일값)으로 튀어 `±0.0475` 가짜 셰이핑 노이즈 유발.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/submissions/A29.md`, `docs/submissions/S30.md`, `docs/submissions/S31.md`, `docs/submissions/H32.md`, `docs/submissions/H33.md`
  - `rl/sil.py`, `rl/rewards.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/log_summary.py`
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인
  - `docs/submissions/A30.md` 작성 후 `A30: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A30: `k8+` 장기 공성 핵심 병목 3종 수정 (`SIL PENDING_BYTES` · 셰이핑 `None` 가드 · `run_gate --steps`) + `S30+A29` 실제 `Civ6EraEnv` 통합 E2E 검증]

1. [P0 · `rl/sil.py` `PENDING_BYTES` 155스텝 앞부분 조용한 절단 해결 + 드롭 계측 로깅]
   - `PENDING_BYTES`를 **`4_000_000 → 16_000_000`** (`16 MB`, 12환경 기준 환경당 `1.33 MB` ≈ **~620스텝** 보존 — `k8` 16턴 에피소드 전 구간 커버! RAM 예산 `4.0 GB` 대비 +12 MB = `0.3%` 수준)으로 상향하세요.
   - `SILBuffer`에 `pending_dropped_steps` (업데이트당/누적 드롭 카운터)를 추가해, `rl/ppo.py` `train.jsonl`에 `sil_pending_dropped_steps`를 기록하고 `rl/log_summary.py` 요약에서도 확인할 수 있게 하세요(기존 `sil.bin` 포맷 및 `MAGIC` 100% 하위 호환!).
   - `tests/rl/`에서 12환경 × 450스텝짜리 장기 성공 에피소드가 `PENDING_BYTES` 절단 `0건`으로 앞부분 스텝까지 전부 SIL에 저장됨을 L1 테스트로 증명하세요.

2. [P0 · `rl/rewards.py` `known_capital_hp(obs) is None` 가짜 셰이핑 스파이크 안전 차단]
   - `shaping_rewards()`에서 **비종료 전이(`not done[i]`) 중 `known_capital_hp(obs)` 또는 `known_capital_hp(next_obs)` 중 하나라도 `None`이면 해당 스텝의 셰이핑을 `0.0`으로 중립 처리**하세요(단, 실제 종료 `done[i]`이며 `not bootstrap[i]`인 흡수 상태는 기존대로 `future = 0.0` 유지 — 정복 시 `+coef * (known_hp / 200)` 정상 부여; 종료 시 `obs` 자체가 `None`이면 `0.0`, `bootstrap[i]`일 때 `obs` 또는 `final_obs`가 `None`이면 `0.0`).
   - 기존 `tests/rl/` 셰이핑 테스트 통과를 확인하고, "수도 HP=180 → 일시 `None` 절단 → 수도 HP=180 복귀" 시퀀스에서 가짜 스파이크가 `0.0`으로 억제됨을 단위 테스트로 검증하세요.

3. [P1 · `S30 + A29` 실제 `Civ6EraEnv` 통합 E2E 검증 (`A29.md` 변경 제안 반영)]
   - `S30`이 병합된 최신 `main` 위에서 실제 `Civ6EraEnv`로:
     - 절단 시드(`1,700,021` T50 등)에서 `--obs-cities-layout legacy` vs `cap_reserve_1`의 실제 `obs["cities"]` 차이 확인,
     - `rl.ppo` (`--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1`) 1회 저장 → 재개 → `rl.eval_compare` 혼합 후보(`legacy` vs `cap_reserve_1`) 및 `rl.export_summary` **실제 T1 재생(`replay`)** 이 오류·불일치 없이 100% 일치함을 테스트로 고정하세요!

4. [P1 · `rl/run_gate.py --steps <int>` 선택 오버라이드 (`S31` 권고 `--steps 1024` 대응)]
   - `rl/run_gate.py`에 선택 옵션 `--steps <int>` (기본값 `None` → 미지정 시 기존 프리셋 `512` 및 Gate-F~I 기본 드라이런 SHA-256 100% 불변!, 양의 정수 검증)를 추가해 PPO 단계에만 전달하세요.

5. L1 검증 및 제출 (`docs/submissions/A30.md`)
   - 신규 `tests/rl/test_a30_sil_pending_shaping_and_s30_e2e.py`로 위 1~4항 전체 검증 + Mock 12환경 (`--steps 1024` 포함) 메모리 실측(`worker_torch=[False]`, RAM ≤ 4.0 GB, VRAM ≤ 2.5 GB).
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인 후, **`A30` 적용 후 23차 `k8 → contact` 본 돌파용 Windows CMD 명령(`--steps 1024`, `--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --sil-coef 0.05`, `--init-weights runs/g20_s128_v32_k4_v2_s128_n14_cap/best_ppo.pt` 또는 `k8` 이어달리기 — `--dry-run` 검증 완료)** 과 함께 `docs/submissions/A30.md` 작성, `A30: ...` 제목으로 `main` 대상 Ready PR을 열어 주세요.
```

---

## `[32단계 · 병렬 2]` Claude (`S32`) 프롬프트 — **새 Claude Code 채팅창 전용!**

> ⚠️ **반드시 새 Claude Code 채팅창에 복사·전달하세요!** (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개)

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S32]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S32`** 1건만 수행한다.
  - 기준 `main`: PR #94(`S31`), `H33` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `s32-assembly-contact-anatomy-and-v04-migration-audit` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/siege_anatomy.py`, `sim/obs_audit.py` (읽기 전용 진단 함수 추가만), `tests/sim/`, `docs/submissions/S32.md`
  - 수정 금지: `sim/env.py`, `sim/world.py`, `data/`, `rl/`, `tests/rl/` (6.3 아스트라 `A30` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 (`sim/siege_anatomy.py` 내부 진단 지표는 절대 `obs`/`reward`/`action_mask`에 노출 금지)
  - **읽기 전용 감사 과제**: 게임 규칙·관측·보상·`sim/env.py` 기본값 `"legacy"` 및 `deity 90/90` 고정 지문 3종은 단 1비트도 바꾸지 말 것!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #94 (S31)`: `k4/k6/k8` 12,700롤아웃 해부 및 `v0.4` 번들 30시드 `Fisher p=1.000`·240판 자국 도시 탈락 `0건` 완료(`783 passed, 1 skipped`).
  - `RTX 3050 22차 (v2_s128_n14_cap, nearest_14_10 + cap_reserve_1 + --sil-coef 0.05)`: **`k1` 5회(`0.781`) → `k2` 5회(`0.719`) → `k4` 10회(`0.469`) → `k8` `0.3125` (+6.25%p vs 21차!)** 로 `v0.4` 번들 실기 우위 입증! 현재 6.3 아스트라(`A30`)가 `PENDING_BYTES 4→16 MB` + `shaping None 가드` + `--steps 1024`를 병렬 구현 중이며, `A30` 병합 직후 23차에서 `k8 → assembly → contact` 본 돌파를 실행할 예정.
  - `H33` 코드 감사에서 `rl/obs_layout.py`가 `"legacy"`일 때 config 키를 제거(`pop`)하므로, `sim/env.py` 기본값을 `v0.4`로 승격하기 전 구형 체크포인트 호환 마이그레이션 영향 감사가 필요함을 확인.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/submissions/S30.md`, `docs/submissions/S31.md`, `docs/submissions/H33.md`
  - `sim/siege_anatomy.py`, `sim/obs_audit.py`, `sim/env.py` (읽기 전용 참조), `rl/run_gate.py` (`gate_g` `assembly`/`contact` 시드 대역·마감 턴 참조, 읽기 전용)
- 완료·제출 규칙:
  - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 + `deity 90/90` 고정 지문 불변 확인
  - `docs/submissions/S32.md` 작성 후 `S32: ...` 제목으로 `main` 대상 PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — S32: 읽기 전용 `assembly`(22턴)·`contact`(30턴) 사전 공성·길이 해부 + `CONTRACT v0.4` 번들 기본값 승격 마이그레이션 영향 감사]

1. [P0 · `Gate-G` 후반 단계(`assembly` · `contact`) 사전 해부 (`S31` 연장선 · 읽기 전용)]
   - `rl/run_gate.py` `gate_g`와 동일한 `prince` 중세 시드 대역(`assembly`: `min_units=4, max_dist=2`, 마감 **22턴**, 통과 기준 `0.25`; `contact`: `min_units=2, max_dist=3`, 마감 **30턴**, 통과 기준 `0.1875`)에서 훈련/검증 표본(각 32~64 시작점)을 수집하고 `S31`과 같은 축으로 정량 해부하세요:
     - **시작 상태**: 초기 목표 수도 HP(중앙/평균/만피율/성벽율), 반경 2·3칸 아군 근접/원거리/공성 병력, AI 수비 유닛 수, 아군 총 유닛 수, 알려진 도시 수(`>8` 비율).
     - **정책별(`Conquest`, `ε=25%`, `ε=50%`, `Random`) 롤아웃**: Gate 마감(`22턴`/`30턴`) 내 정복률, 에피소드당 결정 수(중앙·90분위·최대, **`>512` · `>620` (`PENDING_BYTES 16 MB` 기준!) · `>1024` 비율**), `hp_drop == 0` 실패판의 회복 상쇄 vs 접근 실패 분해.
     - **관측 절단 비교 (`legacy+legacy` vs `nearest_14_10 + cap_reserve_1`)**: `assembly`/`contact` 롤아웃 중 `obs["units"]` 가시 적 탈락률과 `obs["cities"]` 목표 수도 절단율이 번들에서 얼마나 감소하는지 수치화.
   - 핵심 질문에 수치로 답하세요:
     1. `A30` (`PENDING_BYTES 16 MB` ≈ `~620`스텝 + `--steps 1024`)으로 **`assembly`(22턴)와 `contact`(30턴)의 승리판 결정 수가 충분히 보존되는가**, 아니면 `contact`(30턴)에서 추가 상향(예: `32 MB` 또는 `relay_max_turns` 조정)이 필요한가?
     2. `k8 → assembly` (`min_best 0.40 → 0.25`) 및 `assembly → contact` (`0.25 → 0.1875`) 전환 구간에 `k4 → k8` 같은 숨은 절벽이 있는가?

2. [P1 · `CONTRACT v0.4` 번들(`nearest_14_10 + cap_reserve_1`) 기본값 승격 마이그레이션 영향 감사 (읽기 전용)]
   - `sim/env.py`는 수정하지 않고, 향후 `S33`+`A31`에서 기본값을 `nearest_14_10 + cap_reserve_1`로 승격할 때 영향을 받는 모든 항목을 파일·함수 단위로 체크리스트화하세요:
     - `sim/env.py` 기본값 2곳 및 `env.config` 키 보관 규칙(기본값일 때 키 생략 vs 명시 — 기존 `state_hash()`·스냅샷 풀·`rl/obs_layout.py`의 `"legacy"` 키 `pop` 호환성 포함!),
     - `tests/sim/` 내 `DEITY_FINGERPRINTS` 및 `"legacy"` 기본값을 가정하는 모든 기존 테스트 목록(`grep`/정적 조사),
     - `v0.4` 승격 시 `S*`(Claude)와 `A*`(6.3 아스트라)의 안전한 2단계 순서(예: 1단계 `A*`가 `with_layouts`에서 `"legacy"` 명시 전달 → 2단계 `S*`가 기본값 전환) 제안.

3. L1 검증 및 제출 (`docs/submissions/S32.md`)
   - 신규 `tests/sim/test_s32_assembly_contact_and_v04_audit.py`로 진단 함수 결정론성·공개/비공개 경계·`sim/env.py` 기본값 `"legacy"` 및 `deity 90/90` 지문 불변을 검증하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S32.md` 작성, `S32: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
