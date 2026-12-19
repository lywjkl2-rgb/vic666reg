# 30단계 작업 프롬프트 (docs/PROMPTS_PHASE30.md)

> **실행 순서 안내 (`S29` PR #88 + `A28` PR #89 + `H31` 병합 후 RTX 3050 21차 `128/32 + --lr-max`와 2-AI 모두 새 채팅창 병렬 진행)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`S29` (PR #88)**, **`A28` (PR #89 — 초안(Draft) 해제 후 병합)**, **`H31` (신규 PR)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[즉시 병행 · 사용자 RTX 3050 21차 128/32 + --lr-max Gate-G 완주]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--dry-run` 확인 → `rl.run_gate --preset gate_g --train-size 128 --val-size 32 ... --lr 3e-5 --lr-max 5e-5 --init-weights runs/g20_s64_v32_k2_v2_s64_n14_g/best_ppo.pt ...`** 를 실행합니다!
> 3. **`[30단계 · 2-AI 모두 새 채팅창 병렬 전달 · AGENTS.md §4.5 적용]`**:
>    - **Claude (`S30` · 새 Claude 채팅창)**: `S29` 안 B 채택 — `sim/env.py` 옵트인 `config["obs_cities_layout"] = "legacy" | "cap_reserve_1"` 구현(기본 `"legacy"`·스냅샷 풀·`deity 90/90` 100% 불변).
>    - **6.3 아스트라 (`A29` · 새 Codex 채팅창)**: `S30` 병렬 `--obs-cities-layout {legacy,cap_reserve_1}` CLI·체크포인트 자동 복원 연동 + `rl/run_gate.py --sil-coef <float>` 오버라이드 추가.

---

## `[30단계 · 병렬 1]` Claude (`S30`) 프롬프트 (새 Claude 채팅 전용 · 인수인계 포함)

> 아래 블록 전체를 복사해 **새 Claude Code 채팅창**에 그대로 전달하세요. (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개 원칙 적용)

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S30]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S30`** 1건만 수행한다.
  - 기준 `main`: PR #88(`S29`), PR #89(`A28`), `H31` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `s30-optin-cities-layout-cap-reserve` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S30.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A29` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **기본값 `"legacy"`에서는 게임 규칙·관측 바이트·보상·마스크·`env.config`·스냅샷·`state_hash()` 및 `deity 90/90` 고정 지문 3종이 단 1비트도 바뀌지 않아야 함!**
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #82 (S27)`: `sim/env.py` 옵트인 `config["obs_units_layout"] = "legacy" | "nearest_14_10"` 구현 완료(기본 `"legacy"` 시 `env.config` 키 제거, 스냅샷·`state_hash()` 비포함).
  - `PR #88 (S29)`: `obs["cities"]` (`MAX_CITIES=8`) 반사실 감사(164,457결정) 완료 — 안 B(`cap_reserve_1`: 알려진 주요 AI 수도 전쟁 우선·거리순 최소 1행 예약)가 자국 도시 손실 0건으로 후반 적 수도 `89.2~98.6%→99.9~100%`, `deity contact` 후방 `73.4%→100%`를 회복. 번들(`nearest_14_10 + cap_reserve_1`) 예상 지문: ancient `c4f8b37074ed2bb6cd5752e8`, classical `a504c9e069b33e570fb9f669`, medieval `2c4bbae21c3eb18ce322b16c`.
  - `RTX 3050 20차 (v2 nearest_14_10 + greedy)`: `Gate-G k1` 25회 통과(`0.531`) → `k2` 5회 통과(`0.625`) → `k4` 지속 공성 474승(64시드 과적합·1회차 KL 충격으로 `0.375` 정체). 현재 사용자는 `128/32 + --lr 3e-5 --lr-max 5e-5`로 21차 `Gate-G` 완주를 실행 중.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/CONTRACT_v0.3.md` (`v0.3.5` §2.3 `obs_units_layout` 및 `obs["cities"]` 부록)
  - `docs/submissions/S27.md` (옵트인 레이아웃 구현 패턴), `docs/submissions/S29.md` (§1·§4), `docs/submissions/H31.md`
  - `sim/env.py` (`OBS_UNITS_LAYOUTS`, `__init__`, `_export_state`, `_obs_cities`), `sim/obs_audit.py` (`layout_cities`)
- 완료·제출 규칙:
  - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 + `deity 90/90` 고정 지문 불변 확인
  - `docs/submissions/S30.md` 작성 후 `S30: ...` 제목으로 `main` 대상 PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — S30: `sim/env.py` 옵트인 `config["obs_cities_layout"] = "legacy" | "cap_reserve_1"` 구현 (`S29` 안 B 채택 · 기본 `"legacy"` 및 `deity 90/90` 100% 불변)]

1. [P0 · `S27`과 동일한 무중단 옵트인 패턴으로 `sim/env.py` 확장]
   - 상수 `OBS_CITIES_LAYOUTS = ("legacy", "cap_reserve_1")` 및 인스턴스 속성 `env.obs_cities_layout` 추가.
   - `config["obs_cities_layout"]`: 대소문자 무관 소문자 정규화, 그 외 값(비문자열 포함)은 `ValueError`.
   - **`"legacy"` (기본값)**: 기존 `_obs_cities()` 경로 그대로, `env.config`에서 `"obs_cities_layout"` 키를 제거 → 기존 `env.config`, 관측, 스냅샷, `state_hash()`가 100% 바이트 불변.
   - **`"cap_reserve_1"` (`S29` 안 B, `shape=(8, 16)` 불변, 공개 `known_cities` + 본인 외교 상태 전용)**:
     - 알려진 주요 AI 수도(`1 <= kc["owner"] < w.n_major` and `kc["capital"]`) 중 1행을 `(전쟁 중인 AI 우선, 거리 d 오름차순)`으로 예약하고, 나머지 7행(및 미예약 슬롯)은 기존 A 규칙으로 채운 뒤 A의 상대 순서를 유지(활성 도시 항상 0행).
     - 실제 `env.get_observation()["cities"]`·`cities_mask`가 `sim.obs_audit.layout_cities(city_candidates(env), "cap_reserve_1")`과 매 스텝 100% 바이트 일치해야 합니다.
   - **스냅샷·`state_hash()` 비포함 & 풀 100% 재사용**:
     - `_export_state()`에서 `"obs_cities_layout"`을 제외하고 `_restore()`에서도 검사하지 않아, 기존 `legacy` 스냅샷 풀(`runs/g20_s64_v32_*`, `g20_s128_v32_*`)을 `cap_reserve_1` 환경(또는 `nearest_14_10 + cap_reserve_1` 조합)에 100% 무손실 로드하고 동일한 `state_hash()`를 유지해야 합니다.

2. L1 검증 및 제출 (`docs/submissions/S30.md`)
   - 신규 `tests/sim/test_s30_obs_cities_layout.py`에 ① `"legacy"` 기본/명시/대문자 바이트 동치 및 config 키 부재, ② `"cap_reserve_1"`이 `sim.obs_audit.layout_cities(..., "cap_reserve_1")`과 전 판 바이트 일치 + 다른 관측 키·보상·`state_hash()` 불변, ③ `S29` 원거리 절단 시드에서 `legacy`는 적 수도 누락 → `cap_reserve_1`은 적 수도 포함, ④ 스냅샷 양방향 왕복 로드 & `state_hash()` 동일, ⑤ 잘못된 값 `ValueError`, ⑥ `nearest_14_10 + cap_reserve_1` 조합 지문이 `S29` 예상 지문(`c4f8b37074ed2bb6cd5752e8` / `a504c9e069b33e570fb9f669` / `2c4bbae21c3eb18ce322b16c`)과 정확 일치, ⑦ **기본 `"legacy"` `deity 90/90` 지문 3종 바이트 불변** 테스트를 추가하세요.
   - `ruff check` (0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S30.md` 작성, `S30: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[30단계 · 병렬 2]` 6.3 아스트라 (`A29`) 프롬프트 (새 Codex 채팅 전용 · 인수인계 포함)

> 아래 블록 전체를 복사해 **새 Codex 채팅창**에 그대로 전달하세요. (`AGENTS.md` §4.5: 과제 1건 = 새 채팅 1개 원칙 적용)

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A29]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A29`** 1건만 수행한다.
  - 기준 `main`: PR #88(`S29`), PR #89(`A28`), `H31` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `a29-cities-layout-and-gate-sil-coef` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A29.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S30` 병렬 작업 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 기존 CLI 기본값·드라이런 출력·구형 체크포인트·구형 로그 100% 하위 호환
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #89 (A28)`: `rl/ppo.py --lr-max`, `rl/run_gate.py --lr`/`--lr-max`/`gate_g --init-weights`, 공개 관측 기반 `rollout_frontline_unit_ratio` 구현 완료(`711 passed`).
  - `PR #88 (S29)` → `S30` (Claude 병렬): `sim/env.py`에 옵트인 `config["obs_cities_layout"] = "legacy" | "cap_reserve_1"` 추가 예정(`S27`의 `obs_units_layout`과 완전히 동일한 계약: 기본 `"legacy"` 시 `config` 키 생략, 스냅샷·`state_hash()` 비포함 → 기존 풀 100% 재사용, 체크포인트 메타데이터 귀속).
  - `RTX 3050 20차 (v2 nearest_14_10 + greedy)`: `Gate-G k1` 25회 통과(`0.531`) → `k2` 5회 통과(`0.625`) → `k4` 지속 공성 474승(64시드 과적합 `train 49.7% vs val 37.5%`, `overfit_gap=+0.122`). 현재 사용자는 `128/32 + --lr 3e-5 --lr-max 5e-5`로 21차 `Gate-G` 완주를 실행 중.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/CONTRACT_v0.3.md` (`v0.3.5` §2.3 `obs_units_layout` 및 `obs["cities"]` 부록)
  - `docs/submissions/A26.md` (레이아웃 연동 패턴), `docs/submissions/A28.md`, `docs/submissions/H31.md`
  - `rl/obs_layout.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/eval_compare.py`, `rl/contact_eval.py`, `rl/evolve.py`
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인
  - `docs/submissions/A29.md` 작성 후 `A29: ...` 제목으로 `main` 대상 PR 생성 (**Merge 금지** — 사용자 최종 검토·병합; 가능하면 Draft가 아닌 Ready PR로 생성)

---

[본 지시 — A29: `S30` 병렬 `--obs-cities-layout {legacy,cap_reserve_1}` CLI·체크포인트 자동 복원 연동 + `rl/run_gate.py --sil-coef <float>` 오버라이드]

1. [P0 · `A26`과 동일한 패턴으로 `--obs-cities-layout {legacy,cap_reserve_1}` 연동]
   - `rl/obs_layout.py`:
     - `OBS_CITIES_LAYOUTS = ("legacy", "cap_reserve_1")`, `validate_cities_layout(layout)`, `with_layouts(config, units_layout="legacy", cities_layout="legacy")` (기존 `with_layout(config, layout)` 100% 하위 호환 유지!).
     - `"legacy"`일 때는 `config`에서 `"obs_cities_layout"` 키를 제거해 `S30` 미병합 환경·Mock 환경에서도 100% 호환되게 하세요.
   - `rl/ppo.py`:
     - `PPO(..., obs_cities_layout="legacy")`, `save()` / `restore()` / `train.jsonl`에 `"obs_cities_layout"` 기록·복원(구형 체크포인트·로그 키 부재 시 `"legacy"`).
     - CLI `--obs-cities-layout {legacy,cap_reserve_1}`: `--resume` 시 불일치 차단, `--init-weights` 시 기본 상속 + 새 실험에서 명시 전환 허용(`obs_units_layout`과 동일 규칙).
   - `rl/run_gate.py`:
     - `--obs-cities-layout {legacy,cap_reserve_1}`을 PPO 단계에만 전달(`rl.relay` 풀 생성 단계에는 전달하지 않아 기존 64/32·128/32 풀 100% 재사용), 기존 출력 로그와 배치 불일치 시 중단.
   - `rl/eval_compare.py`, `rl/export_summary.py`, `rl/contact_eval.py`, `rl/evolve.py`:
     - 체크포인트별 `obs_cities_layout` 자동 복원, 후보별 `config` 복사, `summary[name]["obs_cities_layout"]` 및 `contact_eval` 결과 기록, T1 재생(`replay`) 동일 설정 적용.

2. [P1 · 20차 `k4` `overfit_gap = +0.122` 대응 — `rl/run_gate.py --sil-coef <float>` 오버라이드]
   - `rl/run_gate.py`에 선택 옵션 **`--sil-coef <float>`** (기본값 `None` → 미지정 시 기존 프리셋 `0.1` 및 드라이런 출력 100% 불변!, 유한 비음수 `>= 0` 검증)을 추가해 PPO 단계에 전달하도록 하세요. (`k4+` 장기 구간에서 SIL 암기 강도를 `0.05` 등으로 조절할 수 있게 정비)

3. L1 검증 및 제출 (`docs/submissions/A29.md`)
   - 신규 `tests/rl/test_a29_cities_layout_and_sil_coef.py`에 ① `OBS_CITIES_LAYOUTS` 검증 및 `"legacy"` 키 생략, ② `rl.ppo` 체크포인트 저장·`--resume` 불일치 차단·`--init-weights` 상속/전환, ③ `rl.run_gate` `--obs-cities-layout`·`--sil-coef` 드라이런 및 기존 Gate-F~I 기본 드라이런 문자열 일치, ④ `eval_compare`/`export_summary`/`contact_eval` 혼합 체크포인트(`legacy` vs `cap_reserve_1`) config 전달 검증을 추가하세요(`S30` 미병합 상태에서도 단독 통과!).
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인 후, `nearest_14_10 + cap_reserve_1` A/B용 Windows CMD 예시(드라이런 검증 완료)와 함께 `docs/submissions/A29.md` 작성, `A29: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
